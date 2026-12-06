"""Общая проверка разбиения и метрик третьего этапа."""

import hashlib

import numpy as np
import pandas as pd

from config import BASELINE_DIR, GROUP_COL, N_SPLITS, ROOT, TARGET
from src.data import DATASET_PATH, load_data, prepare_data
from src.validation import calculate_metrics

STAGE3_DIR = ROOT / "experiments" / "stage3"
BASELINE_NAME = "cip_credential_median"
METRICS = ["mae", "rmse", "r2"]


def load_verified_development():
    """Development и пять фолдов этапа 2 из сохранённого splits.csv.

    Фолды не пересчитываются через make_splits(): GroupKFold в разных версиях
    scikit-learn раскладывает группы по-разному, и результат зависел бы от версии.
    """
    reference = BASELINE_DIR / "splits.csv"
    splits = pd.read_csv(reference, dtype=str)
    splits = splits[splits["split"].eq("development")].reset_index(drop=True)
    if not DATASET_PATH.is_file():
        prepare_data()

    dev_df = load_data().set_index("row_id").loc[splits["row_id"]].reset_index()
    if not dev_df[GROUP_COL].eq(splits[GROUP_COL]).all() or dev_df[TARGET].isna().any():
        raise ValueError("Датасет не совпадает с разбиением этапа 2.")

    folds = splits["validation_fold"].astype(int).to_numpy()
    cv_splits = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k))
                 for k in range(1, N_SPLITS + 1)]
    for fit_idx, val_idx in cv_splits:
        if dev_df[GROUP_COL].iloc[fit_idx].isin(dev_df[GROUP_COL].iloc[val_idx]).any():
            raise ValueError(f"Группа {GROUP_COL} попала и в train, и в validation.")

    baseline_table = pd.read_csv(BASELINE_DIR / "metrics.csv")
    baseline_mae = baseline_table.loc[baseline_table["baseline"].eq(BASELINE_NAME), "mae_mean"].item()
    return dev_df, cv_splits, float(baseline_mae), hashlib.sha256(reference.read_bytes()).hexdigest()


def evaluate_predictions(dev_df, cv_splits, predictions, experiments, baseline_mae):
    """Собрать общие таблицы из прогнозов в порядке validation каждого фолда."""
    if predictions.keys() != experiments.keys():
        raise ValueError("Для каждого эксперимента нужны настройки и прогнозы.")

    fold_rows, oof_blocks = [], []
    for experiment_id, settings in experiments.items():
        for fold, ((fit_idx, val_idx), y_pred) in enumerate(
            zip(cv_splits, predictions[experiment_id], strict=True), start=1
        ):
            val = dev_df.iloc[val_idx]
            oof_blocks.append(pd.DataFrame({
                "experiment_id": experiment_id,
                "row_id": val["row_id"].to_numpy(),
                "fold": fold,
                "y_true": val[TARGET].to_numpy(),
                "y_pred": y_pred,
            }))
            fold_rows.append({
                "experiment_id": experiment_id,
                "fold": fold,
                **settings,
                "train_rows": len(fit_idx),
                "validation_rows": len(val_idx),
                **calculate_metrics(val[TARGET], y_pred),
            })

    oof = pd.concat(oof_blocks, ignore_index=True)
    rows_per_experiment = oof.groupby("experiment_id").size()
    if oof.duplicated(["experiment_id", "row_id"]).any() or not rows_per_experiment.eq(len(dev_df)).all():
        raise ValueError("У каждой development-строки должен быть один прогноз на эксперимент.")

    fold_metrics = pd.DataFrame(fold_rows)
    aggregated = fold_metrics.groupby("experiment_id", sort=False)[METRICS].agg(["mean", "std"])
    aggregated.columns = [f"{metric}_{stat}" for metric, stat in aggregated.columns]
    model_info = pd.DataFrame.from_dict(experiments, orient="index")
    summary = model_info.join(aggregated)
    summary["mae_oof"] = [
        calculate_metrics(part["y_true"], part["y_pred"])["mae"]
        for _, part in oof.groupby("experiment_id", sort=False)
    ]
    summary["delta_mae"] = summary["mae_mean"] - baseline_mae
    summary["improvement_pct"] = -100 * summary["delta_mae"] / baseline_mae
    return fold_metrics, summary.rename_axis("experiment_id").reset_index(), oof
