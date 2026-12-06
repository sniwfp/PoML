"""Общая проверка разбиения и метрик третьего этапа."""

import hashlib
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd

from config import BASELINE_DIR, ROOT, TARGET
from src.data import DATASET_PATH, load_data, prepare_data
from src.validation import calculate_metrics, make_splits

STAGE3_DIR = ROOT / "experiments" / "stage3"
BASELINE_NAME = "cip_credential_median"
METRICS = ["mae", "rmse", "r2"]


def load_verified_development():
    """Воспроизвести разбиение этапа 2, не перезаписывая его CSV."""
    reference = (BASELINE_DIR / "splits.csv").read_bytes()
    if not DATASET_PATH.is_file():
        prepare_data()

    backup = DATASET_PATH.parent / "stage3_splits_reference.csv"
    try:
        with backup.open("xb") as stream:
            stream.write(reference)
    except FileExistsError:
        if backup.read_bytes() != reference:
            raise ValueError("Разбиение не совпадает с сохранённой копией этапа 2.")

    with TemporaryDirectory(prefix="poml-splits-") as directory:
        dev_df, _, cv_splits = make_splits(load_data(), output_dir=directory)
        if (Path(directory) / "splits.csv").read_bytes() != reference:
            raise ValueError("Воспроизведённые назначения отличаются от этапа 2.")

    baseline_table = pd.read_csv(BASELINE_DIR / "metrics.csv")
    baseline_mae = baseline_table.loc[baseline_table["baseline"].eq(BASELINE_NAME), "mae_mean"].item()
    return dev_df, cv_splits, float(baseline_mae), hashlib.sha256(reference).hexdigest()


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
