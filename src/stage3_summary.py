"""Общее сравнение и настройки кандидата третьего этапа."""

import json

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold

from config import BASELINE_DIR, GROUP_COL, N_SPLITS, RANDOM_STATE, ROOT, TARGET
from src.features import build_features, get_feature_columns
from src.linear_models import _pipeline
from src.stage3_evaluation import BASELINE_NAME, STAGE3_DIR, load_verified_development

BLOCKS = ("linear", "feature_selection", "ensembles")
BASELINE_ID = "S2_BASE"
SELECTED_ID = "S3_EGOR_06"
METRIC_COLUMNS = ["mae_mean", "mae_std", "rmse_mean", "rmse_std", "r2_mean", "r2_std", "mae_oof"]


def collect_comparison(baseline_mae, splits_sha256):
    """Собрать сравнение из сохранённых результатов без повторного обучения."""
    stage2 = pd.read_csv(BASELINE_DIR / "metrics.csv").assign(
        model=lambda rows: rows["baseline"].map({
            BASELINE_NAME: "Медиана по CIP и квалификации",
            "cip_median": "Медиана по CIP",
            "global_median": "Общая медиана",
        }),
        experiment_id=lambda rows: rows["baseline"].map({
            BASELINE_NAME: BASELINE_ID, "cip_median": "S2_CIP", "global_median": "S2_GLOBAL",
        }),
        feature_set=lambda rows: rows["baseline"].map({
            BASELINE_NAME: "program_base", "cip_median": "CIPCODE", "global_median": "intercept",
        }),
        anomaly_policy="none", protocol="fixed_cv",
        candidate=lambda rows: rows["baseline"].eq(BASELINE_NAME),
        source="experiments/baseline/metrics.csv",
        settings="experiments/baseline/report.md",
    )
    historical = pd.read_csv(ROOT / "experiments" / "anomalies" / "experiment_metrics.csv").assign(
        experiment_id=lambda rows: rows["experiment"].map({
            "EXP_01": "S2_CATBOOST_NONE", "EXP_02": "S2_CATBOOST_IQR", "EXP_03": "S2_CATBOOST_IF",
        }),
        model="CatBoost", feature_set="program_base",
        anomaly_policy=lambda rows: rows["experiment"].map({
            "EXP_01": "none", "EXP_02": "iqr", "EXP_03": "isolation_forest",
        }),
        protocol="stage2_history", candidate=False,
        source="experiments/anomalies/experiment_metrics.csv",
        settings="experiments/anomalies/run_metadata.json",
    )
    tables = [stage2, historical]
    for name in BLOCKS:
        folder = STAGE3_DIR / name
        metadata = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))
        if metadata["splits_sha256"] != splits_sha256 or metadata["baseline_mae"] != baseline_mae:
            raise ValueError(f"Блок {name} использовал другое разбиение или baseline.")
        if metadata.get("holdout_evaluated", metadata.get("holdout", {}).get("evaluated")) is not False:
            raise ValueError(f"Блок {name} не подтвердил, что test остался отложенным.")
        params = json.loads((folder / "params.json").read_text(encoding="utf-8"))
        table = pd.read_csv(folder / "metrics.csv")
        table = table.assign(
            protocol=table["experiment_id"].map({key: value["protocol"] for key, value in params.items()}),
            candidate=lambda rows: rows["anomaly_policy"].eq("none"),
            source=f"experiments/stage3/{name}/metrics.csv",
            settings=f"experiments/stage3/{name}/params.json",
        )
        tables.append(table)

    combined = pd.concat(tables, ignore_index=True)
    combined["delta_mae"] = combined["mae_mean"] - baseline_mae
    combined["improvement_pct"] = -100 * combined["delta_mae"] / baseline_mae
    columns = [
        "experiment_id", "model", "feature_set", "anomaly_policy", "protocol",
        *METRIC_COLUMNS, "delta_mae", "improvement_pct", "candidate", "source", "settings",
    ]
    result = combined[columns].sort_values("mae_mean", kind="stable").reset_index(drop=True)
    if result.isna().any().any() or not result["experiment_id"].is_unique:
        raise ValueError("У экспериментов должны быть полные метрики и уникальные ID.")
    return result


def build_checkpoint():
    dev, _, baseline_mae, digest = load_verified_development()
    comparison = collect_comparison(baseline_mae, digest)
    best = comparison.loc[comparison["candidate"]].iloc[0]
    if best["experiment_id"] != SELECTED_ID:
        raise ValueError("Лучший кандидат по MAE изменился. Команде нужно обновить решение.")

    settings_path = ROOT / best["settings"]
    settings = json.loads(settings_path.read_text(encoding="utf-8"))[SELECTED_ID]
    feature_set = settings["feature_set"]
    categorical, numerical = get_feature_columns(feature_set)
    x = build_features(dev, feature_set)
    search_info = settings["search"]
    regressor = Ridge(**settings["model_params"])
    search = GridSearchCV(
        _pipeline(categorical, numerical, regressor),
        {"model__alpha": search_info["alpha_grid"]},
        scoring=search_info["scoring"],
        cv=GroupKFold(n_splits=search_info["folds"]),
        error_score="raise",
    )
    search.fit(x, dev[TARGET], groups=dev[GROUP_COL])

    baseline_folds = pd.read_csv(BASELINE_DIR / "fold_metrics.csv")
    baseline_folds = baseline_folds[baseline_folds["baseline"].eq(BASELINE_NAME)].set_index("fold")
    selected_folds = pd.read_csv(settings_path.with_name("fold_metrics.csv"))
    selected_folds = selected_folds[selected_folds["experiment_id"].eq(SELECTED_ID)].set_index("fold")
    wins = int(selected_folds["mae"].lt(baseline_folds["mae"]).sum())
    result = {
        "experiment_id": SELECTED_ID,
        "model": "Ridge",
        "feature_set": feature_set,
        "features": categorical + numerical,
        "preprocessing": settings["preprocessing"],
        "params": search.best_estimator_.named_steps["model"].get_params(),
        "random_state": RANDOM_STATE,
        "anomaly_policy": settings["anomaly_policy"],
        "selection": {
            "metric": "MAE",
            "mae_mean": float(best["mae_mean"]),
            "baseline_mae_mean": baseline_mae,
            "delta_mae": float(best["delta_mae"]),
            "improvement_pct": float(best["improvement_pct"]),
            "outer_folds_better_than_baseline": wins,
            "outer_cv": {"method": "GroupKFold", "folds": N_SPLITS, "group": GROUP_COL,
                         "splits_sha256": digest, "assignments": "experiments/baseline/splits.csv"},
            "alpha_by_outer_fold": search_info["best_alpha_by_outer_fold"],
            "comparison": "experiments/stage3/comparison.csv",
        },
        "full_development_search": {
            "method": "GroupKFold", "folds": search_info["folds"], "group": GROUP_COL,
            "rows": len(dev), "scoring": search_info["scoring"],
            "alpha_grid": search_info["alpha_grid"],
            "selected_alpha": float(search.best_params_["model__alpha"]),
            "trials": [
                {"alpha": float(alpha), "mae_mean": -float(score)}
                for alpha, score in zip(search.cv_results_["param_model__alpha"],
                                        search.cv_results_["mean_test_score"], strict=True)
            ],
        },
        "holdout_evaluated": False,
    }
    comparison.to_csv(STAGE3_DIR / "comparison.csv", index=False, float_format="%.8f")
    (STAGE3_DIR / "final_model.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    result = build_checkpoint()
    print(f"{result['experiment_id']}: MAE={result['selection']['mae_mean']:.2f}, "
          f"alpha={result['params']['alpha']:g}")
