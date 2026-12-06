"""CatBoost и Random Forest на общих фолдах третьего этапа.

    python -m src.ensemble_models
"""

import hashlib
import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import BASELINE_DIR, DATA_VERSION, GROUP_COL, N_SPLITS, RANDOM_STATE, TARGET, TEST_SIZE
from src.data import DATASET_PATH, load_data, prepare_data
from src.features import build_features, get_feature_columns
from src.stage3_evaluation import BASELINE_NAME, STAGE3_DIR, evaluate_predictions

OUT_DIR = STAGE3_DIR / "ensembles"
THREADS = 6
INNER_FOLDS = 3
N_TRIALS = 12

# Стартовые настройки CatBoost взяты с этапа 2, чтобы сравнение было прямым.
DEFAULT_PARAMS = {
    "CatBoost": {"iterations": 300, "depth": 6, "learning_rate": 0.1},
    "RandomForest": {"n_estimators": 300, "max_features": 0.5, "min_samples_leaf": 3},
}
SEARCH_SPACES = {
    "CatBoost": {
        "iterations": [300, 600, 1000],
        "depth": [4, 6, 8],
        "learning_rate": [0.03, 0.1],
        "l2_leaf_reg": [1, 3, 10],
    },
    "RandomForest": {
        "n_estimators": [200, 400],
        "max_features": [0.2, 0.5, 1.0],
        "min_samples_leaf": [1, 3, 5, 10],
        "max_depth": [None, 30],
    },
}

# id: (модель, набор признаков, loss CatBoost, подбор параметров)
EXPERIMENTS = {
    "S3_ZAHAR_01": ("CatBoost", "program_base", "RMSE", False),
    "S3_ZAHAR_02": ("CatBoost", "program_base", "MAE", False),
    "S3_ZAHAR_03": ("CatBoost", "program_extended", "MAE", False),
    "S3_ZAHAR_04": ("RandomForest", "program_base", None, False),
    "S3_ZAHAR_05": ("RandomForest", "program_extended", None, False),
    "S3_ZAHAR_06": ("CatBoost", "program_extended", "MAE", True),
    "S3_ZAHAR_07": ("RandomForest", "program_extended", None, True),
}


def load_development():
    """Development и пять фолдов этапа 2 по сохранённому splits.csv.

    GroupKFold в разных версиях scikit-learn раскладывает группы по фолдам
    по-разному, поэтому назначения берём из файла, а не пересчитываем.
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
    cv_splits = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(1, N_SPLITS + 1)]
    for fit_idx, val_idx in cv_splits:
        if dev_df[GROUP_COL].iloc[fit_idx].isin(dev_df[GROUP_COL].iloc[val_idx]).any():
            raise ValueError("Группа попала и в train, и в validation.")

    baseline = pd.read_csv(BASELINE_DIR / "metrics.csv").set_index("baseline")
    sha256 = hashlib.sha256(reference.read_bytes()).hexdigest()
    return dev_df, cv_splits, float(baseline.loc[BASELINE_NAME, "mae_mean"]), sha256


def make_model(model_name, categorical, loss, params):
    if model_name == "CatBoost":
        return CatBoostRegressor(
            **params, loss_function=loss, cat_features=categorical, random_seed=RANDOM_STATE,
            thread_count=THREADS, allow_writing_files=False, verbose=0,
        )
    encoder = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])
    forest = RandomForestRegressor(**params, random_state=RANDOM_STATE, n_jobs=THREADS)
    return Pipeline([("encode", encoder), ("model", forest)])


def search_params(model_name, fit_x, y, groups, categorical, loss):
    """Перебор конфигураций на внутренних групповых фолдах обучающей части.

    Возвращает лучшие параметры и строки журнала попыток.
    """
    candidates = list(ParameterSampler(SEARCH_SPACES[model_name], N_TRIALS, random_state=RANDOM_STATE))
    inner = list(GroupKFold(n_splits=INNER_FOLDS).split(fit_x, groups=groups))
    log = []
    for params in candidates:
        maes = []
        for inner_fit, inner_val in inner:
            model = make_model(model_name, categorical, loss, params)
            model.fit(fit_x.iloc[inner_fit], y.iloc[inner_fit])
            maes.append(np.abs(model.predict(fit_x.iloc[inner_val]) - y.iloc[inner_val]).mean())
        log.append({**params, **{f"inner_mae_{i}": m for i, m in enumerate(maes, start=1)},
                    "inner_mae_mean": np.mean(maes)})
    best = int(np.argmin([row["inner_mae_mean"] for row in log]))
    for i, row in enumerate(log):
        row["selected"] = i == best
    return candidates[best], log


def run_ensembles(dev_df, cv_splits, baseline_mae, splits_sha256):
    experiments, predictions, parameters, trials = {}, {}, {}, []
    for experiment_id, (model_name, feature_set, loss, tune) in EXPERIMENTS.items():
        categorical, _ = get_feature_columns(feature_set)
        experiments[experiment_id] = {"model": model_name, "feature_set": feature_set,
                                      "anomaly_policy": "none"}
        parameters[experiment_id] = {
            **experiments[experiment_id], "features": categorical, "loss_function": loss,
            "preprocessing": ("категории строками, кодирование внутри CatBoost" if model_name == "CatBoost"
                              else "OneHotEncoder(handle_unknown=ignore), обучается на train фолда"),
            "protocol": "nested_cv" if tune else "fixed_cv", "seed": RANDOM_STATE,
        }
        if tune:
            parameters[experiment_id]["search"] = {
                "space": SEARCH_SPACES[model_name], "trials": N_TRIALS, "sampler": "ParameterSampler",
                "cv": "GroupKFold", "folds": INNER_FOLDS, "group": GROUP_COL, "scoring": "MAE",
                "best_params_by_outer_fold": {},
            }
        else:
            parameters[experiment_id]["model_params"] = DEFAULT_PARAMS[model_name]

        predictions[experiment_id] = []
        for fold, (fit_idx, val_idx) in enumerate(cv_splits, start=1):
            fit_df, val_df = dev_df.iloc[fit_idx], dev_df.iloc[val_idx]
            fit_x, val_x = build_features(fit_df, feature_set), build_features(val_df, feature_set)
            y = fit_df[TARGET]
            params = DEFAULT_PARAMS[model_name]
            if tune:
                params, log = search_params(model_name, fit_x, y, fit_df[GROUP_COL], categorical, loss)
                parameters[experiment_id]["search"]["best_params_by_outer_fold"][fold] = params
                trials += [{"experiment_id": experiment_id, "outer_fold": fold, **row} for row in log]
            model = make_model(model_name, categorical, loss, params)
            model.fit(fit_x, y)
            predictions[experiment_id].append(model.predict(val_x))
            print(f"{experiment_id} фолд {fold} готов", flush=True)

    fold_metrics, metrics, oof = evaluate_predictions(
        dev_df, cv_splits, predictions, experiments, baseline_mae)
    save_results(fold_metrics, metrics, oof, pd.DataFrame(trials), parameters,
                 dev_df, baseline_mae, splits_sha256)
    return metrics


def save_results(fold_metrics, metrics, oof, trials, parameters, dev_df, baseline_mae, splits_sha256):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in (("fold_metrics.csv", fold_metrics), ("metrics.csv", metrics),
                        ("oof_predictions.csv", oof), ("tuning_trials.csv", trials)):
        table.to_csv(OUT_DIR / name, index=False, float_format="%.8f")
    metadata = {
        "data_version": DATA_VERSION, "splits_sha256": splits_sha256, "baseline_mae": baseline_mae,
        "development_rows": len(dev_df), "development_groups": int(dev_df[GROUP_COL].nunique()),
        "outer_cv": {"method": "GroupKFold", "folds": N_SPLITS, "group": GROUP_COL},
        "holdout": {"method": "GroupShuffleSplit", "group_share": TEST_SIZE,
                    "seed": RANDOM_STATE, "evaluated": False},
        "threads": THREADS, "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "catboost")},
    }
    for name, payload in (("params.json", parameters), ("run_metadata.json", metadata)):
        (OUT_DIR / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")


if __name__ == "__main__":
    print(run_ensembles(*load_development()).to_string(index=False))
