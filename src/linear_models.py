"""Linear Regression и Ridge на общих фолдах третьего этапа."""

import json
import platform
from importlib.metadata import version

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import DATA_VERSION, GROUP_COL, N_SPLITS, RANDOM_STATE, TARGET, TEST_SIZE
from src.features import build_features, get_feature_columns
from src.stage3_evaluation import STAGE3_DIR, evaluate_predictions, load_verified_development

OUT_DIR = STAGE3_DIR / "linear"
FEATURE_SETS = ("program_base", "program_extended")
INNER_FOLDS = 3
ALPHAS = (0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
RIDGE_PARAMS = {"alpha": 1.0, "solver": "lsqr", "tol": 1e-8}


def _pipeline(categorical, numerical, regressor):
    transformers = [("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)]
    if numerical:
        numeric_pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ])
        transformers.append(("numerical", numeric_pipeline, numerical))
    return Pipeline([
        ("features", ColumnTransformer(transformers, sparse_threshold=1.0)),
        ("model", regressor),
    ])


def run_linear_models(dev_df, cv_splits, baseline_mae, splits_sha256):
    """Запустить фиксированные оценки и вложенный подбор Ridge на development."""
    registry = pd.read_csv(STAGE3_DIR / "features" / "feature_registry.csv").set_index("feature")
    allowed = set(registry.index[registry["status"].eq("allowed")])
    experiments, predictions, parameters, trials = {}, {}, {}, []
    feature_columns = {name: get_feature_columns(name) for name in FEATURE_SETS}
    for feature_set, (categorical, numerical) in feature_columns.items():
        if not set(categorical + numerical).issubset(allowed):
            raise ValueError(f"Набор {feature_set} содержит признаки вне списка allowed.")

    for prefix, model_name, tune in ((1, "LinearRegression", False), (3, "Ridge", False), (5, "Ridge", True)):
        for number, feature_set in enumerate(FEATURE_SETS, start=prefix):
            name = f"S3_EGOR_{number:02d}"
            regressor = LinearRegression() if model_name == "LinearRegression" else Ridge(**RIDGE_PARAMS)
            categorical, numerical = feature_columns[feature_set]
            pipeline = _pipeline(categorical, numerical, regressor)
            experiments[name] = {
                "model": model_name,
                "feature_set": feature_set,
                "anomaly_policy": "none",
            }
            parameters[name] = {
                **experiments[name],
                "features": categorical + numerical,
                "model_params": regressor.get_params(),
                "protocol": "nested_cv" if tune else "fixed_cv",
                "seed": RANDOM_STATE,
                "preprocessing": {
                    "categorical": "OneHotEncoder(handle_unknown=ignore)",
                    "numerical": ["медианное заполнение", "масштабирование"] if numerical else [],
                },
            }
            if tune:
                parameters[name]["search"] = {
                    "cv": "GroupKFold", "folds": INNER_FOLDS, "group": GROUP_COL,
                    "scoring": "neg_mean_absolute_error", "alpha_grid": ALPHAS,
                    "best_alpha_by_outer_fold": {},
                }
            predictions[name] = []
            for fold, (fit_idx, val_idx) in enumerate(cv_splits, start=1):
                fit_df, val_df = dev_df.iloc[fit_idx], dev_df.iloc[val_idx]
                fit_x = build_features(fit_df, feature_set)
                val_x = build_features(val_df, feature_set)
                estimator = pipeline
                if tune:
                    search = GridSearchCV(
                        pipeline, {"model__alpha": ALPHAS}, scoring="neg_mean_absolute_error",
                        cv=GroupKFold(n_splits=INNER_FOLDS), error_score="raise",
                    )
                    search.fit(fit_x, fit_df[TARGET], groups=fit_df[GROUP_COL])
                    estimator = search.best_estimator_
                    best = search.best_params_["model__alpha"]
                    parameters[name]["search"]["best_alpha_by_outer_fold"][fold] = best
                    for index, alpha in enumerate(search.cv_results_["param_model__alpha"]):
                        trials.append({
                            "experiment_id": name, "outer_fold": fold, "alpha": float(alpha),
                            **{f"inner_mae_{i + 1}": -float(search.cv_results_[f"split{i}_test_score"][index])
                               for i in range(INNER_FOLDS)},
                            "inner_mae_mean": -float(search.cv_results_["mean_test_score"][index]),
                            "selected": index == search.best_index_,
                        })
                else:
                    estimator.fit(fit_x, fit_df[TARGET])
                predictions[name].append(estimator.predict(val_x))
            print(f"{name} {model_name} {feature_set} — готово", flush=True)

    fold_metrics, metrics, oof = evaluate_predictions(
        dev_df, cv_splits, predictions, experiments, baseline_mae,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, table in (
        ("fold_metrics.csv", fold_metrics), ("metrics.csv", metrics),
        ("oof_predictions.csv", oof), ("tuning_trials.csv", pd.DataFrame(trials)),
    ):
        table.to_csv(OUT_DIR / filename, index=False, float_format="%.8f")
    metadata = {
        "data_version": DATA_VERSION, "splits_sha256": splits_sha256, "baseline_mae": baseline_mae,
        "development_rows": len(dev_df), "development_groups": int(dev_df[GROUP_COL].nunique()),
        "outer_cv": {"method": "GroupKFold", "folds": N_SPLITS, "group": GROUP_COL},
        "holdout": {"method": "GroupShuffleSplit", "group_share": TEST_SIZE, "seed": RANDOM_STATE,
                    "evaluated": False},
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")},
    }
    for filename, payload in (("params.json", parameters), ("run_metadata.json", metadata)):
        (OUT_DIR / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
    _write_report(metrics, parameters, baseline_mae)
    return metrics


def _write_report(metrics, parameters, baseline_mae):
    best = metrics.loc[metrics["mae_mean"].idxmin()]
    tuned = metrics[metrics["experiment_id"].map(
        lambda name: parameters[name]["protocol"] == "nested_cv"
    )].set_index("feature_set")
    fixed = metrics[metrics["experiment_id"].map(
        lambda name: parameters[name]["protocol"] == "fixed_cv"
    ) & metrics["model"].eq("Ridge")].set_index("feature_set")
    lines = [
        "# Линейные модели",
        "",
        "Проверяем, улучшают ли укрупнённый CIP и сочетание CIP с квалификацией качество "
        "линейного прогноза и помогает ли регуляризация.",
        "",
        "Использованы пять сохранённых фолдов по OPEID6. OneHotEncoder обучался внутри "
        "каждого train, неизвестные категории игнорировались. Ridge сравнили с фиксированным "
        "alpha = 1 и с подбором alpha по MAE на трёх внутренних групповых фолдах. "
        "Внешний validation использовался для оценки. Отложенный test не оценивался.",
        "",
        "| Эксперимент | Модель | Признаки | MAE ± SD, долл. | RMSE ± SD, долл. | R² ± SD | ΔMAE, долл. | Улучшение, % |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in metrics.itertuples(index=False):
        label = "Ridge с подбором" if parameters[row.experiment_id]["protocol"] == "nested_cv" else row.model
        lines.append(
            f"| {row.experiment_id} | {label} | {row.feature_set} "
            f"| {row.mae_mean:.2f} ± {row.mae_std:.2f} | {row.rmse_mean:.2f} ± {row.rmse_std:.2f} "
            f"| {row.r2_mean:.4f} ± {row.r2_std:.4f} | {row.delta_mae:+.2f} | {row.improvement_pct:+.2f} |"
        )
    lines += [
        "",
        f"Средняя MAE лучшего baseline этапа 2 — {baseline_mae:.2f} доллара. "
        f"Лучший линейный вариант, `{best['experiment_id']}`, дал MAE {best['mae_mean']:.2f}. "
        f"Разница относительно baseline составляет {best['delta_mae']:+.2f} доллара.",
        "",
        "Влияние подбора относительно фиксированного Ridge с alpha = 1 по каждому набору:",
    ]
    for feature_set in FEATURE_SETS:
        tuned_row = tuned.loc[feature_set]
        values = parameters[tuned_row["experiment_id"]]["search"]["best_alpha_by_outer_fold"]
        alphas = ", ".join(f"{value:g}" for value in values.values())
        delta = tuned_row["mae_mean"] - fixed.loc[feature_set, "mae_mean"]
        lines.append(f"- `{feature_set}` — alpha по внешним фолдам {alphas}, изменение MAE {delta:+.2f} доллара.")
    lines += [
        "",
        "Результаты относятся к программам с опубликованным доходом. Признаки вузов "
        "и фильтрация аномалий исключены, поскольку доступность этих полей "
        "на момент прогноза не подтверждена в реестре.",
        "",
        "Запуск из корня проекта — `python -m src.linear_models`. Выбранные alpha по фолдам "
        "записаны в `params.json`, оценки всех вариантов поиска — в `tuning_trials.csv`.",
    ]
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    print(run_linear_models(*load_verified_development()).to_string(index=False))
