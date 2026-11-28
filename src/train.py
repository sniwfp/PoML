"""Три способа обработки аномалий при одном фиксированном CatBoost.

Запуск из корня: python -m src.train
"""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from config import (
    ANOMALY_FEATURES, CATEGORICAL_FEATURES, DATA_VERSION, FEATURES,
    GROUP_COL, MISSING_VALUES, NUMERICAL_FEATURES, RANDOM_STATE, TARGET,
)
from src.ml_anomalies import (
    IF_PARAMS, OUT_DIR, detect_isolation_forest, numeric_anomaly_features,
    run_isolation_forest_analysis,
)
from src.stat_anomalies import detect_iqr
from src.validation import calculate_metrics

MODEL_PARAMS = {
    "iterations": 300,
    "depth": 6,
    "learning_rate": 0.1,
    "random_seed": RANDOM_STATE,
    "loss_function": "RMSE",
    "thread_count": 4,
    "verbose": False,
    "allow_writing_files": False,
}
EXPERIMENTS = {"EXP_01": "Без удаления", "EXP_02": "Удаление IQR", "EXP_03": "Удаление IF"}
CATEGORY_MISSING = "__MISSING__"


def _model_features(fit_df, val_df):
    """Категории — строки; медианы чисел — только по оставшимся train-строкам."""
    fit, val = fit_df[FEATURES].copy(), val_df[FEATURES].copy()
    for data in (fit, val):
        for column in CATEGORICAL_FEATURES:
            data[column] = (data[column].astype("string").str.strip()
                            .replace(MISSING_VALUES, pd.NA).fillna(CATEGORY_MISSING).astype(str))
        for column in NUMERICAL_FEATURES:
            data[column] = pd.to_numeric(data[column], errors="raise").replace(
                [np.inf, -np.inf], np.nan)
    if NUMERICAL_FEATURES:
        medians = fit[NUMERICAL_FEATURES].median().fillna(0)
        fit[NUMERICAL_FEATURES] = fit[NUMERICAL_FEATURES].fillna(medians)
        val[NUMERICAL_FEATURES] = val[NUMERICAL_FEATURES].fillna(medians)
    return fit, val


def _check_splits(data, cv_splits):
    """Не принимать случайно пересекающиеся или неполные CV-разбиения."""
    target = pd.to_numeric(data[TARGET], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(target).all():
        raise ValueError("В development должен быть конечный числовой таргет.")
    if data[GROUP_COL].isna().any() or data["row_id"].isna().any() or not data["row_id"].is_unique:
        raise ValueError("Нужны уникальные row_id и непустые группы.")
    if len(cv_splits) < 2:
        raise ValueError("Для сравнительного CV нужны хотя бы два фолда.")
    seen = np.zeros(len(data), dtype=int)
    for fit_idx, val_idx in cv_splits:
        for indices in (fit_idx, val_idx):
            indices = np.asarray(indices)
            if (indices.ndim != 1 or not len(indices) or indices.dtype.kind not in "iu"
                    or np.any(indices < 0) or np.any(indices >= len(data))
                    or len(np.unique(indices)) != len(indices)):
                raise ValueError("Некорректные позиционные индексы фолда.")
        if np.intersect1d(fit_idx, val_idx).size or len(fit_idx) + len(val_idx) != len(data):
            raise ValueError("Train и validation должны разделять development без пересечения.")
        if data.iloc[fit_idx][GROUP_COL].isin(data.iloc[val_idx][GROUP_COL]).any():
            raise ValueError("Группы train и validation пересекаются.")
        seen[val_idx] += 1
    if not np.all(seen == 1):
        raise ValueError("Каждая development-строка должна быть в validation ровно один раз.")


def run_anomaly_experiments(train_df, cv_splits, output_dir=OUT_DIR):
    """Вернуть итоговые метрики и сохранить результаты на неизменных фолдах.

    Финальный test не принимается. Детекторы каждый раз получают только
    обучающую часть фолда; validation не фильтруется и не используется для fit.
    """
    cv_splits = list(cv_splits)
    _check_splits(train_df, cv_splits)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    oof = {experiment: np.full(len(train_df), np.nan) for experiment in EXPERIMENTS}
    fold_rows, assignments = [], []
    for fold, (fit_idx, val_idx) in enumerate(cv_splits, start=1):
        fit_df, val_df = train_df.iloc[fit_idx], train_df.iloc[val_idx]
        anomaly_data = numeric_anomaly_features(fit_df)
        masks = {
            "EXP_01": np.zeros(len(fit_df), dtype=bool),
            "EXP_02": detect_iqr(anomaly_data),
            "EXP_03": detect_isolation_forest(anomaly_data),
        }
        assignments.append(val_df[["row_id", GROUP_COL]].assign(validation_fold=fold))
        for experiment, mask in masks.items():
            retained = fit_df.iloc[np.flatnonzero(~mask)]
            if len(retained) < 2 or retained[GROUP_COL].nunique() < 2:
                raise ValueError(f"{experiment}, фолд {fold}: после фильтрации слишком мало строк/групп.")
            fit_x, val_x = _model_features(retained, val_df)
            model = CatBoostRegressor(**MODEL_PARAMS)
            model.fit(fit_x, retained[TARGET], cat_features=CATEGORICAL_FEATURES)
            prediction = model.predict(val_x)
            oof[experiment][val_idx] = prediction
            metrics = calculate_metrics(val_df[TARGET], prediction)
            fold_rows.append({
                "experiment": experiment, "fold": fold,
                "train_rows_before": len(fit_df), "train_rows_after": len(retained),
                "removed_rows": int(mask.sum()), "removed_share": float(mask.mean()),
                "train_groups_before": fit_df[GROUP_COL].nunique(),
                "train_groups_after": retained[GROUP_COL].nunique(),
                "validation_rows": len(val_df), "validation_groups": val_df[GROUP_COL].nunique(),
                **metrics,
            })
            print(f"{experiment}, фолд {fold}/{len(cv_splits)}: MAE={metrics['mae']:.2f}, "
                  f"удалено {mask.sum():,} ({mask.mean():.1%})", flush=True)

    folds = pd.DataFrame(fold_rows)
    reference = folds.loc[folds["experiment"].eq("EXP_01")].set_index("fold")["mae"]
    folds["delta_mae"] = folds["mae"] - folds["fold"].map(reference)
    columns = ["mae", "rmse", "r2", "delta_mae", "removed_rows", "removed_share"]
    summary = folds.groupby("experiment", sort=False)[columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["mae_oof"] = [calculate_metrics(train_df[TARGET], oof[e])["mae"] for e in summary.index]
    summary = summary.reset_index()
    folds.to_csv(output_dir / "fold_metrics.csv", index=False, float_format="%.8f")
    summary.to_csv(output_dir / "experiment_metrics.csv", index=False, float_format="%.8f")
    split_rows = pd.concat(assignments).set_index("row_id").loc[train_df["row_id"]].reset_index()
    split_rows.to_csv(output_dir / "cv_assignments.csv", index=False)
    predictions = train_df[["row_id"]].copy()
    for experiment, values in oof.items():
        predictions[experiment] = values
    predictions.to_csv(output_dir / "oof_predictions.csv", index=False, float_format="%.8f")

    # Описательное сравнение выполняется отдельно от обучения всех CV-моделей.
    _, comparison = run_isolation_forest_analysis(train_df, output_dir)
    metadata = {
        "data_version": DATA_VERSION, "development_rows": len(train_df),
        "development_groups": int(train_df[GROUP_COL].nunique()), "folds": len(cv_splits),
        "features": FEATURES, "anomaly_features": ANOMALY_FEATURES,
        "model": MODEL_PARAMS, "isolation_forest": IF_PARAMS, "iqr_k": 1.5,
        "category_missing": CATEGORY_MISSING,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("pandas", "numpy", "scikit-learn", "catboost", "matplotlib")},
        "development_sha256": hashlib.sha256(
            train_df[["row_id", GROUP_COL, TARGET, *dict.fromkeys(FEATURES + ANOMALY_FEATURES)]]
            .to_csv(index=False).encode()).hexdigest(),
        "cv_sha256": hashlib.sha256(split_rows.to_csv(index=False).encode()).hexdigest(),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_report(train_df, folds, summary, comparison.iloc[0], output_dir)
    return summary


def _write_report(data, folds, summary, comparison, output_dir):
    best = summary.loc[summary["mae_mean"].idxmin()]
    profiles = pd.read_csv(output_dir / "method_profiles.csv")
    examples = pd.read_csv(output_dir / "comparison_examples.csv", dtype={"row_id": str})
    lines = [
        "# Аномалии и эксперимент с обработкой", "",
        f"Источник: {DATA_VERSION}. Development: {len(data):,} программ, "
        f"{data[GROUP_COL].nunique():,} групп `{GROUP_COL}`. "
        f"Использованы {folds['fold'].nunique()} общих групповых фолдов. Финальный test не оценивался.", "",
        "## Методы", "",
        f"Одинаковые признаки обоих детекторов: {', '.join(ANOMALY_FEATURES)}. "
        "Таргет, идентификаторы и долг в детекторы не входят.",
        "IQR импортируется из модуля Захара: k=1.5, флаг хотя бы по одному столбцу; "
        "пропуски не считаются аномалиями, столбцы с IQR=0 пропускаются. "
        "IF заполняет пропуски медианами train; полностью пустой столбец становится константой 0. "
        "Поэтому при одинаковых строках и признаках обработка пропусков у методов различается.",
        f"Isolation Forest: {IF_PARAMS}. Contamination=0.05 задан заранее как ориентир, "
        "а не как оценка доли ошибок. Score = -decision_function; больше — аномальнее, флаг при score > 0. "
        "Из-за совпадающих оценок фактическая доля может отличаться от 5%.", "",
        "## Сравнение на development", "",
        f"IQR: {int(comparison.iqr_count):,} ({comparison.iqr_share:.2%}); "
        f"IF: {int(comparison.if_count):,} ({comparison.if_share:.2%}). "
        f"Пересечение: {int(comparison.intersection_count):,}; "
        f"только IQR: {int(comparison.iqr_only_count):,}; "
        f"только IF: {int(comparison.if_only_count):,}; Jaccard={comparison.jaccard:.4f}.",
        "IQR проверяет крайние значения отдельных полей, IF — совместное расположение объекта "
        "по нескольким признакам. Число флагов существенно влияет на пересечение. Без истинных "
        "меток аномалий эти результаты не показывают, какой детектор точнее. "
        "Примеры: isolation_forest_examples.csv и comparison_examples.csv; "
        "медианы и доли пропусков по группам: method_profiles.csv.", "",
    ]
    if comparison.if_only_count == 0:
        lines.append("В этой выборке все флаги IF входят в множество IQR: объектов только IF нет. "
                     "Небольшой Jaccard здесь отражает прежде всего разное количество флагов.")
    lines += ["", "| Группа | Строк | Медиана UGDS | Медиана TUITIONFEE_IN, USD | Медиана IPEDSCOUNT1 |",
              "|---|---:|---:|---:|---:|"]
    for label in ("both", "iqr_only", "if_only", "neither"):
        profile = profiles.loc[profiles["detectors"].eq(label)].set_index("feature")
        if profile["n_rows"].iloc[0] == 0:
            continue
        lines.append(f"| {label} | {int(profile['n_rows'].iloc[0]):,} "
                     f"| {profile.loc['UGDS', 'median']:,.0f} "
                     f"| {profile.loc['TUITIONFEE_IN', 'median']:,.0f} "
                     f"| {profile.loc['IPEDSCOUNT1', 'median']:,.0f} |")
    lines += ["", "Медианы рассчитаны по известным значениям. Размер учреждения повторяется у его "
              "программ, поэтому крупные вузы могут получать много флагов одновременно.", ""]
    if "INSTNM" in examples:
        for row in examples.loc[examples["detectors"].ne("neither")].drop_duplicates("INSTNM").head(3).itertuples():
            lines.append(f"- {row.INSTNM}, row_id={row.row_id}: группа {row.detectors}, "
                         f"UGDS={row.UGDS:,.0f}, IPEDSCOUNT1={row.IPEDSCOUNT1:,.0f}, "
                         f"TUITIONFEE_IN={row.TUITIONFEE_IN:,.0f}, score={row.anomaly_score:.4f}.")
    lines += ["", "Для приведённых примеров большой размер вуза или программы — возможное "
              "объяснение флага. Это наблюдаемые значения исходных полей, а не подтверждение ошибки: "
              "удалять такие программы только из-за флага без проверки источника нельзя.", "",
        "## Контролируемый эксперимент", "",
        f"Признаки регрессора из config.py: {', '.join(FEATURES)}. CatBoost: {MODEL_PARAMS}. "
        f"Категории приведены к строкам, пропуски заменены на {CATEGORY_MISSING}. "
        "Если в конфигурацию добавлены числовые признаки, их медианы считаются по train после фильтрации.",
        "В каждом фолде детекторы обучаются заново только на его train. После удаления строк "
        "CatBoost обучается с нуля. Validation во всех вариантах одинаковый и не фильтруется. "
        "Параметры модели и пороги не подбирались. Описательные глобальные маски не используются в CV.", "",
        "| Эксперимент | MAE ± SD, USD | RMSE ± SD, USD | R² ± SD | ΔMAE к EXP_01 | Удалено, среднее |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(f"| {row.experiment}: {EXPERIMENTS[row.experiment]} "
                     f"| {row.mae_mean:,.2f} ± {row.mae_std:,.2f} "
                     f"| {row.rmse_mean:,.2f} ± {row.rmse_std:,.2f} "
                     f"| {row.r2_mean:.4f} ± {row.r2_std:.4f} "
                     f"| {row.delta_mae_mean:+,.2f} | {row.removed_share_mean:.2%} |")
    lines += ["", "SD — выборочное стандартное отклонение по фолдам, не доверительный интервал. "
              "Отрицательная ΔMAE означает улучшение. OOF MAE сохранена в experiment_metrics.csv.", "",
              f"Наименьшая средняя MAE у {best['experiment']} ({EXPERIMENTS[best['experiment']]}): "
              f"{best['mae_mean']:,.2f} USD. Это предварительный выбор по development CV."]
    for experiment in ("EXP_02", "EXP_03"):
        rows = folds.loc[folds["experiment"].eq(experiment)]
        lines.append(f"{experiment}: MAE улучшилась на {int(rows.delta_mae.lt(0).sum())} "
                     f"из {len(rows)} фолдов; удалено {rows.removed_share.min():.2%}–"
                     f"{rows.removed_share.max():.2%} строк, осталось минимум "
                     f"{rows.train_rows_after.min():,} строк и {rows.train_groups_after.min():,} групп.")
    if best["experiment"] == "EXP_01":
        lines.append("На следующий этап оставляем данные без удаления аномалий: "
                     "ни один из двух способов не улучшил среднюю MAE.")
    else:
        lines.append(f"Для этой фиксированной модели по основной метрике MAE выбираем "
                     f"{best['experiment']} как кандидата на следующий этап. "
                     "Выигрыш на этих фолдах не доказывает улучшение на новых данных.")
    reference = summary.set_index("experiment").loc["EXP_01"]
    if best["experiment"] != "EXP_01":
        lines.append(f"Изменение MAE относительно EXP_01: {best['delta_mae_mean']:+,.2f} USD "
                     f"({best['delta_mae_mean'] / reference.mae_mean:+.2%}); "
                     f"изменение RMSE: {best['rmse_mean'] - reference.rmse_mean:+,.2f} USD. "
                     "Результат по одной метрике не означает улучшения по всем метрикам.")
    baseline_dir = output_dir.parent / "baseline"
    if (baseline_dir / "splits.csv").exists() and (baseline_dir / "metrics.csv").exists():
        saved = pd.read_csv(baseline_dir / "splits.csv", dtype=str)
        columns = ["row_id", GROUP_COL, "validation_fold"]
        saved = saved.loc[saved["split"].eq("development"), columns].reset_index(drop=True)
        current = pd.read_csv(output_dir / "cv_assignments.csv", dtype=str)[columns]
        if saved.equals(current):
            baselines = pd.read_csv(baseline_dir / "metrics.csv")
            baseline = baselines.loc[baselines["mae_mean"].idxmin()]
            lines.append(f"Для контекста: сохранённый baseline Егора {baseline['baseline']} на тех же "
                         f"строках и фолдах имеет MAE={baseline['mae_mean']:,.2f} USD. "
                         f"Лучший вариант CatBoost отличается на "
                         f"{best['mae_mean'] - baseline['mae_mean']:+,.2f} USD "
                         "(плюс означает худшую MAE). Эксперимент с аномалиями сам по себе "
                         "не обосновывает замену baseline. CatBoost здесь оптимизирует RMSE, "
                         "а основной критерий сравнения — MAE; loss_function не подбиралась.")
    lines += ["", "## Ограничения и воспроизведение", "",
              "Числовые признаки детекторов взяты из Most Recent: их доступность на момент "
              "прогноза для исторических когорт не подтверждена. Они используются только для "
              "экспериментального отбора строк, но и для такого отбора требуется временная проверка "
              "перед практическим применением. В текущей конфигурации регрессор использует только "
              "специальность и квалификацию. Вывод относится именно к этой модели и выборке "
              "с опубликованным доходом, а не ко всем программам.",
              "Удаление большого числа строк IQR меняет состав обучения; редкое или крупное "
              "учреждение не обязательно содержит ошибочные данные. Порог не меняли по результатам CV. "
              "Причины изменения метрик требуют отдельных проверок, причинный эффект не установлен.", "",
              "Запуск из корня: `python -m src.data`, затем `python -m src.train`. "
              "В ноутбуке: `run_anomaly_experiments(train_df, cv_splits)`. "
              "Параметры, версии библиотек и хеши входных development-данных/фолдов — run_metadata.json. "
              "Метрики по фолдам — fold_metrics.csv; назначения строк — cv_assignments.csv."]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    from src.data import load_data
    from src.validation import make_splits

    train_df, _, cv_splits = make_splits(load_data())
    print(run_anomaly_experiments(train_df, cv_splits).to_string(index=False))
