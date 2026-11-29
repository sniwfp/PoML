"""Медианные baseline для общей development-выборки."""

import pandas as pd

from config import BASELINE_DIR, DATA_VERSION, GROUP_COL, MISSING_VALUES, RANDOM_STATE, TARGET, TEST_SIZE
from src.validation import calculate_metrics

BASELINES = {
    "global_median": "Общая медиана",
    "cip_median": "Медиана по специальности",
    "cip_credential_median": "Медиана по специальности и квалификации",
}
METRICS = ["mae", "rmse", "r2"]


def _predict_medians(fit_df, val_df):
    overall = fit_df[TARGET].median()
    by_cip = fit_df.groupby("CIPCODE")[TARGET].median()
    by_pair = fit_df.groupby(["CIPCODE", "CREDLEV"])[TARGET].median()

    predictions = pd.DataFrame(index=val_df.index)
    predictions["global_median"] = overall
    predictions["cip_median"] = val_df["CIPCODE"].map(by_cip).fillna(overall)
    pairs = pd.MultiIndex.from_frame(val_df[["CIPCODE", "CREDLEV"]])
    pair_predictions = pd.Series(by_pair.reindex(pairs).to_numpy(), index=val_df.index)
    predictions["cip_credential_median"] = pair_predictions.fillna(predictions["cip_median"])
    return predictions


def run_baseline(train_df, cv_splits):
    """Сравнить три baseline на переданных фолдах и сохранить результаты."""
    columns = ["CIPCODE", "CREDLEV", TARGET, GROUP_COL]
    data = train_df[columns].reset_index(drop=True)
    for column in ("CIPCODE", "CREDLEV"):
        data[column] = data[column].astype("string").str.strip().replace(MISSING_VALUES, pd.NA)

    oof = pd.DataFrame(index=data.index, columns=list(BASELINES), dtype=float)
    fold_rows = []
    for fold, (fit_idx, val_idx) in enumerate(cv_splits, start=1):
        fit_df, val_df = data.iloc[fit_idx], data.iloc[val_idx]
        predictions = _predict_medians(fit_df, val_df)
        oof.iloc[val_idx] = predictions.to_numpy()
        sizes = {
            "train_rows": len(fit_df),
            "validation_rows": len(val_df),
            "train_groups": fit_df[GROUP_COL].nunique(),
            "validation_groups": val_df[GROUP_COL].nunique(),
        }
        for baseline in BASELINES:
            metrics = calculate_metrics(val_df[TARGET], predictions[baseline])
            fold_rows.append({"fold": fold, "baseline": baseline, **sizes, **metrics})

    fold_metrics = pd.DataFrame(fold_rows)
    metrics = fold_metrics.groupby("baseline", sort=False)[METRICS].agg(["mean", "std"])
    metrics.columns = [f"{metric}_{stat}" for metric, stat in metrics.columns]
    metrics["mae_oof"] = [
        calculate_metrics(data[TARGET], oof[baseline])["mae"] for baseline in metrics.index
    ]
    metrics = metrics.sort_values("mae_mean", kind="stable").reset_index()

    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    fold_metrics.to_csv(BASELINE_DIR / "fold_metrics.csv", index=False, float_format="%.8f")
    metrics.to_csv(BASELINE_DIR / "metrics.csv", index=False, float_format="%.8f")
    _write_report(train_df, fold_metrics, metrics)
    return metrics


def _write_report(train_df, fold_metrics, metrics):
    best = metrics.iloc[0]
    lines = [
        "# Валидация и baseline",
        "",
        f"Источник — {DATA_VERSION}. Целевая переменная — `{TARGET}`.",
        f"В development-выборке {len(train_df):,} строк с числовым доходом и "
        f"{train_df[GROUP_COL].nunique():,} групп.",
    ]
    split_path = BASELINE_DIR / "splits.csv"
    if "row_id" in train_df and split_path.is_file():
        keys = ["row_id", GROUP_COL]
        assignments = pd.read_csv(split_path, usecols=[*keys, "split"], dtype="string")
        saved_dev = assignments.loc[assignments["split"].eq("development"), keys]
        # Отчёт может строиться отдельно от make_splits(), со своей выборкой.
        current_dev = train_df[keys].astype("string").reset_index(drop=True)
        if saved_dev.reset_index(drop=True).equals(current_dev):
            test = assignments.loc[assignments["split"].eq("test")]
            lines.append(f"В отложенном тесте {len(test):,} строк и {test[GROUP_COL].nunique():,} группы.")

    lines += [
        "",
        f"Разбиение выполнено по `{GROUP_COL}`, чтобы филиалы одного учреждения "
        "оставались в одной части выборки. Строки без числового дохода остаются доступны "
        "для аудита исходных данных. Пропуск идентификатора группы в строке с доходом "
        "останавливает разбиение.",
        f"GroupShuffleSplit откладывает около {TEST_SIZE:.0%} групп для финального теста "
        f"с random_state={RANDOM_STATE}. В development используется GroupKFold "
        f"на {fold_metrics['fold'].nunique()} фолдах. Метрики рассчитаны на валидационных "
        "частях development. Принадлежность строк к выборкам и фолдам записана в `splits.csv`.",
        "",
        "Все медианы рассчитаны на обучающей части соответствующего фолда. Если сочетание "
        "специальности и квалификации отсутствует или один из кодов пропущен, берём "
        "медиану по специальности, а при её отсутствии — общую медиану.",
        "",
        "MAE — основная метрика, поскольку она показывает типичный масштаб абсолютной "
        "ошибки в долларах. RMSE сильнее реагирует на крупные ошибки. R² сравнивает "
        "сумму квадратов ошибок с прогнозом средним и может принимать отрицательные значения.",
        "",
        "| Baseline | MAE, среднее ± SD | RMSE, среднее ± SD | R², среднее ± SD | MAE на всех OOF |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in metrics.itertuples(index=False):
        lines.append(
            f"| {BASELINES[row.baseline]} | {row.mae_mean:,.2f} ± {row.mae_std:,.2f} "
            f"| {row.rmse_mean:,.2f} ± {row.rmse_std:,.2f} "
            f"| {row.r2_mean:.4f} ± {row.r2_std:.4f} | {row.mae_oof:,.2f} |"
        )
    lines += [
        "",
        f"Основной baseline — **{BASELINES[best['baseline']].lower()}**. "
        f"У него минимальная средняя MAE по фолдам — {best['mae_mean']:,.2f} доллара.",
    ]
    (BASELINE_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    from src.data import load_data
    from src.validation import make_splits

    train_df, test_df, cv_splits = make_splits(load_data())
    print(f"Development: {len(train_df):,} строк, {train_df[GROUP_COL].nunique():,} групп.")
    print(f"Финальный тест: {len(test_df):,} строк, {test_df[GROUP_COL].nunique():,} групп.")
    print(run_baseline(train_df, cv_splits).to_string(index=False))
    print(f"Результаты: {BASELINE_DIR}")
