"""Поиск аномалий методом IQR.

Значение признака аномально, если лежит вне [Q1 - k*IQR, Q3 + k*IQR].
Строка аномальна, если аномален хотя бы один признак. Пропуски аномалией
не считаются. Признаки с IQR = 0 пропускаются: при них любое значение,
отличное от Q1, оказалось бы выбросом.

    python -m src.stat_anomalies   # анализ на development-части
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "experiments" / "anomalies"

TARGET = "EARN_MDN_4YR"
DEFAULT_FEATURES = ["ADM_RATE", "TUITIONFEE_IN", "TUITIONFEE_OUT", "UGDS", "IPEDSCOUNT1", "IPEDSCOUNT2"]


def anomaly_features():
    try:
        from config import ANOMALY_FEATURES
        return list(ANOMALY_FEATURES)
    except ImportError:
        return DEFAULT_FEATURES


def iqr_bounds(X, features=None, k=1.5):
    """Границы для каждого признака, посчитанные по X."""
    features = features or anomaly_features()
    q1 = X[features].quantile(0.25)
    q3 = X[features].quantile(0.75)
    iqr = q3 - q1
    bounds = pd.DataFrame({"q1": q1, "q3": q3, "iqr": iqr,
                           "lower": q1 - k * iqr, "upper": q3 + k * iqr})
    return bounds[bounds["iqr"] > 0]


def iqr_flags(X, bounds):
    """Таблица флагов той же формы, что X[bounds.index]: True — значение вне границ."""
    values = X[bounds.index]
    return values.lt(bounds["lower"]) | values.gt(bounds["upper"])


def detect_iqr(X_train, features=None, k=1.5):
    """Булева маска аномалий (True — аномалия) в порядке строк X_train.

    Границы считаются только по X_train, поэтому в кросс-валидации функцию
    вызывают отдельно на обучающей части каждого фолда.
    """
    bounds = iqr_bounds(X_train, features, k)
    return iqr_flags(X_train, bounds).any(axis=1).to_numpy()


def iqr_summary(X, features=None, k=1.5):
    bounds = iqr_bounds(X, features, k)
    flags = iqr_flags(X, bounds)
    values = X[bounds.index]
    summary = bounds.assign(
        missing_share=values.isna().mean(),
        n_low=values.lt(bounds["lower"]).sum(),
        n_high=values.gt(bounds["upper"]).sum(),
        n_anomalies=flags.sum(),
        share=flags.mean(),
    )
    total = flags.any(axis=1)
    summary.loc["any_feature"] = {"n_anomalies": total.sum(), "share": total.mean()}
    return summary.round(4)


def iqr_examples(df, features=None, k=1.5, n=5):
    """По каждому признаку n строк, дальше всего вышедших за границы."""
    bounds = iqr_bounds(df, features, k)
    info = ["row_id", "INSTNM", "CIPDESC", "CREDLEV", "CONTROL", "STABBR"]
    examples = []
    for feature, b in bounds.iterrows():
        excess = (df[feature] - b["upper"]).clip(lower=0) + (b["lower"] - df[feature]).clip(lower=0)
        top = df.loc[excess[excess > 0].nlargest(n).index, info + list(bounds.index)]
        examples.append(top.assign(flagged_by=feature))
    return pd.concat(examples, ignore_index=True)


def target_outliers_by_group(df, group=("CIPCODE", "CREDLEV"), k=1.5, min_size=10):
    """Необычно высокие или низкие доходы внутри специальности и уровня.

    Описательный анализ, в детекторе не используется. Группы меньше
    min_size пропускаются: квартили по ним ненадёжны.
    """
    group = list(group)
    stats = df.groupby(group)[TARGET].describe()[["count", "25%", "50%", "75%"]]
    stats = stats[stats["count"] >= min_size]
    iqr = stats["75%"] - stats["25%"]
    stats["lower"] = stats["25%"] - k * iqr
    stats["upper"] = stats["75%"] + k * iqr
    merged = df.join(stats[["50%", "lower", "upper"]], on=group, how="inner")
    outliers = merged[(merged[TARGET] < merged["lower"]) | (merged[TARGET] > merged["upper"])]
    return outliers.assign(ratio_to_median=outliers[TARGET] / outliers["50%"])


def run_iqr_analysis(train_df, features=None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = iqr_summary(train_df, features)
    examples = iqr_examples(train_df, features)
    thresholds = pd.DataFrame(
        [{"k": k, "share": detect_iqr(train_df, features, k).mean().round(4)} for k in (1.5, 2, 3)])
    outliers = target_outliers_by_group(train_df)

    summary.to_csv(OUT_DIR / "iqr_summary.csv")
    examples.to_csv(OUT_DIR / "iqr_examples.csv", index=False)
    thresholds.to_csv(OUT_DIR / "iqr_thresholds.csv", index=False)
    columns = ["row_id", "INSTNM", "CIPDESC", "CREDLEV", TARGET, "50%", "ratio_to_median"]
    outliers.sort_values("ratio_to_median")[columns].to_csv(
        OUT_DIR / "iqr_target_outliers.csv", index=False)
    return summary, examples, thresholds, outliers


if __name__ == "__main__":
    from src.data import load_data
    from src.validation import make_splits

    train_df, _, _ = make_splits(load_data())
    summary, _, thresholds, outliers = run_iqr_analysis(train_df)
    print(summary.to_string())
    print(thresholds.to_string(index=False))
    print(f"Выбросов дохода внутри специальности и уровня: {len(outliers)}")
