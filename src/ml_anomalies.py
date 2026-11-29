"""Isolation Forest и описательное сравнение с IQR на development-выборке.

Запуск: python -m src.ml_anomalies
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

from config import ANOMALY_FEATURES, RANDOM_STATE
from src.stat_anomalies import detect_iqr

OUT_DIR = Path(__file__).resolve().parents[1] / "experiments" / "anomalies"
IF_PARAMS = {
    "n_estimators": 200,
    "max_samples": "auto",
    "contamination": 0.05,
    "random_state": RANDOM_STATE,
    "n_jobs": 1,
}


def numeric_anomaly_features(data):
    """Выбрать только согласованные признаки; бесконечности считать пропусками."""
    values = data[ANOMALY_FEATURES].apply(pd.to_numeric, errors="raise")
    if values.empty:
        raise ValueError("Для поиска аномалий нужны непустые данные и признаки.")
    return values.replace([np.inf, -np.inf], np.nan)


def isolation_forest_scores(X_train):
    """Обучить IF и вернуть маску и score в исходном порядке строк.

    score = -decision_function: чем больше, тем аномальнее; score > 0 — флаг.
    Медианы оцениваются только по X_train. Полностью пустой столбец становится
    константой 0 и не помогает разделять объекты.
    """
    values = numeric_anomaly_features(X_train)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    filled = imputer.fit_transform(values)
    model = IsolationForest(**IF_PARAMS).fit(filled)
    scores = -model.decision_function(filled)
    return scores > 0, scores


def detect_isolation_forest(X_train):
    """Булева маска: True — аномалия; длина и порядок совпадают с X_train."""
    mask, _ = isolation_forest_scores(X_train)
    return mask


def run_isolation_forest_analysis(train_df, output_dir=OUT_DIR):
    """Сохранить сравнение детекторов; эти маски не используются в CV."""
    # pyplot импортируем здесь, чтобы импорт модуля не создавал графики/кэши.
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    values = numeric_anomaly_features(train_df)
    if_mask, scores = isolation_forest_scores(values)
    iqr_mask = detect_iqr(values)
    both, union = iqr_mask & if_mask, iqr_mask | if_mask
    n = len(train_df)

    summary = pd.DataFrame([{
        "n_rows": n,
        "n_anomalies": int(if_mask.sum()),
        "share": float(if_mask.mean()),
        **IF_PARAMS,
        "score_direction": "higher_is_more_anomalous; threshold > 0",
    }])
    comparison = pd.DataFrame([{
        "n_rows": n,
        "iqr_count": int(iqr_mask.sum()), "iqr_share": float(iqr_mask.mean()),
        "if_count": int(if_mask.sum()), "if_share": float(if_mask.mean()),
        "intersection_count": int(both.sum()), "intersection_share": float(both.mean()),
        "iqr_only_count": int((iqr_mask & ~if_mask).sum()),
        "iqr_only_share": float((iqr_mask & ~if_mask).mean()),
        "if_only_count": int((if_mask & ~iqr_mask).sum()),
        "if_only_share": float((if_mask & ~iqr_mask).mean()),
        "union_count": int(union.sum()), "union_share": float(union.mean()),
        "jaccard": float(both.sum() / union.sum()) if union.any() else np.nan,
    }])
    labels = np.select(
        [both, iqr_mask & ~if_mask, if_mask & ~iqr_mask],
        ["both", "iqr_only", "if_only"], default="neither",
    )
    info = [c for c in ("row_id", "INSTNM", "CIPDESC", "CREDLEV", "CONTROL", "STABBR")
            if c in train_df]
    examples = train_df[info + ANOMALY_FEATURES].copy()
    examples["anomaly_score"] = scores
    examples["iqr_flag"] = iqr_mask
    examples["if_flag"] = if_mask
    examples["detectors"] = labels
    examples.loc[if_mask].nlargest(20, "anomaly_score").to_csv(
        output_dir / "isolation_forest_examples.csv", index=False)
    examples.sort_values("anomaly_score", ascending=False).groupby(
        "detectors", sort=False).head(5).to_csv(output_dir / "comparison_examples.csv", index=False)

    profiles = []
    for label in ("both", "iqr_only", "if_only", "neither"):
        subset = values.loc[labels == label]
        for feature in ANOMALY_FEATURES:
            profiles.append({"detectors": label, "feature": feature, "n_rows": len(subset),
                             "median": subset[feature].median(),
                             "missing_share": subset[feature].isna().mean()})
    pd.DataFrame(profiles).to_csv(output_dir / "method_profiles.csv", index=False)
    score_rows = pd.DataFrame({"anomaly_score": scores, "iqr_flag": iqr_mask, "if_flag": if_mask})
    if "row_id" in train_df:
        score_rows.insert(0, "row_id", train_df["row_id"].to_numpy())
    score_rows.to_csv(output_dir / "isolation_forest_scores.csv", index=False)
    summary.to_csv(output_dir / "isolation_forest_summary.csv", index=False)
    comparison.to_csv(output_dir / "method_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(scores, bins=60, color="#497a9c", edgecolor="white", linewidth=0.3)
    ax.axvline(0, color="#ad3434", linestyle="--", label="IF threshold: score > 0")
    ax.set(xlabel="Anomaly score (higher = more anomalous)", ylabel="Programs",
           title="Isolation Forest: development data")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "anomaly_scores.png", dpi=160)
    plt.close(fig)
    return summary, comparison


if __name__ == "__main__":
    from src.data import load_data
    from src.validation import make_splits

    train_df, _, _ = make_splits(load_data())
    summary, comparison = run_isolation_forest_analysis(train_df)
    print(summary.to_string(index=False))
    print(comparison.to_string(index=False))
