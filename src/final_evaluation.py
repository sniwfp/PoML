"""Финальная оценка зафиксированной пары моделей. Запуск: python -m src.final_evaluation."""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from config import GROUP_COL, MISSING_VALUES, ROOT, TARGET
from src.baseline import _predict_medians
from src.data import load_data
from src.features import build_features, get_feature_columns
from src.linear_models import _pipeline
from src.stage3_evaluation import BASELINE_NAME, STAGE3_DIR
from src.validation import calculate_metrics


def evaluate_holdout():
    spec = json.loads((STAGE3_DIR / "final_model.json").read_text())
    feature_set = spec["feature_set"]
    cat, num = get_feature_columns(feature_set)
    if (spec["model"] != "Ridge" or spec["anomaly_policy"] != "none"
            or cat + num != spec["features"]):
        raise ValueError("Конфигурация финальной модели изменилась.")

    cv = spec["selection"]["outer_cv"]
    path = ROOT / cv["assignments"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != cv["splits_sha256"]:
        raise ValueError("Назначения строк отличаются от зафиксированных на этапе 3.")
    splits = pd.read_csv(path, dtype=str).set_index("row_id")
    data = load_data().set_index("row_id")
    if not data.index.is_unique or not splits.index.is_unique:
        raise ValueError("Обнаружены повторяющиеся row_id.")
    labeled = data.loc[np.isfinite(data[TARGET])]
    if not labeled.index.sort_values().equals(splits.index.sort_values()):
        raise ValueError("Набор размеченных программ изменился.")
    ordered = labeled.loc[splits.index]
    if not ordered[GROUP_COL].eq(splits[GROUP_COL]).all():
        raise ValueError("Изменилась принадлежность программ к группам.")
    dev = ordered.loc[splits.split.eq("development")]
    test = ordered.loc[splits.split.eq("test")]
    if dev[GROUP_COL].isin(test[GROUP_COL]).any():
        raise ValueError("Группы development и test пересекаются.")

    ridge = _pipeline(cat, num, Ridge(**spec["params"]))
    ridge.fit(build_features(dev, feature_set), dev[TARGET])
    pred = test[[GROUP_COL, TARGET]].copy()
    pred["Ridge"] = ridge.predict(build_features(test, feature_set))

    # Повторяем обработку пустых категорий из run_baseline этапа 2.
    keys = ["CIPCODE", "CREDLEV"]
    def baseline_keys(frame):
        return frame[keys].astype("string").apply(lambda s: s.str.strip().replace(MISSING_VALUES, pd.NA))

    median = _predict_medians(baseline_keys(dev).join(dev[TARGET]), baseline_keys(test))
    pred["S2_BASE"] = median[BASELINE_NAME]
    rows = [
        {"model": name, "sample": "test", "rows": len(test), "groups": test[GROUP_COL].nunique(),
         **calculate_metrics(test[TARGET], pred[name])}
        for name in ("Ridge", "S2_BASE")
    ]
    out = ROOT / "experiments/stage4/models"
    out.mkdir(exist_ok=True, parents=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "test_metrics.csv", index=False)
    pred.to_csv(out / "test_predictions.csv")
    return metrics


if __name__ == "__main__":
    print(evaluate_holdout().to_string(index=False))
