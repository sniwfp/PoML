"""SHAP и LIME для двух зафиксированных моделей на одних и тех же программах."""

import json
from importlib.metadata import version

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.linear_model import Ridge

from config import GROUP_COL, ROOT, TARGET
from src.baseline import _predict_medians
from src.data import load_data
from src.features import MISSING_CATEGORY, build_features, get_feature_columns
from src.linear_models import _pipeline
from src.stage3_evaluation import BASELINE_NAME, STAGE3_DIR, load_verified_development

OUT = ROOT / "experiments" / "stage4" / "interpretation"
PREDICTIONS = OUT.parent / "models" / "test_predictions.csv"
FEATURES = ("CIPCODE", "CREDLEV")
FEATURE_LABELS = {"CIPCODE": "Специальность", "CREDLEV": "Квалификация"}
MODELS = {"Ridge": "Ridge", "S2_BASE": "Медианный baseline"}
MISSING_CIP = 10_000
SEED = 42
BACKGROUND_SIZE = 128
GLOBAL_SIZE = 512
LIME_SAMPLES = 8_000


def _encode(frame):
    categories = build_features(frame, "program_base")
    cip = categories["CIPCODE"].replace(MISSING_CATEGORY, str(MISSING_CIP)).astype(int)
    level = categories["CREDLEV"].replace(MISSING_CATEGORY, "0").astype(int)
    return np.column_stack([cip, level])


def _decode(matrix):
    values = np.asarray(matrix, dtype=int)
    return pd.DataFrame({
        "CIPCODE": [pd.NA if value == MISSING_CIP else f"{value:04d}" for value in values[:, 0]],
        "CREDLEV": [pd.NA if value == 0 else str(value) for value in values[:, 1]],
    }).astype("string")


def _predictors(dev, spec):
    feature_set = spec["feature_set"]
    categorical, numerical = get_feature_columns(feature_set)
    if (spec["model"] != "Ridge" or spec["anomaly_policy"] != "none"
            or categorical + numerical != spec["features"]):
        raise ValueError("Настройки Ridge отличаются от зафиксированной конфигурации.")
    ridge = _pipeline(categorical, numerical, Ridge(**spec["params"]))
    ridge.fit(build_features(dev, feature_set), dev[TARGET])

    median_train = _decode(_encode(dev)).assign(**{TARGET: dev[TARGET].to_numpy()})

    def predict_ridge(matrix):
        return ridge.predict(build_features(_decode(matrix), feature_set))

    def predict_median(matrix):
        return _predict_medians(median_train, _decode(matrix))[BASELINE_NAME].to_numpy()

    return {"Ridge": predict_ridge, "S2_BASE": predict_median}


def _reference_predictions(test):
    saved = pd.read_csv(PREDICTIONS, dtype={"row_id": str, GROUP_COL: str}).set_index("row_id")
    if not saved.index.equals(test.index):
        raise ValueError("Порядок отложенных программ не совпадает с опубликованными прогнозами.")
    if not saved[GROUP_COL].eq(test[GROUP_COL]).all() or not saved[TARGET].eq(test[TARGET]).all():
        raise ValueError("Состав групп или фактические доходы отличаются от итоговой оценки.")
    return saved


def _choose_cases(saved):
    errors = (saved["Ridge"] - saved[TARGET]).abs()
    ranked = pd.DataFrame({
        "Обычная по величине ошибка Ridge": (errors - errors.median()).abs(),
        "Крупнейшая ошибка Ridge": -errors,
        "Наибольшее расхождение моделей": -(saved["Ridge"] - saved["S2_BASE"]).abs(),
    }).sort_index()
    cases = {}
    for reason in ranked:
        row_id = ranked[reason].drop(index=list(cases)).idxmin()
        cases[row_id] = reason
    return cases


def _lime(background, point, predict, *, include_instance=True):
    categorical_names = {
        0: [f"{value:04d}" for value in range(MISSING_CIP)] + ["пропуск"],
        1: ["пропуск", *map(str, range(1, 9))],
    }
    # For rare CIP codes the original category barely appears among empirical draws.
    # Match-or-replace sampling retains the case category in half of the draws.
    distribution = background
    if include_instance:
        distribution = np.vstack([background, np.broadcast_to(point, background.shape)])
    explainer = LimeTabularExplainer(
        distribution, mode="regression", feature_names=list(FEATURES),
        categorical_features=[0, 1], categorical_names=categorical_names,
        feature_selection="none", discretize_continuous=False, random_state=SEED,
    )
    result = explainer.explain_instance(point, predict, num_features=2, num_samples=LIME_SAMPLES)
    # Для регрессии ключ 1 содержит коэффициенты с исходными знаками.
    weights = dict(result.as_map()[1])
    return weights, float(result.score), float(result.local_pred[0])


def _write_plot(global_shap):
    table = global_shap.pivot(index="feature", columns="model", values="mean_abs_shap_usd").reindex(FEATURES)
    table.index = [FEATURE_LABELS[name] for name in table.index]
    table = table.rename(columns=MODELS)[list(MODELS.values())]
    ax = table.plot.barh(figsize=(8.5, 3.7), color=["#356f88", "#c37a48"], width=0.64)
    ax.invert_yaxis()
    ax.set(ylabel="", xlabel="Средний абсолютный вклад, USD",
           title="SHAP по 512 отложенным программам")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="")
    ax.figure.tight_layout()
    ax.figure.savefig(OUT / "shap_importance.png", dpi=160)
    plt.close(ax.figure)


def _write_report(global_shap, cases, local):
    qualification = global_shap[global_shap.feature.eq("CREDLEV")].set_index("model")["mean_abs_shap_usd"]
    lines = [
        "# Как модели объясняют прогнозы",
        "",
        "Сравниваем зафиксированный Ridge и медианный baseline. Для обеих моделей объясняем "
        "два исходных признака. Производные CIP2 и CIP_CREDLEV пересчитываются при "
        "замене специальности или квалификации и учитываются внутри их вкладов.",
        "",
        "Глобальный SHAP построен на одной случайной выборке из 512 тестовых программ. "
        "Фон содержит 128 программ из development, seed = 42. Использован ExactExplainer "
        "с независимым маскером. Сумма вкладов и фонового прогноза совпадает с прогнозом модели.",
        "",
        "| Модель | Специальность, среднее | Квалификация, среднее |",
        "| --- | ---: | ---: |",
    ]
    for model in MODELS:
        values = global_shap[global_shap.model.eq(model)].set_index("feature")["mean_abs_shap_usd"]
        lines.append(f"| {MODELS[model]} | {values['CIPCODE']:,.0f} | {values['CREDLEV']:,.0f} |")
    lines += [
        "",
        "Таблица показывает средний абсолютный вклад в долларах. "
        "[График SHAP](shap_importance.png) · [Численные значения](global_shap.csv).",
        "",
        f"У обеих моделей больший средний вклад даёт специальность. Для Ridge вклад "
        f"квалификации составляет {qualification['Ridge']:,.0f} доллара "
        f"против {qualification['S2_BASE']:,.0f} у медианного baseline.",
        "",
        "## Разбор отдельных прогнозов",
        "",
        "Для LIME генерируем 8 000 соседей на каждую пару модели и программы. Категория "
        "с вероятностью 1/2 фиксируется на исходном значении, в остальных случаях берётся "
        "из распределения development. Прогнозы двух моделей сравниваются на одинаковых "
        "соседях. Для проверки чувствительности также приводим R² при семплировании только "
        "из распределения development. R² LIME характеризует локальную аппроксимацию.",
    ]
    for row_id, sample in cases.groupby("row_id", sort=False):
        details = sample.iloc[0]
        lines += [
            "",
            f"### {details['case']}",
            "",
            f"{details['INSTNM']}, {details['CIPDESC'].rstrip('.')}, "
            f"{details['CREDDESC']}. Фактический доход — {details[TARGET]:,.0f} доллара.",
            "",
            "| Модель | Прогноз, USD | SHAP: специальность / квалификация | LIME: специальность / квалификация | R² LIME | R² LIME, только development |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in sample.itertuples(index=False):
            values = local[(local.row_id.eq(row_id)) & (local.model.eq(row.model))].set_index("feature")
            shap_text = " / ".join(f"{values.at[key, 'shap_usd']:+,.0f}" for key in FEATURES)
            lime_text = " / ".join(f"{values.at[key, 'lime_weight_usd']:+,.0f}" for key in FEATURES)
            lines.append(f"| {MODELS[row.model]} | {row.prediction_usd:,.0f} "
                         f"| {shap_text} | {lime_text} | {row.lime_score:.2f} | {row.lime_empirical_score:.2f} |")
        if details["development_cip_rows"] == 0:
            lines += [
                "",
                f"В development не было ни одной строки с CIP {details['CIPCODE']}. "
                "Медианный baseline перешёл к общей медиане. Ridge использовал доступные "
                "категории укрупнённого CIP и квалификации.",
            ]
    lines += [
        "",
        f"На этих примерах R² LIME составляет {cases.lime_score.min():.2f}–{cases.lime_score.max():.2f}. "
        "Локальная модель объясняет только часть изменений прогноза.",
        "",
        "Вклады SHAP измеряются относительно фонового прогноза. Коэффициенты LIME "
        "показывают, как локальная модель реагирует на совпадение категории с исходной "
        "программой. Знаки могут различаться из-за разного способа сравнения и слабого "
        "локального приближения. Синтетические сочетания категорий могут не встречаться "
        "в данных. Эти объяснения описывают прогноз модели, а причинный эффект обучения "
        "по выбранной специальности или квалификации по ним оценить нельзя.",
        "",
        "[Программы и прогнозы](cases.csv) · [Локальные вклады](local_explanations.csv) "
        "· [Настройки расчёта](metadata.json).",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_interpretation():
    dev, _, _, split_hash = load_verified_development()
    spec = json.loads((STAGE3_DIR / "final_model.json").read_text(encoding="utf-8"))
    cv = spec["selection"]["outer_cv"]
    if split_hash != cv["splits_sha256"]:
        raise ValueError("Разбиение отличается от зафиксированного на этапе 3.")
    splits = pd.read_csv(ROOT / cv["assignments"], dtype=str)
    test_ids = splits.loc[splits.split.eq("test"), "row_id"]
    test = load_data().set_index("row_id").loc[test_ids]
    saved = _reference_predictions(test)
    if dev[GROUP_COL].isin(test[GROUP_COL]).any():
        raise ValueError("Группы development и test пересекаются.")

    predictions = _predictors(dev, spec)
    test_x = _encode(test)
    reference_diffs = {}
    for name, predict in predictions.items():
        observed = predict(test_x)
        reference_diffs[name] = float(np.max(np.abs(observed - saved[name].to_numpy())))
        np.testing.assert_allclose(observed, saved[name], rtol=0, atol=0.10)

    dev_x = _encode(dev)
    rng = np.random.default_rng(SEED)
    background = dev_x[rng.choice(len(dev_x), BACKGROUND_SIZE, replace=False)]
    sample_indices = rng.choice(len(test), GLOBAL_SIZE, replace=False)
    saved_cases = _choose_cases(saved)
    case_indices = test.index.get_indexer(saved_cases)
    points = test_x[np.r_[sample_indices, case_indices]]
    global_rows, case_rows, local_rows = [], [], []
    for name, predict in predictions.items():
        masker = shap.maskers.Independent(background, max_samples=BACKGROUND_SIZE)
        explanation = shap.ExactExplainer(predict, masker, feature_names=list(FEATURES))(points)
        expected = predict(points)
        np.testing.assert_allclose(explanation.base_values + explanation.values.sum(axis=1),
                                   expected, rtol=0, atol=1e-6)
        for j, feature in enumerate(FEATURES):
            global_rows.append({
                "model": name, "feature": feature, "test_rows": GLOBAL_SIZE,
                "mean_abs_shap_usd": float(np.abs(explanation.values[:GLOBAL_SIZE, j]).mean()),
            })
        for i, (row_id, reason) in enumerate(saved_cases.items(), start=GLOBAL_SIZE):
            row = test.loc[row_id]
            weights, score, local_prediction = _lime(dev_x, points[i], predict)
            _, empirical_score, _ = _lime(dev_x, points[i], predict, include_instance=False)
            same_cip = dev_x[:, 0] == points[i, 0]
            case_rows.append({
                "row_id": row_id, "case": reason, "model": name,
                **row[["INSTNM", "CIPCODE", "CIPDESC", "CREDLEV", "CREDDESC", TARGET]].to_dict(),
                "development_cip_rows": int(same_cip.sum()),
                "development_pair_rows": int((same_cip & (dev_x[:, 1] == points[i, 1])).sum()),
                "prediction_usd": expected[i], "shap_base_usd": explanation.base_values[i],
                "lime_prediction_usd": local_prediction, "lime_score": score,
                "lime_empirical_score": empirical_score,
            })
            for j, feature in enumerate(FEATURES):
                local_rows.append({
                    "row_id": row_id, "model": name, "feature": feature,
                    "shap_usd": explanation.values[i, j], "lime_weight_usd": weights[j],
                })

    global_shap, cases, local = map(pd.DataFrame, (global_rows, case_rows, local_rows))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in (("global_shap", global_shap), ("cases", cases), ("local_explanations", local)):
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.8f")
    metadata = {
        "split_sha256": split_hash, "seed": SEED,
        "global_test_rows": GLOBAL_SIZE, "background_development_rows": BACKGROUND_SIZE,
        "lime_training_rows": len(dev), "lime_samples_per_case": LIME_SAMPLES,
        "lime_instance_mixture_weight": 0.5,
        "cases": saved_cases, "max_prediction_diff_usd": reference_diffs,
        "versions": {name: version(name) for name in ("shap", "lime", "scikit-learn", "numpy", "pandas")},
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_plot(global_shap)
    _write_report(global_shap, cases, local)
    return global_shap


if __name__ == "__main__":
    print(run_interpretation().to_string(index=False))
