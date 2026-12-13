"""Ошибки финальной модели и baseline на отложенном тесте по срезам.

    python -m src.error_analysis

Использует сохранённые прогнозы experiments/stage4/models/test_predictions.csv.
Характеристики вузов (тип, регион) здесь только описывают срезы и в модель не входят.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import BASELINE_DIR, GROUP_COL, ROOT, TARGET
from src.data import load_data

OUT_DIR = ROOT / "experiments" / "stage4" / "errors"
PREDICTIONS = ROOT / "experiments" / "stage4" / "models" / "test_predictions.csv"
MODELS = {"Ridge": "Ridge", "S2_BASE": "Медиана"}
COLORS = {"Ridge": "#257de0", "S2_BASE": "#f47230"}
SMALL_SLICE = 100

CREDENTIALS = {
    "1": "1 Сертификат", "2": "2 Associate", "3": "3 Бакалавриат", "4": "4 Сертификат после бакалавриата",
    "5": "5 Магистратура", "6": "6 Докторантура", "7": "7 Профессиональная степень",
    "8": "8 Сертификат после магистратуры",
}
CONTROLS = {"Public": "Государственный", "Private, nonprofit": "Частный некоммерческий",
            "Private, for-profit": "Частный коммерческий"}
REGIONS = {
    "0": "Военные вузы", "1": "Новая Англия", "2": "Средне-Атлантический", "3": "Великие озёра",
    "4": "Равнины", "5": "Юго-Восток", "6": "Юго-Запад", "7": "Скалистые горы", "8": "Дальний Запад",
    "9": "Территории США",
}
# Десять самых частых двухзначных групп CIP на тесте; остальные в этот срез не входят.
CIP_FAMILIES = {
    "09": "Коммуникации и медиа", "11": "Компьютерные науки", "13": "Образование", "14": "Инженерия",
    "42": "Психология", "43": "Правоохранительная деятельность", "45": "Социальные науки",
    "50": "Искусство", "51": "Здравоохранение", "52": "Бизнес и менеджмент",
}
PAIR_BINS = [-1, 0, 9, 49, 199, np.inf]
PAIR_LABELS = ["нет в обучении", "1–9", "10–49", "50–199", "200 и больше"]


def load_test_errors():
    """Прогнозы на тесте с характеристиками программ и частотой пары в development."""
    pred = pd.read_csv(PREDICTIONS, dtype={"row_id": str, GROUP_COL: str})
    data = load_data().set_index("row_id")
    columns = ["INSTNM", "CIPCODE", "CIPDESC", "CREDLEV", "CONTROL", "STABBR", "REGION"]
    test = pred.join(data[columns], on="row_id")

    splits = pd.read_csv(BASELINE_DIR / "splits.csv", dtype=str)
    dev = data.loc[splits.loc[splits["split"].eq("development"), "row_id"]]
    pair_counts = (dev["CIPCODE"] + "|" + dev["CREDLEV"]).value_counts()
    test["pair_in_dev"] = (test["CIPCODE"] + "|" + test["CREDLEV"]).map(pair_counts).fillna(0)
    test["pair_frequency"] = pd.cut(test["pair_in_dev"], PAIR_BINS, labels=PAIR_LABELS)
    test["credential"] = test["CREDLEV"].map(CREDENTIALS)
    test["control"] = test["CONTROL"].map(CONTROLS)
    test["region"] = test["REGION"].map(REGIONS)
    test["cip_family"] = test["CIPCODE"].str[:2].map(CIP_FAMILIES)
    edges = test[TARGET].quantile(np.linspace(0, 1, 6)).to_numpy()
    labels = [f"Q{i}: {lo / 1000:.0f}–{hi / 1000:.0f} тыс." for i, (lo, hi) in enumerate(zip(edges, edges[1:]), 1)]
    test["income_quintile"] = pd.qcut(test[TARGET], 5, labels=labels)
    for model in MODELS:
        test[f"error_{model}"] = test[model] - test[TARGET]
    return test


def slice_metrics(test):
    """MAE и средняя ошибка (смещение) обеих моделей по каждому срезу."""
    slices = {"Уровень": "credential", "Тип вуза": "control", "Регион": "region",
              "Группа специальностей": "cip_family", "Пара в обучении": "pair_frequency",
              "Квинтиль фактического дохода": "income_quintile"}
    rows = [{"slice": "Весь тест", "value": "все программы", "programs": len(test),
             "groups": test[GROUP_COL].nunique(), **_errors(test)}]
    for name, column in slices.items():
        for value, part in test.groupby(column, observed=True, sort=True):
            rows.append({"slice": name, "value": value, "programs": len(part),
                         "groups": part[GROUP_COL].nunique(), **_errors(part)})
    table = pd.DataFrame(rows)
    table["mae_diff"] = table["mae_Ridge"] - table["mae_S2_BASE"]
    table["small"] = table["programs"] < SMALL_SLICE
    return table


def _errors(part):
    result = {}
    for model in MODELS:
        error = part[f"error_{model}"]
        result[f"mae_{model}"] = error.abs().mean()
        result[f"bias_{model}"] = error.mean()
    return result


def institution_share(test):
    """Доля дисперсии ошибки Ridge, которая приходится на различия между учреждениями."""
    error = test["error_Ridge"]
    group_mean = error.groupby(test[GROUP_COL]).transform("mean")
    return float(((group_mean - error.mean()) ** 2).sum() / ((error - error.mean()) ** 2).sum())


def largest_errors(test, n=15):
    columns = ["row_id", "INSTNM", "STABBR", "CIPDESC", "credential", "pair_in_dev",
               TARGET, "Ridge", "S2_BASE", "error_Ridge"]
    top = test.loc[test["error_Ridge"].abs().nlargest(n).index, columns]
    return top.round({"Ridge": 0, "S2_BASE": 0, "error_Ridge": 0})


def plot_slices(table, path):
    panels = [("Уровень", "mae", "MAE по уровню, USD"),
              ("Пара в обучении", "mae", "MAE по числу таких пар в обучении, USD"),
              ("Квинтиль фактического дохода", "bias", "Средняя ошибка (прогноз − факт), USD")]
    thousands = plt.FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", " "))
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    for ax, (name, metric, title) in zip(axes, panels):
        part = table[table["slice"].eq(name)].iloc[::-1]
        labels = [f"{v} (n={n:,})".replace(",", " ") for v, n in zip(part["value"], part["programs"])]
        y = np.arange(len(part))
        for shift, model in ((0.2, "Ridge"), (-0.2, "S2_BASE")):
            ax.barh(y + shift, part[f"{metric}_{model}"], height=0.38, color=COLORS[model],
                    edgecolor="white", linewidth=1, label=MODELS[model])
        ax.set_yticks(y, labels, fontsize=9)
        ax.set_title(title, fontsize=11, loc="left")
        ax.xaxis.set_major_formatter(thousands)
        ax.axvline(0, color="#9c9c9c", linewidth=0.8)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    total = table.iloc[0]
    fig.suptitle(f"Ошибки на отложенном тесте: {total['programs']:,} программ из {total['groups']} групп "
                 f"{GROUP_COL}".replace(",", " "), fontsize=12, x=0.01, ha="left")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_error_analysis():
    test = load_test_errors()
    table = slice_metrics(test)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.round(2).to_csv(OUT_DIR / "slice_metrics.csv", index=False)
    largest_errors(test).to_csv(OUT_DIR / "largest_errors.csv", index=False)
    plot_slices(table, OUT_DIR / "slice_errors.png")
    summary = {
        "error_correlation": float(np.corrcoef(test["error_Ridge"], test["error_S2_BASE"])[0, 1]),
        "institution_share_of_error_variance": institution_share(test),
        "share_abs_error_over_20k": float((test["error_Ridge"].abs() > 20_000).mean()),
    }
    pd.Series(summary).round(4).to_csv(OUT_DIR / "summary.csv", header=["value"])
    return table, summary


if __name__ == "__main__":
    table, summary = run_error_analysis()
    pd.set_option("display.width", 200)
    print(table.round(0).to_string(index=False))
    print(summary)
