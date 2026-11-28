"""College Scorecard data audit and development-only exploratory analysis."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parents[1] / "experiments" / "eda"
TARGET = "EARN_MDN_4YR"
CATEGORIES = ("CIPCODE", "CREDLEV", "CONTROL", "STABBR")
NUMERIC = ("ADM_RATE", "TUITIONFEE_IN", "TUITIONFEE_OUT", "UGDS", "IPEDSCOUNT1", "IPEDSCOUNT2")
DEBT = "DEBT_ALL_STGP_ANY_MDN"
MISSING = {"", "null", "na", "n/a", "nan", "none", "ps", "privacysuppressed"}
MIN_GROUP_SIZE = 100


def _clean(values):
    markers = values.astype("string").str.strip().str.casefold()
    return values.mask(markers.isin(MISSING))


def _numeric(values):
    return pd.to_numeric(_clean(values), errors="coerce").replace([np.inf, -np.inf], np.nan)


def _groups(values):
    return _clean(values).astype("string").fillna("Пропуск")


def _save_table(name, table):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT / f"{name}.csv")
    return table


def _save_plot(name, fig):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT / f"{name}.png", dpi=140)
    plt.close(fig)


def analyze_missing_values(df):
    """Audit full-pool availability without summarizing income amounts."""
    income = _numeric(df[TARGET])
    status_col = next(
        (col for col in df if col.casefold() in {"target_status", "earn_mdn_4yr_status"}),
        None,
    )
    status = (
        _groups(df[status_col]) if status_col else
        df[TARGET].astype("string").str.strip().fillna("Причина не указана")
        .replace("", "Причина не указана")
    )
    status = status.where(income.isna(), "Числовой доход")
    counts = {col: int(_clean(df[col]).isna().sum()) for col in df}
    counts[TARGET] = int(income.isna().sum())
    missing = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": pd.Series(counts)})
    missing["share"] = missing["missing"] / len(df) if len(df) else np.nan
    missing = missing.sort_values("share", ascending=False)
    overview = {"rows": len(df), "columns": len(df.columns), "exact_duplicates": df.duplicated().sum()}
    for col in ("UNITID", "OPEID6", "CIPCODE", "CREDLEV"):
        if col in df:
            overview[f"unique_{col}"] = _clean(df[col]).nunique()
    keys = ["UNITID", "CIPCODE", "CREDLEV"]
    if set(keys).issubset(df):
        overview["repeated_program_keys_after_first"] = df.duplicated(keys).sum()
    if {*keys, "OPEID6"}.issubset(df):
        overview["duplicate_full_keys"] = df.duplicated([*keys, "OPEID6"]).sum()
    overview["numeric_target_rows"] = income.count()
    tables = {
        "overview": _save_table("overview", pd.Series(overview, name="value").to_frame()),
        "missing_values": _save_table("missing_values", missing),
        "target_status": _save_table("target_status", status.value_counts().to_frame("rows")),
    }
    shown = missing.loc[missing["missing"].gt(0)].head(20)
    if not shown.empty:
        fig, ax = plt.subplots(figsize=(9, max(3, 0.3 * len(shown) + 1)))
        (shown["share"].iloc[::-1] * 100).plot.barh(ax=ax, color="#296f86")
        ax.set(xlabel="Доля пропусков, %", title="Столбцы с наибольшей долей пропусков")
        _save_plot("missing_values", fig)

    for col in CATEGORIES:
        if col not in df:
            continue
        summary = income.notna().groupby(_groups(df[col])).agg(rows="size", available="sum")
        summary["share"] = summary["available"] / summary["rows"]
        name = f"availability_{col}"
        tables[name] = _save_table(name, summary.sort_values("rows", ascending=False))
        shown = summary.loc[summary["rows"].ge(MIN_GROUP_SIZE)].nlargest(15, "rows")
        if not shown.empty:
            fig, ax = plt.subplots(figsize=(9, max(3, 0.4 * len(shown) + 1)))
            ax.barh([f"{key} (n={row.rows:,})" for key, row in shown.iterrows()], shown["share"] * 100)
            ax.invert_yaxis()
            ax.set(xlim=(0, 100), xlabel="Строки с числовым доходом, %", title=f"Доступность дохода • {col}")
            _save_plot(name, fig)
    return tables


def analyze_target(df):
    income = _numeric(df[TARGET]).dropna()
    summary = income.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99])
    summary.loc["skew"] = income.skew()
    if not income.empty:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.hist(income, bins=60, color="#296f86")
        ax.axvline(income.median(), color="#ac442f", label="Медиана")
        ax.legend()
        ax.set(xlabel="Медианный годовой доход, USD", ylabel="Число строк", title="Доход через четыре года • development")
        _save_plot("target_distribution", fig)
    extremes = pd.concat(
        {"lowest": income.nsmallest(5), "highest": income.nlargest(5)},
        names=["tail", "input_index"],
    ).to_frame(TARGET)
    _save_table("target_extremes", extremes)
    return _save_table("target_distribution", summary.to_frame(TARGET))


def analyze_categories(df):
    tables = {}
    income = _numeric(df[TARGET])
    for col in CATEGORIES:
        if col not in df:
            continue
        groups = _groups(df[col])
        summary = income.groupby(groups).agg(rows="count", median="median", mean="mean")
        summary = summary.sort_values("rows", ascending=False)
        name = f"income_{col}"
        tables[name] = _save_table(name, summary)
        shown = summary.loc[summary["rows"].ge(MIN_GROUP_SIZE)].head(15)
        if shown.empty:
            continue
        shown = shown.sort_values("median")
        labels = [f"{key} (n={row.rows:,})" for key, row in shown.iterrows()]
        fig, ax = plt.subplots(figsize=(9, max(3, 0.4 * len(shown) + 1)))
        if col in ("CREDLEV", "CONTROL"):
            values = [income.loc[groups.eq(key)].dropna() for key in shown.index]
            ax.boxplot(values, vert=False)
            ax.set_yticks(range(1, len(labels) + 1), labels)
        else:
            ax.barh(labels, shown["median"], color="#296f86")
        ax.set(xlabel="Доход, USD", title=f"Доход по группам • {col} • development")
        _save_plot(name, fig)
    return tables


def _numeric_summary(df, columns):
    numeric = df.loc[:, [TARGET, *columns]].apply(_numeric)
    rows = {}
    for col in columns:
        paired = numeric[[col, TARGET]].dropna()
        rows[col] = {
            "pairs": len(paired),
            "pearson": paired[col].corr(paired[TARGET]) if len(paired) > 1 else np.nan,
            "spearman": paired[col].corr(paired[TARGET], method="spearman") if len(paired) > 1 else np.nan,
        }
        if len(paired) > 1:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            points = ax.hexbin(paired[col], paired[TARGET], gridsize=45, bins="log", mincnt=1, cmap="Blues")
            fig.colorbar(points, ax=ax, label="Число строк")
            ax.set(xlabel=col, ylabel="Доход, USD", title=f"{col} и доход • development")
            _save_plot(f"relation_{col}", fig)
    return numeric, pd.DataFrame.from_dict(rows, orient="index", columns=["pairs", "pearson", "spearman"])


def analyze_numeric_features(df):
    numeric, pairs = _numeric_summary(df, [col for col in NUMERIC if col in df])
    correlation = numeric.corr(method="spearman", min_periods=2)
    if len(correlation) > 1:
        fig, ax = plt.subplots(figsize=(8, 6))
        image = ax.imshow(correlation, cmap="RdBu", vmin=-1, vmax=1)
        ax.set_xticks(range(len(correlation)), correlation.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(correlation)), correlation.index)
        fig.colorbar(image, ax=ax, label="Корреляция Спирмена")
        _save_plot("numeric_correlations", fig)
    _save_table("numeric_correlations", correlation)
    return _save_table("numeric_target_relationships", pairs)


def analyze_debt(df):
    if DEBT not in df:
        return None
    numeric, pairs = _numeric_summary(df, [DEBT])
    paired = numeric.loc[numeric[TARGET].gt(0) & numeric[DEBT].ge(0)].dropna()
    groups = [col for col in ("CREDLEV", "CONTROL", "CIPCODE") if col in df]
    ratio = paired[DEBT] / paired[TARGET]
    comparisons = []
    for col in groups:
        summary = ratio.groupby(_groups(df[col])).agg(rows="size", median_ratio="median")
        comparisons.append(summary.loc[summary["rows"].ge(MIN_GROUP_SIZE)].assign(feature=col))
    if comparisons:
        _save_table("debt_income_ratio", pd.concat(comparisons))
    return _save_table("debt_target_relationship", pairs)


def run_eda(df, train_df):
    """Use the full pool only for technical audit and target availability."""
    return {
        "audit": analyze_missing_values(df),
        "target": analyze_target(train_df),
        "categories": analyze_categories(train_df),
        "numeric": analyze_numeric_features(train_df),
        "debt": analyze_debt(train_df),
        "absent_columns": [
            col for col in (*CATEGORIES, *NUMERIC, DEBT) if col not in train_df
        ],
    }
