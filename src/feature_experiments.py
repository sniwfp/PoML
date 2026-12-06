"""Сравнение признаков, вложенный отбор и анализ ошибок на development."""
import json
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from config import DATA_VERSION, GROUP_COL, MISSING_VALUES, RANDOM_STATE, TARGET
from src.baseline import _predict_medians
from src.features import build_features, get_feature_columns
from src.stage3_evaluation import (
    BASELINE_NAME, STAGE3_DIR, evaluate_predictions, load_verified_development,
)

OUTPUT = STAGE3_DIR / "feature_selection"
RIDGE_PARAMS = {"alpha": 1.0, "solver": "lsqr", "tol": 1e-8}
INNER_FOLDS = 3
MIN_GROUP_ROWS = 100
MIN_MATCHED_CIP_ROWS = 30


def _ridge():
    return make_pipeline(OneHotEncoder(handle_unknown="ignore"), Ridge(**RIDGE_PARAMS))


def _feature_candidates():
    base, _ = get_feature_columns("program_base")
    extended, _ = get_feature_columns("all_allowed")
    added = [name for name in extended if name not in base]
    candidates = {"program_base": base, "program_extended": extended}
    candidates.update({f"base_plus_{name}": [*base, name] for name in added})
    return candidates


def _group_errors(oof, dev):
    columns = ["row_id", "CIPCODE", "CREDLEV", "CREDDESC", "CONTROL", "STABBR", "INSTNM", "CIPDESC"]
    errors = oof.merge(dev[columns], on="row_id", validate="many_to_one")
    errors["signed_error"] = errors["y_pred"] - errors["y_true"]
    errors["abs_error"] = errors["signed_error"].abs()
    baseline = errors.loc[errors["experiment_id"].eq("baseline"), ["row_id", "abs_error"]]
    errors = errors.merge(
        baseline.rename(columns={"abs_error": "baseline_abs_error"}), on="row_id", validate="many_to_one"
    )
    errors["delta_abs_error"] = errors["abs_error"] - errors["baseline_abs_error"]
    summaries = []
    for field in ("CREDLEV", "CONTROL", "CIPCODE", "STABBR"):
        summary = errors.groupby(["experiment_id", field], dropna=False).agg(
            rows=("row_id", "size"), mae=("abs_error", "mean"),
            bias=("signed_error", "mean"), delta_mae=("delta_abs_error", "mean"),
        ).reset_index().rename(columns={field: "group"})
        summary["field"] = field
        summary["enough_rows"] = summary["rows"].ge(MIN_GROUP_ROWS)
        summaries.append(summary)
    worst = (errors.loc[errors["experiment_id"].ne("baseline")]
             .sort_values(["experiment_id", "abs_error", "row_id"], ascending=[True, False, True])
             .groupby("experiment_id", sort=False).head(10))
    levels = errors.loc[errors["CREDLEV"].isin(["3", "5"])]
    by_level = levels.groupby(["experiment_id", "CIPCODE", "CREDLEV"])["abs_error"].agg(["size", "mean"])
    matched = by_level.unstack("CREDLEV").dropna()
    matched = matched.loc[matched["size"].min(axis=1).ge(MIN_MATCHED_CIP_ROWS)].copy()
    matched.columns = ["bachelor_rows", "master_rows", "bachelor_mae", "master_mae"]
    matched["master_minus_bachelor_mae"] = matched["master_mae"] - matched["bachelor_mae"]
    return pd.concat(summaries, ignore_index=True), worst, matched.reset_index()


def _load_linear_comparison(baseline_oof, splits_sha):
    directory = STAGE3_DIR / "linear"
    metadata = json.loads((directory / "run_metadata.json").read_text(encoding="utf-8"))
    if metadata["splits_sha256"] != splits_sha:
        raise ValueError("Линейный блок использует другое разбиение.")
    metrics = pd.read_csv(directory / "metrics.csv")
    best_id = metrics.loc[metrics["mae_mean"].idxmin(), "experiment_id"]
    oof = pd.read_csv(directory / "oof_predictions.csv")
    best = oof.loc[oof["experiment_id"].eq(best_id)]
    keys = ["row_id", "fold", "y_true"]
    expected = baseline_oof[keys].sort_values("row_id").reset_index(drop=True)
    actual = best[keys].sort_values("row_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    if not np.isfinite(best["y_pred"]).all():
        raise ValueError("В линейном блоке есть некорректные прогнозы.")
    return best


def run_feature_experiments(dev, splits, baseline_mae, splits_sha):
    candidates = _feature_candidates()
    x = build_features(dev, "all_allowed")
    fixed = dict(zip((f"S3_SONYA_{i:02d}" for i in range(1, len(candidates) + 1)), candidates))
    selected_id = f"S3_SONYA_{len(candidates) + 1:02d}"
    experiments = {
        key: {"model": "Ridge", "feature_set": name, "anomaly_policy": "none"}
        for key, name in {**fixed, selected_id: "selected"}.items()
    }
    predictions = {key: [] for key in experiments}
    trials, baseline_blocks = [], []
    for fold, (fit, val) in enumerate(splits, start=1):
        train_x, val_x = x.iloc[fit], x.iloc[val]
        train = dev.iloc[fit]
        train_y = train[TARGET]
        inner = list(GroupKFold(n_splits=INNER_FOLDS).split(train_x, groups=train[GROUP_COL]))
        scores = {
            name: -cross_val_score(_ridge(), train_x[cols], train_y, cv=inner,
                                   scoring="neg_mean_absolute_error", error_score="raise")
            for name, cols in candidates.items()
        }
        winner = min(scores, key=lambda name: (scores[name].mean(), len(candidates[name]), name))
        for name, score in scores.items():
            trials.append({
                "outer_fold": fold, "feature_set": name, "features": "|".join(candidates[name]),
                **{f"inner_mae_{i}": value for i, value in enumerate(score, start=1)},
                "inner_mae_mean": score.mean(), "selected": name == winner,
            })
        outer_predictions = {
            name: _ridge().fit(train_x[cols], train_y).predict(val_x[cols])
            for name, cols in candidates.items()
        }
        for key, name in fixed.items():
            predictions[key].append(outer_predictions[name])
        predictions[selected_id].append(outer_predictions[winner])

        val_df = dev.iloc[val]
        clean = [frame.assign(**{
            col: frame[col].astype("string").str.strip().replace(MISSING_VALUES, pd.NA)
            for col in ("CIPCODE", "CREDLEV")
        }) for frame in (train, val_df)]
        baseline_blocks.append(pd.DataFrame({
            "experiment_id": "baseline", "row_id": val_df["row_id"].to_numpy(), "fold": fold,
            "y_true": val_df[TARGET].to_numpy(),
            "y_pred": _predict_medians(*clean)[BASELINE_NAME].to_numpy(),
        }))

    folds, metrics, oof = evaluate_predictions(dev, splits, predictions, experiments, baseline_mae)
    baseline_oof = pd.concat(baseline_blocks, ignore_index=True)
    baseline_errors = baseline_oof.assign(error=lambda df: (df["y_pred"] - df["y_true"]).abs())
    if not np.isclose(baseline_errors.groupby("fold")["error"].mean().mean(), baseline_mae, atol=1e-7, rtol=0):
        raise ValueError("Воспроизведённый baseline отличается от контрольной MAE.")
    linear = _load_linear_comparison(baseline_oof, splits_sha)
    group_metrics, worst, matched = _group_errors(pd.concat([oof, baseline_oof, linear], ignore_index=True), dev)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "metrics": metrics, "fold_metrics": folds, "oof_predictions": oof,
        "tuning_trials": pd.DataFrame(trials), "group_metrics": group_metrics, "large_errors": worst,
        "matched_credential_errors": matched,
    }.items():
        table.to_csv(OUTPUT / f"{name}.csv", index=False, float_format="%.8f")
    params = {
        key: {
            **setting, "model_params": RIDGE_PARAMS, "seed": RANDOM_STATE,
            "preprocessing": "OneHotEncoder(handle_unknown=ignore)",
            "protocol": "fixed_cv" if key in fixed else "nested_cv",
            "features": candidates[fixed[key]] if key in fixed else None,
        }
        for key, setting in experiments.items()
    }
    params[selected_id]["search"] = {
        "cv": "GroupKFold", "folds": INNER_FOLDS, "group": GROUP_COL,
        "scoring": "MAE", "candidates": candidates,
        "selected_by_outer_fold": {x["outer_fold"]: x["feature_set"] for x in trials if x["selected"]},
    }
    metadata = {
        "data_version": DATA_VERSION, "splits_sha256": splits_sha, "baseline_mae": baseline_mae,
        "development_rows": len(dev), "development_groups": int(dev[GROUP_COL].nunique()),
        "outer_cv": {"method": "GroupKFold", "folds": len(splits), "group": GROUP_COL},
        "holdout_evaluated": False, "min_group_rows": MIN_GROUP_ROWS,
        "linear_comparison_id": linear["experiment_id"].iloc[0],
        "min_matched_cip_rows_per_credential": MIN_MATCHED_CIP_ROWS,
        "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")},
    }
    for name, payload in (("params", params), ("run_metadata", metadata)):
        (OUTPUT / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(run_feature_experiments(*load_verified_development()).to_string(index=False))
