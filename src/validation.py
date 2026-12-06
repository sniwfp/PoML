"""Единое разбиение по учреждениям и метрики регрессии."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from config import BASELINE_DIR, GROUP_COL, MISSING_VALUES, N_SPLITS, RANDOM_STATE, TARGET, TEST_SIZE


def _check_disjoint(left, right):
    for column in ("row_id", GROUP_COL):
        if left[column].isin(right[column]).any():
            raise ValueError(f"Обнаружено пересечение выборок по {column}.")


def make_splits(df, *, output_dir=None):
    """Вернуть выборки и фолды, записав назначения в указанную папку."""
    target = pd.to_numeric(df[TARGET], errors="coerce")
    usable = target.notna() & np.isfinite(target)
    labeled = df.loc[usable].copy()
    labeled[TARGET] = target.loc[usable].astype(float)

    for column in ("row_id", GROUP_COL):
        values = labeled[column].astype("string").str.strip().replace(MISSING_VALUES, pd.NA)
        if values.isna().any():
            raise ValueError(f"В строках с числовым таргетом есть пропуски в {column}.")
        labeled[column] = values
    if not labeled["row_id"].is_unique:
        raise ValueError("Строки с числовым таргетом должны иметь уникальный row_id.")

    # Один UNITID должен принадлежать одной группе даже при нескольких программах.
    if "UNITID" in df and GROUP_COL != "UNITID":
        units = df["UNITID"].astype("string").str.strip().replace(MISSING_VALUES, pd.NA)
        groups = df[GROUP_COL].astype("string").str.strip().replace(MISSING_VALUES, pd.NA)
        if groups.groupby(units).nunique().gt(1).any():
            raise ValueError(f"Один UNITID связан с несколькими значениями {GROUP_COL}.")

    n_groups = labeled[GROUP_COL].nunique()
    if n_groups - int(np.ceil(n_groups * TEST_SIZE)) < N_SPLITS:
        raise ValueError(f"После выделения теста требуется хотя бы {N_SPLITS} групп для CV.")

    holdout = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    dev_idx, test_idx = next(holdout.split(labeled, groups=labeled[GROUP_COL]))
    train_df = labeled.iloc[dev_idx].reset_index(drop=True)
    test_df = labeled.iloc[test_idx].reset_index(drop=True)
    _check_disjoint(train_df, test_df)

    cv = GroupKFold(n_splits=N_SPLITS)
    cv_splits = list(cv.split(train_df, groups=train_df[GROUP_COL]))
    fold_numbers = np.zeros(len(train_df), dtype=int)
    for fold, (fit_idx, val_idx) in enumerate(cv_splits, start=1):
        _check_disjoint(train_df.iloc[fit_idx], train_df.iloc[val_idx])
        if fold_numbers[val_idx].any():
            raise ValueError("Строка попала в валидацию несколько раз.")
        fold_numbers[val_idx] = fold
    if not fold_numbers.all():
        raise ValueError("Часть development-строк осталась без валидационного фолда.")

    columns = ["row_id", GROUP_COL]
    development = train_df[columns].assign(split="development", validation_fold=fold_numbers)
    holdout_rows = test_df[columns].assign(split="test", validation_fold=pd.NA)
    assignments = pd.concat([development, holdout_rows], ignore_index=True)
    output_dir = BASELINE_DIR if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(output_dir / "splits.csv", index=False)
    return train_df, test_df, cv_splits


def calculate_metrics(y_true, y_pred):
    """Рассчитать MAE, RMSE и R² для одной выборки."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
