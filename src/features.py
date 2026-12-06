"""Допустимые признаки третьего этапа, без обучения и обращения к таргету.

build_features() можно вызывать отдельно для train и validation: результат
зависит только от значений в самой строке. Кодировки и отбор — в моделях.
"""

import pandas as pd

from config import MISSING_VALUES

MISSING_CATEGORY = "__MISSING__"
PROGRAM_BASE = ("CIPCODE", "CREDLEV")
PROGRAM_EXTENDED = (*PROGRAM_BASE, "CIP2", "CIP_CREDLEV")
FEATURE_SETS = {
    "program_base": PROGRAM_BASE,
    "program_extended": PROGRAM_EXTENDED,
    "all_allowed": PROGRAM_EXTENDED,
}


def get_feature_columns(feature_set="program_base"):
    """Вернуть новые списки (категориальные, числовые) в порядке столбцов.

    all_allowed пока совпадает с program_extended: характеристики вузов
    не подтверждены по времени. selected формируется внутри фолда в блоке
    отбора, поэтому здесь заранее заданного набора с таким именем нет.
    """
    if feature_set == "institution_only":
        raise ValueError("institution_only недоступен: нет подтверждённых признаков вузов.")
    if feature_set == "selected":
        raise ValueError("selected выбирается внутри train-фолда; возьмите нужные столбцы "
                         "из build_features(..., 'all_allowed') после отбора.")
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Неизвестный набор {feature_set!r}. Доступны: {list(FEATURE_SETS)}")
    return list(FEATURE_SETS[feature_set]), []


def _clean_code(values, column):
    values = values.astype("string").str.strip().replace(MISSING_VALUES, pd.NA)
    if column == "CIPCODE":
        # Поддерживаем также текстовую запись четырёхзначного CIP: '01.01'.
        dotted = values.str.fullmatch(r"[0-9]{2}\.[0-9]{2}").fillna(False)
        values = values.mask(dotted, values.str.replace(".", "", regex=False))
        valid = values.str.fullmatch(r"[0-9]{4}")
        expected = "четыре цифры с ведущими нулями (например, '0101'); читайте CIPCODE как строку"
    else:
        # Числовой CREDLEV с NaN часто становится float при чтении CSV.
        values = values.str.replace(r"^([1-8])\.0+$", r"\1", regex=True)
        valid = values.str.fullmatch(r"[1-8]")
        expected = "код уровня квалификации от 1 до 8"
    invalid = values.notna() & ~valid.fillna(False)
    if invalid.any():
        examples = values.loc[invalid].head(3).tolist()
        raise ValueError(f"Некорректный {column}: {examples}; ожидается {expected}.")
    return values.fillna(MISSING_CATEGORY).astype(str)


def build_features(df, feature_set="program_base"):
    """Построить фиксированный набор, сохранив индекс и порядок всех строк.

    Пропуск категории получает постоянный маркер, без оценки статистик.
    Новые корректные CIP сохраняются: неизвестные категории обрабатывает
    модель (например, OneHotEncoder(handle_unknown='ignore')).
    Лишние столбцы, включая таргет, ID и неподтверждённые поля, игнорируются.
    """
    cat_cols, _ = get_feature_columns(feature_set)
    if not df.columns.is_unique:
        raise ValueError("Имена входных столбцов должны быть уникальны.")
    missing = set(PROGRAM_BASE) - set(df.columns)
    if missing:
        raise ValueError(f"Не хватает исходных признаков: {sorted(missing)}")

    result = pd.DataFrame(index=df.index)
    for column in PROGRAM_BASE:
        result[column] = _clean_code(df[column], column)
    if feature_set != "program_base":
        result["CIP2"] = result["CIPCODE"].str[:2].where(
            result["CIPCODE"].ne(MISSING_CATEGORY), MISSING_CATEGORY)
        # Частично отсутствующую пару сохраняем: '__MISSING__|3', '0101|__MISSING__'.
        result["CIP_CREDLEV"] = result["CIPCODE"] + "|" + result["CREDLEV"]
    return result[cat_cols]


def audit_features():
    """Проверить локальный снимок и записать технический отчёт без обучения моделей."""
    import hashlib
    import json
    from pathlib import Path

    from config import ANOMALY_FEATURES, DATA_VERSION, GROUP_COL
    from src.data import load_data
    from src.validation import make_splits

    root = Path(__file__).resolve().parents[1]
    output = root / "experiments" / "stage3" / "features"
    registry = pd.read_csv(output / "feature_registry.csv").set_index("feature")
    df = load_data()
    if not registry.index.is_unique or not set(df.columns).issubset(registry.index):
        raise ValueError("Реестр должен однозначно описывать все исходные столбцы.")
    allowed = set(registry.index[registry["status"].eq("allowed")])
    if allowed != set(PROGRAM_EXTENDED):
        raise ValueError("Разрешённые поля реестра расходятся с интерфейсом признаков.")
    if not registry.loc[ANOMALY_FEATURES, "status"].eq("unconfirmed").all():
        raise ValueError("Изменился статус полей детектора; нужна повторная проверка политики.")

    sources = json.loads((root / "experiments/data/data_summary.json").read_text())["sources"]
    raw_hashes = {}
    for name, expected in sources.items():
        digest = hashlib.sha256((root / "data/raw" / name).read_bytes()).hexdigest()
        if digest != expected["sha256"]:
            raise ValueError(f"Изменился исходный снимок: {name}")
        raw_hashes[name] = digest

    split_path = root / "experiments/baseline/splits.csv"
    original = split_path.read_bytes()
    # make_splits перезаписывает файл, поэтому сначала сохраняем исходную копию.
    backup = root / "data/processed/stage3_splits_reference.csv"
    if backup.exists() and backup.read_bytes() != original:
        raise ValueError("Текущие разбиения отличаются от сохранённой копии этапа 2.")
    if not backup.exists():
        backup.write_bytes(original)
    try:
        development, holdout, splits = make_splits(df)
        if split_path.read_bytes() != original:
            raise ValueError("make_splits не воспроизвёл сохранённые назначения этапа 2.")
    finally:
        if split_path.read_bytes() != original:
            split_path.write_bytes(original)

    checks = []
    for name in FEATURE_SETS:
        X = build_features(development, name)
        if not X.index.equals(development.index) or len(X) != len(development):
            raise AssertionError("Порядок или количество строк изменились.")
        for fold, (fit_idx, val_idx) in enumerate(splits, start=1):
            fit_x = build_features(development.iloc[fit_idx], name)
            val_x = build_features(development.iloc[val_idx], name)
            pd.testing.assert_frame_equal(X.iloc[fit_idx], fit_x)
            pd.testing.assert_frame_equal(X.iloc[val_idx], val_x)
            checks.append({"feature_set": name, "fold": fold, "train_rows": len(fit_x),
                           "validation_rows": len(val_x),
                           "unknown_categories": {c: int((~val_x[c].isin(fit_x[c])).sum()) for c in X}})
    sets = {name: {"categorical": get_feature_columns(name)[0], "numerical": []}
            for name in FEATURE_SETS}
    result = {
        "data_version": DATA_VERSION, "raw_sha256": raw_hashes,
        "splits_sha256": hashlib.sha256(original).hexdigest(),
        "split_backup": str(backup.relative_to(root)),
        "development_rows": len(development), "holdout_rows": len(holdout),
        "development_groups": int(development[GROUP_COL].nunique()),
        "folds": len(splits), "fold_checks": checks,
        "registered_fields": len(registry), "allowed_fields": sorted(allowed),
        "anomaly_policy": "none: all detector fields are unconfirmed",
        "test_used_for_features_or_metrics": False,
    }
    (output / "feature_sets.json").write_text(json.dumps(sets, indent=2) + "\n", encoding="utf-8")
    (output / "validation_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    preview = build_features(development.head(10), "program_extended")
    preview.insert(0, "row_id", development.head(10)["row_id"].to_numpy())
    preview.to_csv(output / "feature_preview.csv", index=False)
    return result


if __name__ == "__main__":
    summary = audit_features()
    print(f"Проверено {summary['development_rows']:,} development-строк, "
          f"{summary['folds']} фолдов; исходные разбиения сохранены.")
