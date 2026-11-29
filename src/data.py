"""Загрузка и подготовка данных College Scorecard.

    python -m src.data --download   # скачать исходники через API (нужен ключ в .env)
    python -m src.data              # собрать data/processed/dataset.csv
"""

import argparse
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DATASET_PATH = ROOT / "data" / "processed" / "dataset.csv"
SUMMARY_PATH = ROOT / "experiments" / "data" / "data_summary.json"

TARGET = "EARN_MDN_4YR"
KEY = ["UNITID", "OPEID6", "CIPCODE", "CREDLEV"]
MIN_ROWS = 50_000

# Колонки, которые читаем как строки: идентификаторы с ведущими нулями и категории.
STRING_COLUMNS = [
    "row_id", "UNITID", "OPEID6", "INSTNM", "CONTROL", "CIPCODE", "CIPDESC",
    "CREDLEV", "CREDDESC", "DISTANCE", "TARGET_STATUS", "STABBR", "REGION",
    "LOCALE", "PREDDEG", "HIGHDEG",
]
NA_VALUES = ["NULL", "PrivacySuppressed"]

API_URL = "https://api.data.gov/ed/collegescorecard/v1/schools"

# Поле API -> колонка таблицы вузов.
API_SCHOOL_FIELDS = {
    "id": "UNITID",
    "ope6_id": "OPEID6",
    "school.state": "STABBR",
    "school.region_id": "REGION",
    "school.locale": "LOCALE",
    "school.degrees_awarded.predominant": "PREDDEG",
    "school.degrees_awarded.highest": "HIGHDEG",
    "latest.admissions.admission_rate.overall": "ADM_RATE",
    "latest.cost.tuition.in_state": "TUITIONFEE_IN",
    "latest.cost.tuition.out_of_state": "TUITIONFEE_OUT",
    "latest.student.size": "UGDS",
}

# Поле программы в API -> колонка таблицы Field of Study.
API_PROGRAM_FIELDS = {
    "unit_id": "UNITID",
    "ope6_id": "OPEID6",
    "school.name": "INSTNM",
    "school.type": "CONTROL",
    "code": "CIPCODE",
    "title": "CIPDESC",
    "credential.level": "CREDLEV",
    "credential.title": "CREDDESC",
    "distance": "DISTANCE",
    "counts.ipeds_awards1": "IPEDSCOUNT1",
    "counts.ipeds_awards2": "IPEDSCOUNT2",
    "earnings.4_yr.overall_median_earnings": TARGET,
    "earnings.4_yr.working_not_enrolled.overall_count": "EARN_COUNT_WNE_4YR",
    "debt.staff_grad_plus.all.all_inst.median": "DEBT_ALL_STGP_ANY_MDN",
    "debt.staff_grad_plus.all.eval_inst.median": "DEBT_ALL_STGP_EVAL_MDN",
    "debt.parent_plus.all.all_inst.median": "DEBT_ALL_PP_ANY_MDN",
    "debt.parent_plus.all.eval_inst.median": "DEBT_ALL_PP_EVAL_MDN",
}


def _api_key():
    key = os.environ.get("SCORECARD_API_KEY")
    env_file = ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("SCORECARD_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        raise RuntimeError("Добавьте SCORECARD_API_KEY=<ключ> в файл .env (ключ: https://api.data.gov/signup/)")
    return key


def _get_nested(obj, path):
    for part in path.split("."):
        obj = obj.get(part) if isinstance(obj, dict) else None
    return obj


def _request_page(params, retries=3):
    url = API_URL + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=180) as response:
                return json.loads(response.read())
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(10)


def download_raw(per_page=50):
    """Скачивает данные через API и сохраняет два CSV в data/raw/."""
    key = _api_key()
    fields = ",".join([*API_SCHOOL_FIELDS, "latest.programs.cip_4_digit"])
    schools, programs = [], []
    page, total = 0, 1
    while page * per_page < total:
        data = _request_page({"api_key": key, "fields": fields, "per_page": per_page,
                              "page": page, "sort": "id"})
        total = data["metadata"]["total"]
        for school in data["results"]:
            schools.append({col: school.get(field) for field, col in API_SCHOOL_FIELDS.items()})
            for program in school.get("latest.programs.cip_4_digit") or []:
                programs.append({col: _get_nested(program, field)
                                 for field, col in API_PROGRAM_FIELDS.items()})
        page += 1
        print(f"страница {page}: вузов {len(schools)}, программ {len(programs)}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    date = datetime.now(UTC).strftime("%Y%m%d")
    pd.DataFrame(schools).to_csv(RAW_DIR / f"institutions_{date}.csv.gz", index=False, na_rep="NULL")
    pd.DataFrame(programs).to_csv(RAW_DIR / f"field_of_study_{date}.csv.gz", index=False, na_rep="NULL")


def _latest_file(pattern):
    files = sorted(RAW_DIR.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Нет файла {pattern} в {RAW_DIR}, см. data/README.md")
    return files[-1]


def _read_raw(path, columns):
    df = pd.read_csv(path, dtype=str, na_values=NA_VALUES, keep_default_na=False)
    df = df[[c for c in columns if c in df.columns]]
    numeric = [c for c in df.columns if c not in STRING_COLUMNS]
    df[numeric] = df[numeric].apply(pd.to_numeric)
    return df


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_data():
    """Объединяет программы с характеристиками вузов и сохраняет датасет.

    Одна строка — программа: вуз (UNITID) x направление (CIPCODE) x уровень (CREDLEV).
    Строки без дохода остаются в датасете, их статус — в колонке TARGET_STATUS.
    Пропуски не заполняются и выбросы не удаляются: это делается внутри фолдов.
    """
    fos_path = _latest_file("field_of_study_*.csv.gz")
    inst_path = _latest_file("institutions_*.csv.gz")
    fos = _read_raw(fos_path, API_PROGRAM_FIELDS.values())
    inst = _read_raw(inst_path, API_SCHOOL_FIELDS.values())

    assert fos["CIPCODE"].str.len().eq(4).all() and fos["OPEID6"].str.len().eq(6).all()
    assert not fos.duplicated(KEY).any(), "ключ программы не уникален"
    assert inst["UNITID"].is_unique, "UNITID в таблице вузов не уникален"

    df = fos.merge(inst, on="UNITID", how="left", validate="m:1",
                   suffixes=("", "_inst"), indicator=True)
    matched = df.pop("_merge").eq("both")
    opeid_mismatch = int((df["OPEID6"] != df.pop("OPEID6_inst"))[matched].sum())

    df["TARGET_STATUS"] = df[TARGET].notna().map({True: "available", False: "missing"})
    df.insert(0, "row_id", df[KEY].agg("_".join, axis=1))

    has_target = df["TARGET_STATUS"] == "available"
    by_level = df.groupby("CREDLEV")["TARGET_STATUS"].agg(
        rows="size", with_target=lambda s: int((s == "available").sum()))
    by_control = df.groupby("CONTROL")["TARGET_STATUS"].agg(
        rows="size", with_target=lambda s: int((s == "available").sum()))
    summary = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "sources": {p.name: {"rows": n, "sha256": _sha256(p)}
                    for p, n in [(fos_path, len(fos)), (inst_path, len(inst))]},
        "key": KEY,
        "join": {
            "rows_before": len(fos),
            "rows_after": len(df),
            "unmatched_rows": int((~matched).sum()),
            "opeid6_mismatch": opeid_mismatch,
        },
        "unique": {c: int(df[c].nunique()) for c in ["UNITID", "OPEID6", "CIPCODE", "STABBR"]},
        "opeid6_with_several_unitid": int((df.groupby("OPEID6")["UNITID"].nunique() > 1).sum()),
        "target": {
            "rows_with_target": int(has_target.sum()),
            "share_with_target": round(has_target.mean(), 4),
            "unitid_with_target": int(df.loc[has_target, "UNITID"].nunique()),
            "opeid6_with_target": int(df.loc[has_target, "OPEID6"].nunique()),
            "by_credlev": by_level.to_dict("index"),
            "by_control": by_control.to_dict("index"),
        },
        "missing_share": df.isna().mean().round(4)[lambda s: s > 0].to_dict(),
        "missing_share_with_target": df[has_target].isna().mean().round(4)[lambda s: s > 0].to_dict(),
    }

    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET_PATH, index=False)
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    if has_target.sum() < MIN_ROWS:
        print(f"Строк с доходом меньше {MIN_ROWS}: {has_target.sum()}")
    return df


def load_data():
    """Читает подготовленный датасет; идентификаторы и категории — строки."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError("Сначала запустите python -m src.data")
    return pd.read_csv(DATASET_PATH, dtype={c: str for c in STRING_COLUMNS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="скачать исходники через API")
    if parser.parse_args().download:
        download_raw()
    df = prepare_data()
    print(f"Строк: {len(df)}, с доходом: {(df['TARGET_STATUS'] == 'available').sum()}")
    print(f"Сохранено: {DATASET_PATH.relative_to(ROOT)}, {SUMMARY_PATH.relative_to(ROOT)}")
