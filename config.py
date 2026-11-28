"""Общие настройки второго этапа проекта."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASELINE_DIR = ROOT / "experiments" / "baseline"

DATA_VERSION = "College Scorecard Most Recent API, снимок от 2026-11-27"
TARGET = "EARN_MDN_4YR"
GROUP_COL = "OPEID6"
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
MISSING_VALUES = ("", "NULL", "PrivacySuppressed", "NA", "PS")

# Подтверждённый для baseline набор. Коды сохраняются строками.
CATEGORICAL_FEATURES = ["CIPCODE", "CREDLEV"]
NUMERICAL_FEATURES: list[str] = []
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

# Кандидаты для описательного анализа аномалий. Для прогнозирования
# нужно подтвердить, к какому периоду относятся эти поля.
ANOMALY_FEATURES = [
    "ADM_RATE",
    "TUITIONFEE_IN",
    "TUITIONFEE_OUT",
    "UGDS",
    "IPEDSCOUNT1",
    "IPEDSCOUNT2",
]
