# Данные

Источник: [College Scorecard](https://collegescorecard.ed.gov/data/) (Министерство образования США),
данные *Most Recent*, полученные через [официальный API](https://collegescorecard.ed.gov/data/api-documentation/).
Сайт с ZIP-архивами из нашей сети отвечает 403, а API доступен.

Исходные файлы (3,3 МБ в gzip) лежат в репозитории в `data/raw/`, так что у всех одинаковые данные.
Собранный `data/processed/dataset.csv` в Git не хранится, его делает `python -m src.data`.

| Файл | Строк | sha256 |
|---|---|---|
| `field_of_study_20261127.csv.gz` | 215 613 | `13dabfa331ca5b6a941f3623b4eceaeb066840340cac711adaf60fc9c947d87d` |
| `institutions_20261127.csv.gz` | 6 272 | `b4e3648187df077b405e3a042912b188d57e7be87ee942442336f53c73abe59c` |

Выгрузка 2026-11-27. Скачать заново (нужен только для обновления данных): получить ключ на
https://api.data.gov/signup/, создать в корне файл `.env` со строкой `SCORECARD_API_KEY=<ключ>`
и запустить `python -m src.data --download` (около 10 минут).

## Подготовка

```bash
pip install -r requirements.txt
python -m src.data
```

```python
from src.data import load_data
df = load_data()
```

`prepare_data()` объединяет программы с характеристиками вузов по `UNITID` и проверяет,
что ключ `UNITID + OPEID6 + CIPCODE + CREDLEV` уникален, а join не меняет число строк.
Результат сохраняется в `data/processed/dataset.csv`, отчёт — в `experiments/data/data_summary.json`.

- Строки без дохода остаются в датасете, `TARGET_STATUS` = `available` или `missing`.
- Пропуски не заполняются, выбросы не удаляются: это делается внутри обучающей части фолдов.
- API отдаёт скрытые значения (`PrivacySuppressed`) как пустые, поэтому их нельзя отличить от отсутствующих.

## Колонки

| Колонки | Назначение |
|---|---|
| `row_id`, `UNITID`, `OPEID6` | идентификаторы, не признаки |
| `EARN_MDN_4YR`, `TARGET_STATUS` | таргет и его доступность |
| `CIPCODE`, `CREDLEV`, `CONTROL`, `STABBR`, `REGION`, `LOCALE`, `PREDDEG`, `HIGHDEG`, `DISTANCE` | категориальные признаки-кандидаты |
| `ADM_RATE`, `TUITIONFEE_IN`, `TUITIONFEE_OUT`, `UGDS`, `IPEDSCOUNT1`, `IPEDSCOUNT2` | числовые признаки-кандидаты |
| `DEBT_*`, `EARN_COUNT_WNE_4YR` | только описательный анализ |
| `INSTNM`, `CIPDESC`, `CREDDESC` | названия |
