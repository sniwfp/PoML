# Данные

Источник: [College Scorecard](https://collegescorecard.ed.gov/data/) (Министерство образования США),
данные *Most Recent*, полученные через [официальный API](https://collegescorecard.ed.gov/data/api-documentation/).
Сайт с ZIP-архивами из нашей сети отвечает 403, а API доступен.

Файлы данных в Git не хранятся (`data/raw/` и `data/processed/` в `.gitignore`).

## Получение

**Вариант 1: взять файлы у команды.** Положить `field_of_study_20261127.csv` и
`institutions_20261127.csv` в `data/raw/`. Так у всех будут одинаковые данные.

**Вариант 2: скачать заново.** Получить ключ на https://api.data.gov/signup/, создать в корне
файл `.env` со строкой `SCORECARD_API_KEY=<ключ>` и запустить:

```bash
python -m src.data --download
```

Загрузка занимает около 10 минут. Если вышел новый релиз, данные будут отличаться от командных.

| Файл | Строк | sha256 |
|---|---|---|
| `field_of_study_20261127.csv` | 215 613 | `da0613483aad477683e76c462b919d5503d7faaebd2a8b3908c61ff729bccaf7` |
| `institutions_20261127.csv` | 6 272 | `e1916b877c47b4a017510a0ef290afacd2e852914d3d2c5e8d6d4f20058992fe` |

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
