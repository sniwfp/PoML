# Сколько приносит диплом?

По данным College Scorecard оцениваем медианный годовой доход выпускников образовательной программы через четыре года после выпуска.

## Данные и запуск

Используем сохранённый снимок от 27 ноября 2026 года. Исходные gzip-файлы находятся в `data/raw/`. [Описание данных](data/README.md).

Из корня репозитория, в окружении с Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook notebooks/checkpoint_4.ipynb
```

Ноутбук читает сохранённые результаты. Чтобы воспроизвести оценку, интерпретацию и анализ ошибок, запустите из корня:

```bash
python -m src.data
python -m src.final_evaluation
python -m src.stage4_explain
python -m src.error_analysis
```

Модели обучаются на development. Оценка проводится на отложенных учреждениях из сохранённого `experiments/baseline/splits.csv`.

## Материалы

- [Чекпоинт 4](notebooks/checkpoint_4.ipynb) и [итоговый отчёт](experiments/stage4/report.md).
- [Объяснения SHAP и LIME](experiments/stage4/interpretation/report.md).
- [Анализ ошибок по срезам](experiments/stage4/errors/report.md).
- [Итоговые метрики и прогнозы на тесте](experiments/stage4/models/).
- [Выбор модели на этапе 3](notebooks/checkpoint_3.ipynb) и [зафиксированные параметры Ridge](experiments/stage3/final_model.json).
