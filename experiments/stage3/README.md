# Формат экспериментов этапа 3

Используем снимок College Scorecard от 27.11.2026 и назначения второго этапа из
`experiments/baseline/splits.csv`. Функция `src.stage3_evaluation.load_verified_development()`
берёт development-строки и пять внешних фолдов прямо из этого файла (не пересчитывает
`GroupKFold`, результат которого зависит от версии scikit-learn) и возвращает development,
фолды, точную MAE базовой медианы и SHA-256 разбиения. Отложенный test остаётся на этап 4.

Каждому эксперименту присваиваем уникальный ID с префиксом `S3_EGOR_`,
`S3_SONYA_`, `S3_ZAHAR_` или `S3_SANYA_`. Во всех запусках сохраняем одни и те же
validation-строки. Группировка по `OPEID6` действует и во внутреннем CV. Прогнозы
передаём в порядке позиционных индексов validation.

| Файл | Поля или содержание |
|---|---|
| `fold_metrics.csv` | `experiment_id, fold, model, feature_set, anomaly_policy, train_rows, validation_rows, mae, rmse, r2` |
| `metrics.csv` | `experiment_id, model, feature_set, anomaly_policy, mae_mean, mae_std, rmse_mean, rmse_std, r2_mean, r2_std, mae_oof, delta_mae, improvement_pct` |
| `oof_predictions.csv` | `experiment_id, row_id, fold, y_true, y_pred`. Один прогноз на development-строку для каждого эксперимента. |
| `params.json` | Параметры модели, признаки, предобработка, политика аномалий, seed и протокол проверки. Для вложенного CV сохраняем выбранные параметры по каждому внешнему фолду. |
| `run_metadata.json` | Версия данных, SHA-256 разбиения, версии библиотек и параметры CV. |
| `tuning_trials.csv` | Оценки всех опробованных конфигураций, если выполнялся подбор. |
| `report.md` | Гипотеза, метод, результаты, вывод, ограничения и команда запуска. |

`delta_mae` равна разности средней MAE эксперимента и точной MAE
`cip_credential_median` из `experiments/baseline/metrics.csv`. Знак минус
означает снижение ошибки. `improvement_pct = -100 * delta_mae / baseline_mae`.
Стандартные отклонения выборочные, по внешним фолдам. В `params.json` различаем
`fixed_cv`, `nested_cv` и предварительный `development_search`.

## Общий вход для Сони и Захара

```python
from src.features import build_features, get_feature_columns
from src.stage3_evaluation import load_verified_development

dev_df, cv_splits, baseline_mae, splits_sha256 = load_verified_development()
feature_set = "program_extended"  # второй запуск с program_base
categorical, numerical = get_feature_columns(feature_set)
for fit_idx, val_idx in cv_splits:
    fit_df, val_df = dev_df.iloc[fit_idx], dev_df.iloc[val_idx]
    X_fit = build_features(fit_df, feature_set)
    X_val = build_features(val_df, feature_set)
    # Кодировщики, отбор и параметры обучаем по fit_df.
```

Соня сравнивает наборы при фиксированных настройках одной модели, а отбор
проверяет внутри train каждого внешнего фолда. Захар может запускать CatBoost
и Random Forest на двух наборах параллельно, затем отдельно проверить набор
Сони. По текущему реестру разрешены только признаки программы и их
детерминированные производные. В основных запусках ставим `anomaly_policy=none`,
так как временная доступность признаков детектора пока не подтверждена.

## Линейный блок Егора

Требуется модуль признаков из блока Саши. Запуск из корня репозитория после
установки зависимостей из `requirements.txt`.

```bash
python -m src.linear_models
```

Команда подготавливает датасет при первом запуске из сохранённого снимка.
Результаты сохраняются в `experiments/stage3/linear/`.

## Третий чекпоинт

Для просмотра откройте `notebooks/checkpoint_3.ipynb`. По умолчанию ноутбук
читает сохранённые метрики, реестр и настройки модели. Для локального запуска
используйте Python 3.12 и установите зависимости из корня репозитория.

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook notebooks/checkpoint_3.ipynb
```

Для полного пересчёта можно включить `RECOMPUTE = True` в первой ячейке
или выполнить следующие команды из корня.

```bash
python -m src.linear_models
python -m src.feature_experiments
python -m src.ensemble_models
python -m src.stage3_summary
```

Первый модуль подготовит данные из сохранённого снимка, если обработанного
датасета ещё нет. Подбор ансамблей может занять около 12 минут и зависит от
машины. Точные версии отдельных запусков указаны в их `run_metadata.json`.
Настройки финального кандидата сохраняются без оценки отложенного test.
