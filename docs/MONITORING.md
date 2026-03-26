# Мониторинг ML-компонента

Отслеживание качества, деградации и состояния модели.

## 1. Эндпоинты ML-сервиса

| Эндпоинт | Назначение |
|----------|------------|
| `GET /health` | Быстрая проверка: `ml_loaded` — загружена ли модель |
| `GET /internal/ml/version` | `loaded`, `loadError`, `contractVersion`, `modelVersion`, `featureVersion` |
| `GET /metrics` | Метрики в формате Prometheus |

## 2. Метрики (GET /metrics)

| Метрика | Тип | Описание |
|---------|-----|----------|
| `ml_recommendations_requests_total` | counter | Всего запросов к рекомендациям |
| `ml_recommendations_fallback_total` | counter | Запросов с fallback (модель не загружена или исключение) |
| `ml_recommendations_fallback_rate` | gauge | Доля fallback (0–1) |
| `ml_recommendations_errors_total` | counter | Ошибки (исключение или модель не загружена) |
| `ml_recommendations_errors_rate` | gauge | Доля ошибок (0–1) |
| `ml_recommendations_latency_ms_avg` | gauge | Средняя задержка ответа, мс |
| `ml_recommendations_latency_ms_sum` | counter | Сумма задержек |
| `ml_recommendations_latency_ms_count` | counter | Количество замеров |
| `ml_recommendations_latency_ms_p50` | gauge | Медиана задержки, мс (по последним 1000 запросам) |
| `ml_recommendations_latency_ms_p95` | gauge | 95-й перцентиль задержки |
| `ml_recommendations_latency_ms_p99` | gauge | 99-й перцентиль задержки |

Рекомендуется скрапить `/metrics` раз в 10–30 секунд.

## 3. Рекомендуемые алерты

| Алерт | Условие | Критичность |
|-------|---------|-------------|
| Модель не загружена | `GET /internal/ml/version` → `loaded == false` | Критично: все запросы идут в fallback |
| Высокая доля fallback | `ml_recommendations_fallback_rate > 0.5` | Предупреждение: деградация или нехватка данных |
| Высокая доля ошибок | `ml_recommendations_errors_rate > 0.1` | Критично |
| Высокая задержка | `ml_recommendations_latency_ms_p95 > 2000` | Предупреждение: риск таймаутов на бэкенде |
| Нет трафика | `rate(requests_total[5m]) == 0` при наличии трафика на бэкенде | Предупреждение: ML может быть недоступен или circuit breaker открыт |

## 4. Бэкенд

- `MlClientService` логирует ошибки и fallback с уровнем `warn`.
- В API-ответе клиенту приходят `fallbackUsed`, `modelVersion`, `recommendationRequestId` — для трейсинга и аналитики.
- Circuit breaker: 5 ошибок → open на 30с → half-open (одна пробная попытка).
- Метрики бэкенда: `recommendations_served_total` (OTel counter), `ml_fallback_total` (OTel counter).

## 5. Дрейф и качество

- Прямых метрик дрейфа входных данных в текущей реализации нет.
- Косвенные сигналы: рост `fallback_rate` или доля запросов с `score=null` может указывать на изменение распределения (новые пользователи без профилей, смена источника данных).
- Офлайн-качество оценивается в ноутбуке (см. `ML_MODEL_SUMMARY.md`); при обновлении артефактов перепроверять метрики и критерии приёмки.
