# ML Inference Server

Внутренний сервис ранжирования: бэкенд отдаёт **eligible pool** (viewerUserId + candidateUserIds), ML возвращает **ranked** список с score, confidence и safe explanations.

## Откуда берутся ML-данные

1. **Исходные данные** — транзакции в CSV в каталоге `ml/data/`:
   - Файлы вида `transaction_1_new.csv`, `transaction_2_new.csv`, …
   - Колонки: `real_transaction_dttm`, `party_rk` (id пользователя), `transaction_rk`, `merchant_type_code`, `merchant_nm`, `category_nm`.

2. **Сборка фичей** выполняется скриптом `build_features_chunked.py` из этих CSV:
   - Агрегаты по пользователям: доли по времени суток, категориям, типам, кросс-фичи (category×time, type×time);
   - **user_features_full** (таблица фич по `party_rk`), **tx_counts** (число транзакций), **feature_groups** (разметка групп).

3. **Inference-сервер** сырые CSV **не читает**. Он грузит только **артефакты**:
   - `ml/artifacts/features.parquet` — user-level фичи;
   - `ml/artifacts/tx_counts.parquet` — число транзакций;
   - `ml/artifacts/feature_groups.json` — группы фич;
   - `ml/artifacts/top_party_rk_for_registration.json` — топ party_rk для регистрации (отдаётся бэкенду через `GET /internal/ml/top-party-rk`).

### Сборка фичей из больших объёмов (десятки ГБ)

Скрипт `build_features_chunked.py` читает CSV чанками, накапливает агрегаты в фиксированном numpy float32 массиве, не загружая весь датасет в память.

```bash
# Все CSV в каталоге
python -m ml.build_features_chunked --input ml/data/ --chunksize 500000 --out ml/artifacts

# Тест: только 5 чанков
python -m ml.build_features_chunked --input ml/data/ --chunksize 100000 --out ml/artifacts --max-chunks 5
```

Потребление: один чанк в памяти + аккумулятор (~5–7 GB для 6.6M пользователей).

## Контракт API

| Эндпоинт | Метод | Описание |
|----------|-------|----------|
| `/internal/ml/recommendations` | POST | Ранжирование пула кандидатов |
| `/internal/ml/feedback` | POST | Приём событий (LIKE, SKIP, MATCH_CREATED, …) — заглушка |
| `/internal/ml/top-party-rk` | GET | Пул party_rk для регистрации новых пользователей |
| `/internal/ml/version` | GET | Версии модели, фичей, контракта; статус загрузки |
| `/health` | GET | Здоровье сервиса: `ml_loaded` |
| `/metrics` | GET | Метрики в формате Prometheus |

В ответе рекомендаций: **contractVersion** (`v1`), **modelVersion**, **featureVersion**, **fallbackUsed**, **ranked** с compatibility (commonTags, parallels, reasonCodes).

**OpenAPI:** после запуска `GET /docs` — интерактивная документация.

## Подготовка артефактов

Нужны файлы в каталоге артефактов (`ARTIFACTS_DIR`, по умолчанию `ml/artifacts`):

| Файл | Описание |
|------|----------|
| `features.parquet` | Таблица user-level фич с колонкой `party_rk` |
| `tx_counts.parquet` | Два столбца: `party_rk`, `tx_count` |
| `feature_groups.json` | Словарь `{"time": [...], "type": [...], ...}` |
| `top_party_rk_for_registration.json` | Список party_rk (топ по транзакциям) |

### Оптимизация для ограниченной RAM

Для серверов с ≤ 4 GB RAM используйте `optimize_artifacts.py`:

```bash
python ml/optimize_artifacts.py
```

Создаёт `ml/artifacts/deploy/` с float16-фичами и фильтром пользователей (tx_count ≥ 3). Загружайте на сервер файлы из `deploy/`.

## Запуск

### Локально (Python)

```bash
pip install -r ml/server/requirements.txt
python -m uvicorn ml.server.main:app --reload --host 0.0.0.0 --port 8001
```

### Docker Compose (локально)

```bash
cd ml
docker compose up --build
```

Сервис: `http://localhost:8001`. Артефакты монтируются из `ml/artifacts/`.

### Docker Compose (деплой)

`ml/docker-compose.deploy.yml` — образ из registry (`ML_APP_IMAGE`), артефакты с хоста (`ML_ARTIFACTS_PATH`), лимит памяти (`ML_MEMORY_LIMIT`, по умолчанию 12G).

CI/CD: `ml/.gitlab-ci.yml` — стадии build и deploy (manual). Подробнее: [PIPELINE_TRAINING_DEPLOY.md](docs/PIPELINE_TRAINING_DEPLOY.md).

## Fallback

Если артефакты не найдены или модель не загрузилась, сервер стартует, но на `POST /internal/ml/recommendations` возвращает `fallbackUsed: true` и пустой `ranked`. Бэкенд в этом случае использует собственное ранжирование по `createdAt`.

## Версии

- **contractVersion:** `v1`
- **modelVersion:** `hybrid-ranker-2026-03-16`
- **featureVersion:** `behavior-features-v4`

## Документация

- [Контур обучения и деплой](docs/PIPELINE_TRAINING_DEPLOY.md)
- [Границы применимости и ошибки](docs/BOUNDARIES_APPLICABILITY.md)
- [Мониторинг](docs/MONITORING.md)
- [Сводка по модели](ML_MODEL_SUMMARY.md)
