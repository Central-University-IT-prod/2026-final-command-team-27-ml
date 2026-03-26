# Контур обучения, обновления и деплоя ML

Прослеживаемый пайплайн от данных до продакшена.

## 1. Источники данных

- **Транзакции:** CSV в `ml/data/` (колонки: `real_transaction_dttm`, `party_rk`, `transaction_rk`, `merchant_type_code`, `merchant_nm`, `category_nm`).
- Для больших объёмов (десятки ГБ) используется чанковая обработка без загрузки всего датасета в RAM.

## 2. Шаги пайплайна

| Шаг | Действие | Вход | Выход | Версионирование |
|-----|----------|------|--------|------------------|
| 1 | Сборка фичей | CSV в `ml/data/` | Артефакты в `ml/artifacts/` | Версия = git commit + дата запуска |
| 2 | Проверка артефактов | Каталог артефактов | Проверка наличия файлов и формата | Тот же контур |
| 3 | Оптимизация (опционально) | `ml/artifacts/` | `ml/artifacts/deploy/` (float16, фильтр) | Для ограниченной RAM на сервере |
| 4 | Деплой артефактов | Каталог артефактов | SCP на сервер в `ARTIFACTS_DIR` | Один набор артефактов = одна версия `featureVersion` |
| 5 | Перезапуск ML-сервиса | Триггер деплоя | Сервис подхватывает новые файлы при старте | `modelVersion` + `featureVersion` в коде |

## 3. Артефакты после шага 1

Скрипт: `python -m ml.build_features_chunked --input ml/data/ --chunksize 500000 --out ml/artifacts`.

Выходные файлы:

| Файл | Описание | Размер (полный прогон) |
|------|----------|----------------------|
| `features.parquet` | Share-фичи по `party_rk` (224 колонки) | ~1 GB |
| `tx_counts.parquet` | Число транзакций по `party_rk` | ~400 MB |
| `feature_groups.json` | Группы колонок (time, type, category, type_time, category_time) | ~6 KB |
| `top_party_rk_for_registration.json` | Топ-50k party_rk для назначения новым пользователям | ~3 MB |

Все четыре файла должны быть из **одного запуска** скрипта. Бэкенд загружает `top_party_rk_for_registration.json` с ML-сервиса по HTTP (`GET /internal/ml/top-party-rk`), а не из локального файла.

### 3.1 Характеристики полного прогона

| Параметр | Значение |
|----------|----------|
| Входные данные | 275 CSV файлов, ~49 GB |
| Обработанных строк | ~275 000 000 |
| Уникальных пользователей | 6 612 338 |
| Фич на пользователя | 224 |
| Время сборки | ~20 минут |
| Потребление RAM | стабильно ~5–7 GB (numpy float32 аккумулятор) |
| Скорость | ~225 000 rows/s |

### 3.2 Как устроена сборка

1. CSV читаются чанками по 500k строк (в памяти одновременно один чанк + аккумулятор).
2. Для каждого чанка: `pd.crosstab` + `np.select` строят таблицу подсчётов по (party_rk × feature) без фрагментации DataFrame.
3. Результаты накапливаются в фиксированном numpy float32 массиве через `np.add.at` (scatter-add, zero-copy).
4. После всех файлов: подсчёты нормализуются делением на число транзакций → share-фичи ∈ [0, 1].
5. Генерируются `top_party_rk_for_registration.json` и `feature_groups.json`.

### 3.3 Оптимизация для деплоя

Если на сервере ограниченная RAM (4 GB), перед загрузкой артефактов запустить:

```bash
python ml/optimize_artifacts.py
```

Скрипт создаёт `ml/artifacts/deploy/` с:
- `features.parquet` — float16 вместо float32 (в 2 раза меньше RAM)
- `tx_counts.parquet` — только пользователи с ≥ 3 транзакциями (остальные всегда идут в fallback)
- Копии `feature_groups.json` и `top_party_rk_for_registration.json`

## 4. Версии в коде и ответах

- **modelVersion** — задаётся в `ml/server/artifacts.py` (например `hybrid-ranker-2026-03-16`). Менять при смене логики ранжирования.
- **featureVersion** — в том же файле (например `behavior-features-v4`). Менять при смене набора фич или групп.
- **contractVersion** — версия API запрос/ответ (например `v1`). Бэкенд проверяет поддерживаемые версии; при несовместимости не использует ответ ML и переходит в fallback.

Связь с данными: один прогон `build_features_chunked` с фиксированным коммитом кода и датой даёт воспроизводимый набор артефактов.

## 5. Откат

- **Откат артефактов:** развернуть предыдущий каталог артефактов в `ARTIFACTS_DIR` и перезапустить ML-сервис.
- **Откат бэкенда:** при несовместимости контракта бэкенд сам уходит в fallback (ранжирование без ML).

## 6. Деплой артефактов на сервер (runbook)

Артефакты **не входят в Docker-образ** — они монтируются с хоста через volume (`ML_ARTIFACTS_PATH`).

```bash
# 1. Создать оптимизированные артефакты (локально)
python ml/optimize_artifacts.py

# 2. Создать директорию на сервере (один раз)
ssh $DEPLOY_USER@$DEPLOY_HOST "mkdir -p /opt/ml-artifacts"

# 3. Загрузить артефакты
scp ml/artifacts/deploy/* $DEPLOY_USER@$DEPLOY_HOST:/opt/ml-artifacts/

# 4. Перезапустить ML-сервис
ssh $DEPLOY_USER@$DEPLOY_HOST "\
  docker compose -f /opt/ml-inference/docker-compose.deploy.yml restart ml"

# 5. Проверить здоровье
ssh $DEPLOY_USER@$DEPLOY_HOST "curl -s http://localhost:8000/health"
ssh $DEPLOY_USER@$DEPLOY_HOST "curl -s http://localhost:8000/internal/ml/version"
```

## 7. Критерии приёмки после обновления

- `GET /health` возвращает `ml_loaded: true`
- `GET /internal/ml/version` без `loadError`
- Пробный `POST /internal/ml/recommendations` возвращает `contractVersion`, `ranked` (или осознанный fallback)
- `GET /metrics`: рост `ml_recommendations_requests_total`, отсутствие аномального роста `ml_recommendations_errors_rate`

## 8. Признаки деградации и мониторинг

| Сигнал | Где смотреть | Порог |
|--------|-------------|-------|
| ML-сервис не отвечает | `GET /health` → `ml_loaded: false` | Алерт |
| Высокий fallback_rate | `GET /metrics` → `ml_recommendations_fallback_rate` | > 60% — расследовать |
| Низкий средний confidence | Логи ML-сервера | < 0.15 — расследовать |
| Рост latency | `GET /metrics` → `ml_recommendations_latency_ms_p95` | > 500ms — расследовать |

### Когда пересобирать артефакты

- При получении новых транзакционных данных (новые CSV).
- При изменении маппингов категорий/типов в коде сборки.
- При добавлении новых категорий в данных, не покрытых текущим маппингом.

## 9. Docker Compose и CI/CD

### Архитектура деплоя

ML разворачивается на **отдельной VM** (бэкенд-VM — 4 GB RAM, не хватит для ML-артефактов).
Бэкенд обращается к ML по внешнему IP: `ML_SERVICE_URL=http://<ML_VM_IP>:8000`.

```
┌─────────────────────┐       HTTP        ┌──────────────────────┐
│  Backend VM (4 GB)  │  ──────────────▶  │   ML VM (4+ GB)      │
│  api, db, minio     │  ML_SERVICE_URL   │   ml (FastAPI)       │
│  alloy              │                   │   /opt/ml-artifacts  │
└─────────────────────┘                   └──────────────────────┘
```

### Конфигурации

- **Локально:** `cd ml && docker compose up --build` — сборка из Dockerfile, порт 8001, артефакты из `ml/artifacts/`.
- **Деплой:** `ml/docker-compose.deploy.yml` — образ из registry (`ML_APP_IMAGE`), артефакты с хоста в volume (`ML_ARTIFACTS_PATH`), лимит памяти по умолчанию 12 GB.
- **CI/CD:** `ml/.gitlab-ci.yml` — стадии build (buildkit, push) и deploy (manual: SSH, scp compose + .env, `docker compose up -d`, health check + version check).

### CI/CD переменные (GitLab → Settings → CI/CD → Variables)

#### ML-репозиторий (обязательные)

| Переменная | Пример | Описание |
|-----------|--------|----------|
| `ML_SSH_PRIVATE_KEY` | `-----BEGIN OPENSSH...` | SSH-ключ для деплоя (masked) |
| `ML_DEPLOY_HOST` | `10.0.0.2` | IP/hostname ML-сервера |
| `ML_DEPLOY_USER` | `deploy` | SSH-пользователь |

#### ML-репозиторий (опциональные)

| Переменная | По умолчанию | Описание |
|-----------|-------------|----------|
| `ML_SSH_KNOWN_HOSTS` | (ssh-keyscan) | Known hosts |
| `ML_APP_PORT` | `8000` | Порт ML на хосте |
| `ML_ARTIFACTS_PATH` | `/opt/ml-artifacts` | Путь к артефактам на сервере |
| `ML_MEMORY_LIMIT` | `12G` | Лимит памяти Docker-контейнера |

#### Backend-репозиторий

| Переменная | Пример | Описание |
|-----------|--------|----------|
| `BACKEND_ML_SERVICE_URL` | `http://10.0.0.2:8000` | URL ML-сервиса |

### Требования к ML-VM

| Ресурс | Минимум | Рекомендуется |
|--------|---------|---------------|
| RAM | 4 GB | 8–12 GB |
| Диск | 3 GB | 5 GB |
| vCPU | 1 | 2 |
| Docker | 24+ | 24+ |
