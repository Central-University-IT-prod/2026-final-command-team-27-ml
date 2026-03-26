# Дизайн real-time инжеста транзакций и ML

Чтобы не гонять 50 ГБ руками и чтобы новые транзакции быстро попадали в ранжирование.

---

## 1. Идея

- **Транзакции** летят в одно место (очередь или БД).
- **Агрегаты по пользователям** обновляются **инкрементально** (один party_rk = одна строка, при новой транзакции — обновляем только её).
- **ML** читает агрегаты из этого хранилища (БД или снимок parquet, который джоба подновляет из БД).
- **Топ party_rk** для регистрации считается из тех же агрегатов (запрос или кэш), без статичного JSON.

---

## 2. Схема данных

### 2.1 Сырые транзакции (append-only)

Либо в той же БД бэка, либо в отдельном хранилище.

```sql
-- Пример (можно в Prisma или отдельная БД)
CREATE TABLE transactions (
  id         BIGSERIAL PRIMARY KEY,
  party_rk   TEXT NOT NULL,
  at         TIMESTAMPTZ NOT NULL,
  category_nm TEXT,
  merchant_type_code TEXT,
  created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX idx_transactions_party_rk ON transactions(party_rk);
CREATE INDEX idx_transactions_at ON transactions(at);
```

### 2.2 Агрегаты по пользователю (обновляются инкрементально)

Одна строка на `party_rk`: счётчик транзакций и фичи (доли). При каждой новой транзакции — обновляем только эту строку.

Формула для одной новой транзакции (доля = share):

- `tx_count_new = tx_count + 1`
- Для фичи, которая сработала (например, вечер + категория "Рестораны"):  
  `share_new = (share_old * tx_count + 1) / tx_count_new`
- Для остальных фич:  
  `share_new = (share_old * tx_count) / tx_count_new`

Хранить можно так:

- **Вариант A**: колонки `tx_count`, `share_night`, `share_morning`, … (все share_* как в EDA) — ~225 колонок. Обновление: один `UPDATE` с формулой по одной строке.
- **Вариант B**: хранить **счётчики** (count_night, count_morning, …, count_cat_*, …), а доли считать при экспорте/чтении: `share_x = count_x / tx_count`. Тогда при новой транзакции: `tx_count += 1`, один из count_* += 1. Удобно для инкремента.

```sql
-- Пример (вариант B: счётчики)
CREATE TABLE user_behavior_aggregates (
  party_rk    TEXT PRIMARY KEY,
  tx_count    INT NOT NULL DEFAULT 0,
  count_night INT NOT NULL DEFAULT 0,
  count_morning INT NOT NULL DEFAULT 0,
  count_day   INT NOT NULL DEFAULT 0,
  count_evening INT NOT NULL DEFAULT 0,
  -- count_cat_*, count_type_*, count_cat_*_*, count_type_*_* ...
  updated_at  TIMESTAMPTZ DEFAULT now()
);
```

Для полноты фич нужно столько же счётчиков, сколько колонок в EDA (time + cat + type + cat_time + type_time). Либо один JSONB с ключами-счётчиками — тогда один UPDATE с jsonb_set.

---

## 3. Поток инжеста

```
[Источник транзакций] --> (1) --> [Очередь или API]
                                       |
                                       v
                              (2) Append в transactions
                                       |
                                       v
                              (3) Инкрементальный апдейт
                                  user_behavior_aggregates
                                  по party_rk
```

- **(1)** Источник: API бэка (`POST /internal/transactions` батчами), Kafka/Redis stream, или ETL из файлов — на выбор.
- **(2)** Каждая транзакция (или батч) пишется в `transactions` (append-only).
- **(3)** Для каждого затронутого `party_rk` пересчитываются счётчики/доли в `user_behavior_aggregates` (одна транзакция = один UPDATE по одному party_rk, или батч UPDATE’ов).

(3) можно делать:
- **синхронно** в том же запросе после INSERT (триггер или код в API);
- **асинхронно**: воркер читает из очереди (или tail по `transactions`) и применяет инкремент к агрегатам.

---

## 4. Как ML получает фичи (быстро в рилтайме)

Два варианта.

### 4A. ML читает из БД при каждом запросе

- ML-сервер при старте не грузит parquet, а при запросе ранжирования:
  - получает от бэка `viewerUserId`, `candidateUserIds` (это party_rk);
  - один запрос: `SELECT party_rk, tx_count, share_*, ... FROM user_behavior_aggregates WHERE party_rk = ANY($1)`;
  - строит маленький DataFrame и прогоняет тот же StateAwareMatcherV1 (или упрощённый scorer по этим строкам).
- Плюс: всегда актуальные данные. Минус: латентность БД на каждый запрос; нужно индексы и, при необходимости, кэш (Redis) по party_rk.

### 4B. Джоба подновляет снимок, ML читает снимок

- Периодически (например каждые 1–5 мин) джоба:
  - читает из `user_behavior_aggregates` полный снимок (или только изменённые с `updated_at > last_run`);
  - пишет `features.parquet`, `tx_counts.parquet` в каталог артефактов;
  - при необходимости перезагружает модель (SIGHUP / reload endpoint) или ML просто читает те же файлы при следующем запросе (если перечитывает кэш раз в N секунд).
- Плюс: ML остаётся на parquet, как сейчас. Минус: задержка до 1–5 мин.

Для «в рилтайме быстро» логичнее 4A (или гибрид: 4A + Redis-кэш по party_rk с TTL 30–60 сек).

---

## 5. Топ party_rk для регистрации

- **Не** из статичного JSON, а из того же источника, что и фичи:
  - либо **запрос к БД**: `SELECT party_rk FROM user_behavior_aggregates ORDER BY tx_count DESC LIMIT 50000` (бэкенд при старте или по TTL кэширует список);
  - либо джоба из 4B при экспорте пишет `top_party_rk_for_registration.json` из того же снимка — тогда бэкенд может продолжать читать JSON, но файл уже из одной консистентной версии с артефактами.
- Так и инжест новых транзакций, и топ всегда из одних и тех же агрегатов.

---

## 6. Минимальный план внедрения

1. **Таблицы**: `transactions` (append-only), `user_behavior_aggregates` (party_rk + tx_count + счётчики или share_*).
2. **Ingest**: endpoint или воркер, который пишет в `transactions` и обновляет `user_behavior_aggregates` по формуле инкремента (одна транзакция → один party_rk, один UPDATE).
3. **Маппинг category_nm → фичи**: тот же, что в EDA (час → night/morning/day/evening; category → cat_short, type; те же имена счётчиков/долей). Вынести в общий конфиг (уже есть `ml/feature_config.py`).
4. **ML**:
   - либо переход на чтение из БД (4A) + при необходимости Redis-кэш;
   - либо джоба экспорта в parquet (4B) + оставить текущий ML на parquet.
5. **Топ для регистрации**: бэкенд читает из БД (или из JSON, который джоба пишет из того же снимка) и при старте/по TTL обновляет пул.

Дальше можно добавить: схему счётчиков под твой EDA (список колонок), пример SQL для инкрементального UPDATE и пример кода воркера/API.
