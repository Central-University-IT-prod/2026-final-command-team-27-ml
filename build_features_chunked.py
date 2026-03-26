#!/usr/bin/env python3
"""
Сборка user-level фичей из транзакций по чанкам — без загрузки всех 50 ГБ в память.

Оптимизации v3 (memory-safe):
  - numpy float32 аккумулятор вместо pandas DataFrame (фиксированная память)
  - np.add.at для scatter-add (zero-copy, no DataFrame.add)
  - usecols — из CSV читаются только 3 нужные колонки
  - pd.crosstab для per-chunk агрегации (bounded memory)
  - ~4-5 GB RAM для 5M пользователей (vs 85 GB раньше)

Использование:
  python -m ml.build_features_chunked --input data/ --chunksize 500000 --out artifacts
  python -m ml.build_features_chunked --input data/transaction_1_new.csv --out artifacts --max-chunks 5
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time as _time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

REQUIRED_COLUMNS = ["party_rk", "real_transaction_dttm", "category_nm"]


def _ensure_ml_path():
    root = Path(__file__).resolve().parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root.parent))


_ensure_ml_path()
from ml.feature_config import (
    CATEGORY_TO_TYPE,
    HOUR_BINS,
    RAW_CATEGORY_FEATURE_NAMES,
    TIME_PARTS,
)

_HOUR_BINS_LIST = [(lo, hi, name) for name, (lo, hi) in HOUR_BINS.items()]


def _all_feature_columns() -> list[str]:
    time_cols = [f"is_{t}" for t in TIME_PARTS]
    cat_shorts = sorted(set(RAW_CATEGORY_FEATURE_NAMES.values()))
    type_names = sorted(set(CATEGORY_TO_TYPE.values()))
    cat_cols = [f"is_cat_{c}" for c in cat_shorts]
    type_cols = [f"is_type_{t}" for t in type_names]
    cat_time_cols = [f"is_cat_{c}_{tp}" for c in cat_shorts for tp in TIME_PARTS]
    type_time_cols = [f"is_type_{t}_{tp}" for t in type_names for tp in TIME_PARTS]
    return time_cols + cat_cols + type_cols + cat_time_cols + type_time_cols


class NumpyAccumulator:
    """Fixed-memory accumulator: numpy float32 array + dict index. No DataFrame copies."""

    def __init__(self, n_features: int, initial_capacity: int = 500_000):
        self._n_feat = n_features
        self._cap = initial_capacity
        self._data = np.zeros((initial_capacity, n_features), dtype=np.float32)
        self._tx = np.zeros(initial_capacity, dtype=np.int64)
        self._idx_map: dict[int, int] = {}
        self.n_users = 0

    def _grow(self, needed: int) -> None:
        new_cap = max(self._cap * 2, needed + 100_000)
        new_data = np.zeros((new_cap, self._n_feat), dtype=np.float32)
        new_data[: self._cap] = self._data
        self._data = new_data
        new_tx = np.zeros(new_cap, dtype=np.int64)
        new_tx[: self._cap] = self._tx
        self._tx = new_tx
        self._cap = new_cap

    def add_chunk(self, agg_df: pd.DataFrame, tx_series: pd.Series) -> None:
        parties = agg_df.index.values
        new_needed = 0
        for pk in parties:
            if pk not in self._idx_map:
                new_needed += 1

        if self.n_users + new_needed > self._cap:
            self._grow(self.n_users + new_needed)

        idxs = np.empty(len(parties), dtype=np.int64)
        for i, pk in enumerate(parties):
            if pk not in self._idx_map:
                self._idx_map[pk] = self.n_users
                self.n_users += 1
            idxs[i] = self._idx_map[pk]

        np.add.at(self._data, idxs, agg_df.values.astype(np.float32))

        tx_parties = tx_series.index.values
        tx_idxs = np.empty(len(tx_parties), dtype=np.int64)
        for i, pk in enumerate(tx_parties):
            tx_idxs[i] = self._idx_map[pk]
        np.add.at(self._tx, tx_idxs, tx_series.values.astype(np.int64))

    def to_dataframes(self, all_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        data = self._data[: self.n_users]
        tx = self._tx[: self.n_users]

        inv_map = {v: k for k, v in self._idx_map.items()}
        party_rks = [inv_map[i] for i in range(self.n_users)]

        tx_safe = np.where(tx == 0, 1, tx).astype(np.float32)
        shares = data / tx_safe[:, np.newaxis]

        share_cols = ["share_" + c[3:] if c.startswith("is_") else c for c in all_cols]
        features = pd.DataFrame(shares, columns=share_cols)
        features.insert(0, "party_rk", party_rks)

        tx_counts = pd.DataFrame({"party_rk": party_rks, "tx_count": tx.astype(int)})
        return features, tx_counts


def aggregate_chunk_fast(df: pd.DataFrame, all_cols: list[str]) -> pd.DataFrame:
    """Crosstab-based aggregation: features + groupby in one pass per dimension."""
    dt = pd.to_datetime(df["real_transaction_dttm"], errors="coerce")
    hour = dt.dt.hour.fillna(12).astype(int)

    tp_arr = np.select(
        [(hour >= lo) & (hour < hi) for lo, hi, _ in _HOUR_BINS_LIST],
        [name for _, _, name in _HOUR_BINS_LIST],
        default="evening",
    )
    tp_series = pd.Series(tp_arr, index=df.index)

    cat_short = df["category_nm"].map(RAW_CATEGORY_FEATURE_NAMES)
    cat_type = df["category_nm"].map(CATEGORY_TO_TYPE)
    party = df["party_rk"]

    frames: list[pd.DataFrame] = []

    time_ct = pd.crosstab(party, tp_series)
    time_ct.columns = [f"is_{c}" for c in time_ct.columns]
    frames.append(time_ct)

    cat_valid = cat_short.notna()
    if cat_valid.any():
        cat_ct = pd.crosstab(party[cat_valid], cat_short[cat_valid])
        cat_ct.columns = [f"is_cat_{c}" for c in cat_ct.columns]
        frames.append(cat_ct)

        cat_time_key = cat_short[cat_valid].astype(str) + "_" + tp_series[cat_valid].astype(str)
        ct_cross = pd.crosstab(party[cat_valid], cat_time_key)
        ct_cross.columns = [f"is_cat_{c}" for c in ct_cross.columns]
        frames.append(ct_cross)

    type_valid = cat_type.notna()
    if type_valid.any():
        type_ct = pd.crosstab(party[type_valid], cat_type[type_valid])
        type_ct.columns = [f"is_type_{c}" for c in type_ct.columns]
        frames.append(type_ct)

        type_time_key = cat_type[type_valid].astype(str) + "_" + tp_series[type_valid].astype(str)
        tt_cross = pd.crosstab(party[type_valid], type_time_key)
        tt_cross.columns = [f"is_type_{c}" for c in tt_cross.columns]
        frames.append(tt_cross)

    if not frames:
        return pd.DataFrame(columns=all_cols, dtype="float64")

    result = pd.concat(frames, axis=1).reindex(columns=all_cols, fill_value=0).fillna(0)
    return result


def _iter_csv(path: Path, chunksize: int, encoding: str):
    """Yield chunks reading only the 3 required columns."""
    try:
        for chunk in pd.read_csv(
            path,
            chunksize=chunksize,
            encoding=encoding,
            usecols=lambda c: c in REQUIRED_COLUMNS,
        ):
            yield chunk
    except Exception as e:
        print(f"  error reading {path.name}: {e}", file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunked build of user features from transaction CSV(s)")
    parser.add_argument("--input", required=True, help="CSV file or directory with CSV files")
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--chunksize", type=int, default=500_000)
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--encoding", default="utf-8")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)

    all_cols = _all_feature_columns()
    acc = NumpyAccumulator(len(all_cols))
    chunk_count = 0
    total_rows = 0
    t0 = _time.time()

    def flush_chunk(chunk_df: pd.DataFrame) -> None:
        nonlocal chunk_count, total_rows
        agg = aggregate_chunk_fast(chunk_df, all_cols)
        tx = chunk_df.groupby("party_rk").size()
        acc.add_chunk(agg, tx)
        chunk_count += 1
        total_rows += len(chunk_df)
        if chunk_count % 10 == 0:
            elapsed = _time.time() - t0
            rps = total_rows / elapsed if elapsed > 0 else 0
            mem_mb = (acc._data.nbytes + acc._tx.nbytes) / 1024 / 1024
            print(
                f"  chunks: {chunk_count}, rows: {total_rows:,}, "
                f"users: {acc.n_users:,}, {elapsed:.0f}s ({rps:,.0f} rows/s) "
                f"[mem: {mem_mb:.0f} MB]",
                flush=True,
            )
            gc.collect()

    if input_path.is_file():
        if input_path.suffix.lower() != ".csv":
            print("--input must be .csv file or directory", file=sys.stderr)
            sys.exit(1)
        print(f"Reading {input_path.name}...", flush=True)
        for chunk in _iter_csv(input_path, args.chunksize, args.encoding):
            if args.max_chunks is not None and chunk_count >= args.max_chunks:
                break
            if all(c in chunk.columns for c in REQUIRED_COLUMNS):
                flush_chunk(chunk)
    else:
        csv_files = sorted(input_path.glob("*.csv"))
        if not csv_files:
            print(f"No .csv in {input_path}", file=sys.stderr)
            sys.exit(1)
        print(f"Found {len(csv_files)} CSV files in {input_path}", flush=True)
        for fi, f in enumerate(csv_files):
            if args.max_chunks is not None and chunk_count >= args.max_chunks:
                break
            print(f"  [{fi+1}/{len(csv_files)}] {f.name}", flush=True)
            for chunk in _iter_csv(f, args.chunksize, args.encoding):
                if args.max_chunks is not None and chunk_count >= args.max_chunks:
                    break
                if all(c in chunk.columns for c in REQUIRED_COLUMNS):
                    flush_chunk(chunk)
                else:
                    missing = [c for c in REQUIRED_COLUMNS if c not in chunk.columns]
                    print(f"    skip (missing: {missing})", file=sys.stderr, flush=True)
                    break

    if acc.n_users == 0:
        print("No data to aggregate", file=sys.stderr)
        sys.exit(1)

    print(f"  Building output ({acc.n_users:,} users)...", flush=True)
    features, tx_counts = acc.to_dataframes(all_cols)

    features.to_parquet(out_path / "features.parquet", index=False)
    tx_counts.to_parquet(out_path / "tx_counts.parquet", index=False)

    top_n = 50_000
    top_party_rk = (
        tx_counts.sort_values("tx_count", ascending=False)
        .head(top_n)["party_rk"]
        .tolist()
    )
    with open(out_path / "top_party_rk_for_registration.json", "w", encoding="utf-8") as f:
        json.dump(top_party_rk, f, ensure_ascii=False)
    print(f"  top_party_rk_for_registration.json: {len(top_party_rk)} ids")

    time_cols = [c for c in features.columns if c in ("share_night", "share_morning", "share_day", "share_evening")]
    type_cols = [c for c in features.columns if c.startswith("share_type_") and not any(c.endswith(f"_{t}") for t in TIME_PARTS)]
    cat_cols = [c for c in features.columns if c.startswith("share_cat_") and not any(c.endswith(f"_{t}") for t in TIME_PARTS)]
    type_time_cols = [c for c in features.columns if c.startswith("share_type_") and any(c.endswith(f"_{t}") for t in TIME_PARTS)]
    cat_time_cols = [c for c in features.columns if c.startswith("share_cat_") and any(c.endswith(f"_{t}") for t in TIME_PARTS)]

    feature_groups = {
        "time": sorted(time_cols),
        "type": sorted(type_cols),
        "category": sorted(cat_cols),
        "type_time": sorted(type_time_cols),
        "category_time": sorted(cat_time_cols),
    }
    with open(out_path / "feature_groups.json", "w", encoding="utf-8") as f:
        json.dump(feature_groups, f, ensure_ascii=False)

    elapsed = _time.time() - t0
    print(f"Done. Users: {len(features):,}, features: {len(features.columns)-1}, time: {elapsed:.0f}s, out: {out_path}")


if __name__ == "__main__":
    main()
