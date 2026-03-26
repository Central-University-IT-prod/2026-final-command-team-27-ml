"""
Load model artifacts: features, tx_counts, feature_groups.
Expects ARTIFACTS_DIR (default ml/artifacts) to contain:
  - features.parquet   (user_features_full with party_rk)
  - tx_counts.parquet (index=party_rk, column=tx_count)
  - feature_groups.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .model import (
    GroupWeightConfig,
    ReliabilityConfig,
    StateAwareMatcherV1,
)

MODEL_VERSION = "hybrid-ranker-2026-03-16"
FEATURE_VERSION = "behavior-features-v4"


def get_artifacts_dir() -> Path:
    default = Path(__file__).resolve().parent.parent / "artifacts"
    return Path(os.environ.get("ARTIFACTS_DIR", str(default))).resolve()


def load_feature_groups(artifacts_dir: Path) -> Optional[Dict[str, List[str]]]:
    path = artifacts_dir / "feature_groups.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_features(artifacts_dir: Path) -> Optional[pd.DataFrame]:
    path = artifacts_dir / "features.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


def load_tx_counts(artifacts_dir: Path) -> Optional[pd.Series]:
    path = artifacts_dir / "tx_counts.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if "party_rk" in df.columns and "tx_count" in df.columns:
        return df.set_index("party_rk")["tx_count"]
    if "party_rk" in df.columns and len(df.columns) == 2:
        other = [c for c in df.columns if c != "party_rk"][0]
        return df.set_index("party_rk")[other]
    if df.index.name == "party_rk" and len(df.columns) >= 1:
        return df.iloc[:, 0]
    return df.squeeze()


def load_model(
    artifacts_dir: Optional[Path] = None,
) -> Tuple[Optional[StateAwareMatcherV1], Optional[str]]:
    """
    Load StateAwareMatcherV1 from artifacts. Returns (model, error_message).
    If any artifact is missing, returns (None, "reason").
    """
    ad = artifacts_dir or get_artifacts_dir()
    features = load_features(ad)
    tx_counts = load_tx_counts(ad)
    feature_groups = load_feature_groups(ad)

    if features is None:
        return None, f"Missing {ad / 'features.parquet'}"
    if tx_counts is None:
        return None, f"Missing {ad / 'tx_counts.parquet'}"
    if feature_groups is None:
        return None, f"Missing {ad / 'feature_groups.json'}"

    if "party_rk" not in features.columns and features.index.name != "party_rk":
        return None, "features must have party_rk column or index"

    reliability_cfg = ReliabilityConfig()
    weight_cfg = GroupWeightConfig()

    model = StateAwareMatcherV1(
        features=features,
        tx_count_by_user=tx_counts,
        feature_groups=feature_groups,
        reliability_cfg=reliability_cfg,
        weight_cfg=weight_cfg,
        min_tx_fallback=3,
        confidence_threshold=0.18,
    )
    return model, ""
