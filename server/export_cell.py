"""
Run this in a Jupyter cell *after* the EDA notebook has built:
  user_features_full, tx_counts, feature_groups
Saves artifacts to ml/artifacts/ for the inference server.

In the notebook:
  1. Run all cells up to and including the StateAwareMatcherV1 definition and feature_groups.
  2. Then run the code below (or %run ml/server/export_cell.py from the notebook).
"""
from pathlib import Path

# Uncomment and run inside the notebook (so that user_features_full, tx_counts, feature_groups exist):
#
# import json
# import pandas as pd
#
# ARTIFACTS_DIR = Path("artifacts")  # or Path("ml/artifacts") if you run from repo root
# ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
#
# user_features_full.to_parquet(ARTIFACTS_DIR / "features.parquet", index=False)
# tx_counts.rename("tx_count").to_frame().assign(party_rk=tx_counts.index).to_parquet(
#     ARTIFACTS_DIR / "tx_counts.parquet", index=False
# )
# with open(ARTIFACTS_DIR / "feature_groups.json", "w", encoding="utf-8") as f:
#     json.dump(feature_groups, f, ensure_ascii=False)
#
# print("Exported:", list(ARTIFACTS_DIR.iterdir()))
