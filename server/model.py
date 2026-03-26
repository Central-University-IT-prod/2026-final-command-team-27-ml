"""
State-aware matcher v1: hierarchical scorer for user compatibility.
No user-id embeddings; encodes users from fixed feature groups; fallback-safe.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ID_COL = "party_rk"


@dataclass
class ReliabilityConfig:
    min_tx_for_full: int = 30
    type_scale: float = 10.0
    category_scale: float = 20.0
    type_time_scale: float = 35.0
    category_time_scale: float = 45.0


def reliability_by_group(tx_count: float, cfg: ReliabilityConfig) -> Dict[str, float]:
    tx = float(max(tx_count, 0.0))
    return {
        "time": tx / (tx + 6.0),
        "type": tx / (tx + cfg.type_scale),
        "category": tx / (tx + cfg.category_scale),
        "type_time": tx / (tx + cfg.type_time_scale),
        "category_time": tx / (tx + cfg.category_time_scale),
    }


@dataclass
class GroupWeightConfig:
    version: str = "v1.0-state-aware"
    weights: Optional[Dict[str, float]] = None

    def __post_init__(self) -> None:
        if self.weights is None:
            self.weights = {
                "time": 0.10,
                "type": 0.20,
                "category": 0.25,
                "type_time": 0.20,
                "category_time": 0.25,
            }


class StateAwareMatcherV1:
    def __init__(
        self,
        features: pd.DataFrame,
        tx_count_by_user: pd.Series,
        feature_groups: Dict[str, List[str]],
        reliability_cfg: ReliabilityConfig,
        weight_cfg: GroupWeightConfig,
        min_tx_fallback: int = 3,
        confidence_threshold: float = 0.18,
    ):
        self.id_col = ID_COL
        self.features = features.copy()
        self.features = self.features.drop_duplicates(subset=[self.id_col]).set_index(self.id_col)
        self.features = self.features.fillna(0.0)

        self.tx_count = tx_count_by_user.copy()
        self.feature_groups = feature_groups
        self.reliability_cfg = reliability_cfg
        self.weight_cfg = weight_cfg
        self.min_tx_fallback = min_tx_fallback
        self.confidence_threshold = confidence_threshold

        self.supported_tag_rules = {
            "morning_coffee": ["share_morning", "share_cat_supermarkets", "share_cat_fastfood"],
            "home_cooking": ["share_cat_supermarkets", "share_type_home"],
            "gastronomy": ["share_cat_restaurants", "share_cat_fastfood", "share_type_food"],
            "night_owl": ["share_night", "share_evening"],
            "entertainment": [
                "share_type_leisure",
                "share_cat_entertainment",
                "share_cat_cinema",
                "share_cat_music",
            ],
        }

    @staticmethod
    def _safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def _get_tx(self, user_id: str) -> float:
        if user_id in self.tx_count.index:
            return float(self.tx_count.loc[user_id])
        return 0.0

    def _group_reliability(self, user_id: str) -> Dict[str, float]:
        return reliability_by_group(self._get_tx(user_id), self.reliability_cfg)

    def _get_row(self, user_id: str) -> Optional[pd.Series]:
        if user_id not in self.features.index:
            return None
        return self.features.loc[user_id]

    def encode_user_features(self, user_id: str) -> Dict[str, np.ndarray]:
        row = self._get_row(user_id)
        if row is None:
            return {}
        rel = self._group_reliability(user_id)
        encoded = {}
        for g, cols in self.feature_groups.items():
            if len(cols) == 0:
                encoded[g] = np.array([], dtype=float)
                continue
            vec = row.reindex(cols).fillna(0.0).astype(float).values
            encoded[g] = vec * rel.get(g, 0.0)
        return encoded

    def _tag_scores(self, user_id: str) -> Dict[str, float]:
        row = self._get_row(user_id)
        if row is None:
            return {k: 0.0 for k in self.supported_tag_rules}
        out = {}
        for tag, cols in self.supported_tag_rules.items():
            vals = [float(row.get(c, 0.0)) for c in cols]
            out[tag] = float(np.mean(vals)) if vals else 0.0
        return out

    def _extract_tags(self, user_id: str, threshold: float = 0.12, top_n: int = 4) -> List[str]:
        scores = self._tag_scores(user_id)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [t for t, s in ranked if s >= threshold][:top_n]

    def _coarse_score(self, user_a: str, user_b: str) -> Dict[str, float]:
        a = self._get_row(user_a)
        b = self._get_row(user_b)
        if a is None or b is None:
            return {"score": np.nan, "time": 0.0, "type": 0.0}
        time_cols = self.feature_groups.get("time", [])
        type_cols = self.feature_groups.get("type", [])
        time_sim = (
            self._safe_cosine(
                a.reindex(time_cols).fillna(0.0).values,
                b.reindex(time_cols).fillna(0.0).values,
            )
            if time_cols
            else 0.0
        )
        type_sim = (
            self._safe_cosine(
                a.reindex(type_cols).fillna(0.0).values,
                b.reindex(type_cols).fillna(0.0).values,
            )
            if type_cols
            else 0.0
        )
        score = 0.4 * time_sim + 0.6 * type_sim
        return {"score": float(score), "time": float(time_sim), "type": float(type_sim)}

    def _build_parallels(self, component_scores: Dict[str, float]) -> List[str]:
        parallels = []
        if component_scores.get("time", 0.0) > 0.55:
            parallels.append("похожий ритм активности в течение дня")
        if component_scores.get("type", 0.0) > 0.50:
            parallels.append("схожий баланс повседневных сценариев")
        if component_scores.get("category", 0.0) > 0.45:
            parallels.append("близкие потребительские привычки по категориям")
        if component_scores.get("category_time", 0.0) > 0.35:
            parallels.append("похожие lifestyle-паттерны по категориям и времени")
        return parallels[:3]

    def _confidence(self, user_a: str, user_b: str, component_scores: Dict[str, float]) -> float:
        ra = self._group_reliability(user_a)
        rb = self._group_reliability(user_b)
        rel_mean = np.mean(
            [(ra.get(g, 0.0) + rb.get(g, 0.0)) / 2.0 for g in self.weight_cfg.weights]
        )
        comp_mean = (
            np.mean([max(v, 0.0) for v in component_scores.values()]) if component_scores else 0.0
        )
        return float(np.clip(0.65 * rel_mean + 0.35 * comp_mean, 0.0, 1.0))

    def compare(
        self, user_a: str, user_b: str, state_meta: Optional[dict] = None, **kwargs: object
    ) -> Dict[str, object]:
        enc_a = self.encode_user_features(user_a)
        enc_b = self.encode_user_features(user_b)

        if len(enc_a) == 0 or len(enc_b) == 0:
            common = list(set(self._extract_tags(user_a)) & set(self._extract_tags(user_b)))
            return {
                "candidateUserId": user_b,
                "score": None,
                "confidence": 0.0,
                "component_scores": {},
                "reliability": {
                    "user": reliability_by_group(0.0, self.reliability_cfg),
                    "candidate": reliability_by_group(0.0, self.reliability_cfg),
                },
                "compatibility": {
                    "score": None,
                    "commonTags": common,
                    "userUniqueTags": [],
                    "candidateUniqueTags": [],
                    "parallels": ["недостаточно данных для персонального сравнения"],
                },
                "reasonCodes": ["fallback_missing_profile"],
                "fallback": True,
            }

        tx_a = self._get_tx(user_a)
        tx_b = self._get_tx(user_b)
        use_fallback = (tx_a < self.min_tx_fallback) or (tx_b < self.min_tx_fallback)

        component_scores: Dict[str, float] = {}
        if use_fallback:
            coarse = self._coarse_score(user_a, user_b)
            component_scores = {"time": coarse["time"], "type": coarse["type"]}
            total_score = coarse["score"]
            reason_fallback = "fallback_sparse_profile"
        else:
            weighted_sum = 0.0
            weight_sum = 0.0
            for g, w in self.weight_cfg.weights.items():
                sim = self._safe_cosine(enc_a.get(g, np.array([])), enc_b.get(g, np.array([])))
                component_scores[g] = float(sim)
                weighted_sum += w * sim
                weight_sum += w
            total_score = float(weighted_sum / weight_sum) if weight_sum > 0 else np.nan
            reason_fallback = None

        confidence = self._confidence(user_a, user_b, component_scores)

        tags_a = self._extract_tags(user_a)
        tags_b = self._extract_tags(user_b)
        common = sorted(list(set(tags_a) & set(tags_b)))
        a_unique = sorted(list(set(tags_a) - set(tags_b)))
        b_unique = sorted(list(set(tags_b) - set(tags_a)))

        parallels = self._build_parallels(component_scores)
        if len(parallels) == 0:
            parallels = ["умеренно близкий поведенческий профиль"]

        score_for_api = (
            None
            if (np.isnan(total_score) or confidence < self.confidence_threshold)
            else float(total_score)
        )

        reason_codes = []
        if reason_fallback is not None:
            reason_codes.append(reason_fallback)
        else:
            reason_codes.append("state_aware_rank_v1")
        if score_for_api is None:
            reason_codes.append("low_confidence")
        if len(common) > 0:
            reason_codes.append("shared_lifestyle_tags")

        if isinstance(state_meta, dict) and state_meta.get("isInterestedInYou") is True:
            reason_codes.append("state_signal_interested")

        return {
            "candidateUserId": user_b,
            "score": score_for_api,
            "confidence": float(confidence),
            "component_scores": component_scores,
            "reliability": {
                "user": self._group_reliability(user_a),
                "candidate": self._group_reliability(user_b),
            },
            "compatibility": {
                "score": score_for_api,
                "commonTags": common,
                "userUniqueTags": a_unique,
                "candidateUniqueTags": b_unique,
                "parallels": parallels,
            },
            "reasonCodes": reason_codes,
            "fallback": bool(use_fallback or score_for_api is None),
        }

    def top_k_similar(
        self,
        viewer_id: str,
        candidate_ids: Optional[List[str]] = None,
        top_k: int = 20,
        state_meta_by_candidate: Optional[Dict[str, dict]] = None,
    ) -> pd.DataFrame:
        if candidate_ids is None:
            candidate_ids = [uid for uid in self.features.index.tolist() if uid != viewer_id]
        else:
            candidate_ids = [uid for uid in candidate_ids if uid != viewer_id]

        rows = []
        for cid in candidate_ids:
            meta = state_meta_by_candidate.get(cid) if isinstance(state_meta_by_candidate, dict) else None
            r = self.compare(viewer_id, cid, state_meta=meta)
            rows.append({
                "candidateUserId": r["candidateUserId"],
                "score": -1.0 if r["score"] is None else float(r["score"]),
                "score_or_null": r["score"],
                "confidence": r["confidence"],
                "fallback": r["fallback"],
                "commonTags": ", ".join(r["compatibility"]["commonTags"]),
                "parallels": " | ".join(r["compatibility"]["parallels"]),
                "reasonCodes": ", ".join(r["reasonCodes"]),
                "payload": r,
            })

        recs = pd.DataFrame(rows)
        if recs.empty:
            return recs
        recs = recs.sort_values(["score", "confidence"], ascending=[False, False]).head(top_k).reset_index(drop=True)
        return recs
