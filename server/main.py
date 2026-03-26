"""
Internal ML inference server.
POST /internal/ml/recommendations — rank eligible pool, return score + safe explanations.
POST /internal/ml/feedback — accept feedback events (stub for future learning).
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI

from .artifacts import (
    FEATURE_VERSION,
    MODEL_VERSION,
    get_artifacts_dir,
    load_model,
)
from .metrics import get_metrics as metrics_get_metrics, record_request as metrics_record_request
from .schemas import (
    CONTRACT_VERSION,
    CompatibilityDto,
    CommonTagItem,
    ParallelItem,
    RankedItem,
    RecommendationsRequest,
    RecommendationsResponse,
    DiagnosticsDto,
    FeedbackRequest,
    FeedbackResponse,
    tag_to_common_tag,
    parallel_text_to_parallel_item,
)


# Global model; set at startup
_matcher: Optional[object] = None
_load_error: Optional[str] = None
_logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _matcher, _load_error
    artifacts_dir = get_artifacts_dir()
    try:
        _matcher, _load_error = load_model(artifacts_dir)
    except Exception as error:
        _matcher = None
        _load_error = f"{type(error).__name__}: {error}"
        _logger.exception("Failed to load ML model from %s", artifacts_dir)
    if _load_error:
        app.state.ml_ready = False
    else:
        app.state.ml_ready = True
    yield
    _matcher = None
    _load_error = None


app = FastAPI(
    title="ML Inference API",
    description="Internal ML: rank eligible candidates, return score + safe explanations",
    version="1.0.0",
    lifespan=lifespan,
)


@app.post(
    "/internal/ml/recommendations",
    response_model=RecommendationsResponse,
    summary="Rank eligible candidates",
)
def post_recommendations(body: RecommendationsRequest):
    """
    Backend sends viewerUserId + eligible candidateUserIds. ML returns ranked list
    with score, confidence, compatibility (safe tags + parallels), reasonCodes.
    """
    start = time.perf_counter()
    fallback_used = False

    if _matcher is None:
        fallback_used = True
        latency_ms = int((time.perf_counter() - start) * 1000)
        metrics_record_request(latency_ms, fallback_used=True, error=True)
        return RecommendationsResponse(
            requestId=body.requestId,
            contractVersion=CONTRACT_VERSION,
            modelVersion=MODEL_VERSION,
            featureVersion=FEATURE_VERSION,
            fallbackUsed=True,
            ranked=[],
            diagnostics=DiagnosticsDto(
                poolSize=len(body.candidateUserIds),
                rankedSize=0,
                latencyMs=latency_ms,
            ),
        )

    try:
        recs = _matcher.top_k_similar(
            viewer_id=body.viewerUserId,
            candidate_ids=body.candidateUserIds,
            top_k=body.limit,
        )
    except Exception:
        fallback_used = True
        latency_ms = int((time.perf_counter() - start) * 1000)
        metrics_record_request(latency_ms, fallback_used=True, error=True)
        return RecommendationsResponse(
            requestId=body.requestId,
            contractVersion=CONTRACT_VERSION,
            modelVersion=MODEL_VERSION,
            featureVersion=FEATURE_VERSION,
            fallbackUsed=True,
            ranked=[],
            diagnostics=DiagnosticsDto(
                poolSize=len(body.candidateUserIds),
                rankedSize=0,
                latencyMs=latency_ms,
            ),
        )

    ranked: list[RankedItem] = []
    for _, row in recs.iterrows():
        payload = row.get("payload") if hasattr(row, "get") else row["payload"]
        comp = payload.get("compatibility") or {}
        common_tags = [CommonTagItem(**tag_to_common_tag(t)) for t in comp.get("commonTags", [])]
        user_unique = [CommonTagItem(**tag_to_common_tag(t)) for t in comp.get("userUniqueTags", [])]
        candidate_unique = [CommonTagItem(**tag_to_common_tag(t)) for t in comp.get("candidateUniqueTags", [])]
        parallels_raw = comp.get("parallels", [])
        parallel_items = [
            ParallelItem(**(parallel_text_to_parallel_item(p) if isinstance(p, str) else p))
            for p in parallels_raw
        ]
        compatibility = CompatibilityDto(
            score=payload.get("score"),
            commonTags=common_tags,
            userUniqueTags=user_unique,
            candidateUniqueTags=candidate_unique,
            parallels=parallel_items,
        )
        ranked.append(
            RankedItem(
                candidateUserId=payload["candidateUserId"],
                score=payload.get("score"),
                confidence=float(payload.get("confidence", 0.0)),
                compatibility=compatibility,
                reasonCodes=payload.get("reasonCodes", []),
                safeToExplain=not payload.get("fallback", True),
            )
        )

    latency_ms = int((time.perf_counter() - start) * 1000)
    metrics_record_request(latency_ms, fallback_used=fallback_used, error=False)
    return RecommendationsResponse(
        requestId=body.requestId,
        contractVersion=CONTRACT_VERSION,
        modelVersion=MODEL_VERSION,
        featureVersion=FEATURE_VERSION,
        fallbackUsed=fallback_used,
        ranked=ranked,
        diagnostics=DiagnosticsDto(
            poolSize=len(body.candidateUserIds),
            rankedSize=len(ranked),
            latencyMs=latency_ms,
        ),
    )


@app.post(
    "/internal/ml/feedback",
    response_model=FeedbackResponse,
    summary="Accept feedback event (for future learning)",
)
def post_feedback(body: FeedbackRequest):
    """Stub: accept LIKE, SKIP, MATCH_CREATED, BLOCK, REPORT, etc. For now only acknowledged."""
    return FeedbackResponse(eventId=body.eventId, accepted=True)


@app.get("/health")
def health():
    return {"status": "ok", "ml_loaded": _matcher is not None}


@app.get("/internal/ml/version")
def ml_version():
    return {
        "contractVersion": CONTRACT_VERSION,
        "modelVersion": MODEL_VERSION,
        "featureVersion": FEATURE_VERSION,
        "loaded": _matcher is not None,
        "loadError": _load_error,
    }


from fastapi.responses import PlainTextResponse, JSONResponse


_top_party_rk: list[str] | None = None


@app.get("/internal/ml/top-party-rk", summary="Top party_rk pool for registration")
def top_party_rk():
    """Backend calls this on startup to load the party_rk pool for new user registration."""
    global _top_party_rk
    if _top_party_rk is None:
        path = get_artifacts_dir() / "top_party_rk_for_registration.json"
        if not path.exists():
            return JSONResponse({"error": f"not found: {path}"}, status_code=404)
        import json as _json
        with open(path, "r", encoding="utf-8") as f:
            _top_party_rk = _json.load(f)
    return JSONResponse({"count": len(_top_party_rk), "partyRks": _top_party_rk})


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    """Prometheus-format metrics: requests, fallback rate, errors, latency (avg, p50, p95, p99)."""
    return PlainTextResponse(metrics_get_metrics(), media_type="text/plain; charset=utf-8")
