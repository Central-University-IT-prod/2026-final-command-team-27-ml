"""
Request/response schemas for internal ML API.
Matches backend–ML contract: backend sends eligible pool, ML returns rank + safe explanations.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ─── Tag label/emoji mapping (safe, whitelist-only) ───
TAG_LABELS: Dict[str, Dict[str, str]] = {
    "morning_coffee": {"label": "Утренний кофе и завтраки", "emoji": "☕"},
    "home_cooking": {"label": "Домашняя кухня и продукты", "emoji": "🏠"},
    "gastronomy": {"label": "Рестораны и кафе", "emoji": "🍽"},
    "night_owl": {"label": "Вечерний ритм", "emoji": "🌙"},
    "entertainment": {"label": "Кино, досуг, развлечения", "emoji": "🎬"},
}


def tag_to_common_tag(tag: str) -> Dict[str, str]:
    info = TAG_LABELS.get(tag, {"label": tag.replace("_", " ").title(), "emoji": "✨"})
    return {"tag": tag, "label": info["label"], "emoji": info["emoji"]}


def parallel_text_to_parallel_item(text: str) -> Dict[str, Any]:
    """Map Russian parallel phrase to structured object for API."""
    return {
        "period": "general",
        "periodLabel": "Общее",
        "userActivity": text,
        "candidateActivity": text,
        "match": True,
    }


# ─── Request ───


class RecommendationsRequest(BaseModel):
    requestId: str = Field(..., description="Idempotency / correlation id")
    viewerUserId: str = Field(..., description="User who sees recommendations")
    candidateUserIds: List[str] = Field(..., description="Eligible pool (already filtered by backend)")
    limit: int = Field(20, ge=1, le=100, description="Max number of ranked candidates to return")
    surface: Optional[str] = Field("feed", description="e.g. feed, search")
    includeExplanations: bool = Field(True, description="Include compatibility and parallels")
    includeDebug: bool = Field(False, description="Include component_scores, reliability in response")


# ─── Response (safe compatibility) ───


class CommonTagItem(BaseModel):
    tag: str
    label: str
    emoji: str


class ParallelItem(BaseModel):
    period: str
    periodLabel: str
    userActivity: str
    candidateActivity: str
    match: bool


class CompatibilityDto(BaseModel):
    score: Optional[float] = None
    commonTags: List[CommonTagItem] = Field(default_factory=list)
    userUniqueTags: List[CommonTagItem] = Field(default_factory=list)
    candidateUniqueTags: List[CommonTagItem] = Field(default_factory=list)
    parallels: List[ParallelItem] = Field(default_factory=list)


class RankedItem(BaseModel):
    candidateUserId: str
    score: Optional[float] = None
    confidence: float
    compatibility: Optional[CompatibilityDto] = None
    reasonCodes: List[str] = Field(default_factory=list)
    safeToExplain: bool = True


class DiagnosticsDto(BaseModel):
    poolSize: int
    rankedSize: int
    latencyMs: int


CONTRACT_VERSION = "v1"


class RecommendationsResponse(BaseModel):
    requestId: str
    contractVersion: str = Field(default=CONTRACT_VERSION, description="API contract version for backend compatibility")
    modelVersion: str
    featureVersion: str
    fallbackUsed: bool = False
    ranked: List[RankedItem]
    diagnostics: DiagnosticsDto


# ─── Feedback (for future learning) ───


class FeedbackRequest(BaseModel):
    eventId: str
    eventType: str = Field(..., description="LIKE, SKIP, MATCH_CREATED, BLOCK, REPORT, MESSAGE_SENT, CONVERSATION_STARTED")
    viewerUserId: str
    candidateUserId: str
    recommendationRequestId: Optional[str] = None
    rank: Optional[int] = None
    servedAt: Optional[str] = None
    actedAt: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class FeedbackResponse(BaseModel):
    eventId: str
    accepted: bool = True
