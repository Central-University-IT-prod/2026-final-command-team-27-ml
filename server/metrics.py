"""
In-memory metrics for monitoring: request count, fallback count, errors, latency.
Exposed via GET /metrics in Prometheus text format.
"""
from __future__ import annotations

import threading
import time
from typing import List

_lock = threading.Lock()
_requests_total = 0
_fallback_total = 0
_errors_total = 0
_latency_ms_sum: float = 0.0
_latency_ms_count = 0
_latency_ms_samples: List[float] = []  # last 1000 samples for histogram-like view
_MAX_SAMPLES = 1000


def record_request(latency_ms: float, fallback_used: bool, error: bool = False) -> None:
    with _lock:
        global _requests_total, _fallback_total, _errors_total
        global _latency_ms_sum, _latency_ms_count, _latency_ms_samples
        _requests_total += 1
        if fallback_used:
            _fallback_total += 1
        if error:
            _errors_total += 1
        _latency_ms_sum += latency_ms
        _latency_ms_count += 1
        _latency_ms_samples.append(latency_ms)
        if len(_latency_ms_samples) > _MAX_SAMPLES:
            _latency_ms_samples.pop(0)


def get_metrics() -> str:
    """Prometheus text format."""
    with _lock:
        req = _requests_total
        fallback = _fallback_total
        err = _errors_total
        lat_sum = _latency_ms_sum
        lat_count = _latency_ms_count
        samples = list(_latency_ms_samples)

    fallback_rate = fallback / req if req else 0
    error_rate = err / req if req else 0
    avg_latency = lat_sum / lat_count if lat_count else 0

    lines = [
        "# HELP ml_recommendations_requests_total Total recommendation requests.",
        "# TYPE ml_recommendations_requests_total counter",
        f"ml_recommendations_requests_total {req}",
        "# HELP ml_recommendations_fallback_total Requests that returned fallback.",
        "# TYPE ml_recommendations_fallback_total counter",
        f"ml_recommendations_fallback_total {fallback}",
        "# HELP ml_recommendations_fallback_rate Fallback rate (0-1).",
        "# TYPE ml_recommendations_fallback_rate gauge",
        f"ml_recommendations_fallback_rate {fallback_rate}",
        "# HELP ml_recommendations_errors_total Total errors (exception or model not loaded).",
        "# TYPE ml_recommendations_errors_total counter",
        f"ml_recommendations_errors_total {err}",
        "# HELP ml_recommendations_errors_rate Error rate (0-1).",
        "# TYPE ml_recommendations_errors_rate gauge",
        f"ml_recommendations_errors_rate {error_rate}",
        "# HELP ml_recommendations_latency_ms_avg Average latency in milliseconds.",
        "# TYPE ml_recommendations_latency_ms_avg gauge",
        f"ml_recommendations_latency_ms_avg {avg_latency}",
        "# HELP ml_recommendations_latency_ms_sum Sum of latencies (for rate-based avg).",
        "# TYPE ml_recommendations_latency_ms_sum counter",
        f"ml_recommendations_latency_ms_sum {lat_sum}",
        "# HELP ml_recommendations_latency_ms_count Number of latency samples.",
        "# TYPE ml_recommendations_latency_ms_count counter",
        f"ml_recommendations_latency_ms_count {lat_count}",
    ]

    if samples:
        sorted_s = sorted(samples)
        n = len(sorted_s)
        p50 = sorted_s[int(n * 0.5) - 1] if n else 0
        p95 = sorted_s[int(n * 0.95) - 1] if n else 0
        p99 = sorted_s[int(n * 0.99) - 1] if n else 0
        lines.extend([
            "# HELP ml_recommendations_latency_ms_p50 Median latency ms.",
            "# TYPE ml_recommendations_latency_ms_p50 gauge",
            f"ml_recommendations_latency_ms_p50 {p50}",
            "# HELP ml_recommendations_latency_ms_p95 95th percentile latency ms.",
            "# TYPE ml_recommendations_latency_ms_p95 gauge",
            f"ml_recommendations_latency_ms_p95 {p95}",
            "# HELP ml_recommendations_latency_ms_p99 99th percentile latency ms.",
            "# TYPE ml_recommendations_latency_ms_p99 gauge",
            f"ml_recommendations_latency_ms_p99 {p99}",
        ])

    return "\n".join(lines) + "\n"
