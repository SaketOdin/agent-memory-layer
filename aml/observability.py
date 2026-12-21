"""Structured logging and Prometheus metrics. Logs carry ids and counts, never memory text."""

from __future__ import annotations

import logging
from typing import Any

import structlog
from prometheus_client import Counter, Histogram

HTTP_REQUESTS = Counter("aml_http_requests_total", "HTTP requests", ["route", "method", "status"])
HTTP_LATENCY = Histogram("aml_http_request_seconds", "HTTP request latency", ["route"])
MEMORY_WRITES = Counter("aml_memory_writes_total", "Write-path outcomes", ["action"])
SEARCHES = Counter("aml_searches_total", "Memory searches", ["found"])
SEARCH_TOKENS = Histogram(
    "aml_search_context_tokens", "Estimated tokens of memory context returned per search",
    buckets=(0, 25, 50, 100, 200, 300, 500, 1000, 2000),
)
EXTRACTIONS = Counter("aml_extractions_total", "Write-path extraction calls", ["provider", "outcome"])
LLM_TOKENS = Counter("aml_llm_tokens_total", "LLM tokens reported by the API", ["phase", "kind"])
TOOL_CALLS = Counter("aml_tool_calls_total", "Memory tool calls", ["tool", "status"])
MAINTENANCE = Counter("aml_maintenance_total", "Maintenance actions", ["action"])


def configure_logging(env: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    renderer: Any = (
        structlog.processors.JSONRenderer() if env == "prod" else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
    )


def quiet_logging() -> None:
    """Only warnings and errors (benchmarks, demos)."""
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
