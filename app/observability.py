"""Per-request tracing with latency, token, and cost attribution.

Deliberately dependency-free: it emits one structured JSON line per request with
a span per pipeline stage. That is enough to answer "where did the 4 seconds
go?" and "what did this answer cost?" without standing up a vendor. The span
model maps onto OpenTelemetry directly if you later export it.
"""

import json
import logging
import os
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional

from app.config import Config

logger = logging.getLogger("rag.trace")

_handler_configured = False


def _configure_handler() -> None:
    global _handler_configured
    if _handler_configured:
        return

    logger.setLevel(logging.INFO)
    logger.propagate = False

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(stream)

    if Config.TRACE_LOG_PATH:
        os.makedirs(os.path.dirname(Config.TRACE_LOG_PATH) or ".", exist_ok=True)
        file_handler = logging.FileHandler(Config.TRACE_LOG_PATH, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(file_handler)

    _handler_configured = True


# USD per 1M tokens, (input, output). Approximate and provider-published; used
# for relative attribution, not billing. Override via PRICING_OVERRIDES env if
# your rates differ.
PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "command-r-plus-08-2024": (2.50, 10.00),
    "command-r-08-2024": (0.15, 0.60),
    "command-a-03-2025": (2.50, 10.00),
    "meta-llama/Llama-3.3-70B-Instruct-Turbo": (0.88, 0.88),
    "embed-english-v3.0": (0.10, 0.0),
    "embed-v4.0": (0.12, 0.0),
    "rerank-v3.5": (2.00, 0.0),  # priced per 1K searches; approximated here
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    rates = PRICING.get(model)
    if not rates:
        return 0.0
    in_rate, out_rate = rates
    return (input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate


@dataclass
class Span:
    name: str
    duration_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class Trace:
    """Collects spans and usage for one logical operation (one question)."""

    operation: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    spans: list[Span] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    _started: float = field(default_factory=time.perf_counter)

    def set(self, **attrs: Any) -> None:
        self.attributes.update(attrs)

    @contextmanager
    def span(self, name: str, **attributes: Any):
        """Time a pipeline stage. Records the span even when the body raises."""
        start = time.perf_counter()
        holder: dict[str, Any] = dict(attributes)
        error = None
        try:
            yield holder
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.spans.append(
                Span(
                    name=name,
                    duration_ms=round((time.perf_counter() - start) * 1000, 2),
                    attributes=holder,
                    error=error,
                )
            )

    def record_usage(
        self, model: str, input_tokens: int, output_tokens: int = 0
    ) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost_usd += estimate_cost_usd(model, input_tokens, output_tokens)

    @property
    def duration_ms(self) -> float:
        return round((time.perf_counter() - self._started) * 1000, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "operation": self.operation,
            "duration_ms": self.duration_ms,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "attributes": self.attributes,
            "spans": [
                {
                    "name": s.name,
                    "duration_ms": s.duration_ms,
                    **({"error": s.error} if s.error else {}),
                    **({"attributes": s.attributes} if s.attributes else {}),
                }
                for s in self.spans
            ],
        }

    def emit(self) -> None:
        if not Config.TRACE_LOG_ENABLED:
            return
        _configure_handler()
        try:
            logger.info(json.dumps(self.to_dict(), default=str))
        except (TypeError, ValueError):
            logger.info(json.dumps({"trace_id": self.trace_id, "operation": self.operation}))

    def timings(self) -> dict[str, float]:
        """Stage -> milliseconds, for returning to the client as diagnostics."""
        out: dict[str, float] = {}
        for span in self.spans:
            out[span.name] = round(out.get(span.name, 0.0) + span.duration_ms, 2)
        return out


@contextmanager
def trace(operation: str, **attributes: Any):
    """Create a trace, guarantee it is emitted, and expose it to the body."""
    t = Trace(operation=operation)
    t.set(**attributes)
    try:
        yield t
    except BaseException as exc:
        t.set(error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        t.emit()
