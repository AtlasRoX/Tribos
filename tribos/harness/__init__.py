"""Tribos Agentic Engineering Harness Runtime."""

from typing import TYPE_CHECKING

from ..utils.lazy import lazy_exports

if TYPE_CHECKING:
    from .cost_ledger import CostLedger, CostRecord
    from .durable import DurableExecutionHarness, RunCheckpoint
    from .hitl import ArtifactHITLManager, ArtifactReview
    from .preflight import PreflightError, PreflightGate
    from .tracing import GenAISpan, GenAITracer

__getattr__, __dir__ = lazy_exports(__name__, {
    "cost_ledger": ("CostLedger", "CostRecord"),
    "durable": ("DurableExecutionHarness", "RunCheckpoint"),
    "hitl": ("ArtifactHITLManager", "ArtifactReview"),
    "preflight": ("PreflightError", "PreflightGate"),
    "tracing": ("GenAISpan", "GenAITracer"),
})

__all__ = [
    "ArtifactHITLManager",
    "ArtifactReview",
    "CostLedger",
    "CostRecord",
    "DurableExecutionHarness",
    "GenAISpan",
    "GenAITracer",
    "PreflightError",
    "PreflightGate",
    "RunCheckpoint",
]
