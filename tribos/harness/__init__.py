"""Tribos Agentic Engineering Harness Runtime."""

from typing import TYPE_CHECKING

from ..utils.lazy import lazy_exports

if TYPE_CHECKING:
    from .hitl import ArtifactHITLManager, ArtifactReview
    from .preflight import PreflightError, PreflightGate

__getattr__, __dir__ = lazy_exports(__name__, {
    "hitl": ("ArtifactHITLManager", "ArtifactReview"),
    "preflight": ("PreflightError", "PreflightGate"),
})

__all__ = [
    "ArtifactHITLManager",
    "ArtifactReview",
    "PreflightError",
    "PreflightGate",
]
