"""The base of every tool's input model: an argument the tool does not take is an error, never ignored.

A call with `rtol=1e-12` or `n_points=5000` to a solver that knows neither ran with its defaults and reported success, and the
answer described a run that never took place. A warning beside such a result does not help much: models still use the number
(SilentGuard, arXiv:2611.20595). So the call is refused, and the message names the arguments the tool does take."""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


def unknown_arguments(schema: type[BaseModel] | None, arguments: Iterable[str]) -> str | None:
    """What to tell the caller about arguments the schema does not take, or None when it takes them all."""
    config: Mapping[str, Any] = getattr(schema, "model_config", {}) or {}
    fields = getattr(schema, "model_fields", None)
    if fields is None or config.get("extra") == "allow":
        return None
    names = {*fields, *(str(f.alias) for f in fields.values() if f.alias)}
    unknown = sorted(str(a) for a in arguments if a not in names)
    if not unknown:
        return None
    hints = []
    for name in unknown[:5]:
        close = difflib.get_close_matches(name, sorted(names), n=1, cutoff=0.6)
        hints.append(f"{name} (did you mean {close[0]}?)" if close else name)
    return f"unknown argument(s) {', '.join(hints)}; nothing was run. The tool takes: {', '.join(fields) or 'no arguments'}"


__all__ = ["ToolInput", "unknown_arguments"]
