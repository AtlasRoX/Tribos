"""
Optional procedural hints, one short Markdown file per stage, that the outer loop may tune (tribos/evolve, "hints" surface).

These are suggestions about procedure ("make the equation dimensionless first"). The grounding, citation and
verification rules live in tribos/agents/prompts.py and in the stages' own system prompts, are not tunable, and take
precedence: a hint is appended after them and introduced as subordinate. An empty file (the default) leaves a prompt
exactly as it is without hints. tribos/evolve/firewall.py limits what a hint may say.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

STAGES = ("planner", "lean")
MAX_HINT_CHARS = 800


@functools.lru_cache(maxsize=len(STAGES))
def _hint(stage: str) -> str:
    if stage not in STAGES:
        raise ValueError(f"unknown stage: {stage!r}")
    try:
        text = Path(__file__).with_name(f"{stage}.md").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("No hint for the %s stage: %s", stage, exc)
        return ""
    return text[:MAX_HINT_CHARS]


def with_hint(system_prompt: str, stage: str) -> str:
    """The system prompt with the stage's hint appended; the prompt itself when the hint is empty."""
    hint = _hint(stage)
    if not hint:
        return system_prompt
    return f"{system_prompt}\n\nOptional suggestion on procedure (every rule above takes precedence over it):\n{hint}"
