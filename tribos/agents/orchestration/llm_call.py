"""
One plain model call from a pipeline stage: the run's synthesis model, its API key, the run budget charged.

Used by the stages that hold a conversation with the model outside drafting: the code-writing loop (codeact),
construct mode, the proof loop and the reviser.
"""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING, Any, cast

from .context import RunContext, orchestrator_module

if TYPE_CHECKING:
    from ...agentic.budget import Allocation

DEFAULT_TIMEOUT_S = 240.0
MIN_REPLY_TOKENS = 1024  # a code block or a program shorter than this is cut off


def stage_model(run: RunContext) -> str:
    return os.getenv("TRIBOS_SYNTHESIS_MODEL", "").strip() or run.synthesis_model or run.model_name


def budget_admits(run: RunContext, calls: int) -> bool:
    """False when `calls` more model calls do not fit before the ones kept for the final answer and its verification
    (no budget: always admitted)."""
    budget = _budget(run)
    if budget is None:
        return True
    return not budget.optional_exhausted() and budget.max_llm_calls - budget.final_reserve_calls - budget.llm_calls >= calls


def calls_left(run: RunContext, wanted: int) -> int:
    """How many of `wanted` optional model calls the run still has room for."""
    budget = _budget(run)
    if budget is None:
        return wanted
    if budget.optional_exhausted():
        return 0
    return max(0, min(wanted, budget.max_llm_calls - budget.final_reserve_calls - budget.llm_calls))


def _budget(run: RunContext) -> Any:
    return getattr(run.agent_state, "budget", None) if run.agent_state is not None else None


def _admit(budget: Any, phase: str, prompt_chars: int) -> Allocation:
    """Charge one stage call. A conversation that has grown too long for what is left stops here, before admit(): a call
    refused there ends all optional work of the run, and a shorter one of another stage may still fit."""
    from ...agentic.budget import BudgetExhausted, estimate_tokens
    from .agent_rounds import configured_rewrite_cap

    cap = configured_rewrite_cap()
    least = min(cap, MIN_REPLY_TOKENS)
    if budget.optional_remaining_tokens() < max(1, estimate_tokens(prompt_chars)) + least:
        raise BudgetExhausted(f"the next {phase} call does not fit in the tokens left for optional work")
    return cast("Allocation", budget.admit(phase, prompt_chars, cap, min_output=least))


def _content(reply: Any) -> str:
    content = getattr(reply, "content", reply)
    if isinstance(content, list):  # content blocks
        content = "".join(str(b.get("text", "")) if isinstance(b, dict) else str(b) for b in content)
    return str(content or "").strip()


def settle_reply(budget: Any, allocation: Allocation, reply: Any) -> None:
    """Replace an admitted call's allocation with what it used: the provider's own count when it gave one, else the
    reply's length. `reply` None: the call failed or was cancelled, and its prompt stays charged."""
    if reply is None:
        budget.settle(allocation, failed=True)
        return
    from ...agentic import llm

    llm.settle_reply(budget, allocation, reply, _content(reply))


async def ask(run: RunContext, system: str, messages: list[tuple[str, str]] | str, *,
              phase: str = "stage", timeout_s: float = DEFAULT_TIMEOUT_S, model: str | None = None,
              allocation: Allocation | None = None, temperature: float | None = None) -> str:
    """The model's reply to `messages` ([(role, text)] with role "user" or "assistant", or one user text).

    The call is charged to the run budget under `phase` before it is made, unless the caller admitted it already and
    passes its allocation. `temperature` is for callers that want several different replies to one request (the default is
    the most likely one). The reply is capped to the allocation, which is settled here to what the call used, also
    after a failure. Raises BudgetExhausted, without calling the model, when it does not fit."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    ao = orchestrator_module()
    name = model or stage_model(run)
    budget = _budget(run)
    turns = [("user", messages)] if isinstance(messages, str) else messages
    if allocation is None and budget is not None:
        allocation = _admit(budget, phase, len(system) + sum(len(text) for _role, text in turns))
    llm_kwargs = dict(ao._edit_llm_kwargs(name))
    if allocation is not None:
        llm_kwargs["max_tokens"] = allocation.output_cap
    if temperature is not None:
        llm_kwargs["temperature"] = temperature
    chat: list[Any] = [SystemMessage(content=system)]
    chat += [AIMessage(content=t) if role == "assistant" else HumanMessage(content=t) for role, t in turns]
    reply: Any = None
    try:
        # The client's own limit (LLM_TIMEOUT, 60 s) would end a long reply before timeout_s does.
        llm = ao.get_llm(model_name=name, api_key=run.api_key, timeout=timeout_s, **llm_kwargs)
        reply = await asyncio.wait_for(llm.ainvoke(chat), timeout_s)
    finally:
        if allocation is not None and budget is not None:
            settle_reply(budget, allocation, reply)
    return _content(reply)


__all__ = ["ask", "budget_admits", "settle_reply", "stage_model"]
