"""
Code-as-action problem solving (docs/plans/tribos-harness-landscape.md item 5; OpenHands CodeAct, NeMo-Skills
tool-integrated reasoning).

The model works the problem in a persistent Python session: each reply is a short piece of reasoning and one Python
cell; the cell runs in the sandbox (tribos.agentic.sandbox.session) and its output is the next observation. It stops
with "FINAL ANSWER:" or at the step limit. What the cells printed is computed; the model's final summary is not
itself checked, and the evidence renderer says so.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any

from .budget import BudgetExhausted
from .sandbox.session import PythonSession

logger = logging.getLogger(__name__)

CODE_RE = re.compile(r"```(?:python3?|py|ipython)?[ \t]*\r?\n(.*?)```", re.S | re.I)
OPEN_BLOCK_RE = re.compile(r"```(?:python3?|py|ipython)[ \t]*\r?\n", re.I)
FINAL_RE = re.compile(r"FINAL ANSWER:\s*(.*)", re.S | re.I)
OBS_CHARS = 2500
EXTRA_STEPS = 2  # when the last block that ran has a note: a correction must not fail for want of a step

SYSTEM = """You solve the user's problem by working in a persistent Python session, like a careful mathematician with a notebook.

Each reply: one or two sentences of reasoning, then exactly ONE ```python``` block. The block runs; you see its printed output next turn. Variables, functions and imports persist between blocks.
- Print every value you rely on. Prefer exact arithmetic (sympy, fractions.Fraction, integers) over floats; when you use floats, say so.
- Check results a second, independent way before relying on them (substitute back, a different method, a brute-force count on small cases).
- Seed any randomness. Keep each block short and fast (seconds). No network, no file writes outside the working directory.
- Exploring examples or testing a conjecture numerically is evidence, never proof: say so.
- A formula you write by hand for a steady state, a limit or a check has to follow from the same equations as the run: compute it by setting the rates to zero, and compare it with the run.
- If a block fails, read the error and fix that block; do not repeat it unchanged.

- A system that changes in time: integrate it with scipy.integrate.solve_ivp (rtol 1e-9, atol 1e-11), use an event for the moment a condition is met (landing, a peak), and repeat with another method. An event with terminal = True ends the run there: y[:, -1] is then the state at the event, not at the end of t_span. For the state at a later time leave terminal unset and read the event from t_events and y_events.

When the printed results answer the question, reply with no code block and start with "FINAL ANSWER:", then state the results, which were checked and how, and what remains unproved."""


def session_available() -> bool:
    """Whether this process may run a Python session for a question."""
    from ..config.settings import get_bool
    from .sandbox import execution_permitted_now, sandbox_enabled

    return bool(get_bool("TRIBOS_CODEACT") and sandbox_enabled() and execution_permitted_now())


async def solve(question: str, ask: Callable[[str, list[tuple[str, str]]], Awaitable[str]], *, max_steps: int = 6,
                context: str = "", on_cell: Callable[[int, dict[str, Any]], Awaitable[None]] | None = None,
                session: PythonSession | None = None, remark: Callable[[str], str] | None = None) -> dict[str, Any]:
    """Work `question` in a Python session. `ask(system, messages)` returns the model's next reply. `remark(code)` is said to
    the model with the output of a cell, once, when it is not empty."""
    session = session or PythonSession()
    opening = f"Problem:\n{question.strip()}"
    if context.strip():
        opening += f"\n\nAlready established (from other tools):\n{context.strip()[:4000]}"
    messages: list[tuple[str, str]] = [("user", opening)]
    final, stopped, remarked, asked, extended, nudged = "", "step limit", False, False, False, False
    incomplete = False  # the model was told once that its reply was empty or cut off
    noted: tuple[int, str] | None = None  # the last block that ran without an error, when it has a note
    step = 0
    while step < max_steps:
        step += 1
        try:
            reply = await ask(SYSTEM, messages)
        except BudgetExhausted as exc:  # what the earlier cells printed still counts
            stopped = f"run budget used ({exc})"
            break
        except Exception as exc:  # noqa: BLE001 - one lost reply must not lose the cells that ran
            if not session.history:
                raise
            logger.info("Python session stopped by a failed model call: %s: %s", type(exc).__name__, exc)
            stopped = f"the model call failed ({type(exc).__name__})"
            break
        if not reply.strip() or (CODE_RE.search(reply) is None and OPEN_BLOCK_RE.search(reply)):
            # Neither is a final answer: the output limit was used up by reasoning, or it cut the block.
            empty = not reply.strip()
            stopped = "the model gave an empty reply" if empty else "the last code block was cut off"
            if incomplete or step == max_steps:
                break
            incomplete, stopped = True, "step limit"
            messages[-1] = ("user", messages[-1][1] + ("\n\nYour last reply was empty." if empty else
                            "\n\nYour last reply was cut off before its code block ended, so nothing of it ran.")
                            + " Reply again, short: one small block, or the FINAL ANSWER.")
            continue
        messages.append(("assistant", reply))
        code = CODE_RE.search(reply)
        if code is None:
            if noted is not None and not asked and step < max_steps:
                asked = True
                messages.append(("user", f"Block {noted[0]} is the last one that ran without an error, and it has this note: {noted[1]}\nDoes a result use "
                                         "its last values as the state at another time? Then correct that result, and those that follow "
                                         "from it, in one more block. If not, repeat the FINAL ANSWER."))
                continue
            if not session.history and not nudged and step < max_steps:
                # Some models (gpt-oss) describe the program, or answer from memory, before they have run anything.
                nudged = True
                messages.append(("user", "Nothing has been run yet: your reply holds no code block. Reply with one block that starts with ```python "
                                         "and ends with ```, which computes the result and prints it. Write no other text."))
                continue
            m = FINAL_RE.search(reply)
            final, stopped = (m.group(1) if m else reply).strip(), "final answer"
            break
        cell = await asyncio.to_thread(session.run, code.group(1))
        if on_cell is not None:
            await on_cell(step, cell.to_dict())
        if cell.status == "ok":
            if cell.notes and not extended:
                max_steps, extended = max_steps + EXTRA_STEPS, True
            noted = (step, cell.notes[0]) if cell.notes else None
            observation = f"Output of block {step}:\n{cell.stdout[:OBS_CHARS] or '(nothing printed)'}"
            observation += "".join(f"\n\nNote on block {step}: {note}" for note in cell.notes)
            said = remark(code.group(1)) if remark is not None and not remarked else ""
            if said:
                observation, remarked = f"{observation}\n\n{said}", True
        else:
            observation = f"Block {step} failed ({cell.status}):\n{cell.error[:OBS_CHARS]}"
        if step == max_steps - 1:
            observation += "\n\nOne reply left: give the FINAL ANSWER now."
        messages.append(("user", observation))
    cells = [c.to_dict() for c in session.history]
    return {"question": question[:2000], "cells": cells, "final": final, "stopped": stopped,
            "steps": len(cells), "ok_cells": sum(1 for c in cells if c["status"] == "ok")}


__all__ = ["SYSTEM", "session_available", "solve"]
