"""
Model access for agentic phases: one budget-charged call, JSON extraction and schema validation.

The factory is injected (the orchestrator passes its own get_llm), so offline tests that disable the model
disable every agentic model call too: AgentLLM.available turns False after the first factory failure and
phases fall back to their deterministic paths.
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import math
import os
import re
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from tribos.config.settings import get_float, get_int
from .budget import (  # noqa: F401
    Allocation,
    BudgetExhausted,
    RunBudget,
    RunDeadlineExceeded,
    estimate_tokens,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


_ANSWER_RE = re.compile(r"<answer>(.*?)(</answer>|\Z)", re.S | re.I)


class AgentLLMUnavailable(RuntimeError):
    pass


def cut_answer(text: str) -> tuple[str, str]:
    """(the reply without its <answer> block, the block's text). The text is "" when there is none or it was cut off.
    Text stands beside the JSON object, not in it: LaTeX does not survive a model's JSON escapes."""
    found = _ANSWER_RE.search(text or "")
    if found is None:
        return text, ""
    return text[:found.start()] + text[found.end():], found.group(1).strip() if found.group(2) else ""


def strip_reasoning(text: str) -> str:
    text = _THINK_RE.sub("", text or "")
    if "</think>" in text:  # an unterminated opening tag was cut off by the provider
        text = text.split("</think>", 1)[1]
    return text.strip()


def _clean_and_load(s: str) -> Any:
    s = s.strip()
    if not s:
        raise ValueError("empty string")
    try:
        return json.loads(s, strict=False)
    except (TypeError, ValueError):
        pass
    cleaned = re.sub(r",\s*([}\]])", r"\1", s)
    try:
        return json.loads(cleaned, strict=False)
    except (TypeError, ValueError):
        pass
    # LaTeX inside JSON strings ("\omega", "\sqrt") is an invalid JSON escape: keep the backslash literally.
    escaped = _INVALID_ESCAPE_RE.sub(r"\\\\", cleaned)
    if escaped != cleaned:
        try:
            return json.loads(escaped, strict=False)
        except (TypeError, ValueError):
            pass
    try:
        val = ast.literal_eval(cleaned)
        if isinstance(val, (dict, list)):
            return val
    except Exception:
        pass
    raise ValueError("not valid json")


# A backslash not starting a JSON escape (\" \\ \/ \b \f \n \r \t \uXXXX).
_INVALID_ESCAPE_RE = re.compile(r'(?<!\\)\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})')


def _close_truncated(text: str) -> str | None:
    """A reply cut off by the output limit, closed after its last complete element: '{"a": [1, {"b": 2}, {"c"'
    -> '{"a": [1, {"b": 2}]}'. None when nothing complete precedes the cut."""
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
    if start < 0:
        return None
    stack: list[str] = []
    in_str = esc = False
    last_cut: tuple[int, list[str]] | None = None
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack:
                return None
            stack.pop()
            if not stack:
                return None  # complete: not truncated
            last_cut = (i + 1, list(stack))
        elif ch == "," and stack:
            last_cut = (i, list(stack))
    if last_cut is None:
        return None
    pos, open_stack = last_cut
    return text[start:pos].rstrip().rstrip(",") + "".join(reversed(open_stack))


class _RepeatedKey(Exception):
    pass


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len({k for k, _ in pairs}) != len(pairs):
        raise _RepeatedKey  # the repair merged two objects
    return dict(pairs)


def _bracket_slip(text: str, start: int) -> tuple[int, list[tuple[str, int]], list[int], int] | int:
    """The first bracket that does not fit, reading from start: (its position, the open brackets, the closing brackets
    before it, the last comma at its level). A key inside an array counts too: the array or its last object was closed in
    the wrong place. So does an object where a key should stand: the object before it was not closed. When every bracket fits: the end of the value, or -1 when it was cut off."""
    stack: list[tuple[str, int]] = []
    closers: list[int] = []
    commas: list[int] = []
    in_str = esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            if ch == "{" and stack and stack[-1][0] == "{" and 0 <= commas[-1] and not text[commas[-1] + 1:i].strip():
                return i, stack, closers, commas[-1]
            stack.append((ch, i))
            commas.append(-1)
        elif ch in "}]":
            if stack[-1][0] != ("{" if ch == "}" else "["):
                return i, stack, closers, commas[-1]
            stack.pop()
            commas.pop()
            closers.append(i)
            if not stack:
                return i + 1
        elif ch == ",":
            commas[-1] = i
        elif ch == ":" and stack[-1][0] == "[":
            return i, stack, closers, commas[-1]
    return -1


def _repair_brackets(text: str, edits: int = 2) -> Any:
    """The object of a reply in which one or two closing brackets are missing, extra or misplaced; None when there is no
    such reading. Only brackets change, never a key or a value, and a cut-off reply is left to _close_truncated."""
    start = text.find("{")
    if start < 0:
        return None
    level = [text]
    for left in range(edits, -1, -1):
        following: list[str] = []
        for cand in level:
            found = _bracket_slip(cand, start)
            if isinstance(found, int):
                # Text that goes on like JSON means the object was closed too early.
                if found < 0 or cand[found:].lstrip("]} \r\n\t")[:1] in (",", ":"):
                    continue
                try:
                    json.loads(_INVALID_ESCAPE_RE.sub(r"\\\\", cand[start:found]), strict=False, object_pairs_hook=_unique_keys)
                    return _clean_and_load(cand[start:found])
                except (ValueError, _RepeatedKey):
                    continue
            pos, stack, closers, comma = found
            closer = "}" if stack[-1][0] == "{" else "]"
            if cand[pos] in ":{":
                if comma >= 0:
                    following.append(cand[:comma] + closer + cand[comma:])
            else:
                following += [cand[:pos] + closer + cand[pos:], cand[:pos] + cand[pos + 1:]]
            following += [cand[:c] + cand[c + 1:] for c in reversed(closers[-4:])]
        if not left:
            break
        level = list(dict.fromkeys(following))
    return None


def _json_fault(text: str) -> str:
    """Where the first object of a reply stops being JSON, in words the model can act on."""
    start = text.find("{")
    if start < 0:
        return "it has no JSON object"
    found = _bracket_slip(text, start)
    if isinstance(found, int):
        if found < 0:
            return "it ends before the JSON object is closed"
        try:
            json.loads(text[start:found], strict=False)
        except ValueError as exc:
            at = start + int(getattr(exc, "pos", 0))
            return f"{getattr(exc, 'msg', 'not valid JSON')} after {text[max(start, at - 60):at]!r}"
        return "not valid JSON"
    pos, stack, _closers, _comma = found
    near = text[max(start, pos - 60):pos + 1]
    if text[pos] == "{":
        return f"an object stands where a key should, so the object before it is not closed: {near!r}"
    if text[pos] == ":":
        return f"a key stands directly inside an array, so a bracket before it closes in the wrong place: {near!r}"
    return f"'{text[pos]}' does not close the open '{stack[-1][0]}' at the end of {near!r}"


_FUNCTIONS: dict[str, Callable[[float], float]] = {"sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp, "log": math.log,
              "radians": math.radians}


def _arithmetic(text: str) -> float | None:
    """The value of an expression of plain numbers ("0.5*1.225*pi*(0.12**2)/4"); None for anything else."""

    def value(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return value(node.operand) * (-1.0 if isinstance(node.op, ast.USub) else 1.0)
        if isinstance(node, ast.BinOp):
            a, b = value(node.left), value(node.right)
            if isinstance(node.op, ast.Pow):
                return float(math.pow(a, b))
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
        name = node.func if isinstance(node, ast.Call) else node
        if isinstance(name, ast.Attribute) and isinstance(name.value, ast.Name) and name.value.id in ("math", "np", "numpy"):
            name = ast.Name(name.attr)
        if isinstance(name, ast.Name):
            if isinstance(node, ast.Call) and name.id in _FUNCTIONS and len(node.args) == 1 and not node.keywords:
                return float(_FUNCTIONS[name.id](value(node.args[0])))
            if not isinstance(node, ast.Call) and name.id == "pi":
                return math.pi
        raise ValueError("not plain arithmetic")

    if len(text) > 300:
        return None
    try:
        out = value(ast.parse(text.strip(), mode="eval").body)
    except (SyntaxError, ValueError, ArithmeticError, RecursionError, MemoryError):
        return None
    return out if math.isfinite(out) else None


def _worked_out(text: str) -> str:
    """The reply with arithmetic that stands where JSON needs a number ("k": 0.5*0.35/1.2) replaced by its value. Text in
    quotes is left as it is."""
    out: list[str] = []
    i, before = 0, ""
    while i < len(text):
        ch = text[i]
        if ch == '"':
            j = i + 1
            while j < len(text) and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i, before = j + 1, '"'
        elif ch.isspace() or ch in "{}[]:," or before not in (":", "[", ","):
            out.append(ch)
            i, before = i + 1, before if ch.isspace() else ch
        else:
            j, depth = i, 0
            while j < len(text) and not (depth == 0 and text[j] in ",]}") and text[j] not in '"\n':
                depth += {"(": 1, ")": -1}.get(text[j], 0)
                j += 1
            token = text[i:j]
            try:
                json.loads(token)
                number = None
            except ValueError:
                number = _arithmetic(token)
            out.append(token if number is None else repr(number))
            i, before = max(j, i + 1), "x"
    return "".join(out)


def extract_json(text: str) -> Any:
    """The first JSON object or array in a model reply (fenced or bare); raises ValueError if there is none."""
    text = strip_reasoning(text)
    candidates = [m.group(1) for m in _FENCE_RE.finditer(text)] + [text]
    for n, cand in enumerate(candidates):
        cand = cand.strip()
        try:
            return _clean_and_load(cand)
        except ValueError:
            cand = candidates[n] = _worked_out(cand)
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            if open_ch == "[":  # an object with a misplaced bracket comes before a list inside it
                repaired = _repair_brackets(cand)
                if repaired is not None:
                    logger.info("Model reply had a misplaced bracket; repaired (%d chars)", len(cand))
                    return repaired
            start = cand.find(open_ch)
            if start < 0:
                continue
            depth, in_str, esc = 0, False, False
            for i in range(start, len(cand)):
                ch = cand[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                    if depth == 0:
                        try:
                            return _clean_and_load(cand[start : i + 1])
                        except ValueError:
                            # Continue looking instead of aborting the entire search
                            pass
    for cand in candidates:
        closed = _close_truncated(cand)
        if closed is not None:
            try:
                value = _clean_and_load(closed)
            except ValueError:
                continue
            logger.info("Model reply was cut off; parsed the complete part (%d of %d chars)", len(closed), len(cand))
            return value
    raise ValueError(f"no JSON value found in the model reply: {_json_fault(candidates[0])}")


def agent_model_kwargs(model_name: str) -> dict:
    """Extra client options for the agent's short structured calls (plans, critiques, gap checks, JSON verdicts).

    Nemotron 3 reasons before answering by default; for these calls that roughly halves throughput for no gain in
    the JSON (measured 17.1 s -> 7.5 s and 11.0 s -> 8.1 s on planning/critique prompts), and a slow planner reply
    was hitting the 90 s call limit. The final answer is written elsewhere and keeps its reasoning.
    TRIBOS_AGENT_THINKING=on keeps reasoning for agent calls too.
    """
    if os.getenv("TRIBOS_AGENT_THINKING", "off").strip().lower() in ("1", "on", "true", "yes"):
        return {}
    name = (model_name or "").lower()
    if "nemotron" in name:
        return {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    # Most current models reason by default and their reasoning counts against max_tokens: a math-agent JSON call came
    # back empty (0 chars, the allocation spent thinking), so the agent fell back to a wrong tool. get_llm translates
    # the word for each provider, and leaves it out for models that do not reason.
    return {"reasoning_effort": "minimal"}


# A max_tokens at or above this is not sent: providers reject values above the model's output limit.
OUTPUT_CAP_BIND_LIMIT = 16_384


def output_reserve_tokens() -> int:
    """Output tokens allocated per agent call when it is admitted (TRIBOS_AGENT_OUTPUT_RESERVE_TOKENS, default
    4096, never above TRIBOS_AGENT_MAX_OUTPUT_TOKENS). It is also the call's max_tokens, so it must cover the
    longest JSON reply (plans, hypotheses) and, with TRIBOS_AGENT_THINKING=on, the model's reasoning."""
    value = int(get_int("TRIBOS_AGENT_OUTPUT_RESERVE_TOKENS"))
    configured = _env_output_cap()
    return max(1, min(value, configured) if configured else value)


def _env_output_cap() -> int:
    """TRIBOS_AGENT_MAX_OUTPUT_TOKENS: an explicit per-reply cap for agent calls (0/unset = budget-derived only)."""
    return int(get_int("TRIBOS_AGENT_MAX_OUTPUT_TOKENS"))


def provider_usage(reply: Any) -> tuple | None:
    """(input_tokens, output_tokens) the provider reported for one reply, or None.

    Reads LangChain's `usage_metadata` (input/output tokens; reasoning tokens are part of output_tokens) and
    falls back to the OpenAI-style `response_metadata["token_usage"]`."""
    meta = getattr(reply, "usage_metadata", None)
    if isinstance(meta, dict):
        i, o = meta.get("input_tokens"), meta.get("output_tokens")
        if isinstance(i, int) and isinstance(o, int) and (i or o):
            return i, o
    usage = (getattr(reply, "response_metadata", None) or {}).get("token_usage") if hasattr(reply, "response_metadata") else None
    if isinstance(usage, dict):
        i, o = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if isinstance(i, int) and isinstance(o, int) and (i or o):
            return i, o
    return None


def reasoning_chars(reply: Any) -> int:
    """Characters of reasoning text a reply carried outside its content (OpenAI-compatible reasoning_content)."""
    extra = getattr(reply, "additional_kwargs", None)
    if isinstance(extra, dict):
        r = extra.get("reasoning_content") or extra.get("reasoning")
        if isinstance(r, str):
            return len(r)
    return 0


def charge_reply(
    budget: RunBudget, phase: str, reply: Any, raw_text: str, estimated_prompt: int, reserved_output: int = 0
) -> None:
    """Charge one reply: the provider's reported usage when present, else the raw reply (reasoning included).

    For calls charged with charge_llm (no per-call allocation; see settle_reply for admitted calls).
    estimated_prompt is what charge_llm returned (prompt estimate plus the output it reserved); reserved_output is
    the reserved part, released when the reply is charged from its length."""
    usage = provider_usage(reply)
    if usage is not None:
        budget.record_usage(phase, estimated_prompt=estimated_prompt, input_tokens=usage[0], output_tokens=usage[1])
    else:
        budget.add_output_tokens(phase, len(raw_text or "") + reasoning_chars(reply), reserved=reserved_output)


def settle_reply(budget: RunBudget, alloc: Allocation, reply: Any, raw_text: str) -> None:
    """Settle an admitted call: the provider's reported usage when present, else the raw reply's length."""
    usage = provider_usage(reply)
    if usage is not None:
        budget.settle(alloc, input_tokens=usage[0], output_tokens=usage[1])
    else:
        budget.settle(alloc, output_chars=len(raw_text or "") + reasoning_chars(reply))


class AgentLLM:
    """Budget-charged access to the planning model for one run."""

    def __init__(
        self,
        factory: Callable[..., Any] | None,
        model_name: str,
        api_key: str | None,
        budget: RunBudget,
        timeout_seconds: float | None = None,
    ) -> None:
        self._factory = factory
        self.model_name = model_name
        self._api_key = api_key
        self.budget = budget
        # One agent model call (a plan, critique or JSON verdict). 180 s by default: runs have no time limit, and a
        # long planning prompt was hitting the old 90 s cap.
        self.timeout_seconds = timeout_seconds or float(get_float("TRIBOS_AGENT_CALL_TIMEOUT"))
        self._llm: Any = None
        self._unavailable: str | None = None if factory is not None else "no model factory"

    @property
    def available(self) -> bool:
        if self._unavailable:
            return False
        if self._llm is None:
            try:
                # The client timeout must not undercut this wrapper's own wait, or every slow reply dies early.
                self._llm = self._factory(  # type: ignore[misc]
                    model_name=self.model_name, api_key=self._api_key, timeout=self.timeout_seconds,
                    **agent_model_kwargs(self.model_name),
                )
            except Exception as exc:  # noqa: BLE001
                self._unavailable = f"{type(exc).__name__}: {str(exc)[:160]}"
                logger.info("Agent model unavailable: %s", self._unavailable)
                return False
        return True

    @property
    def unavailable_reason(self) -> str:
        return self._unavailable or ""

    def _invoke_kwargs(self, cap: int) -> dict:
        """max_tokens for this reply: exactly the output allocation the budget admitted for this call (audit F2),
        never the global remainder. Passed only to LangChain chat models, which forward it to the provider."""
        try:
            from langchain_core.language_models import BaseChatModel
        except Exception:  # noqa: BLE001
            return {}
        if not isinstance(self._llm, BaseChatModel):
            return {}
        return {"max_tokens": max(1, int(cap))}

    async def complete(
        self,
        system: str,
        user: str,
        *,
        phase: str = "agent",
        timeout: float | None = None,
        max_output: int | None = None,
    ) -> str:
        if not self.available:
            raise AgentLLMUnavailable(self._unavailable or "model unavailable")
        prompt_chars = len(system) + len(user)
        want = max_output if max_output is not None else output_reserve_tokens()
        configured = _env_output_cap()
        if configured:
            want = min(want, configured)
        # The provider is sent this call's own allocation; a call that cannot get one is refused (BudgetExhausted).
        alloc = self.budget.admit(phase, prompt_chars, want, min_output=min(256, want))
        from langchain_core.messages import HumanMessage, SystemMessage

        wait = min(timeout or self.timeout_seconds, max(1.0, self.budget.remaining_seconds()))
        try:
            reply = await asyncio.wait_for(
                self._llm.ainvoke(
                    [SystemMessage(content=system), HumanMessage(content=user)], **self._invoke_kwargs(alloc.output_cap)
                ),
                timeout=wait,
            )
        except TimeoutError as exc:
            self.budget.settle(alloc, failed=True)
            if self.budget.time_limited and self.budget.remaining_seconds() <= 0:
                self.budget.exhausted()  # records the time-budget reason
                raise RunDeadlineExceeded(self.budget.exhausted_reason or "time budget used") from exc
            raise AgentLLMUnavailable(f"model call timed out after {wait:.0f}s") from exc
        except BaseException as exc:
            # Failed, cancelled (lost client, run cancel) or interrupted: the prompt stays charged, the unused output
            # allocation is released, and no usage is invented.
            self.budget.settle(alloc, failed=True)
            if isinstance(exc, (BudgetExhausted, asyncio.CancelledError)) or not isinstance(exc, Exception):
                raise
            # Client-side failures (openai.APITimeoutError, connection resets, 5xx) must reach the phases as
            # AgentLLMUnavailable so their deterministic fallbacks run instead of the whole phase failing.
            raise AgentLLMUnavailable(f"{type(exc).__name__}: {str(exc)[:160]}") from exc
        content = getattr(reply, "content", reply)
        if isinstance(content, list):  # content blocks
            content = "".join(str(b.get("text", "")) if isinstance(b, dict) else str(b) for b in content)
        raw = str(content or "")
        settle_reply(self.budget, alloc, reply, raw)
        return strip_reasoning(raw)

    async def json(
        self,
        system: str,
        user: str,
        *,
        schema: type[T] | None = None,
        phase: str = "agent",
        retries: int = 1,
        max_output: int | None = None,
        answer: list[str] | None = None,
    ) -> Any:
        """A parsed JSON reply, validated against schema when given; one repair retry on a malformed reply. With
        `answer`, the text of an <answer> block beside the object is added to that list."""
        prompt = user
        last_err: Exception | None = None
        text = ""
        for _ in range(retries + 1):
            text = await self.complete(system, prompt, phase=phase, max_output=max_output)
            if answer is not None:
                text, written = cut_answer(text)
                if written:
                    answer.append(written)
            try:
                value = extract_json(text)
                return schema.model_validate(value) if schema is not None else value
            except (ValueError, ValidationError) as exc:
                last_err = exc
                prompt = (
                    f"{user}\n\nYour previous reply could not be parsed ({str(exc)[:300]}). "
                    "Reply again with only the JSON value, no prose. Write mathematics in plain text (sqrt(391)/4, "
                    "x''(t)) or escape every backslash as \\\\, and keep the reply short enough to finish."
                )
        # The reply itself is what explains an unusable answer (prose, truncation, escapes): keep an excerpt.
        logger.warning("Phase %s: unusable JSON reply (%d chars): %r ... %r", phase, len(text), text[:300], text[-200:])
        raise ValueError(f"model reply was not valid JSON after {retries + 1} attempts: {last_err}")


__all__ = ["AgentLLM", "AgentLLMUnavailable", "BudgetExhausted", "extract_json", "strip_reasoning"]
