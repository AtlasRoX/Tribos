"""Stage 5: Reflexion verification and bounded correction, deterministic claim removal, the citation map and the
reported verification result."""

from __future__ import annotations

import copy
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ...agentic.budget import BudgetExhausted, estimate_tokens  # noqa: F401
from ...agentic.control import RunCancelled
from ...config.settings import get_bool
from ...utils.output_contract import writer_rule
from ...verify.verifier import VerificationReport
from .context import CutOffError, RunContext, logger, mark_layer, orchestrator_module
from .whole_answer import IncompleteRevision, cut_off_note, lost_from, settle_cut_off


# A sentence that throws a witness out because it lies outside the claim's domain. Only words about the domain count:
# "reject", "invalid" or "not in" alone also appear in an answer that accepts the witness ("x = 2 violates it, so we
# reject the statement", "the limit is not in question").
_NUMBER_KIND = (r"(?:(?:non[\s-]?negative|non[\s-]?zero|positive|negative|natural|whole|real|rational|"
                r"valid|admissible|allowed|permitted)\s+)*(?:integers?|numbers?|reals?|rationals?|naturals?|"
                r"witness(?:es)?|candidates?|counter-?examples?)")
# Not "the domain of f": a point where a function is undefined can be the counterexample itself.
# So "domain of" counts only for the claim's own domain ("of the statement", "of the positive integers").
_DOMAIN_WORDS = (r"(?:\w+(?:['’]s)?\s+){0,4}?domain\b(?!\s+of\s+(?!(?:(?:the|this|that|our|all|any)\s+)*(?:\w+\s+)?"
                 r"(?:claim|statement|conjecture|hypothesis|proposition|theorem|assertion|problem|question|quantif\w+|"
                 r"validity|interest|definition|search|variables?|integers?|numbers?|reals?|rationals?|naturals?)\b))")
_NUMBER_SET = r"\$?\s*(?:\\mathbb\b|[ℤℕℚℝ]|[ZNQR]\b)"
_OUT_OF_DOMAIN_RE = re.compile(
    rf"\b(?:out(?:side)?[\s-]+of|outside|violates?)[\s-]+{_DOMAIN_WORDS}|"
    rf"\b(?:not|never)\s+(?:in|within|inside|part\s+of|an?\s+element\s+of)\s+{_DOMAIN_WORDS}|"
    r"\b(?:inadmissible|not\s+(?:admissible|allowed|permitted))\b|"
    r"\binvalid\s+(?:witness|candidate|counter-?example)|"
    # These also say why a claim fails ("1/2 is not an integer"), so they count only next to a discarded witness.
    rf"(?P<kind>\b(?:not|never)\s+(?:an?\s+)?{_NUMBER_KIND}\b|\b(?:not|never)\s+(?:in|among)\s+(?:{_NUMBER_SET}|the\s+interval\b|(?:the\s+)?(?:set\s+of\s+)?{_NUMBER_KIND}\b)|"
    rf"\boutside\s+the\s+interval\b|(?:\\notin\b|∉)\s*{_NUMBER_SET})",
    re.IGNORECASE,
)
_DISCARDED_RE = re.compile(r"\b(?:reject\w*|discard\w*|exclud\w*|dismiss\w*|rule[sd]?\s+(?:it\s+)?out|refutes\s+nothing|"
                           r"(?:does|do|can)\s*not\s+(?:refute|count|apply))\b", re.IGNORECASE)
# "so we reject the statement", "the claim is rejected": the claim is discarded, not the witness.
_CLAIM_WORDS = r"(?:claim|statement|conjecture|hypothesis|proposition|theorem|assertion|inequality|identity)"
_CLAIM_DISCARDED_RE = re.compile(rf"\b(?:reject|discard|dismiss)\w*\s+(?:the\s+|this\s+)?(?:\w+\s+)?{_CLAIM_WORDS}\b|"
                                 rf"\b{_CLAIM_WORDS}\s+(?:\w+\s+){{0,3}}(?:reject|discard|dismiss)\w*", re.IGNORECASE)
# "x = 2 is not outside the domain", "if -1 were outside the domain": no rejection.
_UNREJECTED_RE = re.compile(r"(?:\b(?:not|never|nor|isn['’]t|if|unless|whether|were)\s+(?:\w+\s+){0,2}|"
                            r"\b(?:if|unless|whether)\b[^,;]*)$", re.IGNORECASE)
# What may stand between a value and the words that put it outside the domain ("x = -3 lies", "but is rejected as").
# Anything else has a subject of its own: in "at n = 3, sqrt(n) is not an integer" the witness is not what is rejected.
_SAID_OF_IT_RE = re.compile(
    r"(?:[\s,()]|\b(?:the|a|an|this|that|which|it|itself|candidate|witness|value|point|number|counter-?example|is|was|are|"
    r"be|being|been|lies|falls|sits|clearly|therefore|thus|hence|so|also|must|has|to|rejected|discarded|excluded|dismissed|"
    r"ruled|out|as|for|and|but)\b)*", re.IGNORECASE)
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])[)\]\"'*_]*\s+|\n+")
_CLAUSE_BREAK_RE = re.compile(r";|:\s|,\s*(?:and|but|while|whereas|so|yet|although|though|because|since|which)\b|"
                              r"\b(?:while|whereas|because|since)\b", re.IGNORECASE)
_WITNESS_VALUE_RE = re.compile(r"(?<![\w.^])-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?(?![\w]|\.\d)")


def _plain_values(text: str) -> str:
    """`text` with typographic minus signs and LaTeX fractions written plainly ("−\\frac{1}{7}" -> "-1/7")."""
    text = (text or "").replace("−", "-").replace("$", " ")
    return re.sub(r"\\[dt]?frac\s*\{\s*(-?\d+)\s*\}\s*\{\s*(\d+)\s*\}", r"\1/\2", text)


def _values_in(text: str) -> list[str]:
    return [re.sub(r"\s+", "", m.group(0)) for m in _WITNESS_VALUE_RE.finditer(text)]


def rejects_witness_domain(text: str, witness: Any) -> bool:
    """Whether `text` says that this witness lies outside the claim's domain.

    The rejection must be about the witness's own value: the value its clause names, or, for a clause that names none
    ("..., but is rejected as out of domain"), the first value of the sentence, which is the sentence's subject."""
    names = " ".join(map(str, witness.values())) if isinstance(witness, dict) else str(witness)
    if not isinstance(witness, dict):
        names = re.sub(r"['\"]?\w+['\"]?\s*[:=]", " ", names)  # "{'x': -3}" and "x = -3" name the value -3
    wanted = set(_values_in(_plain_values(names)))
    if not wanted:
        return False
    for sentence in _SENTENCE_BREAK_RE.split(_plain_values(text)):
        for m in _OUT_OF_DOMAIN_RE.finditer(sentence):
            starts = [0, *(b.end() for b in _CLAUSE_BREAK_RE.finditer(sentence, 0, m.start()))]
            lead = sentence[starts[-1]:m.start()]
            if _UNREJECTED_RE.search(lead):
                continue
            if m.group("kind") and not _DISCARDED_RE.search(_CLAIM_DISCARDED_RE.sub(" ", sentence)):
                continue
            values = list(_WITNESS_VALUE_RE.finditer(lead))
            if not _SAID_OF_IT_RE.fullmatch(lead[values[-1].end():] if values else lead):
                continue
            subject = _values_in(lead)[-1:] or _values_in(sentence[:m.start()])[:1] or _values_in(sentence[m.end():])[:1]
            if subject and subject[0] in wanted:
                return True
    return False


def reconcile_math_artifacts_with_answer(run: RunContext) -> None:
    """Make mathematical tool results and artifacts agree with the final revised text.

    If the revised text explicitly rejects a candidate witness / counterexample as outside the claim's domain, the tool
    result and artifact are invalidated and marked as historical attempts so they cannot certify the corrected answer.
    """
    art = run.execution_artifacts.get("math_agent")
    if not isinstance(art, dict) and run.agent_state is not None:
        art = (getattr(run.agent_state, "artifacts", None) or {}).get("math_agent")
    if not isinstance(art, dict):
        return

    # Check for candidate witness in art
    results = ((art.get("answer") or {}).get("results") or []) + (art.get("results") or [])
    ces: list[Any] = [r["counterexample"] for r in results if isinstance(r, dict) and r.get("counterexample") is not None]
    if art.get("counterexample") is not None:
        ces.append(art["counterexample"])

    # Only an explicit statement that this witness lies outside the domain cancels the result. Agreeing prose ("x = 2
    # violates it, so we reject the statement") and a bound such as ">= 1" are no evidence against it.
    rejected = next((ce for ce in ces if rejects_witness_domain(run.candidate_response or "", ce)), None)
    rejection_reason = f"Candidate witness {rejected} rejected in revised answer as out of domain"

    if rejected is not None:
        art["status"] = "rejected"
        art["invalidated"] = True
        art["historical"] = True
        art["invalidation_reason"] = rejection_reason
        art["caveat"] = f"Candidate witness rejected: {rejection_reason}"
        if "confidence" in art:
            art["confidence"] = None
        for c in (art.get("verification") or {}).get("checks") or []:
            if "domain" in c.get("name", ""):
                c["passed"] = False
                c["detail"] = rejection_reason

        # Invalidate in tool_results as well
        for key, res in list(run.tool_results.items()):
            if "math_agent" in key or getattr(res, "tool_name", "") == "axiom_solve_problem":
                # A copy: the same result object is held by the tool cache and the run record.
                res = res.model_copy() if hasattr(res, "model_copy") else copy.copy(res)
                res.success = False
                res.error = rejection_reason
                res.metadata = {**(res.metadata or {}), "invalidated": True, "historical": True, "verification_status": "rejected"}
                run.tool_results[key] = res

        if run.agent_state is not None:
            run.agent_state.artifacts["math_agent"] = art
        run.execution_artifacts["math_agent"] = art


def prefer_primary_reports(text: str, tool_results: dict[str, Any]) -> str:
    """The answer with a named result's retrieved primary paper cited where only a review was cited for its figures."""
    from ...verify import verifier as verifier_mod

    try:
        out, changes = verifier_mod.prefer_primary_reports(text, tool_results)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Primary-report citation step failed: %s", exc)
        return text
    for c in changes:
        subject = c.get("subject") or c.get("trial")
        logger.info("Cited %s's primary report %s next to review %s", subject, c["primary"], c["review"])
    return out


def computed_confidence_band(run: RunContext) -> str | None:
    """The band of the computed answer confidence (agentic confidence phase), or None when it did not run."""
    art = run.execution_artifacts.get("claim_confidence")
    if not isinstance(art, dict) and run.agent_state is not None:
        art = (getattr(run.agent_state, "artifacts", None) or {}).get("claim_confidence")
    ac = art.get("answer_confidence") if isinstance(art, dict) else None
    if not isinstance(ac, (int, float)):
        return None
    from ...agentic.confidence import band

    return band(float(ac))


async def reconcile_confidence(run: RunContext) -> None:
    """Make the answer's stated confidence level agree with the computed answer confidence; the corrected text
    replaces the streamed one. Without a computed confidence (classic pipeline) the answer is left as written."""
    from ...verify import verifier as verifier_mod

    computed = computed_confidence_band(run)
    if computed is None or not run.candidate_response:
        return
    contract = getattr(run, "output_contract", None)
    if contract is not None and contract.strict_form:
        return  # the user fixed the answer's form: no confidence line is added to or rewritten in it
    art = run.execution_artifacts.get("claim_confidence")
    if not isinstance(art, dict) and run.agent_state is not None:
        art = (getattr(run.agent_state, "artifacts", None) or {}).get("claim_confidence")
    verified = isinstance(art, dict) and art.get("method") == "computational_verification"
    note = "(verified by independent computation)" if verified else verifier_mod.COMPUTED_CONFIDENCE_NOTE
    reconciled = verifier_mod.reconcile_confidence_line(run.candidate_response, computed, note)
    if reconciled == run.candidate_response:
        return
    run.candidate_response = reconciled
    await run.send({"type": "content_reset", "reason": "cleanup"})
    await run.send({"type": "content_delta", "delta": reconciled})
    build_citations(run)  # the citation map covers the answer as shown


def defect_lines(report: VerificationReport) -> str:
    from ...verify import verifier as verifier_mod

    # Human labels ("Contradicted by a source: ...") in step text; categories stay in the structured defects.
    return "; ".join(verifier_mod.defect_display(d, 160) for d in report.defects[:4])


_FENCE_RE = re.compile(r"```[^\n`]*\n.*?```", re.S)


def preserve_code_blocks(original: str, revised: str) -> str:
    """`revised` with each fenced code block that matches one of `original` apart from whitespace replaced by the
    original block, so a model-written revision cannot change code's indentation or spacing."""
    def key(block: str) -> str:
        return "".join(block.split())

    originals = {key(b): b for b in _FENCE_RE.findall(original or "")}
    if not originals:
        return revised
    return _FENCE_RE.sub(lambda m: originals.get(key(m.group(0)), m.group(0)), revised or "")


async def check_and_correct(run: RunContext) -> None:
    """Check the draft against the evidence; revise it once if it fails, then remove what is still contradicted."""
    ao = orchestrator_module()
    orch = run.orch
    agent_state, ctx, query, api_key = run.agent_state, run.ctx, run.query, run.api_key
    tool_results, successful_sources, historical_identifiers = run.tool_results, run.successful_sources, run.historical_identifiers
    emit, send, record, on_reasoning, before_verification = run.emit, run.send, run.record, run.on_reasoning, run.before_verification
    reasoning_parts, synthesis_model, system_prompt, synthesis_prompt = (
        run.reasoning_parts, run.synthesis_model, run.system_prompt, run.synthesis_prompt
    )
    candidate_response, streamed_draft = run.candidate_response, run.streamed_draft
    entailment_judge = agent_state.bag.get("entailment_judge") if agent_state is not None else None

    # Display labels, claim tally, entity decoding.
    from ...verify import verifier as verifier_mod

    # HTML entities from abstracts ("&lt;0.001") are decoded before the answer is checked and shown.
    # The sanitized text replaces the streamed draft too, so the client, the verifier and the claims see one text.
    unescaped_draft = prefer_primary_reports(verifier_mod.unescape_entities(candidate_response), tool_results)
    if unescaped_draft != candidate_response or candidate_response.strip() != streamed_draft.strip():
        candidate_response = unescaped_draft
        await send({"type": "content_reset", "reason": "cleanup"})
        await send({"type": "content_delta", "delta": candidate_response})

    run.candidate_response = candidate_response
    reconcile_math_artifacts_with_answer(run)
    await before_verification(candidate_response)

    # -------------------------------------------------------------
    # STAGE 5: REFLEXION VERIFICATION & BOUNDED CORRECTION
    # -------------------------------------------------------------
    await emit("verification", title="Checking claims against the evidence", status="running", agent="Verifier")

    context_identifiers: dict[str, set[str]] = {}

    def merge_ids(ids: Any) -> None:
        for fam, values in (ids or {}).items():
            context_identifiers.setdefault(str(fam), set()).update(str(v) for v in (values or []) if v)

    try:
        merge_ids(ctx.observed_identifiers())
    except Exception as exc:  # noqa: BLE001
        logger.warning("Query context identifiers failed: %s", exc)
    for src in successful_sources:
        try:
            merge_ids(src.allowed_identifiers(tool_results[src.key]))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Source %s allowed identifiers failed: %s", src.key, exc)

    verification_report = orch.verifier.verify_response(
        query=query,
        response_markdown=candidate_response,
        tool_results=tool_results,
        historical_identifiers=dict(historical_identifiers),  # type: ignore[arg-type]  # set[str] ⊂ Iterable[str]
        context_identifiers=dict(context_identifiers),  # type: ignore[arg-type]
        query_context=ctx,
        entailment_judge=entailment_judge,
    )
    first_pass = {
        "passed": verification_report.passed,
        "score": verification_report.verification_score,
        "n_defects": len(verification_report.defects),
    }
    correction_attempted = False
    correction_error: str | None = None

    # Bounded Correction Loop (Max 1 retry if critical/major defect)
    if not verification_report.passed:
        await emit(
            "verification",
            title=(
                f"Found {len(verification_report.defects)} problem(s) to fix "
                f"(score {verification_report.verification_score:.2f})"
            ),
            text=defect_lines(verification_report),
            status="error",
            agent="Verifier",
            extra={"defects": [d.model_dump() for d in verification_report.defects]},
        )
        feedback_prompt = verification_report.to_feedback_prompt()
        correction_messages = [
            SystemMessage(content=f"{system_prompt}\n\n{ao.CORRECTION_SYSTEM_PROMPT}{writer_rule(getattr(run, 'output_contract', None))}"),
            HumanMessage(content=ao.build_correction_request(synthesis_prompt, candidate_response, feedback_prompt)),
        ]
        # Agentic runs charge the revision to the run budget (it may use the finalization reserve). When even that
        # cannot fit it, the revision is skipped: the deterministic removal below still runs, with no model call.
        # The revision is admitted with an exact output allocation that is sent to the model; one that could only be
        # cut off (less output than the draft it rewrites) is not started (audit F3).
        revision_alloc: Any = None
        skip_reason = ""
        skip_title = "Skipped the revision: the agent budget is used up"
        too_large = getattr(run, "too_large", False)
        if not get_bool("TRIBOS_REVISION"):
            skip_title = "Skipped the revision: it is switched off"
            skip_reason = "TRIBOS_REVISION is off"
        elif too_large:
            pass  # a revision request holds the refused prompt and the draft: it is longer still
        elif agent_state is not None:
            from .agent_rounds import generation_allocation

            prompt_chars = sum(len(str(m.content)) for m in correction_messages)
            revision_alloc, skip_reason = generation_allocation(
                agent_state.budget, "revision", prompt_chars, len(candidate_response)
            )
        if too_large and not skip_reason:
            pass
        elif skip_reason:
            await emit(
                "revision",
                title=skip_title,
                text=f"{skip_reason[:200]}. Contradicted statements are still removed and the rest is reported as checked.",
                status="error",
            )
        else:
            await emit("revision", title="Revising the answer to fix them", status="running")
            correction_attempted = True
            mark_layer(run, "revision")
        if not skip_reason and not too_large:
            budget = agent_state.budget if agent_state is not None else None
            holder: dict[str, Any] = {"alloc": revision_alloc}
            revised_parts: list[str] = []
            finish: list[str] = []
            usage: dict[str, int] = {}
            try:
                llm_kwargs = dict(ao._edit_llm_kwargs(synthesis_model))
                if revision_alloc is not None:
                    llm_kwargs["max_tokens"] = revision_alloc.output_cap
                llm = ao.get_llm(model_name=synthesis_model, api_key=api_key, **llm_kwargs)
                if reasoning_parts:
                    await on_reasoning("\n\n---\n\n")

                def before_retry(_attempt: int) -> None:
                    if budget is None or holder["alloc"] is None:
                        return  # classic runs are not ledgered
                    budget.settle(holder["alloc"], output_chars=len("".join(revised_parts)), failed=True)
                    from .agent_rounds import generation_allocation

                    retry, why = generation_allocation(budget, "revision", prompt_chars, len(candidate_response))
                    if retry is None or retry.output_cap < revision_alloc.output_cap:
                        if retry is not None:
                            budget.settle(retry, failed=True)
                        raise BudgetExhausted(why or "no budget left to retry the revision")
                    holder["alloc"] = retry

                # The revision is buffered: the client keeps the first draft until the revision is known to be better.
                corrected_text, corrected_reasoning = await run.watched(
                    "revision",
                    ao.stream_buffered_with_retry(
                        llm, correction_messages, revised_parts, on_reasoning=on_reasoning, before_retry=before_retry,
                        timeout_s=budget.remaining_seconds() if budget is not None and budget.time_limited else None,
                        on_finish=finish.append, on_usage=usage.update,
                    ),
                )
                if holder["alloc"] is not None and budget is not None:
                    budget.settle(
                        holder["alloc"],
                        output_chars=len(corrected_text or "".join(revised_parts)) + len(corrected_reasoning or ""),
                        **usage,
                    )
                if finish[-1:] == ["length"]:
                    raise CutOffError("the revision reached the output limit")  # half an answer never replaces a whole one
                # The correction request escapes the draft, so the model may echo entities ("&lt;0.001"): decode them.
                revised = prefer_primary_reports(
                    verifier_mod.unescape_entities(orch._sanitize_answer(corrected_text or "".join(revised_parts))), tool_results
                )
                # A revision fixes claims, never code: the model re-typed a draft's Python with its indentation
                # flattened (every indent one space), so the script it produced would not run.
                revised = preserve_code_blocks(candidate_response, revised)
                mark_layer(run, "revision", worked=bool(revised.strip()))
                # A revision that holds only the corrected line, or a remark about it, has nothing left to find fault
                # with: it is refused before it is checked.
                if lost := lost_from(candidate_response, revised, verification_report.defects, query or ""):
                    raise IncompleteRevision(lost)
                await before_verification(revised)
                revised_report = orch.verifier.verify_response(
                    query=query,
                    response_markdown=revised,
                    tool_results=tool_results,
                    historical_identifiers=dict(historical_identifiers),  # type: ignore[arg-type]
                    context_identifiers=dict(context_identifiers),  # type: ignore[arg-type]
                    query_context=ctx,
                    entailment_judge=entailment_judge,
                )
                # An empty draft has nothing to flag and so can outscore any real answer; it never wins over one.
                draft_empty = len((candidate_response or "").split()) < 20
                revised_text = revised.strip()
                original_text = (candidate_response or "").strip()
                text_changed = revised_text != original_text
                score_improved = revised_report.verification_score > verification_report.verification_score
                fewer_defects = len(revised_report.defects) < len(verification_report.defects)
                provenance_improved = score_improved or fewer_defects

                if revised_text and (
                    draft_empty
                    or revised_report.passed
                    or score_improved
                    or (revised_report.verification_score == verification_report.verification_score
                        and len(revised_report.defects) <= len(verification_report.defects))
                ):
                    if not text_changed and not provenance_improved:
                        # Zero textual change and no provenance improvement: terminate unproductive repair loop
                        await emit(
                            "revision",
                            title="Revision produced no change; keeping the first draft",
                            text="No textual or verification improvement was produced in the revision round.",
                            status="done",
                        )
                    else:
                        settle_cut_off(run, candidate_response, revised)
                        candidate_response, verification_report = revised, revised_report
                        run.candidate_response = candidate_response
                        reconcile_math_artifacts_with_answer(run)
                        await send({"type": "content_reset", "reason": "revision"})
                        await send({"type": "content_delta", "delta": candidate_response})
                        if not text_changed and provenance_improved:
                            await emit(
                                "revision",
                                title="Revised claim provenance",
                                text="Zero textual change; claim provenance and verification grounding improved.",
                                status="done",
                            )
                        else:
                            await emit("revision", title="Revised the answer", status="done")
                else:
                    await emit(
                        "revision",
                        title="Revision was not better; keeping the first draft",
                        text=f"revised score {revised_report.verification_score:.2f} vs draft {verification_report.verification_score:.2f}",
                        status="error",
                    )
            except BaseException as corr_err:
                if holder["alloc"] is not None and budget is not None:
                    # Failed, cancelled or deadline: the prompt stays charged, the unused allocation is released.
                    budget.settle(holder["alloc"], output_chars=len("".join(revised_parts)), failed=True)
                if isinstance(corr_err, RunCancelled) or not isinstance(corr_err, Exception):
                    raise
                correction_error = f"{type(corr_err).__name__}: {str(corr_err)[:240]}"
                logger.warning("Correction attempt failed: %s", corr_err)
                if isinstance(corr_err, IncompleteRevision):
                    await emit("revision", title="Revision was not complete; keeping the first draft",
                               text=str(corr_err)[:240], status="error")
                else:
                    await emit(
                        "revision",
                        title="Revision failed; keeping the first draft",
                        text=f"{type(corr_err).__name__}: {str(corr_err)[:240]}",
                        status="error",
                    )

    # A contradicted claim or a figure from another population must not survive correction: remove its sentence
    # deterministically, note the removal under "Evidence limitations", and check the result again.
    flagged = verifier_mod.removable_defects(verification_report)
    if flagged:
        pruned, removed = verifier_mod.remove_flagged_sentences(
            candidate_response, flagged, contract=getattr(run, "output_contract", None)
        )
        if removed and pruned.strip():
            try:
                await before_verification(pruned)
                pruned_report = orch.verifier.verify_response(
                    query=query,
                    response_markdown=pruned,
                    tool_results=tool_results,
                    historical_identifiers=dict(historical_identifiers),  # type: ignore[arg-type]
                    context_identifiers=dict(context_identifiers),  # type: ignore[arg-type]
                    query_context=ctx,
                    entailment_judge=entailment_judge,
                )
            except Exception as prune_err:  # noqa: BLE001
                logger.warning("Re-check after removing flagged claims failed: %s", prune_err)
            else:
                candidate_response, verification_report = pruned, pruned_report
                run.candidate_response = candidate_response
                reconcile_math_artifacts_with_answer(run)
                await send({"type": "content_reset", "reason": "cleanup"})
                await send({"type": "content_delta", "delta": candidate_response})
                await emit(
                    "claim_removal",
                    title=f"Removed {len(removed)} statement(s) the evidence does not back",
                    text="; ".join(verifier_mod.defect_display(d, 140) for d in removed[:4]),
                    agent="Verifier",
                    extra={"removed": [d.model_dump() for d in removed]},
                )
    record(
        "set_verification",
        first_pass=first_pass,
        final={
            "passed": verification_report.passed,
            "score": verification_report.verification_score,
            "n_defects": len(verification_report.defects),
        },
        correction_attempted=correction_attempted,
        correction_error=correction_error,
    )
    run.entailment_judge, run.context_identifiers = entailment_judge, context_identifiers
    run.verification_report, run.candidate_response = verification_report, candidate_response


def build_citations(run: RunContext) -> None:
    """Citation map over the answer as shown (before the verification banner is prepended)."""
    ao = orchestrator_module()
    ctx, tool_results, successful_sources, historical_identifiers = (
        run.ctx, run.tool_results, run.successful_sources, run.historical_identifiers
    )
    candidate_response, verification_report = run.candidate_response, run.verification_report

    source_citations: dict[str, list[Any]] = {}
    for src in successful_sources:
        try:
            source_citations[src.key] = list(src.citations(tool_results[src.key]) or [])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Source %s citations failed: %s", src.key, exc)
    try:
        citation_map = ao.build_citation_map(
            candidate_response,
            tool_results,
            verification_report,
            dict(historical_identifiers),  # type: ignore[arg-type]
            ctx,
            source_citations,
        ) or {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Citation map failed: %s", exc)
        citation_map = {}
    run.citation_map = citation_map


async def report_result(run: RunContext) -> None:
    """Report the final verification result; an answer that did not pass gets the verification notice on top."""
    from ...verify import verifier as verifier_mod

    await reconcile_confidence(run)
    run.candidate_response = cut_off_note(run)
    thought_index, emit = run.thought_index, run.emit
    verification_report, candidate_response = run.verification_report, run.candidate_response

    # A first-pass result updates the "verification" step; a re-check after revision gets its own step.
    result_step = (
        "verification_result" if ("revision" in thought_index or "claim_removal" in thought_index) else "verification"
    )
    coverage = dict(getattr(verification_report, "coverage", None) or {})
    if verification_report.passed and coverage.get("evaluated", 0) == 0:
        # Nothing in the answer could be checked: say so; a defect-free score over zero claims is not a result.
        await emit(
            result_step,
            title="No claims could be checked",
            text=(
                f"{coverage.get('extracted', 0)} statement(s) found, none decidable by the checks; cited identifiers "
                "match the tool outputs."
                if coverage.get("extracted")
                else "The answer has no claims the checks can evaluate; cited identifiers match the tool outputs."
            ),
            agent="Verifier",
            extra={"passed": True, "fully_verified": False, "status": "not_evaluated", "coverage": coverage},
        )
    elif verification_report.passed:
        # Say what was actually checked; "Verified" only when every material claim was checked and supported.
        fully = bool(verification_report.fully_verified and verification_report.claims)
        await emit(
            result_step,
            title=(
                f"{'Verified' if fully else 'Checked'}: {coverage.get('passed', 0)} of "
                f"{coverage.get('extracted', len(verification_report.claims))} claim(s) checked and supported"
            ),
            text=verifier_mod.claim_tally(verification_report),
            agent="Verifier",
            extra={
                "verification_score": verification_report.verification_score,
                "passed": True,
                "fully_verified": fully,
                "status": verification_report.status,
                "coverage": coverage,
            },
        )
    else:
        failed_n = coverage.get("failed", 0)
        await emit(
            result_step,
            title=(
                f"{failed_n} claim(s) contradicted by the checks" if failed_n
                else f"{len(verification_report.defects)} problem(s) remain"
            ) + (f" · {coverage.get('passed', 0)} of {coverage.get('extracted', 0)} supported" if coverage.get("extracted") else ""),
            text=defect_lines(verification_report),
            status="error",
            agent="Verifier",
            extra={"verification_score": verification_report.verification_score, "passed": False,
                   "status": verification_report.status, "coverage": coverage},
        )
        # Explicitly mark synthesis as unverified with honest scientific warning banner. When the user fixed the
        # answer's form (exact text, line count, JSON, short word limit) the notice stays in the verification report
        # and the UI's notice; it is never written into the answer itself.
        math_failed = [d for d in verification_report.defects if d.category == "MATH_CONSISTENCY"]
        contract = getattr(run, "output_contract", None)
        if contract is not None and contract.strict_form:
            run.candidate_response = candidate_response
            return
        if math_failed:
            warning_header = (
                f"> ⚠️ **Verification found errors**: {len(math_failed)} mathematical statement(s) in this answer do not "
                "hold when re-evaluated with the question's values and the computed results. Treat the flagged values "
                "as wrong; the computed results in the cards below are the checked ones.\n"
                f"> {'; '.join(verifier_mod.defect_display(d, 220) for d in math_failed[:3])}\n\n"
            )
        else:
            warning_header = (
                f"> ⚠️ **Scientific Verification Notice**: This synthesized assessment contains claims that could not be fully verified against empirical tool artifacts (Verification Score: {verification_report.verification_score:.2f} / 1.00).\n"
                f"> **Unverified Findings**: {'; '.join(verifier_mod.defect_display(d, 200) for d in verification_report.defects[:3])}\n\n"
            )
        candidate_response = warning_header + candidate_response
    run.candidate_response = candidate_response
