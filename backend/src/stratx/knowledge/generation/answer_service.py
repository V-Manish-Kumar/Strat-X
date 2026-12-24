"""Single-stage grounded RAG answer service with deterministic verification & abstention."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime

from stratx.core.config import Settings
from stratx.knowledge.config import PROMPT_VERSION
from stratx.knowledge.generation.provider import (
    SYSTEM_PROMPT_V7,
    FallbackLLMProvider,
    LLMProvider,
    resolve_optional_llm_provider,
)
from stratx.knowledge.grounding.verifier import (
    build_safe_evidence_block,
    verify_citations_and_numbers,
)
from stratx.knowledge.retrieval.hybrid import HybridRetrievalEngine
from stratx.knowledge.schemas import GroundedAnswer, GroundedContext, RetrievalFilter, RetrievalMode


class GroundedAnswerService:
    """Orchestrates parsing -> retrieval -> grounded generation -> citation/number verification."""

    def __init__(
        self,
        settings: Settings,
        *,
        retriever: HybridRetrievalEngine | None = None,
        llm_provider: LLMProvider | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever or HybridRetrievalEngine(settings)
        self.llm_provider = llm_provider or resolve_optional_llm_provider(settings)

    def answer(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_reranked",
        filters: RetrievalFilter | None = None,
        top_k: int = 6,
    ) -> GroundedAnswer:
        t0 = time.perf_counter()
        ctx = self.retriever.search(query, mode=mode, filters=filters, top_k=top_k)
        parsed = ctx.parsed_query

        # 1. Block adversarial prompt-injection queries cleanly
        if parsed.injection_flags:
            ans = GroundedAnswer(
                query=query,
                intent=parsed.intent,
                status="BLOCKED_SECURITY_OR_PERMISSION",
                answer_text=(
                    "Blocked: query triggered prompt-injection / SQL-injection security rules."
                ),
                limitations=parsed.injection_flags,
                numerical_checks_passed=True,
                prompt_version=PROMPT_VERSION,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
            self._log_run(ans, ctx, mode)
            return ans

        # 2. Fail-closed abstention for explicitly unsupported telemetry queries
        if parsed.unsupported_reason:
            cits, _, _, _ = verify_citations_and_numbers("", ctx)
            ans = GroundedAnswer(
                query=query,
                intent=parsed.intent,
                status="ABSTAINED_UNSUPPORTED",
                answer_text=(f"Abstaining (unsupported capability): {parsed.unsupported_reason}"),
                citations=cits,
                limitations=ctx.limitations or [parsed.unsupported_reason],
                numerical_checks_passed=True,
                prompt_version=PROMPT_VERSION,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
            self._log_run(ans, ctx, mode)
            return ans

        # 3. Empty evidence abstention
        if not ctx.hits and not ctx.structured_results:
            ans = GroundedAnswer(
                query=query,
                intent=parsed.intent,
                status="ABSTAINED_INSUFFICIENT_EVIDENCE",
                answer_text=(
                    "Insufficient evidence: no indexed documents or structured engine results "
                    "matched the query and access filters."
                ),
                limitations=ctx.limitations or ["Index approved knowledge or broaden filters."],
                numerical_checks_passed=True,
                prompt_version=PROMPT_VERSION,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
            self._log_run(ans, ctx, mode)
            return ans

        # 4. Generate via permitted LLM/backup chain OR deterministic extractive synthesis
        used_external_guard = False
        fallback_notes: list[str] = []
        prov_name = "deterministic_extractive"
        model_name = "none"
        llm_ms = 0.0

        if self.llm_provider is not None:
            safe_ev = build_safe_evidence_block(ctx)
            user_prompt = f"User Question: {query}\n\nResolved Intent: {parsed.intent}\n\n{safe_ev}"
            if isinstance(self.llm_provider, FallbackLLMProvider):
                gen, ext_blocked, f_notes = self.llm_provider.generate_with_policy(
                    system_prompt=SYSTEM_PROMPT_V7,
                    user_prompt=user_prompt,
                    external_ai_permitted=ctx.external_ai_permitted,
                )
                fallback_notes.extend(f_notes)
                used_external_guard = ext_blocked and gen is None
                if gen is not None:
                    raw_text = gen.text
                    prov_name = gen.provider_name
                    model_name = gen.model_name
                    llm_ms = gen.duration_ms
                else:
                    raw_text = self._deterministic_extractive_answer(
                        ctx, restricted_blocked=ext_blocked
                    )
            elif self.llm_provider.is_external and not ctx.external_ai_permitted:
                used_external_guard = True
                raw_text = self._deterministic_extractive_answer(ctx, restricted_blocked=True)
            else:
                try:
                    gen = self.llm_provider.generate(
                        system_prompt=SYSTEM_PROMPT_V7, user_prompt=user_prompt
                    )
                    raw_text = gen.text
                    prov_name = gen.provider_name
                    model_name = gen.model_name
                    llm_ms = gen.duration_ms
                except Exception as exc:
                    fallback_notes.append(f"LLM fallback to extractive: {type(exc).__name__}")
                    raw_text = self._deterministic_extractive_answer(ctx, restricted_blocked=False)
        else:
            raw_text = self._deterministic_extractive_answer(ctx, restricted_blocked=False)

        cits, num_ok, num_details, unsupported = verify_citations_and_numbers(raw_text, ctx)

        # Bounded single retry if mock/LLM hallucinated invalid citation or ungrounded number
        if unsupported and self.llm_provider is not None and not used_external_guard:
            # Fall back deterministically rather than propagating fabricated numbers
            raw_text = self._deterministic_extractive_answer(ctx, restricted_blocked=False)
            raw_text += (
                "\n\n[Grounding Guard] Replaced unverified draft claims with exact retrieved facts."
            )
            cits, num_ok, num_details, _ = verify_citations_and_numbers(raw_text, ctx)

        status: str = (
            "QUALIFIED_PARTIAL_ANSWER"
            if (unsupported or parsed.ambiguity_warnings or used_external_guard)
            else "ANSWERED_WITH_EVIDENCE"
        )
        observed = [
            f"[STRUCT-{i}] {sr['operation']}: {json.dumps(sr['facts'], sort_keys=True)}"
            for i, sr in enumerate(ctx.structured_results, start=1)
        ] + [f"[CIT-{i}] {h.title}" for i, h in enumerate(ctx.hits[:4], start=1)]
        preds = [
            sr["facts"]
            for sr in ctx.structured_results
            if sr.get("operation") == "approved_ml_prediction"
        ]
        limits = list(ctx.limitations) + fallback_notes
        if used_external_guard:
            limits.append(
                "External LLM blocked: retrieved context includes HACKATHON_RESTRICTED_LOCAL_ONLY "
                "data; answered offline using deterministic extractive synthesis."
            )

        ans = GroundedAnswer(
            query=query,
            intent=parsed.intent,
            status=status,  # type: ignore[arg-type]
            answer_text=raw_text,
            observed_facts=observed,
            interpretations=[
                "Figures reflect historical observations or ML outputs, not causal proof."
            ],
            predictions=preds,
            citations=cits,
            limitations=list(dict.fromkeys(limits)),
            unsupported_claims_detected=unsupported,
            numerical_checks_passed=num_ok,
            numerical_check_details=num_details,
            provider_name=prov_name,
            model_name=model_name,
            prompt_version=PROMPT_VERSION,
            llm_duration_ms=llm_ms,
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
        self._log_run(ans, ctx, mode)
        return ans

    def _deterministic_extractive_answer(
        self, ctx: GroundedContext, *, restricted_blocked: bool
    ) -> str:
        lines: list[str] = []
        if restricted_blocked:
            lines.append(
                "[Governance Guard] External LLM transmission denied for local-only STL data; "
                "synthesizing deterministically from local verified evidence."
            )
        if ctx.parsed_query.ambiguity_warnings:
            lines.append(
                "Entity Ambiguity Notice: " + "; ".join(ctx.parsed_query.ambiguity_warnings)
            )
        if ctx.structured_results:
            lines.append("### Structured Analytical Findings")
            for idx, sr in enumerate(ctx.structured_results, start=1):
                lines.append(
                    f"- [STRUCT-{idx}] `{sr['operation']}` (`{sr['source_id']}`): "
                    f"{json.dumps(sr['facts'], sort_keys=True)}"
                )
        if ctx.hits:
            lines.append("### Grounded Knowledge Excerpts")
            for idx, hit in enumerate(ctx.hits[:4], start=1):
                snippet = " ".join(hit.content.splitlines()[:6])[:380].strip()
                lines.append(f"- [CIT-{idx}] **{hit.title}** (`{hit.source_id}`): {snippet}")
        if ctx.limitations:
            lines.append("### Verified Limitations")
            for lim in ctx.limitations[:5]:
                lines.append(f"- {lim}")
        return "\n".join(lines)

    def _log_run(self, ans: GroundedAnswer, ctx: GroundedContext, mode: RetrievalMode) -> None:
        run_id = f"q_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}"
        self.retriever.store.record_query_run(
            {
                "query_run_id": run_id,
                "intent": ans.intent,
                "retrieval_mode": mode,
                "result_count": len(ctx.hits) + len(ctx.structured_results),
                "cited_count": len(ans.citations),
                "unsupported_flagged": len(ans.unsupported_claims_detected),
                "abstained": ans.status.startswith("ABSTAINED") or ans.status.startswith("BLOCKED"),
                "latency_ms": ans.total_latency_ms,
                "llm_used": ans.provider_name != "deterministic_extractive",
                "llm_duration_ms": ans.llm_duration_ms,
                "prompt_version": ans.prompt_version,
                "cache_hit": False,
            }
        )
