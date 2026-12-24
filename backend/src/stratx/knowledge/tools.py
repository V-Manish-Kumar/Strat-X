"""Typed Phase 8 Agent Tool Contracts exposing allowlisted retrieval & deterministic engines."""

from __future__ import annotations

from typing import Any

from stratx.core.config import Settings
from stratx.core.exceptions import StratXError
from stratx.intelligence.operator.corpus_operator import CorpusOperatorEngine
from stratx.intelligence.tactical.corpus_engine import CorpusTacticalEngine
from stratx.intelligence.tactical.corpus_patterns import build_corpus_scouting_report
from stratx.intelligence.tactical.models import TacticalFilters
from stratx.intelligence.utility.corpus_utility import CorpusUtilityEngine
from stratx.knowledge.grounding.verifier import verify_claim_against_evidence
from stratx.knowledge.retrieval.hybrid import HybridRetrievalEngine
from stratx.knowledge.schemas import EvidenceContract, RetrievalFilter
from stratx.knowledge.storage.store import KnowledgeStore
from stratx.ml.corpus_service import CorpusMLService
from stratx.ml.inference import predict_standardized
from stratx.ml.promotion import evaluate_promotion_eligibility


class AgentKnowledgeToolkit:
    """Bounded, read-only typed tool interfaces prepared for Phase 8 AI agents."""

    def __init__(
        self,
        settings: Settings,
        *,
        retriever: HybridRetrievalEngine | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever or HybridRetrievalEngine(settings)
        self.store: KnowledgeStore = self.retriever.store

    def search_knowledge(
        self, query: str, filters: RetrievalFilter | None = None, *, top_k: int = 6
    ) -> dict[str, Any]:
        ctx = self.retriever.search(query, filters=filters, top_k=top_k)
        return ctx.model_dump(mode="json")

    def get_team_profile(
        self, team_id: str, filters: TacticalFilters | None = None
    ) -> dict[str, Any]:
        tf = (filters or TacticalFilters()).model_copy(update={"team_id": team_id})
        engine = CorpusTacticalEngine(self.settings)
        try:
            return engine.team_profile(tf).model_dump(mode="json")
        finally:
            engine.close()

    def get_player_profile(
        self, player_id: str, filters: TacticalFilters | None = None
    ) -> dict[str, Any]:
        tf = (filters or TacticalFilters()).model_copy(update={"player_id": player_id})
        engine = CorpusTacticalEngine(self.settings)
        try:
            return engine.player_profile(player_id, filters=tf).model_dump(mode="json")
        finally:
            engine.close()

    def get_tactical_findings(
        self, team_id: str, filters: TacticalFilters | None = None
    ) -> dict[str, Any]:
        tf = (filters or TacticalFilters()).model_copy(update={"team_id": team_id})
        engine = CorpusTacticalEngine(self.settings)
        try:
            rep = build_corpus_scouting_report(
                engine, tf, include_charts=False, include_predictions=False
            )
            return {
                "team_id": team_id,
                "patterns": [p.model_dump(mode="json") for p in rep.patterns],
                "weaknesses": [w.model_dump(mode="json") for w in rep.weaknesses],
                "unavailable_capabilities": list(rep.unavailable_capabilities),
                "limitations": list(rep.limitations),
            }
        finally:
            engine.close()

    def get_utility_findings(
        self, team_id: str, filters: TacticalFilters | None = None
    ) -> dict[str, Any]:
        tf = (filters or TacticalFilters()).model_copy(update={"team_id": team_id})
        engine = CorpusUtilityEngine(self.settings)
        return engine.build_report(tf, generate_charts=False).model_dump(mode="json")

    def get_utility_placements(
        self,
        ability_id: str,
        map_id: str,
        filters: TacticalFilters | None = None,
    ) -> dict[str, Any]:
        tf = (filters or TacticalFilters()).model_copy(update={"map_id": map_id})
        engine = CorpusUtilityEngine(self.settings)
        return engine.reference_library(tf, ability_id=ability_id).model_dump(mode="json")

    def get_operator_profile(
        self, player_id: str, filters: TacticalFilters | None = None
    ) -> dict[str, Any]:
        tf = (filters or TacticalFilters()).model_copy(update={"player_id": player_id})
        engine = CorpusOperatorEngine(self.settings)
        return engine.build_report(tf, generate_charts=False).model_dump(mode="json")

    def get_operator_patterns(
        self, player_id: str, filters: TacticalFilters | None = None
    ) -> dict[str, Any]:
        tf = (filters or TacticalFilters()).model_copy(update={"player_id": player_id})
        engine = CorpusOperatorEngine(self.settings)
        pats, vulns = engine.patterns_and_vulnerabilities(tf)
        return {
            "player_id": player_id,
            "patterns": [p.model_dump(mode="json") for p in pats],
            "vulnerabilities": [v.model_dump(mode="json") for v in vulns],
        }

    def compare_entities(
        self,
        entity_a: str,
        entity_b: str,
        metrics: list[str] | None = None,
        filters: TacticalFilters | None = None,
    ) -> dict[str, Any]:
        engine = CorpusTacticalEngine(self.settings)
        try:
            comp = engine.compare_teams(entity_a, entity_b, filters=filters or TacticalFilters())
            payload = comp.model_dump(mode="json")
            if metrics:
                payload["requested_metrics"] = metrics
            return payload
        finally:
            engine.close()

    def get_historical_evidence(self, evidence_id: str) -> dict[str, Any]:
        records = self.store.get_evidence(evidence_id)
        return {
            "evidence_id": evidence_id,
            "found": len(records),
            "records": [r.model_dump(mode="json") for r in records],
        }

    def get_metric_definition(self, metric_id: str) -> dict[str, Any]:
        ctx = self.retriever.search(
            f"metric definition {metric_id}",
            filters=RetrievalFilter(source_ids=["domain_valorant"]),
            top_k=3,
        )
        return {
            "metric_id": metric_id,
            "matches": [h.model_dump(mode="json") for h in ctx.hits],
            "limitations": ctx.limitations,
        }

    def get_model_information(self, model_id: str) -> dict[str, Any]:
        registry = CorpusMLService(self.settings).registry
        try:
            card = registry.load_card(model_id)
            promo = evaluate_promotion_eligibility(self.settings, model_id=model_id, apply=False)
            return {
                "card": card.model_dump(mode="json"),
                "promotion_status": promo.model_dump(mode="json"),
            }
        except StratXError as exc:
            return {"status": "UNAVAILABLE", "model_id": model_id, "detail": str(exc)}

    def get_approved_prediction(
        self,
        task: str,
        inputs: dict[str, Any],
    ) -> dict[str, Any]:
        model_id = str(inputs["model_id"]) if inputs.get("model_id") else None
        if model_id is None:
            reg = CorpusMLService(self.settings).registry
            for card in reg.list_cards():
                if (
                    card.prediction_task == task
                    and card.lifecycle_state == "APPROVED_FOR_INFERENCE"
                ):
                    model_id = card.model_id
                    break
        pred = predict_standardized(
            self.settings,
            task=task,
            target_id=str(inputs["target_id"]) if inputs.get("target_id") else None,
            feature_payload=inputs.get("feature_payload"),
            model_id=model_id,
            require_approved=True,
        )
        return pred.model_dump(mode="json")

    def verify_claim(self, claim: str, evidence: list[EvidenceContract]) -> dict[str, Any]:
        return verify_claim_against_evidence(claim, evidence)

    def build_grounded_context(
        self, query: str, evidence: list[EvidenceContract] | None = None
    ) -> dict[str, Any]:
        ctx = self.retriever.search(query, top_k=6)
        if evidence:
            ctx.evidence_contracts.extend(evidence)
        return ctx.model_dump(mode="json")
