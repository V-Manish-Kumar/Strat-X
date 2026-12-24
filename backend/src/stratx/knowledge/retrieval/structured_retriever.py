"""Allowlisted, parameterized structured retrieval over deterministic engines and ML inference."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from stratx.core.config import Settings
from stratx.intelligence.operator.corpus_operator import CorpusOperatorEngine
from stratx.intelligence.specialized.interactions import CorpusInteractionEngine
from stratx.intelligence.tactical.corpus_engine import CorpusTacticalEngine
from stratx.intelligence.tactical.corpus_patterns import build_corpus_scouting_report
from stratx.intelligence.tactical.models import TacticalFilters
from stratx.intelligence.utility.corpus_utility import CorpusUtilityEngine
from stratx.knowledge.schemas import EvidenceContract, ParsedQuery, RetrievalFilter
from stratx.ml.inference import predict_standardized
from stratx.storage.analytical import resolve_analytical_paths

_SERIES_RE = re.compile(r"\b(\d{7})\b")


class StructuredAnalyticalRetriever:
    """Zero-raw-SQL, typed interface bridging analytical engines and approved ML inference."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def has_stl_corpus(self) -> bool:
        paths = resolve_analytical_paths(self.settings)
        return paths.duckdb_path.is_file()

    def _to_tactical_filters(self, flt: RetrievalFilter) -> TacticalFilters:
        ends_before = None
        if flt.as_of_date:
            try:
                ends_before = datetime.fromisoformat(flt.as_of_date.replace("Z", "+00:00"))
            except ValueError:
                ends_before = None
        return TacticalFilters(
            team_id=flt.team_ids[0] if flt.team_ids else None,
            opponent_id=flt.team_ids[1] if len(flt.team_ids) > 1 else None,
            player_id=flt.player_ids[0] if flt.player_ids else None,
            map_id=flt.map_ids[0] if flt.map_ids else None,
            side=flt.side,  # type: ignore[arg-type]
            patch=flt.game_patch,
            ends_before=ends_before,
        )

    def retrieve_for_query(
        self, parsed: ParsedQuery
    ) -> tuple[list[dict[str, Any]], list[EvidenceContract]]:
        """Execute allowlisted analytical queries and live approved ML calls matching intent."""
        results: list[dict[str, Any]] = []
        evidence: list[EvidenceContract] = []
        if "HACKATHON_RESTRICTED_LOCAL_ONLY" not in parsed.filters.allowed_access:
            return results, evidence
        if parsed.unsupported_reason or not self.has_stl_corpus():
            return results, evidence

        tf = self._to_tactical_filters(parsed.filters)

        if tf.team_id and parsed.intent in {
            "tactical_scouting",
            "statistical_comparison",
            "mixed_analytical",
            "team_analysis",
            "historical_evidence",
        }:
            engine = CorpusTacticalEngine(self.settings)
            try:
                rep = build_corpus_scouting_report(
                    engine, tf, include_charts=False, include_predictions=False
                )
                ov = rep.team_overview
                m_map = {m.name: m for m in ov.metrics}

                def _mv(name: str) -> float | None:
                    metric = m_map.get(name)
                    if metric is not None and metric.value is not None:
                        return round(metric.value, 4)
                    return None

                series_rate = (
                    round(ov.series_won / ov.series_played, 4) if ov.series_played else None
                )
                recent_sids = [
                    str(rs["series_id"])
                    for rs in ov.recent_series
                    if rs.get("series_id") is not None
                ]
                facts = {
                    "team_id": ov.team_id,
                    "team_name": ov.team_name,
                    "series_wins": ov.series_won,
                    "series_played": ov.series_played,
                    "series_win_rate": series_rate,
                    "attack_win_rate": _mv("attack_round_win_rate"),
                    "defence_win_rate": _mv("defence_round_win_rate"),
                    "opening_duel_win_rate": _mv("opening_duel_win_rate"),
                    "weaknesses": [
                        {
                            "metric": w.metric_name,
                            "classification": w.classification,
                            "q": w.adjusted_p_value,
                        }
                        for w in rep.weaknesses[:5]
                    ],
                }
                results.append(
                    {
                        "operation": "tactical_team_scouting",
                        "source_id": "tactical_scouting",
                        "facts": facts,
                        "limitations": list(rep.limitations),
                    }
                )
                evidence.append(
                    EvidenceContract(
                        evidence_id=f"struct:tactical:{ov.team_id}",
                        document_id=f"tac:team:{ov.team_id}",
                        source_id="tactical_scouting",
                        source_category="tactical_analytics",
                        dataset_version=rep.dataset_commit_sha,
                        series_id=recent_sids[0] if recent_sids else None,
                        event_references=[f"series:{s}" for s in recent_sids[:10]],
                        calculation_methodology="CorpusTacticalEngine Wilson + DEFF/FDR",
                        numerical_facts=facts,
                        sample_size=ov.series_played,
                        coverage=f"{ov.games_played} games",
                        source_authority="CorpusTacticalEngine v4.3 (GRID_STL_OFFICIAL)",
                        retrieval_method="structured_tactical_engine",
                        retrieval_relevance=1.0,
                        known_limitations=list(rep.limitations),
                    )
                )
            finally:
                engine.close()

        if (tf.team_id or tf.map_id or parsed.filters.ability_ids) and parsed.intent in {
            "utility_analysis",
            "mixed_analytical",
        }:
            u_engine = CorpusUtilityEngine(self.settings)
            ab_id = parsed.filters.ability_ids[0] if parsed.filters.ability_ids else None
            usage = u_engine.usage_and_timing(tf, ability_id=ab_id)
            seqs = u_engine.sequences_and_coordination(tf, limit=8)
            facts = {
                "team_id": tf.team_id,
                "map_id": tf.map_id,
                "ability_id": ab_id,
                "total_casts": usage.total_casts,
                "eligible_round_count": usage.eligible_round_count,
                "casts_per_eligible_round": usage.casts_per_eligible_round,
                "pre_first_kill_casts": usage.pre_first_kill_casts,
                "top_abilities": [
                    {"ability_id": a.ability_id, "agent_id": a.agent_id, "casts": a.cast_count}
                    for a in usage.abilities[:5]
                ],
                "top_sequences": [
                    {
                        "sequence": (
                            f"{s.first_agent_id}:{s.first_ability_id}"
                            f"->{s.second_agent_id}:{s.second_ability_id}"
                        ),
                        "count": s.occurrences,
                        "classification": s.classification,
                    }
                    for s in seqs[:5]
                ],
            }
            results.append(
                {
                    "operation": "utility_usage_and_sequences",
                    "source_id": "utility_intelligence",
                    "facts": facts,
                    "limitations": list(usage.limitations),
                }
            )
            evidence.append(
                EvidenceContract(
                    evidence_id=f"struct:utility:{tf.team_id or 'all'}:{tf.map_id or 'all'}",
                    document_id=(
                        f"util:team:{tf.team_id}" if tf.team_id else "util:corpus:overview"
                    ),
                    source_id="utility_intelligence",
                    source_category="utility_intelligence",
                    dataset_version=usage.dataset_commit_sha,
                    calculation_methodology="CorpusUtilityEngine (activation_origin only)",
                    observation_category="ACTIVATION_ORIGIN",
                    numerical_facts=facts,
                    sample_size=usage.total_casts,
                    coverage=f"{usage.eligible_round_count} rounds",
                    source_authority="CorpusUtilityEngine v5.0 (GRID_STL_OFFICIAL)",
                    retrieval_method="structured_utility_engine",
                    retrieval_relevance=1.0,
                    known_limitations=list(usage.limitations),
                )
            )

        if (tf.team_id or tf.player_id) and parsed.intent in {
            "operator_profiling",
            "mixed_analytical",
            "player_analysis",
        }:
            op_engine = CorpusOperatorEngine(self.settings)
            ix_engine = CorpusInteractionEngine(self.settings)
            prof = op_engine.profile(tf)
            facts = {
                "team_id": tf.team_id,
                "player_id": tf.player_id,
                "kill_count": prof.kill_count,
                "damage_events": prof.damage_event_count,
                "damage_total": round(prof.damage_total, 1),
                "possession_count": prof.possession_count,
                "observation_categories": "POSSESSION (coords) & KILL/DAMAGE (0 coords)",
            }
            if tf.team_id:
                ix = ix_engine.analyze(tf)
                facts["interaction_rounds"] = ix.total_operator_possession_rounds
                facts["interaction_classification"] = "TEMPORAL_ROUND_ASSOCIATION_NOT_EFFECT"
            results.append(
                {
                    "operation": "operator_profile_and_interactions",
                    "source_id": "operator_intelligence",
                    "facts": facts,
                    "limitations": list(prof.limitations),
                }
            )
            evidence.append(
                EvidenceContract(
                    evidence_id=f"struct:operator:{tf.player_id or tf.team_id or 'all'}",
                    document_id=(
                        f"op:player:{tf.player_id}"
                        if tf.player_id
                        else f"op:team:{tf.team_id or 'corpus'}"
                    ),
                    source_id="operator_intelligence",
                    source_category="operator_intelligence",
                    dataset_version=prof.dataset_commit_sha,
                    calculation_methodology="CorpusOperatorEngine separating POSSESSION vs KILL",
                    observation_category="POSSESSION_AND_KILL",
                    numerical_facts=facts,
                    sample_size=prof.possession_count,
                    source_authority="CorpusOperatorEngine v5.0 (GRID_STL_OFFICIAL)",
                    retrieval_method="structured_operator_engine",
                    retrieval_relevance=1.0,
                    known_limitations=list(prof.limitations),
                )
            )

        if parsed.intent in {"ml_prediction", "model_explanation", "mixed_analytical"}:
            sm = _SERIES_RE.search(parsed.raw_query)
            task_name = "round" if "round" in parsed.raw_query.lower() else "series"
            if sm and task_name == "series":
                from stratx.ml.corpus_service import CorpusMLService

                approved_mid: str | None = None
                for card in CorpusMLService(self.settings).registry.list_cards():
                    if (
                        card.prediction_task == "series"
                        and card.lifecycle_state == "APPROVED_FOR_INFERENCE"
                    ):
                        approved_mid = card.model_id
                        break
                pred = predict_standardized(
                    self.settings,
                    model_id=approved_mid,
                    task="series",
                    target_id=sm.group(1),
                    require_approved=True,
                )
                p_dump = pred.model_dump(mode="json")
                results.append(
                    {
                        "operation": "approved_ml_prediction",
                        "source_id": "ml_intelligence",
                        "facts": {
                            "model_id": pred.model_id,
                            "model_version": pred.model_version,
                            "promotion_status": pred.promotion_status,
                            "availability_status": pred.availability_status,
                            "predicted_class": pred.predicted_class,
                            "predicted_probabilities": pred.predicted_probabilities,
                            "calibration_status": pred.calibration_status,
                            "data_completeness": pred.data_completeness,
                        },
                        "limitations": list(pred.known_limitations),
                    }
                )
                evidence.append(
                    EvidenceContract(
                        evidence_id=f"pred:{pred.prediction_id}",
                        document_id=f"ml:card:{pred.model_id}",
                        source_id="ml_intelligence",
                        source_category="machine_learning_predictions",
                        model_version=pred.model_version,
                        series_id=sm.group(1),
                        numerical_facts=p_dump.get("predicted_probabilities", {}),
                        coverage=f"completeness={pred.data_completeness}",
                        source_authority=f"Approved Model {pred.model_id}",
                        retrieval_method="live_approved_ml_inference",
                        retrieval_relevance=1.0,
                        known_limitations=list(pred.known_limitations),
                    )
                )

        return results, evidence
