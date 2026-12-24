"""Phase 4.3 Unified Tactical & Predictive Intelligence public exports."""

from stratx.intelligence.unified.contracts import (
    UNSUPPORTED_INTELLIGENCE_CAPABILITIES,
    ContradictionFinding,
    IntelligenceBenchmarkReport,
    IntelligenceCapabilityMatrix,
    IntelligenceRequestContext,
    IntelligenceUsefulnessEvaluation,
    MapPreparationItem,
    MatchPreparationBrief,
    NarrativeSummarySet,
    OpponentScoutingProfile,
    PlayerThreatProfile,
    PredictiveOutlook,
    ScenarioComparisonResult,
    UnifiedFinding,
    UnifiedRecommendation,
    UnifiedScoutingReport,
    UnifiedTeamProfile,
    assert_supported_intelligence_capability,
)
from stratx.intelligence.unified.evaluation import (
    benchmark_intelligence_workflows,
    evaluate_intelligence_usefulness,
)
from stratx.intelligence.unified.narratives import (
    render_unified_findings_csv,
    render_unified_markdown,
)
from stratx.intelligence.unified.service import UnifiedIntelligenceService

__all__ = [
    "ContradictionFinding",
    "IntelligenceBenchmarkReport",
    "IntelligenceCapabilityMatrix",
    "IntelligenceRequestContext",
    "IntelligenceUsefulnessEvaluation",
    "MapPreparationItem",
    "MatchPreparationBrief",
    "NarrativeSummarySet",
    "OpponentScoutingProfile",
    "PlayerThreatProfile",
    "PredictiveOutlook",
    "ScenarioComparisonResult",
    "UNSUPPORTED_INTELLIGENCE_CAPABILITIES",
    "UnifiedFinding",
    "UnifiedIntelligenceService",
    "UnifiedRecommendation",
    "UnifiedScoutingReport",
    "UnifiedTeamProfile",
    "assert_supported_intelligence_capability",
    "benchmark_intelligence_workflows",
    "evaluate_intelligence_usefulness",
    "render_unified_findings_csv",
    "render_unified_markdown",
]
