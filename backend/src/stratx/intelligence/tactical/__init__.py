"""Deterministic tactical summaries over validated internal datasets and STL corpus."""

from stratx.intelligence.tactical.corpus_engine import CorpusTacticalEngine
from stratx.intelligence.tactical.corpus_patterns import (
    build_corpus_scouting_report,
    detect_corpus_patterns,
    detect_corpus_weaknesses,
)
from stratx.intelligence.tactical.engine import TacticalEngine
from stratx.intelligence.tactical.models import (
    CorpusScoutingReport,
    CorpusTeamOverview,
    TacticalFilters,
    TacticalProfile,
)

__all__ = [
    "CorpusScoutingReport",
    "CorpusTacticalEngine",
    "CorpusTeamOverview",
    "TacticalEngine",
    "TacticalFilters",
    "TacticalProfile",
    "build_corpus_scouting_report",
    "detect_corpus_patterns",
    "detect_corpus_weaknesses",
]
