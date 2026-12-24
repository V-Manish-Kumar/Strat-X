"""Deterministic Operator profiling over companion JSON and full-corpus DuckDB/Parquet."""

from stratx.intelligence.operator.corpus_operator import CorpusOperatorEngine
from stratx.intelligence.operator.engine import OperatorEngine
from stratx.intelligence.operator.weapon_registry import (
    CanonicalWeaponSpec,
    classify_canonical_weapon,
    list_canonical_weapons,
)

__all__ = [
    "CanonicalWeaponSpec",
    "CorpusOperatorEngine",
    "OperatorEngine",
    "classify_canonical_weapon",
    "list_canonical_weapons",
]
