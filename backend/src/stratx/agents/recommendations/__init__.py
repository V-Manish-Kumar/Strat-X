"""Evidence verification, conflict resolution, critic revision & report assembly."""

from __future__ import annotations

from stratx.agents.recommendations.verifier import (
    build_coaching_report,
    critic_revise,
    verify_evidence_and_conflicts,
)

__all__ = ["build_coaching_report", "critic_revise", "verify_evidence_and_conflicts"]
