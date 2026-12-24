"""Comprehensive per-series and corpus-wide data quality validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from stratx.ingestion.stl_dataset.ability_supplement import StlSupplementResult
from stratx.ingestion.stl_dataset.catalog import StlCatalog, StlSeriesIndexEntry
from stratx.ingestion.stl_dataset.event_parser import ReconstructedSeries


class QualityStatus(StrEnum):
    """Explicit data quality outcome classifications."""

    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNVERIFIED = "UNVERIFIED"


@dataclass(frozen=True)
class QualityCheckResult:
    """One named quality verification check."""

    check_name: str
    status: QualityStatus
    detail: str


@dataclass(frozen=True)
class SeriesQualityReport:
    """Quality classification, accounting checks, and exclusion flags for one series."""

    series_id: str
    overall_status: QualityStatus
    eligible_for_analytics: bool
    checks: tuple[QualityCheckResult, ...]
    exclusion_reason: str | None = None
    supplement_accounted_match: bool = True
    cast_invariant_match: bool = True
    low_rate_fraction: float | None = None
    out_of_bounds_count: int = 0
    unknown_weapon_kills: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "overall_status": self.overall_status.value,
            "checks": [
                {
                    "check_name": c.check_name,
                    "status": c.status.value,
                    "detail": c.detail,
                }
                for c in self.checks
            ],
        }


def evaluate_series_quality(
    entry: StlSeriesIndexEntry,
    rec: ReconstructedSeries,
    supp: StlSupplementResult,
    *,
    catalog: StlCatalog | None = None,
) -> SeriesQualityReport:
    """Run structural, referential, temporal, spatial, combat, and outcome quality checks."""
    checks: list[QualityCheckResult] = []
    exclusion_reason: str | None = None

    # 1. Structural check
    if rec.series is None or not rec.matches or not rec.rounds:
        checks.append(
            QualityCheckResult(
                "structural",
                QualityStatus.FAIL,
                f"no complete valid matches/rounds reconstructed "
                f"(valid_sessions={rec.valid_sessions}, "
                f"invalid_sessions={rec.invalid_sessions})",
            )
        )
        exclusion_reason = (
            "invalid_session_only"
            if rec.valid_sessions == 0 and rec.invalid_sessions > 0
            else "no_complete_matches_reconstructed"
        )
    else:
        checks.append(
            QualityCheckResult(
                "structural",
                QualityStatus.PASS,
                f"{len(rec.matches)} matches, {len(rec.rounds)} rounds, "
                f"{len(rec.combat_events)} events",
            )
        )

    # 2. Referential & metadata reconciliation
    if catalog is not None and rec.matches:
        meta_valid = [
            gm
            for gm in catalog.games_for_series(entry.series_id)
            if gm.session_valid and gm.finished
        ]
        meta_ids = {gm.game_id for gm in meta_valid}
        rec_ids = {m.id for m in rec.matches}
        if meta_ids and meta_ids != rec_ids:
            checks.append(
                QualityCheckResult(
                    "referential_metadata",
                    QualityStatus.WARNING,
                    f"reconstructed game IDs ({len(rec_ids)}) differ from "
                    f"meta/games.csv ({len(meta_ids)})",
                )
            )
        else:
            checks.append(
                QualityCheckResult(
                    "referential_metadata",
                    QualityStatus.PASS,
                    f"matched {len(rec_ids)} valid game IDs against metadata",
                )
            )
    elif rec.matches:
        checks.append(
            QualityCheckResult(
                "referential_metadata",
                QualityStatus.UNVERIFIED,
                "catalog not provided for metadata cross-check",
            )
        )
    else:
        checks.append(
            QualityCheckResult(
                "referential_metadata",
                QualityStatus.NOT_APPLICABLE,
                "no valid matches reconstructed",
            )
        )

    # 3. Temporal check
    bad_rounds = [r.id for r in rec.rounds if r.ended_at < r.started_at]
    bad_matches = [
        m.id for m in rec.matches if m.starts_at and m.ends_at and m.ends_at < m.starts_at
    ]
    if bad_rounds or bad_matches:
        checks.append(
            QualityCheckResult(
                "temporal",
                QualityStatus.FAIL,
                f"inverted timestamps in {len(bad_rounds)} rounds, {len(bad_matches)} matches",
            )
        )
    elif not rec.rounds:
        checks.append(QualityCheckResult("temporal", QualityStatus.NOT_APPLICABLE, "no rounds"))
    else:
        checks.append(
            QualityCheckResult("temporal", QualityStatus.PASS, "all match/round intervals valid")
        )

    # 4. Spatial & cast accounting check
    accounted_ok = supp.supplement_records_accounted == supp.total_records
    cast_invariant_ok = (
        supp.total_unique_accepted_casts
        == supp.joined_grid_events + supp.grid_only_casts + supp.supplement_only_casts
    )
    low_rate_frac: float | None = None
    if entry.supplement_path is None:
        checks.append(
            QualityCheckResult(
                "spatial_supplement",
                QualityStatus.WARNING,
                f"no supplement file; {supp.grid_only_casts} GRID-only casts retained",
            )
        )
    elif not accounted_ok or not cast_invariant_ok:
        checks.append(
            QualityCheckResult(
                "spatial_supplement",
                QualityStatus.FAIL,
                f"cast accounting mismatch: total={supp.total_records}, "
                f"accounted={supp.supplement_records_accounted}",
            )
        )
    else:
        accepted_supp = supp.joined_grid_events + supp.supplement_only_casts
        low_rate_frac = (supp.low_rate_casts / accepted_supp) if accepted_supp > 0 else 0.0
        if supp.out_of_bounds_casts > 0 or supp.mismatched_in_grid > 0 or low_rate_frac > 0.5:
            checks.append(
                QualityCheckResult(
                    "spatial_supplement",
                    QualityStatus.WARNING,
                    f"low_rate={supp.low_rate_casts}/{accepted_supp}, "
                    f"out_of_bounds={supp.out_of_bounds_casts}, "
                    f"mismatched={supp.mismatched_in_grid}, "
                    f"unmatched_valid={supp.unmatched_in_grid}",
                )
            )
        else:
            checks.append(
                QualityCheckResult(
                    "spatial_supplement",
                    QualityStatus.PASS,
                    f"accepted={supp.total_unique_accepted_casts} "
                    f"(joined={supp.joined_grid_events}, grid_only={supp.grid_only_casts}, "
                    f"supp_only={supp.supplement_only_casts})",
                )
            )

    # 5. Combat & weapon attribution check
    kill_events = sum(1 for ce in rec.combat_events if ce.event_type.value == "KILL")
    confirmed_weapon_kills = sum(1 for wo in rec.weapon_observations if wo.kind.value == "KILL")
    unknown_weapon_kills = max(0, kill_events - confirmed_weapon_kills)
    if rec.unsupported_event_counts or rec.anomalies:
        checks.append(
            QualityCheckResult(
                "combat_weapons",
                QualityStatus.WARNING,
                f"kills={kill_events}, confirmed_weapon_kills={confirmed_weapon_kills}, "
                f"unsupported={len(rec.unsupported_event_counts)}, anomalies={len(rec.anomalies)}",
            )
        )
    elif not rec.combat_events:
        checks.append(
            QualityCheckResult("combat_weapons", QualityStatus.NOT_APPLICABLE, "no combat events")
        )
    else:
        checks.append(
            QualityCheckResult(
                "combat_weapons",
                QualityStatus.PASS,
                f"kills={kill_events}, confirmed_weapon_kills={confirmed_weapon_kills}, "
                f"dups={rec.duplicate_events}, reversals={rec.reversal_events}",
            )
        )

    # 6. Outcome check
    if rec.series is None:
        checks.append(
            QualityCheckResult("outcome", QualityStatus.FAIL, "series outcome unavailable")
        )
    elif not rec.series.completed:
        checks.append(
            QualityCheckResult(
                "outcome",
                QualityStatus.WARNING,
                "series incomplete (did not reach clinch map wins)",
            )
        )
    else:
        checks.append(
            QualityCheckResult(
                "outcome",
                QualityStatus.PASS,
                f"series winner {rec.series.winner_team_id} across {len(rec.matches)} matches",
            )
        )

    statuses = {c.status for c in checks}
    if QualityStatus.FAIL in statuses:
        overall = QualityStatus.FAIL
    elif QualityStatus.WARNING in statuses:
        overall = QualityStatus.WARNING
    else:
        overall = QualityStatus.PASS

    eligible = (
        overall is not QualityStatus.FAIL
        and rec.series is not None
        and len(rec.matches) > 0
        and len(rec.rounds) > 0
    )
    return SeriesQualityReport(
        series_id=entry.series_id,
        overall_status=overall,
        eligible_for_analytics=eligible,
        checks=tuple(checks),
        exclusion_reason=exclusion_reason,
        supplement_accounted_match=accounted_ok,
        cast_invariant_match=cast_invariant_ok,
        low_rate_fraction=round(low_rate_frac, 4) if low_rate_frac is not None else None,
        out_of_bounds_count=supp.out_of_bounds_casts,
        unknown_weapon_kills=unknown_weapon_kills,
    )
