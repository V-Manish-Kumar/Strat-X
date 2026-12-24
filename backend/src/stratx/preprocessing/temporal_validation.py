"""Chronological grouped train/val/test splitting and automated leakage validation."""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from stratx.core.exceptions import DataValidationError
from stratx.preprocessing.feature_store import FEATURE_TABLES, FeatureStoreManager
from stratx.preprocessing.historical_features import ATTRIBUTION_VERSION, FEATURE_SCHEMA_VERSION

_FORBIDDEN_FEATURE_COLUMNS = {
    "target_team1_win",
    "target_team1_round_win",
    "winner_team_id",
    "team1_score",
    "team2_score",
    "completed",
    "target_ends_at",
}

_FORBIDDEN_PRE_SERIES_COLUMNS = {
    "map_id",
    "patch",
    "team1_comp_key",
    "team2_comp_key",
}

_FREEZE_END_ONLY_COLUMNS = {
    "team1_loadout_value",
    "team2_loadout_value",
    "loadout_diff",
    "team1_remaining_money",
    "team2_remaining_money",
    "money_diff",
    "team1_buy_category",
    "team2_buy_category",
    "economy_matchup_category",
    "is_anti_eco_t1",
    "is_anti_eco_t2",
    "economy_missing_flag",
}


@dataclass(frozen=True)
class ChronologicalSplitManifest:
    """Frozen series-grouped chronological train / validation / test partition manifest."""

    created_at: str
    dataset_commit_sha: str
    total_series: int
    train_series_ids: tuple[str, ...]
    validation_series_ids: tuple[str, ...]
    test_series_ids: tuple[str, ...]
    train_end_ts: str | None
    validation_start_ts: str | None
    validation_end_ts: str | None
    test_start_ts: str | None
    test_frozen_for_final_eval: bool = True

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["train_count"] = len(self.train_series_ids)
        payload["validation_count"] = len(self.validation_series_ids)
        payload["test_count"] = len(self.test_series_ids)
        return payload


@dataclass(frozen=True)
class LeakageCheckResult:
    """One deterministic leakage audit check."""

    check_name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class LeakageAuditReport:
    """Full automated leakage verification result across feature store and split manifest."""

    passed: bool
    checks: tuple[LeakageCheckResult, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [asdict(c) for c in self.checks],
        }


def build_chronological_splits(
    manager: FeatureStoreManager,
    *,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
) -> ChronologicalSplitManifest:
    """Create deterministic, series-grouped chronological ~70/15/15 splits."""
    rows = manager.load_series_features()
    if len(rows) < 3:
        raise DataValidationError(
            f"At least 3 completed series required for chronological 3-way split; got {len(rows)}"
        )
    rows.sort(key=lambda r: (r["target_starts_at"], str(r["series_id"])))
    total = len(rows)
    train_end_idx = max(1, int(total * train_fraction))
    val_end_idx = max(train_end_idx + 1, int(total * (train_fraction + val_fraction)))
    if val_end_idx >= total:
        val_end_idx = total - 1
        if train_end_idx >= val_end_idx:
            train_end_idx = max(1, val_end_idx - 1)

    # Align split boundaries so ties at identical timestamps stay together chronologically.
    while (
        train_end_idx < val_end_idx - 1
        and rows[train_end_idx]["target_starts_at"] == rows[train_end_idx - 1]["target_starts_at"]
    ):
        train_end_idx += 1
    while (
        val_end_idx < total - 1
        and rows[val_end_idx]["target_starts_at"] == rows[val_end_idx - 1]["target_starts_at"]
    ):
        val_end_idx += 1

    train_rows = rows[:train_end_idx]
    val_rows = rows[train_end_idx:val_end_idx]
    test_rows = rows[val_end_idx:]

    commit_sha = str(rows[0].get("dataset_commit_sha") or "unknown")
    manifest = ChronologicalSplitManifest(
        created_at=datetime.now(UTC).isoformat(),
        dataset_commit_sha=commit_sha,
        total_series=total,
        train_series_ids=tuple(str(r["series_id"]) for r in train_rows),
        validation_series_ids=tuple(str(r["series_id"]) for r in val_rows),
        test_series_ids=tuple(str(r["series_id"]) for r in test_rows),
        train_end_ts=train_rows[-1]["target_starts_at"].isoformat() if train_rows else None,
        validation_start_ts=val_rows[0]["target_starts_at"].isoformat() if val_rows else None,
        validation_end_ts=val_rows[-1]["target_starts_at"].isoformat() if val_rows else None,
        test_start_ts=test_rows[0]["target_starts_at"].isoformat() if test_rows else None,
        test_frozen_for_final_eval=True,
    )
    split_path = split_manifest_path(manager.paths.features_dir)
    tmp = split_path.with_name(f".split_manifest.json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(manifest.as_dict(), indent=2), encoding="utf-8")
    os.replace(tmp, split_path)
    return manifest


def split_manifest_path(features_dir: Path) -> Path:
    return features_dir / "split_manifest.json"


def load_chronological_splits(features_dir: Path) -> ChronologicalSplitManifest | None:
    """Load persisted chronological split manifest if available."""
    path = split_manifest_path(features_dir)
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ChronologicalSplitManifest(
        created_at=str(raw["created_at"]),
        dataset_commit_sha=str(raw["dataset_commit_sha"]),
        total_series=int(raw["total_series"]),
        train_series_ids=tuple(str(x) for x in raw["train_series_ids"]),
        validation_series_ids=tuple(str(x) for x in raw["validation_series_ids"]),
        test_series_ids=tuple(str(x) for x in raw["test_series_ids"]),
        train_end_ts=raw.get("train_end_ts"),
        validation_start_ts=raw.get("validation_start_ts"),
        validation_end_ts=raw.get("validation_end_ts"),
        test_start_ts=raw.get("test_start_ts"),
        test_frozen_for_final_eval=bool(raw.get("test_frozen_for_final_eval", True)),
    )


def _load_optional_feature_rows(
    features_dir: Path,
    table_name: str,
    *,
    columns: list[str] | None = None,
) -> list[dict[str, Any]]:
    path = features_dir / table_name / "features.parquet"
    if not path.is_file():
        return []
    return [dict(item) for item in pq.read_table(str(path), columns=columns).to_pylist()]


def run_leakage_audit(manager: FeatureStoreManager) -> LeakageAuditReport:
    """Run temporal, schema, cold-start, overlap, map, round, and split-isolation audits."""
    checks: list[LeakageCheckResult] = []
    rows = manager.load_series_features()
    if not rows:
        return LeakageAuditReport(
            passed=False,
            checks=(
                LeakageCheckResult(
                    "feature_store_non_empty",
                    False,
                    "series_features Parquet is empty or missing",
                ),
            ),
        )

    # 1. Check pre-series schema excludes post-match and post-veto fields.
    identifier_and_meta = {
        "feature_row_id",
        "series_id",
        "game_id",
        "round_id",
        "tournament_id",
        "map_id",
        "game_order",
        "patch",
        "round_number",
        "team_id",
        "team1_id",
        "team2_id",
        "team1_comp_key",
        "team2_comp_key",
        "target_starts_at",
        "target_ends_at",
        "season",
        "target_team1_win",
        "target_team1_round_win",
        "feature_context",
        "feature_schema_version",
        "dataset_commit_sha",
        "source_label",
    }
    series_cols = set(FEATURE_TABLES["series_features"].names)
    model_input_cols = series_cols - (identifier_and_meta - _FORBIDDEN_PRE_SERIES_COLUMNS)
    bad_cols = sorted(
        (model_input_cols & _FORBIDDEN_FEATURE_COLUMNS)
        | (model_input_cols & _FORBIDDEN_PRE_SERIES_COLUMNS)
    )
    checks.append(
        LeakageCheckResult(
            "pre_series_column_purity",
            not bad_cols,
            "all pre-series feature columns exclude outcomes and post-veto fields"
            if not bad_cols
            else f"forbidden pre-series feature columns found: {bad_cols}",
        )
    )

    # 2. Check map, round, freeze_end, utility, and operator feature tables exclude outcomes.
    bad_downstream: list[str] = []
    for table_name in (
        "map_features",
        "round_features",
        "freeze_end_features",
        "utility_features",
        "operator_features",
    ):
        cols = set(FEATURE_TABLES[table_name].names)
        input_cols = cols - {
            "feature_row_id",
            "series_id",
            "game_id",
            "round_id",
            "tournament_id",
            "map_id",
            "game_order",
            "patch",
            "round_number",
            "team_id",
            "team1_id",
            "team2_id",
            "team1_side",
            "is_pistol",
            "team1_comp_key",
            "team2_comp_key",
            "target_starts_at",
            "season",
            "target_team1_win",
            "target_team1_round_win",
            "feature_context",
            "feature_schema_version",
            "dataset_commit_sha",
            "source_label",
        }
        overlap_bad = sorted(input_cols & _FORBIDDEN_FEATURE_COLUMNS)
        if overlap_bad:
            bad_downstream.append(f"{table_name}:{overlap_bad}")
    checks.append(
        LeakageCheckResult(
            "map_and_round_column_purity",
            not bad_downstream,
            "map, round, utility, and operator schemas exclude target-derived outcome columns"
            if not bad_downstream
            else f"forbidden columns in downstream features: {bad_downstream}",
        )
    )

    # 3. Chronological ordering and cold-start invariant on earliest observation.
    ordered = sorted(rows, key=lambda r: (r["target_starts_at"], str(r["series_id"])))
    first = ordered[0]
    cold_start_ok = (
        first["team1_prior_series"] == 0
        and first["team2_prior_series"] == 0
        and first["team1_has_history"] is False
        and first["team2_has_history"] is False
        and first["team1_hist_series_win_rate"] is None
        and first["team2_hist_series_win_rate"] is None
        and first["team1_elo_before"] == 1500.0
        and first["team2_elo_before"] == 1500.0
    )
    checks.append(
        LeakageCheckResult(
            "cold_start_no_future_history",
            cold_start_ok,
            f"earliest series {first['series_id']} has zero prior history, "
            "null rates, and 1500 Elo",
        )
    )

    # 4. Missing-history invariant: whenever prior_series == 0, hist_win_rate must be None.
    invalid_missing = [
        str(r["series_id"])
        for r in ordered
        if (r["team1_prior_series"] == 0 and r["team1_hist_series_win_rate"] is not None)
        or (r["team2_prior_series"] == 0 and r["team2_hist_series_win_rate"] is not None)
        or (r["team1_prior_series"] == 0 and r["team1_hist_roster_stability"] is not None)
        or (r["team2_prior_series"] == 0 and r["team2_hist_roster_stability"] is not None)
    ]
    checks.append(
        LeakageCheckResult(
            "zero_history_null_rate_invariant",
            not invalid_missing,
            "all zero-history rows keep null win/stability rates rather than imputing zeros"
            if not invalid_missing
            else f"non-null win/stability rates with zero history in {len(invalid_missing)} rows",
        )
    )

    # 5. Historical roster availability guard: cold-start teams never leak current lineup stats.
    invalid_rosters = [
        str(r["series_id"])
        for r in ordered
        if (
            r["team1_prior_series"] == 0
            and (
                r["team1_players_with_history_frac"] != 0.0
                or r["team1_player_kd_avg"] is not None
                or r["team1_player_dpr_avg"] is not None
            )
        )
        or (
            r["team2_prior_series"] == 0
            and (
                r["team2_players_with_history_frac"] != 0.0
                or r["team2_player_kd_avg"] is not None
                or r["team2_player_dpr_avg"] is not None
            )
        )
    ]
    checks.append(
        LeakageCheckResult(
            "historical_roster_availability_guard",
            not invalid_rosters,
            "cold-start teams strictly yield zero prior roster history "
            "without leaking current lineup"
            if not invalid_rosters
            else f"current roster stats leaked on zero-history teams: {invalid_rosters[:5]}",
        )
    )

    # 6. Overlapping-match boundary guard: prior_series <= strictly ended series before start.
    team_ends: dict[str, list[datetime]] = defaultdict(list)
    overlap_violations: list[str] = []
    for r in ordered:
        start_ts = r["target_starts_at"]
        end_ts = r["target_ends_at"]
        if end_ts < start_ts:
            overlap_violations.append(f"{r['series_id']}:end<start")
        for team_col, prior_col in (
            ("team1_id", "team1_prior_series"),
            ("team2_id", "team2_prior_series"),
        ):
            tid = str(r[team_col])
            strictly_finished_before = sum(1 for e in team_ends[tid] if e < start_ts)
            if int(r[prior_col]) > strictly_finished_before:
                overlap_violations.append(
                    f"{r['series_id']}:{tid}({r[prior_col]}>{strictly_finished_before})"
                )
            team_ends[tid].append(end_ts)
    checks.append(
        LeakageCheckResult(
            "overlapping_match_boundary_guard",
            not overlap_violations,
            "no series includes concurrent or unfinished overlapping series in prior counts"
            if not overlap_violations
            else f"overlapping match leakage detected: {overlap_violations[:5]}",
        )
    )

    # 7. Map-level cold-start and zero-prior null rate audit.
    map_rows = _load_optional_feature_rows(
        manager.paths.features_dir,
        "map_features",
        columns=[
            "game_id",
            "team1_map_prior_games",
            "team1_map_win_rate",
            "team2_map_prior_games",
            "team2_map_win_rate",
            "team1_patch_prior_games",
            "team1_patch_win_rate",
            "team2_patch_prior_games",
            "team2_patch_win_rate",
            "team1_comp_prior_games",
            "team1_comp_win_rate",
            "team2_comp_prior_games",
            "team2_comp_win_rate",
        ],
    )
    map_bad = [
        str(r.get("game_id"))
        for r in map_rows
        if (r.get("team1_map_prior_games") == 0 and r.get("team1_map_win_rate") is not None)
        or (r.get("team2_map_prior_games") == 0 and r.get("team2_map_win_rate") is not None)
        or (r.get("team1_patch_prior_games") == 0 and r.get("team1_patch_win_rate") is not None)
        or (r.get("team2_patch_prior_games") == 0 and r.get("team2_patch_win_rate") is not None)
        or (r.get("team1_comp_prior_games") == 0 and r.get("team1_comp_win_rate") is not None)
        or (r.get("team2_comp_prior_games") == 0 and r.get("team2_comp_win_rate") is not None)
    ]
    checks.append(
        LeakageCheckResult(
            "map_feature_cold_start_invariant",
            bool(map_rows) and not map_bad,
            f"checked {len(map_rows)} map rows; zero-prior map/patch/comp rates remain null"
            if map_rows and not map_bad
            else f"map feature cold-start failure (rows={len(map_rows)}, bad={map_bad[:5]})",
        )
    )

    # 8. Round-level pre-round score progression audit (target round outcome cannot precede itself).
    round_rows = _load_optional_feature_rows(
        manager.paths.features_dir,
        "round_features",
        columns=[
            "game_id",
            "round_number",
            "team1_score_before",
            "team2_score_before",
            "score_diff_before",
            "target_team1_round_win",
        ],
    )
    rounds_by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in round_rows:
        rounds_by_game[str(r["game_id"])].append(r)
    round_bad: list[str] = []
    for gid, grs in rounds_by_game.items():
        grs_sorted = sorted(grs, key=lambda item: int(item["round_number"]))
        exp_t1, exp_t2 = 0, 0
        for rr in grs_sorted:
            if (
                int(rr["team1_score_before"]) != exp_t1
                or int(rr["team2_score_before"]) != exp_t2
                or int(rr["score_diff_before"]) != (exp_t1 - exp_t2)
            ):
                round_bad.append(f"{gid}:r{rr['round_number']}")
                break
            if int(rr["target_team1_round_win"]) == 1:
                exp_t1 += 1
            else:
                exp_t2 += 1
    checks.append(
        LeakageCheckResult(
            "round_feature_causal_score_progression",
            bool(round_rows) and not round_bad,
            f"checked {len(round_rows)} round rows across {len(rounds_by_game)} games; "
            "pre-round scores strictly precede target round outcome"
            if round_rows and not round_bad
            else f"round progression mismatch (rows={len(round_rows)}, bad={round_bad[:5]})",
        )
    )

    # 9-10. Split isolation & chronological boundary checks.
    split_manifest = load_chronological_splits(manager.paths.features_dir)
    if split_manifest is None:
        checks.append(
            LeakageCheckResult(
                "split_manifest_present",
                False,
                "split_manifest.json not yet generated",
            )
        )
    else:
        s_train = set(split_manifest.train_series_ids)
        s_val = set(split_manifest.validation_series_ids)
        s_test = set(split_manifest.test_series_ids)
        overlap = (s_train & s_val) | (s_train & s_test) | (s_val & s_test)
        checks.append(
            LeakageCheckResult(
                "series_group_disjoint_splits",
                not overlap and bool(split_manifest.test_frozen_for_final_eval),
                "train, validation, and frozen test splits share zero series_ids"
                if not overlap
                else f"overlapping series IDs across splits: {sorted(overlap)[:5]}",
            )
        )
        by_id = {str(r["series_id"]): r for r in ordered}
        train_max = max(by_id[s]["target_starts_at"] for s in s_train if s in by_id)
        val_min = min(by_id[s]["target_starts_at"] for s in s_val if s in by_id)
        val_max = max(by_id[s]["target_starts_at"] for s in s_val if s in by_id)
        test_min = min(by_id[s]["target_starts_at"] for s in s_test if s in by_id)
        chrono_ok = train_max <= val_min and val_max <= test_min
        checks.append(
            LeakageCheckResult(
                "chronological_split_monotonicity",
                chrono_ok,
                f"train_max={train_max.isoformat()} <= val=[{val_min.isoformat()}.."
                f"{val_max.isoformat()}] <= test_min={test_min.isoformat()}",
            )
        )

    # 11. Freeze-end isolation guard: current-round economy must not leak into earlier contexts.
    early_econ_leaks: list[str] = []
    for early_table in ("series_features", "map_features", "round_features"):
        cols = set(FEATURE_TABLES[early_table].names)
        leaked = sorted(cols & _FREEZE_END_ONLY_COLUMNS)
        if leaked:
            early_econ_leaks.append(f"{early_table}:{leaked}")
    checks.append(
        LeakageCheckResult(
            "freeze_end_isolation_from_earlier_contexts",
            not early_econ_leaks,
            "series, map, and pre-round schemas contain zero current-round freeze-end economy cols"
            if not early_econ_leaks
            else f"freeze-end economy leaked into earlier contexts: {early_econ_leaks}",
        )
    )

    # 12. Within-series map score monotonicity: prev_maps wins must strictly precede game_order.
    map_order_rows = _load_optional_feature_rows(
        manager.paths.features_dir,
        "map_features",
        columns=[
            "game_id",
            "series_id",
            "game_order",
            "prev_maps_in_series_t1_wins",
            "prev_maps_in_series_t2_wins",
            "target_team1_win",
        ],
    )
    by_series_maps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for mr in map_order_rows:
        by_series_maps[str(mr["series_id"])].append(mr)
    map_order_bad: list[str] = []
    for _msid, mlist in by_series_maps.items():
        mlist_s = sorted(mlist, key=lambda x: int(x["game_order"]))
        w1, w2 = 0, 0
        for mr in mlist_s:
            if (
                int(mr.get("prev_maps_in_series_t1_wins") or 0) != w1
                or int(mr.get("prev_maps_in_series_t2_wins") or 0) != w2
                or (w1 + w2) >= int(mr["game_order"])
            ):
                map_order_bad.append(str(mr["game_id"]))
                break
            if int(mr["target_team1_win"]) == 1:
                w1 += 1
            else:
                w2 += 1
    checks.append(
        LeakageCheckResult(
            "within_series_map_order_monotonicity",
            bool(map_order_rows) and not map_order_bad,
            f"checked {len(map_order_rows)} map rows; prior in-series scores precede target game"
            if map_order_rows and not map_order_bad
            else f"within-series map score mismatch: {map_order_bad[:5]}",
        )
    )

    # 13. Round previous-outcome causality: round 1 prev_round_t1_won must be None.
    round_prev_rows = _load_optional_feature_rows(
        manager.paths.features_dir,
        "round_features",
        columns=[
            "game_id",
            "round_number",
            "prev_round_t1_won",
            "prev_round_loadout_diff",
            "target_team1_round_win",
        ],
    )
    rprev_by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rr in round_prev_rows:
        rprev_by_game[str(rr["game_id"])].append(rr)
    rprev_bad: list[str] = []
    for gid, grs in rprev_by_game.items():
        grs_s = sorted(grs, key=lambda x: int(x["round_number"]))
        expected_prev: int | None = None
        for idx, rr in enumerate(grs_s):
            if idx == 0 and (
                rr.get("prev_round_t1_won") is not None
                or rr.get("prev_round_loadout_diff") is not None
            ):
                rprev_bad.append(f"{gid}:r{rr['round_number']}:round1_not_null")
                break
            if idx > 0 and rr.get("prev_round_t1_won") != expected_prev:
                rprev_bad.append(f"{gid}:r{rr['round_number']}:prev_mismatch")
                break
            expected_prev = int(rr["target_team1_round_win"])
    checks.append(
        LeakageCheckResult(
            "round_prev_outcome_causality",
            bool(round_prev_rows) and not rprev_bad,
            f"checked {len(round_prev_rows)} rounds; round-1 lags null & lagged outcomes causal"
            if round_prev_rows and not rprev_bad
            else f"round previous-outcome causality failed: {rprev_bad[:5]}",
        )
    )

    # 14. Attribution version & checksum integrity across manifest and Parquet shards.
    manifest = manager.inventory().get("manifest") or {}
    checksums = manifest.get("artifact_sha256_by_table") or {}
    checksum_mismatches: list[str] = []
    for tname, expected_sha in checksums.items():
        pfile = manager.paths.features_dir / tname / "features.parquet"
        if not pfile.is_file():
            checksum_mismatches.append(f"{tname}:missing")
            continue
        actual = hashlib.sha256(pfile.read_bytes()).hexdigest()
        if actual != expected_sha:
            checksum_mismatches.append(f"{tname}:sha_mismatch")
    attr_ok = (
        manifest.get("attribution_version") == ATTRIBUTION_VERSION
        and manifest.get("feature_schema_version") == FEATURE_SCHEMA_VERSION
        and bool(checksums)
        and not checksum_mismatches
    )
    checks.append(
        LeakageCheckResult(
            "attribution_and_checksum_integrity",
            attr_ok,
            f"schema={manifest.get('feature_schema_version')}, "
            f"attribution={manifest.get('attribution_version')}, "
            f"verified {len(checksums)} Parquet table SHA-256 digests"
            if attr_ok
            else (
                "manifest/checksum mismatch: "
                f"{checksum_mismatches or manifest.get('attribution_version')}"
            ),
        )
    )

    return LeakageAuditReport(
        passed=all(c.passed for c in checks),
        checks=tuple(checks),
    )
