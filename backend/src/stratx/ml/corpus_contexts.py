"""Explicit prediction contexts, feature groups, and chronological split loaders."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from stratx.core.exceptions import DataValidationError
from stratx.preprocessing.feature_store import FeatureStoreManager
from stratx.preprocessing.temporal_validation import (
    ChronologicalSplitManifest,
    load_chronological_splits,
)

PredictionTask = Literal["series", "map", "round", "economy"]
PredictionContextName = Literal["PRE_SERIES", "PRE_MAP", "PRE_ROUND", "FREEZE_END", "IN_ROUND"]

TASK_TO_CONTEXT: dict[PredictionTask, PredictionContextName] = {
    "series": "PRE_SERIES",
    "map": "PRE_MAP",
    "round": "PRE_ROUND",
    "economy": "FREEZE_END",
}

TASK_TO_TABLE: dict[PredictionTask, str] = {
    "series": "series_features",
    "map": "map_features",
    "round": "round_features",
    "economy": "freeze_end_features",
}

TASK_TO_TARGET: dict[PredictionTask, str] = {
    "series": "target_team1_win",
    "map": "target_team1_win",
    "round": "target_team1_round_win",
    "economy": "target_team1_round_win",
}

CONTEXT_NUMERIC_FEATURES: dict[PredictionTask, tuple[str, ...]] = {
    "series": (
        "best_of",
        "team1_prior_series",
        "team2_prior_series",
        "team1_has_history",
        "team2_has_history",
        "team1_elo_before",
        "team2_elo_before",
        "diff_elo_before",
        "elo_expected_team1_win",
        "team1_hist_series_win_rate",
        "team2_hist_series_win_rate",
        "diff_hist_series_win_rate",
        "team1_last5_win_rate",
        "team2_last5_win_rate",
        "team1_last10_win_rate",
        "team2_last10_win_rate",
        "team1_last20_win_rate",
        "team2_last20_win_rate",
        "team1_hist_map_win_rate",
        "team2_hist_map_win_rate",
        "team1_hist_round_win_rate",
        "team2_hist_round_win_rate",
        "diff_hist_round_win_rate",
        "team1_hist_atk_win_rate",
        "team2_hist_atk_win_rate",
        "team1_hist_def_win_rate",
        "team2_hist_def_win_rate",
        "team1_hist_round_diff_per_game",
        "team2_hist_round_diff_per_game",
        "team1_hist_map_diff_per_series",
        "team2_hist_map_diff_per_series",
        "team1_opp_strength_elo",
        "team2_opp_strength_elo",
        "h2h_prior_series",
        "team1_h2h_win_rate",
        "team1_tourn_win_rate",
        "team2_tourn_win_rate",
        "team1_rest_hours",
        "team2_rest_hours",
        "team1_series_last30d",
        "team2_series_last30d",
        "team1_hist_roster_stability",
        "team2_hist_roster_stability",
        "team1_player_kd_avg",
        "team2_player_kd_avg",
        "team1_player_dpr_avg",
        "team2_player_dpr_avg",
        "team1_players_with_history_frac",
        "team2_players_with_history_frac",
        "team1_has_player_history",
        "team2_has_player_history",
        "team1_hist_pistol_win_rate",
        "team2_hist_pistol_win_rate",
        "team1_hist_overtime_win_rate",
        "team2_hist_overtime_win_rate",
        "team1_hist_fk_conversion_rate",
        "team2_hist_fk_conversion_rate",
        "team1_hist_fd_recovery_rate",
        "team2_hist_fd_recovery_rate",
        "team1_hist_post_plant_win_rate",
        "team2_hist_post_plant_win_rate",
        "team1_hist_traded_death_rate",
        "team2_hist_traded_death_rate",
        "team1_hist_avg_loadout",
        "team2_hist_avg_loadout",
        "team1_hist_full_buy_win_rate",
        "team2_hist_full_buy_win_rate",
        "team1_hist_casts_per_round",
        "team2_hist_casts_per_round",
        "team1_hist_op_kills_per_round",
        "team2_hist_op_kills_per_round",
        "team1_hist_op_poss_per_game",
        "team2_hist_op_poss_per_game",
        "team1_hist_warning_frac",
        "team2_hist_warning_frac",
        "team1_hist_low_rate_1hz_frac",
        "team2_hist_low_rate_1hz_frac",
        "team1_hist_unknown_weapon_frac",
        "team2_hist_unknown_weapon_frac",
    ),
    "map": (
        "game_order",
        "prev_maps_in_series_t1_wins",
        "prev_maps_in_series_t2_wins",
        "team1_elo_before",
        "team2_elo_before",
        "diff_elo_before",
        "team1_last5_win_rate",
        "team2_last5_win_rate",
        "team1_hist_round_win_rate",
        "team2_hist_round_win_rate",
        "team1_player_kd_avg",
        "team2_player_kd_avg",
        "team1_map_prior_games",
        "team1_map_win_rate",
        "team2_map_prior_games",
        "team2_map_win_rate",
        "team1_map_atk_win_rate",
        "team1_map_def_win_rate",
        "team2_map_atk_win_rate",
        "team2_map_def_win_rate",
        "h2h_map_prior_games",
        "team1_h2h_map_win_rate",
        "team1_patch_prior_games",
        "team1_patch_win_rate",
        "team2_patch_prior_games",
        "team2_patch_win_rate",
        "team1_comp_prior_games",
        "team1_comp_win_rate",
        "team2_comp_prior_games",
        "team2_comp_win_rate",
    ),
    "round": (
        "round_number",
        "is_pistol",
        "is_overtime",
        "team1_score_before",
        "team2_score_before",
        "score_diff_before",
        "prev_round_t1_won",
        "t1_win_streak",
        "prev_round_loadout_diff",
        "team1_elo_before",
        "team2_elo_before",
        "team1_hist_map_win_rate",
        "team2_hist_map_win_rate",
        "team1_hist_side_win_rate",
        "team2_hist_side_win_rate",
    ),
    "economy": (
        "round_number",
        "is_pistol",
        "is_overtime",
        "team1_score_before",
        "team2_score_before",
        "score_diff_before",
        "prev_round_t1_won",
        "t1_win_streak",
        "team1_elo_before",
        "team2_elo_before",
        "team1_hist_map_win_rate",
        "team2_hist_map_win_rate",
        "team1_hist_side_win_rate",
        "team2_hist_side_win_rate",
        "team1_loadout_value",
        "team2_loadout_value",
        "loadout_diff",
        "team1_remaining_money",
        "team2_remaining_money",
        "money_diff",
        "is_anti_eco_t1",
        "is_anti_eco_t2",
        "economy_missing_flag",
        "team1_hist_econ_tier_win_rate",
        "team2_hist_econ_tier_win_rate",
    ),
}

CONTEXT_CATEGORICAL_FEATURES: dict[PredictionTask, tuple[str, ...]] = {
    "series": (),
    "map": ("map_id",),
    "round": ("map_id", "team1_side"),
    "economy": (
        "map_id",
        "team1_side",
        "team1_buy_category",
        "team2_buy_category",
        "economy_matchup_category",
    ),
}

SERIES_FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "elo_strength": (
        "team1_elo_before",
        "team2_elo_before",
        "diff_elo_before",
        "elo_expected_team1_win",
        "team1_opp_strength_elo",
        "team2_opp_strength_elo",
    ),
    "recent_form": (
        "team1_hist_series_win_rate",
        "team2_hist_series_win_rate",
        "diff_hist_series_win_rate",
        "team1_last5_win_rate",
        "team2_last5_win_rate",
        "team1_last10_win_rate",
        "team2_last10_win_rate",
        "team1_last20_win_rate",
        "team2_last20_win_rate",
        "team1_h2h_win_rate",
        "team1_tourn_win_rate",
        "team2_tourn_win_rate",
    ),
    "map_side_history": (
        "team1_hist_map_win_rate",
        "team2_hist_map_win_rate",
        "team1_hist_round_win_rate",
        "team2_hist_round_win_rate",
        "diff_hist_round_win_rate",
        "team1_hist_atk_win_rate",
        "team2_hist_atk_win_rate",
        "team1_hist_def_win_rate",
        "team2_hist_def_win_rate",
        "team1_hist_round_diff_per_game",
        "team2_hist_round_diff_per_game",
        "team1_hist_map_diff_per_series",
        "team2_hist_map_diff_per_series",
    ),
    "player_roster": (
        "team1_hist_roster_stability",
        "team2_hist_roster_stability",
        "team1_player_kd_avg",
        "team2_player_kd_avg",
        "team1_player_dpr_avg",
        "team2_player_dpr_avg",
        "team1_players_with_history_frac",
        "team2_players_with_history_frac",
        "team1_has_player_history",
        "team2_has_player_history",
    ),
    "tactical_economy_util": (
        "team1_hist_pistol_win_rate",
        "team2_hist_pistol_win_rate",
        "team1_hist_overtime_win_rate",
        "team2_hist_overtime_win_rate",
        "team1_hist_fk_conversion_rate",
        "team2_hist_fk_conversion_rate",
        "team1_hist_fd_recovery_rate",
        "team2_hist_fd_recovery_rate",
        "team1_hist_post_plant_win_rate",
        "team2_hist_post_plant_win_rate",
        "team1_hist_traded_death_rate",
        "team2_hist_traded_death_rate",
        "team1_hist_avg_loadout",
        "team2_hist_avg_loadout",
        "team1_hist_full_buy_win_rate",
        "team2_hist_full_buy_win_rate",
        "team1_hist_casts_per_round",
        "team2_hist_casts_per_round",
        "team1_hist_op_kills_per_round",
        "team2_hist_op_kills_per_round",
        "team1_hist_op_poss_per_game",
        "team2_hist_op_poss_per_game",
    ),
    "temporal_quality": (
        "best_of",
        "team1_prior_series",
        "team2_prior_series",
        "team1_has_history",
        "team2_has_history",
        "team1_rest_hours",
        "team2_rest_hours",
        "team1_series_last30d",
        "team2_series_last30d",
        "team1_hist_warning_frac",
        "team2_hist_warning_frac",
        "team1_hist_low_rate_1hz_frac",
        "team2_hist_low_rate_1hz_frac",
        "team1_hist_unknown_weapon_frac",
        "team2_hist_unknown_weapon_frac",
    ),
}


@dataclass(frozen=True)
class ContextDatasetSplits:
    """Strict chronologically separated partitions for one prediction task."""

    task: PredictionTask
    context_name: PredictionContextName
    target_column: str
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    split_manifest: ChronologicalSplitManifest
    train_rows: tuple[dict[str, Any], ...]
    validation_rows: tuple[dict[str, Any], ...]
    test_rows: tuple[dict[str, Any], ...]


def assert_supported_context(context: str) -> PredictionTask:
    """Reject unsupported contexts like IN_ROUND clearly instead of guessing."""
    normalized = context.strip().upper()
    if normalized == "IN_ROUND":
        raise DataValidationError(
            "IN_ROUND prediction context is unsupported: STL feeds lack reliable uniform "
            "mid-round live state snapshots."
        )
    rev = {v: k for k, v in TASK_TO_CONTEXT.items()}
    if normalized in rev:
        return rev[normalized]
    lower = context.strip().lower()
    if lower in TASK_TO_CONTEXT:
        return lower
    raise DataValidationError(f"Unsupported prediction task/context: {context}")


def load_context_splits(
    manager: FeatureStoreManager,
    task: PredictionTask,
    *,
    include_test: bool = False,
    feature_override: tuple[str, ...] | None = None,
    categorical_override: tuple[str, ...] | None = None,
) -> ContextDatasetSplits:
    """Load context rows partitioned strictly by frozen series-grouped chronological split."""
    split_manifest = load_chronological_splits(manager.paths.features_dir)
    if split_manifest is None:
        raise DataValidationError(
            "split_manifest.json is missing; run `stratx features split` before ML workflows."
        )
    train_ids = set(split_manifest.train_series_ids)
    val_ids = set(split_manifest.validation_series_ids)
    test_ids = set(split_manifest.test_series_ids)
    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise DataValidationError("Split contamination detected across series partitions.")

    table_name = TASK_TO_TABLE[task]
    rows = manager.load_table_rows(table_name)
    if not rows:
        raise DataValidationError(f"Feature table {table_name} is empty or missing.")

    sort_key = {
        "series": lambda r: (r["target_starts_at"], str(r["series_id"])),
        "map": lambda r: (r["target_starts_at"], str(r["series_id"]), int(r["game_order"])),
        "round": lambda r: (
            r["target_starts_at"],
            str(r["series_id"]),
            str(r["game_id"]),
            int(r["round_number"]),
        ),
        "economy": lambda r: (
            r["target_starts_at"],
            str(r["series_id"]),
            str(r["game_id"]),
            int(r["round_number"]),
        ),
    }[task]
    rows.sort(key=sort_key)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    for row in rows:
        sid = str(row["series_id"])
        if sid in train_ids:
            train_rows.append(row)
        elif sid in val_ids:
            val_rows.append(row)
        elif sid in test_ids and include_test:
            test_rows.append(row)

    if not train_rows or not val_rows:
        raise DataValidationError(f"Empty train or validation partition for task {task}")

    return ContextDatasetSplits(
        task=task,
        context_name=TASK_TO_CONTEXT[task],
        target_column=TASK_TO_TARGET[task],
        numeric_features=feature_override or CONTEXT_NUMERIC_FEATURES[task],
        categorical_features=(
            categorical_override
            if categorical_override is not None
            else CONTEXT_CATEGORICAL_FEATURES[task]
        ),
        split_manifest=split_manifest,
        train_rows=tuple(train_rows),
        validation_rows=tuple(val_rows),
        test_rows=tuple(test_rows),
    )


def expanding_window_series_folds(
    rows: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    *,
    n_splits: int = 4,
    min_train_series: int = 120,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build deterministic expanding-window series-grouped CV indices strictly within `rows`."""
    ordered_series: list[str] = []
    seen: set[str] = set()
    for row in rows:
        sid = str(row["series_id"])
        if sid not in seen:
            seen.add(sid)
            ordered_series.append(sid)

    n_series = len(ordered_series)
    eff_min = min(min_train_series, max(10, n_series // 3))
    if n_series <= eff_min + 2:
        raise DataValidationError(f"Too few series ({n_series}) for expanding-window CV.")

    remaining = n_series - eff_min
    eff_splits = max(2, min(n_splits, remaining // 5 or 2))
    step = max(1, remaining // eff_splits)
    series_to_indices: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        series_to_indices.setdefault(str(row["series_id"]), []).append(idx)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(eff_splits):
        cut = eff_min + k * step
        nxt = n_series if k == eff_splits - 1 else min(n_series, cut + step)
        if cut >= n_series or cut >= nxt:
            break
        tr_sids = ordered_series[:cut]
        va_sids = ordered_series[cut:nxt]
        tr_idx = np.array([i for sid in tr_sids for i in series_to_indices[sid]], dtype=int)
        va_idx = np.array([i for sid in va_sids for i in series_to_indices[sid]], dtype=int)
        if len(tr_idx) > 0 and len(va_idx) > 0:
            folds.append((tr_idx, va_idx))
    return folds


def encode_design_matrix(
    rows: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    *,
    numeric_features: tuple[str, ...],
    categorical_features: tuple[str, ...],
    categories_map: dict[str, tuple[str, ...]] | None = None,
) -> tuple[np.ndarray, tuple[str, ...], dict[str, tuple[str, ...]]]:
    """Encode numeric (preserving NaNs) + explicit train-only one-hot categoricals."""
    n = len(rows)
    resolved_cats: dict[str, tuple[str, ...]] = {}
    if categories_map is not None:
        resolved_cats = categories_map
    else:
        for col in categorical_features:
            vals = sorted({str(r[col]) for r in rows if r.get(col) is not None})
            resolved_cats[col] = tuple(vals)

    cat_names: list[str] = []
    for col in categorical_features:
        for val in resolved_cats.get(col, ()):
            cat_names.append(f"{col}=={val}")

    all_names = tuple(numeric_features) + tuple(cat_names)
    mat = np.full((n, len(all_names)), np.nan, dtype=float)

    num_count = len(numeric_features)
    for r_idx, row in enumerate(rows):
        for c_idx, col in enumerate(numeric_features):
            cell_val = row.get(col)
            if cell_val is None:
                continue
            if isinstance(cell_val, bool):
                mat[r_idx, c_idx] = 1.0 if cell_val else 0.0
            else:
                fval = float(cell_val)
                if not math.isnan(fval):
                    mat[r_idx, c_idx] = fval

    offset = num_count
    for col in categorical_features:
        cats = resolved_cats.get(col, ())
        cat_lookup = {val: offset + i for i, val in enumerate(cats)}
        if cats:
            mat[:, offset : offset + len(cats)] = 0.0
            for r_idx, row in enumerate(rows):
                raw_val = row.get(col)
                if raw_val is not None:
                    hit = cat_lookup.get(str(raw_val))
                    if hit is not None:
                        mat[r_idx, hit] = 1.0
        offset += len(cats)

    return mat, all_names, resolved_cats
