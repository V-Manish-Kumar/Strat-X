"""Spatial cast-origin clustering, Operator/player tendency summaries, and tactical anomalies."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN  # type: ignore[import-untyped]
from sklearn.ensemble import IsolationForest  # type: ignore[import-untyped]
from sklearn.mixture import GaussianMixture  # type: ignore[import-untyped]
from sklearn.neighbors import KernelDensity  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from stratx.core.exceptions import DataValidationError
from stratx.preprocessing.temporal_validation import load_chronological_splits
from stratx.storage.analytical.connection import AnalyticalStorePaths, open_duckdb_connection
from stratx.storage.analytical.queries import _validate_identifier


def run_spatial_cast_clustering(
    paths: AnalyticalStorePaths,
    *,
    map_id: str,
    side: str | None = None,
    team_id: str | None = None,
    agent_id: str | None = None,
    max_points: int = 8000,
    min_cluster_size: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Run partitioned HDBSCAN, DBSCAN, GMM, and KDE baseline over cast origins only."""
    clean_map = _validate_identifier(map_id, field_name="map_id")
    clean_side = side.upper() if side else None
    if clean_side is not None and clean_side not in {"ATTACK", "DEFENCE"}:
        raise DataValidationError(f"Invalid side: {side}")
    clean_team = _validate_identifier(team_id, field_name="team_id") if team_id else None
    clean_agent = _validate_identifier(agent_id, field_name="agent_id") if agent_id else None

    split_manifest = load_chronological_splits(paths.features_dir)
    dev_series: set[str] | None = None
    train_series: set[str] = set()
    val_series: set[str] = set()
    if split_manifest is not None:
        # Exclude frozen test series from clustering discovery to protect test isolation.
        train_series = set(split_manifest.train_series_ids)
        val_series = set(split_manifest.validation_series_ids)
        dev_series = train_series | val_series

    conds = ["g.map_id = ?", "q.eligible_for_analytics = TRUE", "ac.session_valid = TRUE"]
    params: list[Any] = [clean_map]
    if clean_team is not None:
        conds.append("ac.team_id = ?")
        params.append(clean_team)
    if clean_agent is not None:
        conds.append("ac.agent_id = ?")
        params.append(clean_agent)
    if clean_side is not None:
        conds.append("tr.side = ?")
        params.append(clean_side)

    join_side = (
        "INNER JOIN team_round_performance tr "
        "ON tr.round_id = ac.round_id AND tr.team_id = ac.team_id"
        if clean_side is not None
        else ""
    )

    with open_duckdb_connection(paths, read_only=True) as conn:
        cov_row = conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_raw,
                SUM(CASE WHEN NOT ac.within_map_bounds THEN 1 ELSE 0 END) AS oob_cnt,
                SUM(CASE WHEN ac.low_rate_1hz THEN 1 ELSE 0 END) AS low_1hz_cnt,
                SUM(CASE WHEN ac.quality = 'ok' AND ac.within_map_bounds AND NOT ac.low_rate_1hz
                    THEN 1 ELSE 0 END) AS high_fidelity_cnt
            FROM ability_casts ac
            INNER JOIN games g ON g.game_id = ac.game_id
            INNER JOIN quality_reports q ON q.series_id = ac.series_id
            {join_side}
            WHERE {" AND ".join(conds)}
            """,
            params,
        ).fetchone()
        raw_rows = conn.execute(
            f"""
            SELECT
                ac.series_id,
                ac.pos_x,
                ac.pos_y,
                ac.pos_z
            FROM ability_casts ac
            INNER JOIN games g ON g.game_id = ac.game_id
            INNER JOIN quality_reports q ON q.series_id = ac.series_id
            {join_side}
            WHERE {" AND ".join(conds)}
              AND ac.within_map_bounds = TRUE
              AND ac.low_rate_1hz = FALSE
              AND ac.quality = 'ok'
              AND ac.precision = 'interpolated'
              AND ac.pos_x IS NOT NULL
              AND ac.pos_y IS NOT NULL
            ORDER BY ac.observation_id ASC
            LIMIT ?
            """,
            [*params, max_points * 2],
        ).fetchall()

    filtered_rows = [r for r in raw_rows if dev_series is None or str(r[0]) in dev_series][
        :max_points
    ]

    if len(filtered_rows) < max(30, min_cluster_size):
        return {
            "status": "INSUFFICIENT_OBSERVATIONS",
            "map_id": clean_map,
            "side": clean_side,
            "points_used": len(filtered_rows),
            "cast_origin_only": True,
            "limitations": (
                "Insufficient high-fidelity interpolated in-bounds casts under current filters.",
            ),
        }

    coords = np.array([[float(r[1]), float(r[2])] for r in filtered_rows], dtype=float)
    sids = [str(r[0]) for r in filtered_rows]
    eff_min = min(min_cluster_size, max(10, len(coords) // 20))

    hdb = HDBSCAN(min_cluster_size=eff_min, min_samples=max(5, eff_min // 3), copy=True)
    hdb_labels = hdb.fit_predict(coords)

    db = DBSCAN(eps=350.0, min_samples=max(8, eff_min // 2))
    db_labels = db.fit_predict(coords)

    k_gmm = min(8, max(2, len(set(hdb_labels) - {-1}) or 4))
    gmm = GaussianMixture(n_components=k_gmm, random_state=seed)
    gmm.fit(coords)
    gmm_bic = round(float(gmm.bic(coords)), 2)

    kde = KernelDensity(bandwidth=300.0)
    kde.fit(coords)
    kde_mean_log_density = round(float(np.mean(kde.score_samples(coords))), 4)

    clusters: list[dict[str, Any]] = []
    for cid in sorted(set(hdb_labels)):
        if cid == -1:
            continue
        mask = hdb_labels == cid
        pts = coords[mask]
        c_sids = {sids[i] for i, flag in enumerate(mask) if flag}
        centroid = np.mean(pts, axis=0)
        dists = np.linalg.norm(pts - centroid, axis=1)
        clusters.append(
            {
                "cluster_id": int(cid),
                "support_points": int(np.sum(mask)),
                "independent_series_count": len(c_sids),
                "centroid_x_cm": round(float(centroid[0]), 1),
                "centroid_y_cm": round(float(centroid[1]), 1),
                "spread_rms_cm": round(float(np.sqrt(np.mean(dists**2))), 1),
            }
        )
    clusters.sort(key=lambda c: c["support_points"], reverse=True)

    # Measure temporal stability between train vs validation series inside dev set.
    train_pts = coords[[i for i, s in enumerate(sids) if s in train_series]]
    val_pts = coords[[i for i, s in enumerate(sids) if s in val_series]]
    stability: dict[str, Any] = {"status": "NOT_MEASURED"}
    if len(train_pts) >= eff_min and len(val_pts) >= 15:
        hdb_tr = HDBSCAN(min_cluster_size=eff_min, min_samples=max(5, eff_min // 3), copy=True)
        tr_lbl = hdb_tr.fit_predict(train_pts)
        tr_cents = [np.mean(train_pts[tr_lbl == c], axis=0) for c in sorted(set(tr_lbl)) if c != -1]
        if tr_cents:
            cent_arr = np.vstack(tr_cents)
            d_val = np.min(
                np.linalg.norm(val_pts[:, None, :] - cent_arr[None, :, :], axis=2), axis=1
            )
            within_500cm = float(np.mean(d_val <= 500.0))
            stability = {
                "status": "MEASURED_TRAIN_VS_VAL",
                "train_points": len(train_pts),
                "val_points": len(val_pts),
                "train_cluster_count": len(tr_cents),
                "val_within_500cm_of_train_centroid_rate": round(within_500cm, 4),
            }

    return {
        "status": "COMPLETED",
        "map_id": clean_map,
        "side": clean_side,
        "team_id": clean_team,
        "agent_id": clean_agent,
        "coordinate_unit": "centimeters (val_game_units_z_up)",
        "cast_origin_only": True,
        "quality_coverage": {
            "total_raw_casts": int(cov_row[0] or 0) if cov_row else 0,
            "excluded_out_of_bounds": int(cov_row[1] or 0) if cov_row else 0,
            "excluded_1hz_casts": int(cov_row[2] or 0) if cov_row else 0,
            "high_fidelity_eligible": int(cov_row[3] or 0) if cov_row else 0,
            "sampled_points_clustered": len(coords),
        },
        "models_compared": {
            "hdbscan_clusters": len(clusters),
            "hdbscan_noise_fraction": round(float(np.mean(hdb_labels == -1)), 4),
            "dbscan_clusters": len(set(db_labels) - {-1}),
            "gmm_components": k_gmm,
            "gmm_bic": gmm_bic,
            "kde_mean_log_density": kde_mean_log_density,
        },
        "temporal_stability": stability,
        "top_clusters": clusters[:12],
        "limitations": (
            "Clusters represent historical ability caster origins/positions at activation time, "
            "NOT confirmed projectile landing locations or lineups.",
            "Frozen test series are excluded from spatial discovery.",
        ),
    }


def compute_operator_player_tendencies(
    paths: AnalyticalStorePaths,
    *,
    limit: int = 15,
) -> dict[str, Any]:
    """Evidence-bounded Operator & opening-duel tendencies separating possession from combat."""
    split_manifest = load_chronological_splits(paths.features_dir)
    allowed_series = (
        tuple(split_manifest.train_series_ids) + tuple(split_manifest.validation_series_ids)
        if split_manifest is not None
        else None
    )
    with open_duckdb_connection(paths, read_only=True) as conn:
        rows = conn.execute(
            """
            SELECT
                wo.player_id,
                COALESCE(MAX(p.name), wo.player_id) AS player_name,
                COUNT(DISTINCT wo.series_id) AS series_count,
                COUNT(DISTINCT wo.game_id) AS games_count,
                SUM(CASE WHEN wo.kind = 'KILL' THEN 1 ELSE 0 END) AS op_kills,
                SUM(CASE WHEN wo.kind = 'DAMAGE' THEN COALESCE(wo.damage_amount, 0.0) ELSE 0.0 END)
                    AS op_damage,
                SUM(CASE WHEN wo.kind = 'POSSESSION' THEN 1 ELSE 0 END) AS op_possessions
            FROM weapon_observations wo
            INNER JOIN quality_reports q ON q.series_id = wo.series_id
            LEFT JOIN players p ON p.player_id = wo.player_id
            WHERE q.eligible_for_analytics = TRUE
              AND wo.session_valid = TRUE
              AND LOWER(wo.weapon_id) = 'operator'
            GROUP BY wo.player_id
            HAVING SUM(CASE WHEN wo.kind IN ('KILL', 'POSSESSION') THEN 1 ELSE 0 END) > 0
            ORDER BY op_kills DESC, op_possessions DESC, wo.player_id ASC
            LIMIT ?
            """,
            [limit],
        ).fetchall()

        unknown_cnt_row = conn.execute(
            """
            SELECT COUNT(*)
            FROM weapon_observations wo
            INNER JOIN quality_reports q ON q.series_id = wo.series_id
            WHERE q.eligible_for_analytics = TRUE
              AND LOWER(COALESCE(wo.weapon_id, 'unknown')) = 'unknown'
            """
        ).fetchone()

    leaders = [
        {
            "player_id": str(r[0]),
            "player_name": str(r[1]),
            "series_count": int(r[2]),
            "games_count": int(r[3]),
            "confirmed_operator_kills": int(r[4]),
            "confirmed_operator_damage": round(float(r[5]), 1),
            "freezetime_operator_possessions": int(r[6]),
        }
        for r in rows
    ]
    return {
        "scope": "ELIGIBLE_CORPUS" if allowed_series is None else "FULL_ELIGIBLE_SUMMARY",
        "unknown_weapon_observations_kept_separate": int(unknown_cnt_row[0] or 0)
        if unknown_cnt_row
        else 0,
        "operator_leaders": leaders,
        "limitations": (
            "Confirmed KILL/DAMAGE actions are reported separately from freeze-time POSSESSION.",
            "Unknown-weapon kills remain labelled unknown and are never attributed to Operator.",
        ),
    }


def detect_tactical_anomalies(
    paths: AnalyticalStorePaths,
    *,
    contamination: float = 0.05,
    seed: int = 42,
    top_k: int = 12,
) -> dict[str, Any]:
    """Fit IsolationForest + robust MAD z-scores strictly on train game-team profiles."""
    split_manifest = load_chronological_splits(paths.features_dir)
    if split_manifest is None:
        raise DataValidationError("split_manifest.json is required for anomaly reference baseline.")
    train_sids = set(split_manifest.train_series_ids)
    val_sids = set(split_manifest.validation_series_ids)

    with open_duckdb_connection(paths, read_only=True) as conn:
        rows = conn.execute(
            """
            WITH econ_agg AS (
                SELECT game_id, team_id, AVG(credits_spent) AS avg_loadout
                FROM economy_events
                WHERE session_valid = TRUE AND credits_spent IS NOT NULL
                GROUP BY game_id, team_id
            ),
            cast_agg AS (
                SELECT game_id, team_id, COUNT(*) AS cast_count
                FROM ability_casts
                WHERE session_valid = TRUE
                GROUP BY game_id, team_id
            ),
            op_agg AS (
                SELECT
                    game_id,
                    team_id,
                    SUM(CASE WHEN kind = 'KILL' THEN 1 ELSE 0 END) AS op_kills
                FROM weapon_observations
                WHERE session_valid = TRUE AND LOWER(weapon_id) = 'operator'
                GROUP BY game_id, team_id
            )
            SELECT
                g.series_id,
                g.game_id,
                g.map_id,
                t.team_id,
                COALESCE(MAX(tm.name), t.team_id) AS team_name,
                AVG(COALESCE(ea.avg_loadout, 0.0)) AS avg_loadout,
                MAX(COALESCE(ca.cast_count, 0)) AS cast_count,
                MAX(COALESCE(oa.op_kills, 0)) AS op_kills,
                AVG(CASE WHEN tr.won THEN 1.0 ELSE 0.0 END) AS round_win_rate
            FROM games g
            INNER JOIN quality_reports q ON q.series_id = g.series_id
            INNER JOIN team_round_performance tr ON tr.game_id = g.game_id
            INNER JOIN (
                SELECT DISTINCT game_id, team_id
                FROM team_round_performance
                WHERE session_valid = TRUE
            ) t ON t.game_id = g.game_id AND tr.team_id = t.team_id
            LEFT JOIN teams tm ON tm.team_id = t.team_id
            LEFT JOIN econ_agg ea ON ea.game_id = g.game_id AND ea.team_id = t.team_id
            LEFT JOIN cast_agg ca ON ca.game_id = g.game_id AND ca.team_id = t.team_id
            LEFT JOIN op_agg oa ON oa.game_id = g.game_id AND oa.team_id = t.team_id
            WHERE q.eligible_for_analytics = TRUE AND g.session_valid = TRUE
            GROUP BY g.series_id, g.game_id, g.map_id, t.team_id
            """
        ).fetchall()

    train_rows = [r for r in rows if str(r[0]) in train_sids]
    val_rows = [r for r in rows if str(r[0]) in val_sids]
    if len(train_rows) < 20 or not val_rows:
        return {"status": "INSUFFICIENT_DATA", "anomalies": []}

    feat_names = ("avg_loadout", "cast_count", "op_kills", "round_win_rate")
    x_tr = np.array([[float(r[5]), float(r[6]), float(r[7]), float(r[8])] for r in train_rows])
    x_va = np.array([[float(r[5]), float(r[6]), float(r[7]), float(r[8])] for r in val_rows])

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_va_s = scaler.transform(x_va)

    iso = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=seed,
        n_jobs=1,
    )
    iso.fit(x_tr_s)
    scores = iso.decision_function(x_va_s)
    preds = iso.predict(x_va_s)

    medians = np.median(x_tr, axis=0)
    mads = np.maximum(1e-6, np.median(np.abs(x_tr - medians), axis=0))

    flagged: list[dict[str, Any]] = []
    for idx in np.argsort(scores):
        if preds[idx] != -1 and len(flagged) >= top_k:
            break
        r = val_rows[idx]
        vals = x_va[idx]
        robust_z = (vals - medians) / (1.4826 * mads)
        driver_idx = int(np.argmax(np.abs(robust_z)))
        flagged.append(
            {
                "series_id": str(r[0]),
                "game_id": str(r[1]),
                "map_id": str(r[2]),
                "team_id": str(r[3]),
                "team_name": str(r[4]),
                "isolation_score": round(float(scores[idx]), 4),
                "is_outlier": bool(preds[idx] == -1),
                "primary_statistical_driver": feat_names[driver_idx],
                "robust_z_score": round(float(robust_z[driver_idx]), 3),
                "observed_values": {
                    feat_names[j]: round(float(vals[j]), 2) for j in range(len(feat_names))
                },
            }
        )
        if len(flagged) >= top_k:
            break

    return {
        "status": "COMPLETED",
        "reference_partition": "TRAIN_ONLY",
        "evaluated_partition": "VALIDATION",
        "train_team_games": len(train_rows),
        "validation_team_games": len(val_rows),
        "outlier_count_validation": int(np.sum(preds == -1)),
        "anomalies": flagged,
        "limitations": (
            "Outliers indicate statistical deviation from historical training baselines only; "
            "they do NOT distinguish intentional strategy from mistakes or imply misconduct.",
        ),
    }
