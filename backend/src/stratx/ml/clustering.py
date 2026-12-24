"""Tasks 12-14: Player behavioural clustering, team clustering, and exploratory strategy groups."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from sklearn.cluster import (  # type: ignore[import-untyped]
    HDBSCAN,
    AgglomerativeClustering,
    KMeans,
)
from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
from sklearn.metrics import (  # type: ignore[import-untyped]
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture  # type: ignore[import-untyped]
from sklearn.preprocessing import RobustScaler, StandardScaler  # type: ignore[import-untyped]

from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError
from stratx.ml.datasets import build_ml_dataset, load_ml_dataset
from stratx.storage.analytical.connection import AnalyticalStorePaths

ClusteringEntity = Literal["player", "team", "strategy-exploratory"]

PLAYER_CLUSTER_FEATURES: tuple[str, ...] = (
    "kills_per_round",
    "deaths_per_round",
    "kd_ratio",
    "assists_per_round",
    "damage_per_round",
    "opening_engagement_rate",
    "opening_kill_share",
    "op_kills_per_round",
    "op_possessions_per_game",
    "casts_per_round",
    "early_cast_20s_share",
    "distinct_agents",
    "spatial_cast_spread_cm",
)

TEAM_CLUSTER_FEATURES: tuple[str, ...] = (
    "atk_win_rate",
    "def_win_rate",
    "mean_round_duration_s",
    "spike_detonation_share",
    "spike_defuse_share",
    "avg_loadout_value",
    "full_buy_rate",
    "eco_rate",
    "casts_per_round",
    "op_possession_rate",
    "op_kills_per_round",
)

STRATEGY_EXPLORATORY_FEATURES: tuple[str, ...] = (
    "round_duration_s",
    "cast_count",
    "early_cast_count",
    "is_detonation",
    "is_defuse",
    "is_elimination",
)


def run_entity_clustering(
    settings: Settings,
    *,
    entity: ClusteringEntity,
    paths: AnalyticalStorePaths | None = None,
    datasets_dir: Any = None,
    n_clusters: int | None = None,
    seed: int = 42,
    rebuild_dataset: bool = True,
    min_player_rounds: int = 120,
    min_team_series: int = 5,
    max_strategy_rows: int = 8000,
) -> dict[str, Any]:
    """Compare KMeans, Hierarchical, GMM, and HDBSCAN over dev-split behavioral profiles."""
    task_map = {
        "player": ("player-behavior", PLAYER_CLUSTER_FEATURES, "player_id", "player_name"),
        "team": ("team-behavior", TEAM_CLUSTER_FEATURES, "team_id", "team_name"),
        "strategy-exploratory": (
            "strategy-exploratory",
            STRATEGY_EXPLORATORY_FEATURES,
            "observation_id",
            "round_id",
        ),
    }
    if entity not in task_map:
        raise DataValidationError(f"Unsupported clustering entity `{entity}`.")

    ds_task, feat_cols, id_col, name_col = task_map[entity]
    if rebuild_dataset:
        manifest = build_ml_dataset(
            settings,
            task=ds_task,
            paths=paths,
            datasets_dir=datasets_dir,
            min_player_rounds=min_player_rounds,
            min_team_series=min_team_series,
        )
        _, rows = load_ml_dataset(settings, task=ds_task, paths=paths, datasets_dir=datasets_dir)
    else:
        manifest, rows = load_ml_dataset(
            settings, task=ds_task, paths=paths, datasets_dir=datasets_dir
        )

    if entity == "strategy-exploratory" and len(rows) > max_strategy_rows:
        step = max(1, len(rows) // max_strategy_rows)
        rows = rows[::step][:max_strategy_rows]

    min_req = 15 if entity == "team" else 30
    if len(rows) < min_req:
        return {
            "status": "INSUFFICIENT_OBSERVATIONS",
            "entity": entity,
            "observation_count": len(rows),
            "minimum_required": min_req,
            "dataset_version": manifest.dataset_version,
            "limitations": [
                f"Fewer than {min_req} eligible entities available for stable clustering."
            ],
        }

    x_raw = np.array(
        [[np.nan if r.get(c) is None else float(r[c]) for c in feat_cols] for r in rows],
        dtype=float,
    )
    # Drop columns that are completely missing
    valid_col_idx = [i for i in range(x_raw.shape[1]) if not np.all(np.isnan(x_raw[:, i]))]
    used_feats = tuple(feat_cols[i] for i in valid_col_idx)
    x_raw = x_raw[:, valid_col_idx]

    imputer = SimpleImputer(strategy="median")
    x_imp = imputer.fit_transform(x_raw)
    std_scaler = StandardScaler()
    x_std = std_scaler.fit_transform(x_imp)
    rob_scaler = RobustScaler()
    x_rob = rob_scaler.fit_transform(x_imp)

    k_candidates = (
        [n_clusters] if n_clusters is not None else [k for k in (3, 4, 5, 6) if k < len(rows) - 2]
    )
    if not k_candidates:
        k_candidates = [2]

    evaluations: list[dict[str, Any]] = []
    best_model_info: dict[str, Any] | None = None
    best_labels: np.ndarray | None = None
    best_sil = -2.0

    for k in k_candidates:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        km_lbl = km.fit_predict(x_std)
        ev_km = _score_clustering("kmeans", k, x_std, km_lbl)
        evaluations.append(ev_km)
        if (ev_km["silhouette"] or -1.0) > best_sil and ev_km["min_cluster_size"] >= 2:
            best_sil = float(ev_km["silhouette"] or -1.0)
            best_model_info = ev_km
            best_labels = km_lbl

        agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
        agg_lbl = agg.fit_predict(x_std)
        ev_agg = _score_clustering("agglomerative_ward", k, x_std, agg_lbl)
        evaluations.append(ev_agg)
        if (ev_agg["silhouette"] or -1.0) > best_sil and ev_agg["min_cluster_size"] >= 2:
            best_sil = float(ev_agg["silhouette"] or -1.0)
            best_model_info = ev_agg
            best_labels = agg_lbl

        gmm = GaussianMixture(n_components=k, covariance_type="diag", random_state=seed)
        gmm_lbl = gmm.fit_predict(x_std)
        ev_gmm = _score_clustering("gaussian_mixture", k, x_std, gmm_lbl)
        ev_gmm["bic"] = round(float(gmm.bic(x_std)), 2)
        evaluations.append(ev_gmm)
        if (ev_gmm["silhouette"] or -1.0) > best_sil and ev_gmm["min_cluster_size"] >= 2:
            best_sil = float(ev_gmm["silhouette"] or -1.0)
            best_model_info = ev_gmm
            best_labels = gmm_lbl

    # Also test HDBSCAN
    min_cs = max(5, min(20, len(rows) // 10))
    hdb = HDBSCAN(min_cluster_size=min_cs, min_samples=max(3, min_cs // 2), copy=True)
    hdb_lbl = hdb.fit_predict(x_std)
    ev_hdb = _score_clustering("hdbscan", len(set(hdb_lbl) - {-1}), x_std, hdb_lbl)
    ev_hdb["noise_fraction"] = round(float(np.mean(hdb_lbl == -1)), 4)
    evaluations.append(ev_hdb)

    if best_labels is None or best_model_info is None:
        km_fb = KMeans(n_clusters=k_candidates[0], n_init=10, random_state=seed)
        best_labels = km_fb.fit_predict(x_std)
        best_model_info = _score_clustering("kmeans", k_candidates[0], x_std, best_labels)

    # Sensitivity checks: RobustScaler & subset stability via Adjusted Rand Index
    k_sel = max(2, int(best_model_info["n_clusters"]))
    rob_labels = KMeans(n_clusters=k_sel, n_init=10, random_state=seed).fit_predict(x_rob)
    scaling_ari = round(float(adjusted_rand_score(best_labels, rob_labels)), 4)

    # Feature-selection sensitivity (drop last feature)
    feat_sub_ari: float | None = None
    if x_std.shape[1] >= 4:
        sub_labels = KMeans(n_clusters=k_sel, n_init=10, random_state=seed).fit_predict(
            x_std[:, :-1]
        )
        feat_sub_ari = round(float(adjusted_rand_score(best_labels, sub_labels)), 4)

    # Chronological half stability (early half vs late half centroid match)
    temporal_stability = _temporal_half_stability(rows, x_std, best_labels, k_sel, seed=seed)

    # Build data-driven interpretable cluster profiles
    profiles = _build_cluster_profiles(
        rows=rows,
        x_raw=x_imp,
        x_std=x_std,
        labels=best_labels,
        feature_names=used_feats,
        id_col=id_col,
        name_col=name_col,
    )

    assignments = [
        {
            "entity_id": str(rows[i].get(id_col) or rows[i].get("observation_id")),
            "entity_name": str(rows[i].get(name_col) or rows[i].get(id_col) or ""),
            "cluster_id": int(best_labels[i]),
            "cluster_label": next(
                p["descriptive_name"] for p in profiles if p["cluster_id"] == int(best_labels[i])
            ),
            "series_count": int(rows[i].get("series_count") or 1),
        }
        for i in range(len(rows))
    ]

    limitations = [
        "Clusters are unsupervised descriptive groupings derived from observed features, "
        "not permanent identities or causal tactical archetypes.",
        "Frozen test series are strictly excluded from cluster discovery.",
    ]
    if entity == "team":
        limitations.append(
            "Team sample size is modest and mixes map-pool distributions; treat as experimental."
        )
    if entity == "strategy-exploratory":
        limitations.append(
            "POST_ROUND_DESCRIPTIVE grouping only; no verified strategy labels exist in STL."
        )

    return {
        "status": "COMPLETED",
        "entity": entity,
        "dataset_task": ds_task,
        "dataset_version": manifest.dataset_version,
        "dataset_checksum": manifest.dataset_checksum,
        "frozen_test_excluded": manifest.frozen_test_excluded,
        "observation_count": len(rows),
        "features_used": list(used_feats),
        "selected_clustering": best_model_info,
        "candidate_comparisons": evaluations,
        "sensitivity_and_stability": {
            "scaling_sensitivity_ari_standard_vs_robust": scaling_ari,
            "feature_drop_sensitivity_ari": feat_sub_ari,
            "temporal_stability": temporal_stability,
        },
        "cluster_profiles": profiles,
        "assignments": assignments[:50],
        "total_assignments": len(assignments),
        "limitations": limitations,
    }


def _score_clustering(
    algorithm: str, n_clusters: int, x: np.ndarray, labels: np.ndarray
) -> dict[str, Any]:
    non_noise = labels != -1
    unique_valid = sorted({int(c) for c in labels[non_noise]})
    sizes = {int(c): int(np.sum(labels == c)) for c in unique_valid}
    sil: float | None = None
    dbi: float | None = None
    if len(unique_valid) >= 2 and int(np.sum(non_noise)) > len(unique_valid):
        try:
            sil = round(float(silhouette_score(x[non_noise], labels[non_noise])), 4)
            dbi = round(float(davies_bouldin_score(x[non_noise], labels[non_noise])), 4)
        except Exception:
            pass
    return {
        "algorithm": algorithm,
        "n_clusters": len(unique_valid),
        "requested_k": n_clusters,
        "silhouette": sil,
        "davies_bouldin": dbi,
        "cluster_sizes": sizes,
        "min_cluster_size": min(sizes.values()) if sizes else 0,
    }


def _temporal_half_stability(
    rows: list[dict[str, Any]],
    x_std: np.ndarray,
    full_labels: np.ndarray,
    k: int,
    *,
    seed: int,
) -> dict[str, Any]:
    """Check cluster stability across earlier vs later ordered observations."""
    if len(rows) < max(20, k * 4):
        return {"status": "INSUFFICIENT_FOR_SPLIT_STABILITY"}
    order = sorted(
        range(len(rows)),
        key=lambda i: (
            str(rows[i].get("observation_timestamp") or ""),
            str(rows[i]["observation_id"]),
        ),
    )
    mid = len(order) // 2
    early_idx = np.array(order[:mid], dtype=int)
    late_idx = np.array(order[mid:], dtype=int)
    km_early = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x_std[early_idx])
    km_late = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x_std[late_idx])
    # Measure agreement of early-fitted model predicting late vs late-fitted labels
    early_on_late = km_early.predict(x_std[late_idx])
    ari_cross = round(float(adjusted_rand_score(km_late.labels_, early_on_late)), 4)
    ari_vs_full = round(float(adjusted_rand_score(full_labels[late_idx], early_on_late)), 4)
    return {
        "status": "MEASURED",
        "early_count": len(early_idx),
        "late_count": len(late_idx),
        "early_to_late_ari": ari_cross,
        "early_vs_full_late_ari": ari_vs_full,
    }


def _build_cluster_profiles(
    *,
    rows: list[dict[str, Any]],
    x_raw: np.ndarray,
    x_std: np.ndarray,
    labels: np.ndarray,
    feature_names: tuple[str, ...],
    id_col: str,
    name_col: str,
) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    for cid in sorted({int(c) for c in labels}):
        mask = labels == cid
        if cid == -1:
            name = "noise_outliers"
        else:
            z_mean = np.mean(x_std[mask], axis=0)
            top_idx = np.argsort(np.abs(z_mean))[::-1][:2]
            parts = [f"{'high' if z_mean[i] >= 0 else 'low'}_{feature_names[i]}" for i in top_idx]
            name = "_and_".join(parts)
        raw_means = {
            feature_names[j]: round(float(np.mean(x_raw[mask, j])), 4)
            for j in range(len(feature_names))
        }
        z_means = {
            feature_names[j]: round(float(np.mean(x_std[mask, j])), 3)
            for j in range(len(feature_names))
        }
        examples = [
            str(rows[i].get(name_col) or rows[i].get(id_col) or "") for i in np.where(mask)[0][:5]
        ]
        profiles.append(
            {
                "cluster_id": cid,
                "descriptive_name": name,
                "size": int(np.sum(mask)),
                "share": round(float(np.mean(mask)), 4),
                "top_z_drivers": dict(
                    sorted(z_means.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
                ),
                "feature_means": raw_means,
                "representative_entities": examples,
            }
        )
    return profiles
