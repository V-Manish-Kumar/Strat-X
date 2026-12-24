"""Phase 6 ML configuration, formal prediction task specs, and promotion criteria."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ReadinessStatus = Literal[
    "READY_FOR_TRAINING",
    "SUITABLE_FOR_EXPERIMENTAL_TRAINING_ONLY",
    "REQUIRES_ADDITIONAL_DATA",
    "REQUIRES_IMPROVED_FEATURE_QUALITY",
    "REQUIRES_VERIFIED_TARGET_LABELS",
    "UNSUPPORTED_BY_AVAILABLE_DATA",
    "BLOCKED_BY_DATA_USAGE_RESTRICTIONS",
]

PredictionBoundary = Literal[
    "PRE_MATCH",
    "PRE_MAP",
    "PRE_ROUND",
    "FREEZE_END",
    "HISTORICAL_IN_ROUND",
    "POST_ROUND_DESCRIPTIVE",
]


@dataclass(frozen=True)
class MLRuntimeConfig:
    """CPU-safe resource budgets and reproducibility defaults."""

    random_seed: int = 42
    max_workers: int = 2
    max_tune_trials: int = 20
    max_shap_rows: int = 250
    max_clustering_points: int = 8000
    min_player_rounds_for_clustering: int = 120
    min_team_series_for_clustering: int = 5
    calibration_min_samples: int = 30
    isotonic_min_samples: int = 200
    psi_warn_threshold: float = 0.15
    psi_critical_threshold: float = 0.25


@dataclass(frozen=True)
class PredictionTaskSpec:
    """Formal specification required before training any supervised or unsupervised ML task."""

    task_id: str
    cli_aliases: tuple[str, ...]
    prediction_objective: str
    intended_coaching_use_case: str
    unit_of_prediction: str
    target_variable: str | None
    target_label_source: str
    prediction_timestamp: str
    prediction_horizon: str
    context_boundary: PredictionBoundary
    eligible_observations: str
    available_input_features: tuple[str, ...]
    excluded_features: tuple[str, ...]
    minimum_data_requirements: str
    evaluation_methodology: str
    baseline_model: str
    success_criteria: str
    known_limitations: tuple[str, ...]
    supported: bool
    readiness_classification: ReadinessStatus


@dataclass(frozen=True)
class PromotionThresholdSpec:
    """Task-specific objective criteria required before approving a model for inference."""

    task_id: str
    requires_legitimate_non_synthetic_data: bool = True
    requires_leakage_audit_pass: bool = True
    requires_baseline_improvement: bool = True
    max_allowed_log_loss_margin_above_baseline: float = 0.0
    max_allowed_ece: float | None = 0.12
    min_validation_series: int = 20
    allow_baseline_promotion: bool = True


DEFAULT_ML_CONFIG = MLRuntimeConfig()


PREDICTION_TASK_SPECS: dict[str, PredictionTaskSpec] = {
    "series_outcome": PredictionTaskSpec(
        task_id="series_outcome",
        cli_aliases=("series", "series-outcome", "match-outcome"),
        prediction_objective="Estimate probability that team1 wins a scheduled best-of-N series.",
        intended_coaching_use_case="Pre-series opponent scouting and baseline matchup expectation.",
        unit_of_prediction="Series",
        target_variable="target_team1_win",
        target_label_source="series.winner_team_id == series.team1_id",
        prediction_timestamp="Strictly before series target_starts_at.",
        prediction_horizon="Full series completion.",
        context_boundary="PRE_MATCH",
        eligible_observations="Completed, session-valid analytical series.",
        available_input_features=(
            "Chronological Elo",
            "Rolling series/map/round/side win rates",
            "Historical roster stability & prior player K/D/DPR",
            "Historical pistol/OT/FK/FD/post-plant/trade/economy/utility/Op tendencies",
            "H2H & tournament priors",
        ),
        excluded_features=(
            "Target map_id",
            "Target patch",
            "Target agent compositions",
            "Target series scores or outcomes",
        ),
        minimum_data_requirements=">= 100 completed chronological series with non-empty splits.",
        evaluation_methodology=(
            "Series-grouped chronological train/val/test + 4-fold expanding-window CV on train."
        ),
        baseline_model="chronological_elo_baseline / majority_prior_baseline",
        success_criteria=(
            "Validation log loss strictly beats majority prior and competitive vs Elo."
        ),
        known_limitations=(
            "Cold-start teams (112/817 series) have NULL historical win rates.",
            "Phase 4.2 frozen 123-series test split was evaluated once in Stage H.",
        ),
        supported=True,
        readiness_classification="READY_FOR_TRAINING",
    ),
    "map_outcome": PredictionTaskSpec(
        task_id="map_outcome",
        cli_aliases=("map", "map-outcome"),
        prediction_objective="Estimate probability that team1 wins an individual map game.",
        intended_coaching_use_case="Pre-map preparation across map pool and observed compositions.",
        unit_of_prediction="Game (map)",
        target_variable="target_team1_win",
        target_label_source="games.winner_team_id == games.team1_id",
        prediction_timestamp="Strictly before game start (after map/patch/comp selection).",
        prediction_horizon="Single map completion.",
        context_boundary="PRE_MAP",
        eligible_observations="Completed games within eligible analytical series.",
        available_input_features=(
            "Pre-series Elo & round history",
            "Prior completed maps in current series",
            "Historical map win/ATK/DEF/H2H-map rates",
            "Historical patch & composition win rates",
        ),
        excluded_features=(
            "Current map round scores",
            "Freeze-end economy",
            "Future maps in the same series",
        ),
        minimum_data_requirements=">= 200 completed games grouped by series.",
        evaluation_methodology="Series-grouped chronological train/val/test + expanding CV.",
        baseline_model="overall_elo_baseline / historical_map_win_rate_baseline",
        success_criteria="Validation log loss outperforms Elo and majority baselines.",
        known_limitations=(
            "Map-specific H2H and exact composition prior counts can be sparse.",
            "Same-series games share roster and form dependence.",
        ),
        supported=True,
        readiness_classification="READY_FOR_TRAINING",
    ),
    "round_outcome": PredictionTaskSpec(
        task_id="round_outcome",
        cli_aliases=("round", "round-outcome"),
        prediction_objective=(
            "Estimate probability that team1 wins a round before freeze-time ends."
        ),
        intended_coaching_use_case="Pre-round tactical pacing and side-score context benchmarking.",
        unit_of_prediction="Round",
        target_variable="target_team1_round_win",
        target_label_source="rounds.winner_team_id == rounds.team1_id",
        prediction_timestamp="Strictly at round start prior to freeze-time loadout resolution.",
        prediction_horizon="Single round completion.",
        context_boundary="PRE_ROUND",
        eligible_observations="Completed rounds in eligible analytical series.",
        available_input_features=(
            "map_id",
            "team1_side",
            "round_number",
            "is_pistol",
            "is_overtime",
            "team1/2_score_before",
            "prev_round_t1_won",
            "t1_win_streak",
            "prev_round_loadout_diff",
            "Pre-series Elo & historical map/side win rates",
        ),
        excluded_features=(
            "Current-round loadoutValue",
            "Current-round remaining_money",
            "Combat kills, damage, or spike events",
        ),
        minimum_data_requirements=">= 1,000 rounds across >= 50 independent series.",
        evaluation_methodology=(
            "Series-grouped chronological evaluation with series-clustered CIs."
        ),
        baseline_model="score_and_side_baseline / side_win_rate_baseline",
        success_criteria="Beats side-and-score baseline log loss with well-calibrated ECE.",
        known_limitations=(
            "Rounds within a game/series are strongly autocorrelated (817 independent series).",
            "Does not see current-round buy decisions.",
        ),
        supported=True,
        readiness_classification="READY_FOR_TRAINING",
    ),
    "freeze_end_outcome": PredictionTaskSpec(
        task_id="freeze_end_outcome",
        cli_aliases=("economy", "freeze-end", "freeze_end"),
        prediction_objective=(
            "Estimate probability that team1 wins a round given observed freeze-end equipment."
        ),
        intended_coaching_use_case="Economy-tier matchup impact benchmarking for coaching review.",
        unit_of_prediction="Round (post freeze-time)",
        target_variable="target_team1_round_win",
        target_label_source="rounds.winner_team_id == rounds.team1_id",
        prediction_timestamp="At freeze-time end before live combat engagement.",
        prediction_horizon="Single round completion.",
        context_boundary="FREEZE_END",
        eligible_observations="Completed rounds with freeze-end economy state.",
        available_input_features=(
            "All PRE_ROUND features",
            "team1/2_loadout_value, loadout_diff",
            "team1/2_remaining_money, money_diff",
            "buy_category, economy_matchup_category, is_anti_eco_t1/t2",
            "Historical buy-tier win rates",
        ),
        excluded_features=(
            "Mid-round kills, deaths, damage",
            "Spike plant/defuse events",
            "Post-round outcome or duration",
        ),
        minimum_data_requirements=">= 1,000 rounds across >= 50 independent series.",
        evaluation_methodology="Series-grouped chronological evaluation + buy-tier slicing.",
        baseline_model="freeze_end_loadout_baseline",
        success_criteria="Beats freeze-end loadout logistic heuristic on validation log loss.",
        known_limitations=(
            "Equipment item IDs are NULL in STL; only total loadoutValue & remaining money exist.",
        ),
        supported=True,
        readiness_classification="READY_FOR_TRAINING",
    ),
    "site_prediction": PredictionTaskSpec(
        task_id="site_prediction",
        cli_aliases=("site-prediction", "site", "plant-site"),
        prediction_objective=(
            "Predict attack target site or spike plant site (A / B / C / No-Plant)."
        ),
        intended_coaching_use_case="Defensive setup planning by opponent site tendency.",
        unit_of_prediction="Round",
        target_variable=None,
        target_label_source="UNAVAILABLE: STL feeds omit A/B/C bombsite labels and polygons.",
        prediction_timestamp="PRE_ROUND",
        prediction_horizon="Round plant / completion.",
        context_boundary="PRE_ROUND",
        eligible_observations="None (missing verified bombsite target labels).",
        available_input_features=(),
        excluded_features=("All post-plant facts",),
        minimum_data_requirements="Verified A/B/C site identifiers or site boundary polygons.",
        evaluation_methodology="Macro F1, multiclass log loss, top-k accuracy when labels exist.",
        baseline_model="Map-specific site prior frequency.",
        success_criteria="Blocked until verified site labels exist.",
        known_limitations=(
            "GRID_STL_OFFICIAL records SPIKE_DEFUSE/SPIKE_DETONATION without site A/B/C labels.",
            "Must fail closed rather than guessing sites from coordinates.",
        ),
        supported=False,
        readiness_classification="UNSUPPORTED_BY_AVAILABLE_DATA",
    ),
    "strategy_classification": PredictionTaskSpec(
        task_id="strategy_classification",
        cli_aliases=("strategy-classification", "strategy"),
        prediction_objective="Classify team round tactical execution archetype.",
        intended_coaching_use_case="Categorizing opponent round pacing and execution profiles.",
        unit_of_prediction="Team-round (post-round descriptive)",
        target_variable=None,
        target_label_source="UNAVAILABLE: No expert-labelled tactical strategy tags in STL.",
        prediction_timestamp="POST_ROUND_DESCRIPTIVE",
        prediction_horizon="Descriptive round summary only.",
        context_boundary="POST_ROUND_DESCRIPTIVE",
        eligible_observations="Completed rounds (exploratory behavioural grouping only).",
        available_input_features=(
            "Round duration, early utility count, opening duel time, plant/elimination outcome",
        ),
        excluded_features=("Synthetic heuristic pseudo-labels claimed as supervised ground truth",),
        minimum_data_requirements="Coach-annotated round strategy labels for supervised training.",
        evaluation_methodology=(
            "Unsupervised silhouette / Davies-Bouldin / temporal stability for exploratory groups."
        ),
        baseline_model="Descriptive pacing quantiles.",
        success_criteria=(
            "Supervised classification blocked; exploratory behavioural grouping only."
        ),
        known_limitations=(
            "Deterministic rules are not independently validated tactical ground truth.",
            "Exploratory behavioural groups must not be labeled as expert strategy tags.",
        ),
        supported=False,
        readiness_classification="REQUIRES_VERIFIED_TARGET_LABELS",
    ),
    "player_clustering": PredictionTaskSpec(
        task_id="player_clustering",
        cli_aliases=("player-clustering", "player"),
        prediction_objective="Group players with recurring historical behavioral profiles.",
        intended_coaching_use_case="Opponent roster role & tendency scouting.",
        unit_of_prediction="Player (historical development-window aggregate)",
        target_variable=None,
        target_label_source="Unsupervised behavioral features (no ground-truth cluster labels).",
        prediction_timestamp="As-of development cutoff (excluding frozen test series).",
        prediction_horizon="Descriptive historical behavioral summary.",
        context_boundary="PRE_MATCH",
        eligible_observations="Players with >= min_rounds (default 120) in development split.",
        available_input_features=(
            "Opening duel attempt/kill rates",
            "K/D, DPR, assist rate",
            "Confirmed Operator kill rate & freeze-time possession rate",
            "Ability casts/round & early-cast (<20s) share",
            "Attack-vs-defence win rate delta",
            "Agent diversity & cast-origin spatial spread",
        ),
        excluded_features=("Frozen test series observations",),
        minimum_data_requirements=">= 30 eligible players meeting round participation minimum.",
        evaluation_methodology="Silhouette, Davies-Bouldin, cluster balance, early-vs-late ARI.",
        baseline_model="K-Means (k=4) / PCA Euclidean reference.",
        success_criteria=(
            "Interpretable, balanced clusters with positive silhouette & temporal ARI."
        ),
        known_limitations=(
            "Cluster membership reflects recent aggregate stats, not permanent player identity.",
            "Map/agent role mix influences raw cast and engagement rates.",
        ),
        supported=True,
        readiness_classification="READY_FOR_TRAINING",
    ),
    "team_clustering": PredictionTaskSpec(
        task_id="team_clustering",
        cli_aliases=("team-clustering", "team"),
        prediction_objective="Group teams exhibiting recurring macro tactical tendencies.",
        intended_coaching_use_case="Macro opponent preparation and style comparison.",
        unit_of_prediction="Team (historical development-window aggregate)",
        target_variable=None,
        target_label_source="Unsupervised team behavioral features.",
        prediction_timestamp="As-of development cutoff (excluding frozen test series).",
        prediction_horizon="Descriptive historical team profile.",
        context_boundary="PRE_MATCH",
        eligible_observations="Teams with >= min_series (default 5) in development split.",
        available_input_features=(
            "Attack/defence round win rates",
            "Opening duel rate & conversion, traded death rate",
            "Full-buy & eco frequencies, mean round duration",
            "Spike detonation & defuse shares",
            "Ability casts/round, Operator possession & kill rates",
            "Composition concentration HHI & cast-origin spread",
        ),
        excluded_features=("Frozen test series observations",),
        minimum_data_requirements=">= 15 eligible teams with >= 5 series.",
        evaluation_methodology="Silhouette, Davies-Bouldin, sensitivity & split-half stability.",
        baseline_model="K-Means (k=3) reference.",
        success_criteria="Interpretable profiles without singleton collapse; experimental only.",
        known_limitations=(
            "Modest number of unique well-sampled teams (~80-110 with >=5 dev series).",
            "Map pool differences across teams are not fully standardized without normalization.",
        ),
        supported=True,
        readiness_classification="SUITABLE_FOR_EXPERIMENTAL_TRAINING_ONLY",
    ),
    "utility_pattern": PredictionTaskSpec(
        task_id="utility_pattern",
        cli_aliases=("utility-pattern", "utility"),
        prediction_objective=(
            "Predict round-level expected ability cast count and early-phase (<20s) activation."
        ),
        intended_coaching_use_case="Pre-round utility tempo & early-pressure preparation.",
        unit_of_prediction="Team-round",
        target_variable="target_early_cast_20s / target_cast_count",
        target_label_source="ability_casts joined to team_round_performance within round.",
        prediction_timestamp="Strictly at round start (PRE_ROUND).",
        prediction_horizon="0-20s early round phase / full round cast count.",
        context_boundary="PRE_ROUND",
        eligible_observations="Eligible team-rounds in quality-verified analytical series.",
        available_input_features=(
            "map_id, side, round_number, is_pistol, is_overtime",
            "Prior team historical casts/round & early-cast rate (< target series)",
            "Prior team-map historical casts/round",
            "Lagged prev-round team casts & prev-round win",
        ),
        excluded_features=(
            "Confirmed projectile landing coordinates (0 in STL)",
            "Current-round combat events or round duration",
            "Censored zero-time substitution for missing activations",
        ),
        minimum_data_requirements=">= 500 team-rounds across >= 30 series.",
        evaluation_methodology="Series-grouped chronological split; MAE/RMSE/R2 & LogLoss/AUC.",
        baseline_model="Historical team+side mean cast baseline / majority prior.",
        success_criteria="Outperforms historical mean/prior baseline cleanly on validation.",
        known_limitations=(
            "STL supplements lack projectile landing coordinates and remaining charges.",
            "Censored rounds with 0 early casts are modeled as binary non-activation, not t=0.",
        ),
        supported=True,
        readiness_classification="SUITABLE_FOR_EXPERIMENTAL_TRAINING_ONLY",
    ),
    "operator_tendency": PredictionTaskSpec(
        task_id="operator_tendency",
        cli_aliases=("operator-tendency", "operator", "operator_possession", "operator_kill"),
        prediction_objective=(
            "Predict confirmed freeze-time Operator POSSESSION (PRE_ROUND) and confirmed "
            "Operator KILL engagement (FREEZE_END) separately."
        ),
        intended_coaching_use_case="Anticipating opponent sniper setups without conflating events.",
        unit_of_prediction="Team-round",
        target_variable="target_op_possession / target_op_kill",
        target_label_source="weapon_observations WHERE LOWER(weapon_id) = 'operator'.",
        prediction_timestamp="PRE_ROUND (possession) or FREEZE_END (kill engagement).",
        prediction_horizon="Round freeze-end / round completion.",
        context_boundary="PRE_ROUND",
        eligible_observations="Eligible team-rounds in analytical series.",
        available_input_features=(
            "map_id, side, round_number, is_pistol, is_overtime",
            "Prior team Operator possession & kill rates (< target series)",
            "Lagged prev-round Operator possession & loadout",
            "Observed freeze-end loadout & Op possession (FREEZE_END kill task only)",
        ),
        excluded_features=(
            "FIRE/PURCHASE/EQUIP events (0 rows in STL)",
            "Kill/Damage coordinates (0 rows in STL)",
            "Unknown-weapon kills (10,478 rows kept separate)",
        ),
        minimum_data_requirements=">= 500 team-rounds with positive Operator observations.",
        evaluation_methodology="Series-grouped chronological split with PR-AUC/ROC-AUC/LogLoss.",
        baseline_model="Team+side historical Operator rate / majority prior.",
        success_criteria="Beats historical prior & simple baseline on imbalanced Operator target.",
        known_limitations=(
            "STL has 0 FIRE/PURCHASE/EQUIP rows and 0 kill/damage coordinates.",
            "Unknown weapon kills are never attributed to Operator.",
        ),
        supported=True,
        readiness_classification="SUITABLE_FOR_EXPERIMENTAL_TRAINING_ONLY",
    ),
    "anomaly_detection": PredictionTaskSpec(
        task_id="anomaly_detection",
        cli_aliases=("anomaly-detection", "anomaly"),
        prediction_objective=(
            "Identify team-game behavioral profiles deviating from train historical baselines."
        ),
        intended_coaching_use_case="Flagging unusual pacing, economy, or utility games for review.",
        unit_of_prediction="Team-game",
        target_variable=None,
        target_label_source="Unsupervised (no verified ground-truth anomaly labels).",
        prediction_timestamp="Post-game offline historical screening.",
        prediction_horizon="Descriptive outlier score relative to train baseline.",
        context_boundary="POST_ROUND_DESCRIPTIVE",
        eligible_observations="Completed eligible team-games in train/validation.",
        available_input_features=(
            "avg_loadout, casts_per_round, op_kills, op_possessions",
            "round_win_rate, mean_round_duration_s, opening_duel_rate, spike_detonation_rate",
        ),
        excluded_features=("Future games when fitting normal baseline",),
        minimum_data_requirements=">= 50 train team-games.",
        evaluation_methodology=(
            "Historical alert rate, train-vs-val score stability, MAD/IQR agreement."
        ),
        baseline_model="Robust MAD & IQR univariate deviation rules.",
        success_criteria="Consistent ~5% flag rate with interpretable MAD feature drivers.",
        known_limitations=(
            "Statistical deviation does not prove intentional tactical change or misconduct.",
            "Anomaly scores are NOT calibrated probabilities; supervised P/R is unavailable.",
        ),
        supported=True,
        readiness_classification="READY_FOR_TRAINING",
    ),
}


PROMOTION_THRESHOLDS: dict[str, PromotionThresholdSpec] = {
    "series": PromotionThresholdSpec(
        task_id="series", max_allowed_ece=0.12, min_validation_series=20
    ),
    "map": PromotionThresholdSpec(task_id="map", max_allowed_ece=0.12, min_validation_series=20),
    "round": PromotionThresholdSpec(
        task_id="round", max_allowed_ece=0.08, min_validation_series=20
    ),
    "economy": PromotionThresholdSpec(
        task_id="economy", max_allowed_ece=0.08, min_validation_series=20
    ),
    "utility_pattern": PromotionThresholdSpec(
        task_id="utility_pattern", max_allowed_ece=0.10, min_validation_series=20
    ),
    "operator_tendency": PromotionThresholdSpec(
        task_id="operator_tendency", max_allowed_ece=0.10, min_validation_series=20
    ),
    "anomaly_detection": PromotionThresholdSpec(
        task_id="anomaly_detection",
        requires_baseline_improvement=False,
        max_allowed_ece=None,
        min_validation_series=20,
    ),
}


def resolve_task_spec(name: str) -> PredictionTaskSpec:
    """Resolve a canonical or CLI-alias prediction task specification."""
    norm = name.strip().lower()
    if norm in PREDICTION_TASK_SPECS:
        return PREDICTION_TASK_SPECS[norm]
    for spec in PREDICTION_TASK_SPECS.values():
        if norm in spec.cli_aliases:
            return spec
    raise KeyError(f"Unknown prediction task specification: {name}")
