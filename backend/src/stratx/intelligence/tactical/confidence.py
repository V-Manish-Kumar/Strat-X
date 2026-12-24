"""Statistical reliability, effect sizes, clustered bootstrap, and FDR helpers."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

_WILSON_Z_95 = 1.959963984540054


def wilson_interval(
    successes: int, trials: int, *, z: float = _WILSON_Z_95
) -> tuple[float, float] | None:
    """Return Wilson 95% interval for independent binomial proportions."""
    if trials <= 0:
        return None
    p = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials)) / denom
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def cohens_h(p1: float, p2: float) -> float:
    """Compute signed Cohen's h effect size between two proportions in [0, 1]."""
    c1 = max(0.0, min(1.0, p1))
    c2 = max(0.0, min(1.0, p2))
    return round(2.0 * math.asin(math.sqrt(c1)) - 2.0 * math.asin(math.sqrt(c2)), 6)


def two_proportion_pvalue(k1: int, n1: int, k2: int, n2: int) -> float | None:
    """Two-sided pooled normal-approximation p-value for two independent proportions."""
    if n1 <= 0 or n2 <= 0:
        return None
    total_n = n1 + n2
    pooled = (k1 + k2) / total_n
    se = math.sqrt(max(0.0, pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2)))
    if se == 0.0:
        return 1.0
    z_stat = abs((k1 / n1) - (k2 / n2)) / se
    # Complementary error function gives exact two-sided normal tail probability.
    return round(min(1.0, max(0.0, math.erfc(z_stat / math.sqrt(2.0)))), 8)


def benjamini_hochberg_fdr(p_values: Sequence[float | None]) -> list[float | None]:
    """Apply deterministic Benjamini-Hochberg FDR correction across hypothesis tests."""
    indexed = [(idx, p) for idx, p in enumerate(p_values) if p is not None]
    out: list[float | None] = [None] * len(p_values)
    m = len(indexed)
    if m == 0:
        return out
    indexed.sort(key=lambda pair: pair[1])
    running_min = 1.0
    adjusted_sorted: list[tuple[int, float]] = []
    for rank_rev, (orig_idx, p_val) in enumerate(reversed(indexed)):
        rank = m - rank_rev
        candidate = min(1.0, (p_val * m) / rank)
        running_min = min(running_min, candidate)
        adjusted_sorted.append((orig_idx, round(running_min, 8)))
    for orig_idx, adj in adjusted_sorted:
        out[orig_idx] = adj
    return out


def clustered_series_bootstrap_ci(
    series_clusters: Sequence[tuple[int, int]],
    *,
    n_resamples: int = 300,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Deterministic series-cluster bootstrap 95% CI for correlated round/game proportions.

    `series_clusters` contains `(successes, trials)` aggregated per independent series.
    """
    valid = [(w, t) for w, t in series_clusters if t > 0]
    if len(valid) < 2:
        return None
    rng = random.Random(seed)
    n_clusters = len(valid)
    estimates: list[float] = []
    for _ in range(n_resamples):
        sampled_wins = 0
        sampled_trials = 0
        for _ in range(n_clusters):
            w, t = valid[rng.randrange(n_clusters)]
            sampled_wins += w
            sampled_trials += t
        if sampled_trials > 0:
            estimates.append(sampled_wins / sampled_trials)
    if not estimates:
        return None
    estimates.sort()
    lo_idx = max(0, int(0.025 * (len(estimates) - 1)))
    hi_idx = min(len(estimates) - 1, int(0.975 * (len(estimates) - 1)))
    return (round(estimates[lo_idx], 6), round(estimates[hi_idx], 6))


def clustered_proportion_pvalue(
    series_clusters: Sequence[tuple[int, int]],
    baseline_successes: int,
    baseline_trials: int,
) -> tuple[float | None, float | None]:
    """Series-clustered Taylor-linearized ratio test vs baseline proportion.

    Returns `(p_value, design_effect)` where `design_effect >= 1.0` measures
    intra-series correlation inflation relative to naive independent-round SRS.
    When `baseline_trials <= 2` (exact theoretical parity like 1/2), baseline
    sampling variance is treated as zero.
    """
    valid = [(w, t) for w, t in series_clusters if t > 0]
    if len(valid) < 2 or baseline_trials <= 0:
        return (None, None)
    total_n = sum(t for _, t in valid)
    if total_n <= 0:
        return (None, None)
    p_hat = sum(w for w, _ in valid) / total_n
    p_base = baseline_successes / baseline_trials

    c_cnt = len(valid)
    mean_t = total_n / c_cnt
    # Taylor-linearized cluster ratio variance:
    # Var(p_hat) = sum_c (w_c - p_hat * t_c)^2 / (C * (C - 1) * mean_t^2)
    sq_dev = sum((w - p_hat * t) ** 2 for w, t in valid)
    var_cluster = sq_dev / (c_cnt * (c_cnt - 1) * (mean_t**2))
    var_srs = max(1e-12, (p_hat * (1.0 - p_hat)) / total_n)
    # Apply small-sample conservative floor so cluster SE never undercuts SRS SE.
    deff = max(1.0, var_cluster / var_srs)
    var_team = max(var_cluster, var_srs)
    var_base = (p_base * (1.0 - p_base)) / baseline_trials if baseline_trials > 2 else 0.0
    se = math.sqrt(max(1e-12, var_team + var_base))
    z_stat = abs(p_hat - p_base) / se
    p_val = round(min(1.0, max(0.0, math.erfc(z_stat / math.sqrt(2.0)))), 8)
    return (p_val, round(deff, 4))
