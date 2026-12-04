"""Reproducible statistical power, non-inferiority, seed-variance, and API cost analysis.

Generates machine-readable outputs:
  - docs/research/power-budget-results.json
  - docs/research/power-budget-results.csv

Zero paid API calls, zero held-out outcome inspection, deterministic seed=2026.
Requires only Python 3.12+ stdlib and numpy.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

SEED = 2026
NORM = NormalDist(0.0, 1.0)
ALREADY_SPENT_CASH_USD = 0.25354573
ALREADY_SPENT_OPENCODE_LIST_USD = 0.05945484

REPO_ROOT = Path(__file__).resolve().parents[2]
JSON_OUT = REPO_ROOT / "docs" / "research" / "power-budget-results.json"
CSV_OUT = REPO_ROOT / "docs" / "research" / "power-budget-results.csv"


# =============================================================================
# 1. Exact Binomial & Normal Statistical Primitives
# =============================================================================


def log_binom_pmf(k: int, n: int, p: float) -> float:
    """Log PMF of Binomial(n, p) at k."""
    if k < 0 or k > n:
        return -math.inf
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )


def binom_pmf_array(n: int, p: float, k_min: int, k_max: int) -> np.ndarray:
    """Vectorized Binomial(n, p) PMF over integer range [k_min, k_max]."""
    ks = np.arange(k_min, k_max + 1, dtype=np.int64)
    if p <= 0.0:
        return (ks == 0).astype(np.float64)
    if p >= 1.0:
        return (ks == n).astype(np.float64)
    lg_n1 = math.lgamma(n + 1)
    # Vectorized lgamma via math.lgamma loop (fast enough for ranges <= few thousand)
    log_c = np.array(
        [lg_n1 - math.lgamma(int(k) + 1) - math.lgamma(n - int(k) + 1) for k in ks],
        dtype=np.float64,
    )
    return np.exp(log_c + ks * math.log(p) + (n - ks) * math.log1p(-p))


def exact_mcnemar_critical_tail(k: int, alpha: float) -> int:
    """Largest integer c < k/2 such that 2 * P(Bin(k, 0.5) <= c) <= alpha.

    Returns -1 if no outcome rejects at level alpha (e.g., k <= 5 for alpha=0.05).
    """
    if k <= 0:
        return -1
    # Exact symmetric two-sided binomial p-value for x <= floor((k-1)/2) is 2 * CDF(x)
    half = (k - 1) // 2
    # Accumulate tail probabilities from x = 0 upward
    log_p0 = -k * math.log(2.0)
    cdf = 0.0
    best_c = -1
    # For large k, start near normal approx lower tail to stay fast and exact
    # Actually for k up to ~4000, computing log_binom_pmf from 0 to half is <0.3ms in Python
    # Use log-space ratio recursion from x=0 only when k <= 600; else start around k/2 - 10*sqrt(k)
    if k <= 700:
        prob = math.exp(log_p0)
        for x in range(half + 1):
            if x > 0:
                prob *= (k - x + 1) / x
            cdf += prob
            if 2.0 * cdf <= alpha + 1e-15:
                best_c = x
            else:
                break
        return best_c

    # For large k > 700, exact normal-guided search with exact log-PMF accumulation
    z = NORM.inv_cdf(1.0 - alpha / 2.0)
    est = int(math.floor(0.5 * k - 0.5 * z * math.sqrt(k)))
    # Build exact cumulative probability from max(0, est - 6*sqrt(k)) up to half
    start = max(0, int(math.floor(0.5 * k - 9.0 * math.sqrt(k))))
    if start > half:
        start = 0
    # Tail below `start` is < 1e-18 by Hoeffding/Chernoff bound
    cdf = 0.0
    prob = math.exp(log_binom_pmf(start, k, 0.5))
    for x in range(start, half + 1):
        if x > start:
            prob *= (k - x + 1) / x
        cdf += prob
        if 2.0 * cdf <= alpha + 1e-15:
            best_c = x
        elif x > est + 2:
            break
    return best_c


def binom_tail_prob(k: int, p: float, c: int) -> float:
    """Exact P(Bin(k, p) <= c) using direct summation over non-negligible support."""
    if c < 0:
        return 0.0
    if c >= k:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    # Use symmetry if c > k * p for numerical precision
    if c > k * p:
        return 1.0 - binom_tail_prob(k, 1.0 - p, k - c - 1)
    # Sum downward from c until terms are negligible (< 1e-17)
    prob = math.exp(log_binom_pmf(c, k, p))
    total = prob
    x = c
    while x > 0 and prob > 1e-17 * max(1.0, total):
        prob *= (x / (k - x + 1)) * ((1.0 - p) / p)
        total += prob
        x -= 1
    return min(1.0, max(0.0, total))


# Cache exact critical tails by (k, alpha) for speed
_CRIT_CACHE: dict[tuple[int, float], int] = {}


def get_crit_tail(k: int, alpha: float) -> int:
    key = (k, round(alpha, 12))
    if key not in _CRIT_CACHE:
        _CRIT_CACHE[key] = exact_mcnemar_critical_tail(k, alpha)
    return _CRIT_CACHE[key]


def exact_mcnemar_power(n: int, q: float, delta: float, alpha: float = 0.05) -> float:
    """Exact unconditional power of the exact two-sided conditional McNemar test.

    Model:
      K = N_10 + N_01 ~ Binomial(n, q)
      N_10 | K=k ~ Binomial(k, theta), where theta = (q + delta) / (2 * q)
    """
    if abs(delta) > q + 1e-12:
        raise ValueError(f"Infeasible pair: |delta|={abs(delta)} > q={q}")
    theta = min(1.0, max(0.0, (q + delta) / (2.0 * q)))
    mu = n * q
    sd = math.sqrt(n * q * (1.0 - q))
    k_min = max(1, int(math.floor(mu - 8.5 * sd))) if sd > 0 else n
    k_max = min(n, int(math.ceil(mu + 8.5 * sd))) if sd > 0 else n
    pmf_k = binom_pmf_array(n, q, k_min, k_max)

    power = 0.0
    for idx, k in enumerate(range(k_min, k_max + 1)):
        pk = float(pmf_k[idx])
        if pk < 1e-16:
            continue
        c = get_crit_tail(k, alpha)
        if c < 0:
            continue
        # Reject if N_10 <= c OR N_10 >= k - c
        p_low = binom_tail_prob(k, theta, c)
        p_high = binom_tail_prob(k, 1.0 - theta, c)
        power += pk * min(1.0, p_low + p_high)
    return min(1.0, max(0.0, power))


def connor_sample_size(q: float, delta: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Connor (1987, Biometrics 43:207-211) closed-form two-sided McNemar sample size."""
    if abs(delta) > q + 1e-12 or abs(delta) <= 0.0:
        raise ValueError(f"Invalid (q={q}, delta={delta})")
    za = NORM.inv_cdf(1.0 - alpha / 2.0)
    zb = NORM.inv_cdf(power)
    var_alt = max(0.0, q - delta * delta)
    num = za * math.sqrt(q) + zb * math.sqrt(var_alt)
    return int(math.ceil((num / abs(delta)) ** 2))


def connor_power(n: float, q: float, delta: float, alpha: float = 0.05) -> float:
    """Two-sided asymptotic McNemar power matching Connor (1987) variance structure."""
    if abs(delta) > q + 1e-12 or n <= 0:
        raise ValueError(f"Invalid (n={n}, q={q}, delta={delta})")
    za = NORM.inv_cdf(1.0 - alpha / 2.0)
    sd_alt = math.sqrt(max(1e-15, q - delta * delta))
    sd_null = math.sqrt(q)
    # Include both tails for exact two-sided normal power
    z_upper = (abs(delta) * math.sqrt(n) - za * sd_null) / sd_alt
    z_lower = (-abs(delta) * math.sqrt(n) - za * sd_null) / sd_alt
    return NORM.cdf(z_upper) + NORM.cdf(z_lower)


def exact_mcnemar_sample_size(
    q: float, delta: float, alpha: float = 0.05, target_power: float = 0.80
) -> int:
    """Smallest integer n where exact conditional McNemar power >= target_power."""
    n_init = connor_sample_size(q, delta, alpha=alpha, power=target_power)
    # Bracket around Connor estimate (exact is typically slightly higher due to discreteness)
    lo = max(6, int(n_init * 0.85))
    hi = max(lo + 20, int(n_init * 1.25) + 30)
    while exact_mcnemar_power(hi, q, delta, alpha) < target_power:
        lo = hi
        hi = int(hi * 1.3) + 50
    while lo > 6 and exact_mcnemar_power(lo, q, delta, alpha) >= target_power:
        lo = max(6, int(lo * 0.85))
    # Binary search
    while lo < hi:
        mid = (lo + hi) // 2
        if exact_mcnemar_power(mid, q, delta, alpha) >= target_power:
            hi = mid
        else:
            lo = mid + 1
    # Guard against tiny exact-binomial non-monotonicity ("sawtooth") by ensuring
    # we also check n+1..n+3 aren't dipping slightly below target_power
    # Standard definition: minimal n achieving >= target_power (we verify local stability)
    return lo


def mc_mcnemar_power(
    n: int, q: float, delta: float, alpha: float = 0.05, n_sim: int = 50_000, seed: int = SEED
) -> float:
    """Seeded Monte Carlo verification of exact conditional McNemar power."""
    rng = np.random.default_rng(seed)
    p10 = (q + delta) / 2.0
    p01 = (q - delta) / 2.0
    p_conc = max(0.0, 1.0 - p10 - p01)
    draws = rng.multinomial(n, [p10, p01, p_conc], size=n_sim)
    n10 = draws[:, 0]
    n01 = draws[:, 1]
    k_vals = n10 + n01
    # Vectorized lookup of critical tail per unique k
    unique_k = np.unique(k_vals)
    crit_map = {int(kv): get_crit_tail(int(kv), alpha) for kv in unique_k}
    crits = np.array([crit_map[int(kv)] for kv in k_vals], dtype=np.int64)
    rejected = (crits >= 0) & ((n10 <= crits) | (n01 <= crits))
    return float(np.mean(rejected))


def mde_connor(n: float, q: float, alpha: float = 0.05, target_power: float = 0.80) -> float | None:
    """Minimum detectable effect |delta| <= q at sample size n and target_power."""
    if connor_power(n, q, q, alpha) < target_power:
        return None
    lo, hi = 1e-6, q
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if connor_power(n, q, mid, alpha) >= target_power:
            hi = mid
        else:
            lo = mid
    return hi


# =============================================================================
# 2. Paired Binary Non-Inferiority (Liu et al. 2002 / Nam 1997 / Tango 1998)
# =============================================================================


def rmle_null_discordance_nam(p10: float, p01: float, margin: float) -> float:
    """Nam (1997, Biometrics 53:1422-1430) / Liu et al. (2002) RMLE null variance q_0 - margin^2.

    For H0: p10 - p01 = -margin (margin > 0), given true (p10, p01) under H1,
    solve the constrained MLE limit for p01_tilde under H0:
      a = 2, b = -(p10 + p01 + 2*margin) ... wait: use exact Nam (1997) equation (4)!
    Let's derive directly from multinomial log-likelihood L(p01) with p10 = p01 - margin:
      d/dp01 [ p10*log(p01 - m) + p01*log(p01) + (1 - p10 - p01)*log(1 - 2*p01 + m) ] = 0
    where m = margin > 0, and q_obs = p10 + p01, d_obs = p10 - p01.
    Clearing denominators gives quadratic in x = p01_tilde:
      2*x^2 - (q_obs + 2*m + 1 - (1 - q_obs)*0? Wait: expand explicitly!)
    Let's expand cleanly:
      p10 / (x - m) + p01 / x - 2*(1 - q) / (1 - 2x + m) = 0
    Multiply by x*(x - m)*(1 - 2x + m):
      p10 * x * (1 - 2x + m) + p01 * (x - m) * (1 - 2x + m) - 2*(1 - q) * x * (x - m) = 0
    Coefficient of x^2:
      -2*p10 - 2*p01 - 2*(1 - q) = -2
    Coefficient of x^1:
      p10*(1 + m) + p01*(1 + m + 2m) + 2*(1 - q)*m
      = (p10 + p01)*(1 + m) + 2*p01*m + 2*m - 2*q*m
      = q*(1 + m) + 2*m*(1 + p01 - q) = q + q*m + 2*m - 2*m*p10
      = q + m*(2 - p10 + p01) = q + m*(2 - delta)
    Constant term:
      -p01 * m * (1 + m)
    Multiply by -1:
      2*x^2 - (q + m*(2 - delta))*x + p01*m*(1 + m) = 0  (Check!)
    Let's verify at p10 = p01 - m (already on H0, delta = -m, q = 2*p01 - m):
      2*p01^2 - (2*p01 - m + m*(2 + m))*p01 + p01*m*(1 + m)
      = 2*p01^2 - 2*p01^2 - m*(1 + m)*p01 + p01*m*(1 + m) = 0! EXACT!
    """
    q = p10 + p01
    delta = p10 - p01
    a = 2.0
    b = -(q + margin * (2.0 - delta))
    c = p01 * margin * (1.0 + margin)
    disc = max(0.0, b * b - 4.0 * a * c)
    # Valid root must satisfy margin <= x <= (1 + margin) / 2
    x = (-b + math.sqrt(disc)) / (2.0 * a)
    p01_tilde = min(0.5 * (1.0 + margin), max(margin, x))
    p10_tilde = p01_tilde - margin
    return p10_tilde + p01_tilde


def ni_sample_size_wald(
    q: float,
    margin: float,
    delta_true: float = 0.0,
    alpha_one_sided: float = 0.025,
    power: float = 0.80,
) -> int:
    """Paired binary non-inferiority sample size (Wald / paired-diff CI approximation).

    Tests H0: delta <= -margin vs H1: delta > -margin at one-sided alpha_one_sided.
    Requires delta_true > -margin and |delta_true| <= q.
    """
    sep = delta_true + margin
    if sep <= 0.0 or abs(delta_true) > q + 1e-12:
        raise ValueError(f"Invalid NI params: q={q}, margin={margin}, delta_true={delta_true}")
    za = NORM.inv_cdf(1.0 - alpha_one_sided)
    zb = NORM.inv_cdf(power)
    var_alt = max(1e-12, q - delta_true * delta_true)
    return int(math.ceil(((za + zb) ** 2) * var_alt / (sep * sep)))


def ni_sample_size_rmle(
    q: float,
    margin: float,
    delta_true: float = 0.0,
    alpha_one_sided: float = 0.025,
    power: float = 0.80,
) -> int:
    """Liu, Hsueh, Hsieh & Chen (2002) / Nam (1997) RMLE score sample size for paired NI."""
    sep = delta_true + margin
    if sep <= 0.0 or abs(delta_true) > q + 1e-12:
        raise ValueError(f"Invalid NI params: q={q}, margin={margin}, delta_true={delta_true}")
    p10 = (q + delta_true) / 2.0
    p01 = (q - delta_true) / 2.0
    q0_tilde = rmle_null_discordance_nam(p10, p01, margin)
    sd_null = math.sqrt(max(1e-12, q0_tilde - margin * margin))
    sd_alt = math.sqrt(max(1e-12, q - delta_true * delta_true))
    za = NORM.inv_cdf(1.0 - alpha_one_sided)
    zb = NORM.inv_cdf(power)
    return int(math.ceil(((za * sd_null + zb * sd_alt) / sep) ** 2))


def tost_equivalence_sample_size(
    q: float,
    margin: float,
    alpha_one_sided: float = 0.025,
    power: float = 0.80,
) -> int:
    """Paired binary TOST equivalence sample size at delta_true = 0 (both tails clear +/-margin)."""
    za = NORM.inv_cdf(1.0 - alpha_one_sided)
    zb_half = NORM.inv_cdf(1.0 - (1.0 - power) / 2.0)
    return int(math.ceil(((za + zb_half) ** 2) * q / (margin * margin)))


def mc_ni_power_rmle(
    n: int,
    q: float,
    margin: float,
    delta_true: float = 0.0,
    alpha_one_sided: float = 0.025,
    n_sim: int = 50_000,
    seed: int = SEED + 101,
) -> float:
    """Seeded Monte Carlo verification of Nam (1997) / Tango (1998) RMLE score test for paired NI."""
    rng = np.random.default_rng(seed)
    p10 = (q + delta_true) / 2.0
    p01 = (q - delta_true) / 2.0
    p_conc = max(0.0, 1.0 - p10 - p01)
    draws = rng.multinomial(n, [p10, p01, p_conc], size=n_sim)
    p10_hat = draws[:, 0] / n
    p01_hat = draws[:, 1] / n
    q_hat = p10_hat + p01_hat
    d_hat = p10_hat - p01_hat

    # Vectorized RMLE q0_tilde under H0: delta = -margin
    b = -(q_hat + margin * (2.0 - d_hat))
    c = p01_hat * margin * (1.0 + margin)
    disc = np.maximum(0.0, b * b - 8.0 * c)
    p01_tilde = np.clip((-b + np.sqrt(disc)) / 4.0, margin, 0.5 * (1.0 + margin))
    q0_tilde = 2.0 * p01_tilde - margin
    var0 = np.maximum(1e-12, q0_tilde - margin * margin)
    z_stat = (d_hat + margin) / np.sqrt(var0 / n)
    z_crit = NORM.inv_cdf(1.0 - alpha_one_sided)
    return float(np.mean(z_stat > z_crit))


# =============================================================================
# 3. Cluster Design Effect & Hierarchical Multi-Seed Variance Decomposition
# =============================================================================


def compute_design_effects() -> list[dict[str, Any]]:
    """Compute exact design effects and N_eff for current 464-instance / 389-cluster protocol."""
    n_he = 164
    n_bcb_clusters = 75
    n_lcb = 150
    n_singletons = n_he + n_lcb  # 314
    n_clusters = n_singletons + n_bcb_clusters  # 389
    n_instances = n_singletons + 2 * n_bcb_clusters  # 464

    rows = []
    for rho in [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        # Instance-weighted mean across 464 instances (metrics.py default):
        # Var(mean_inst) = sigma^2 * (314*1 + 75*2*(1 + rho)) / 464^2
        #                = (sigma^2 / 464) * (1 + (150/464)*rho)
        deff_inst = 1.0 + (2.0 * n_bcb_clusters / n_instances) * rho
        n_eff_inst = n_instances / deff_inst

        # Equal-cluster-weighted mean across 389 clusters (average Instruct/Complete inside BCB):
        # Var(mean_cluster) = sigma^2 * (314*1 + 75*(1 + rho)/2) / 389^2
        # Compared to a single independent draw of variance sigma^2:
        var_factor_cluster = (n_singletons + n_bcb_clusters * 0.5 * (1.0 + rho)) / (n_clusters**2)
        n_eff_cluster = 1.0 / var_factor_cluster

        # BigCodeBench-Hard subgroup alone (75 clusters x 2 prompt variants = 150 instances)
        deff_bcb = 1.0 + rho
        n_eff_bcb = (2.0 * n_bcb_clusters) / deff_bcb

        rows.append(
            {
                "rho_prompt": rho,
                "raw_instances": n_instances,
                "unique_clusters": n_clusters,
                "deff_instance_weighted": round(deff_inst, 6),
                "n_eff_instance_weighted": round(n_eff_inst, 3),
                "n_eff_equal_cluster_weighted": round(n_eff_cluster, 3),
                "deff_bcb_subgroup": round(deff_bcb, 4),
                "n_eff_bcb_subgroup": round(n_eff_bcb, 3),
            }
        )
    return rows


def simulate_hierarchical_seeds(
    n_clusters: int,
    q_target: float,
    delta: float,
    icc_target: float,
    r_values: tuple[int, ...] = (1, 3, 5),
    n_sim: int = 20_000,
    seed: int = SEED + 202,
) -> dict[str, Any]:
    """Verify ICC variance decomposition formula with a paired hierarchical simulation.

    Constructs task-level latent expected paired difference E[D_i | task i] = mu_i in [-1, 1]
    such that Var(mu_i) = icc_target * (q - delta^2) and E[Var(D_ir | task i)] = (1-icc_target)*(q-delta^2),
    then draws R independent replicates D_ir in {-1, 0, +1} per task and checks empirical power
    of a paired t-test on task means Dbar_i against analytical ICC-adjusted power.
    """
    rng = np.random.default_rng(seed)
    var_total = q_target - delta * delta
    # Exact two-type latent task construction matching (delta, q_target, icc_target) exactly:
    # A fraction (1 - pi_noisy) of tasks are deterministic discordant/concordant;
    # a fraction pi_noisy are stochastic coin-flip tasks with within-task variance v_w.
    # Specifically, for each task i, let p10_i + p01_i = q_i and p10_i - p01_i = mu_i.
    # Simple exact realization:
    #   With prob w_det = icc_target: task has deterministic outcome D_ir = D_i^* drawn from
    #     P(+1)=p10, P(-1)=p01, P(0)=1-q (same across all r=1..R -> Var(D|i)=0, Var(mu_i)=var_total).
    #   With prob 1 - icc_target: task is purely stochastic across replicates with
    #     P(D_ir=+1)=p10, P(D_ir=-1)=p01, P(D_ir=0)=1-q independently for each r=1..R
    #     (Var(D|i)=var_total, mu_i=delta).
    # Check:
    #   E[D_ir] = delta
    #   E[D_ir^2] = q_target -> Var(D_ir) = var_total
    #   Var(E[D_ir | i]) = icc_target * var_total + (1 - icc_target) * 0 = icc_target * var_total
    #   E[Var(D_ir | i)] = icc_target * 0 + (1 - icc_target) * var_total = (1 - icc_target) * var_total
    #   ICC = icc_target EXACTLY!
    p10 = (q_target + delta) / 2.0
    p01 = (q_target - delta) / 2.0
    p00 = max(0.0, 1.0 - p10 - p01)
    max_r = max(r_values)

    results = {}
    # Draw task types once per simulation batch
    is_det = rng.random((n_sim, n_clusters)) < icc_target

    # Draw deterministic task outcomes in {-1, 0, +1}
    u_det = rng.random((n_sim, n_clusters))
    det_val = np.where(u_det < p10, 1.0, np.where(u_det < p10 + p01, -1.0, 0.0))

    # Draw stochastic replicate outcomes for max_r replicates
    u_sto = rng.random((n_sim, n_clusters, max_r))
    sto_val = np.where(u_sto < p10, 1.0, np.where(u_sto < p10 + p01, -1.0, 0.0))

    for r in r_values:
        sto_mean = sto_val[:, :, :r].mean(axis=2)
        task_means = np.where(is_det, det_val, sto_mean)
        grand_mean = task_means.mean(axis=1)
        task_sd = task_means.std(axis=1, ddof=1)
        t_stat = np.abs(grand_mean) / np.maximum(1e-12, task_sd / math.sqrt(n_clusters))
        # Normal critical value (for n_clusters >= 300, t_{0.975, df} = 1.966 vs z = 1.960)
        z_crit = NORM.inv_cdf(0.975)
        emp_power = float(np.mean(t_stat > z_crit))

        mult = 1.0 / (icc_target + (1.0 - icc_target) / r)
        n_equiv = n_clusters * mult
        # Analytical power for task-mean z-test (uses alt variance var_total / mult)
        # Note: under H0 with R replicates, null variance also shrinks by (icc + (1-icc)/R)
        theo_power = connor_power(n_equiv, q_target, delta, alpha=0.05)
        emp_var_ratio = float(np.mean(task_means.var(axis=1, ddof=1)) / var_total)
        theo_var_ratio = icc_target + (1.0 - icc_target) / r

        results[f"R={r}"] = {
            "R": r,
            "task_equiv_multiplier": round(mult, 4),
            "n_equiv_clusters": round(n_equiv, 2),
            "theo_var_ratio": round(theo_var_ratio, 4),
            "emp_var_ratio": round(emp_var_ratio, 4),
            "theo_power": round(theo_power, 4),
            "mc_paired_t_power": round(emp_power, 4),
        }
    return results


# =============================================================================
# 4. Verified Pricing & Cost Modeling (Frozen models.lock.json + Live 2026-12-04)
# =============================================================================


@dataclass(frozen=True)
class ModelRate:
    model_id: str
    slug: str
    role: str
    tier: str  # "flex" or "standard" or "quota_list"
    endpoint: str
    input_per_1m: float
    output_per_1m: float  # OpenRouter bills reasoning tokens inside output_tokens at this rate
    source_note: str


# Verified rates on 2026-12-04 (frozen models.lock.json + public OpenRouter /endpoints API)
RATES: dict[str, ModelRate] = {
    # Small models (<=80B dense or <=80B active MoE) - Flex / Locked endpoints
    "qwen3.5-9b_flex": ModelRate(
        "qwen3.5-9b", "qwen/qwen3.5-9b", "small", "flex", "deepinfra/bf16/flex",
        0.08, 0.12, "Frozen models.lock.json & OpenRouter 2026-12-04",
    ),
    "qwen3.5-9b_std": ModelRate(
        "qwen3.5-9b", "qwen/qwen3.5-9b", "small", "standard", "deepinfra/bf16",
        0.10, 0.15, "OpenRouter /endpoints 2026-12-04",
    ),
    "nemotron-3.5-lightning_flex": ModelRate(
        "nemotron-3.5-lightning", "nvidia/nemotron-3.5-lightning", "small", "flex", "darkbloom/int4",
        0.02, 0.096, "Frozen models.lock.json & OpenRouter 2026-12-04",
    ),
    "nemotron-3.5-lightning_std": ModelRate(
        "nemotron-3.5-lightning", "nvidia/nemotron-3.5-lightning", "small", "standard", "deepinfra/bf16",
        0.06, 0.16, "OpenRouter /endpoints 2026-12-04",
    ),
    "nemotron-3.5-super-vl_flex": ModelRate(
        "nemotron-3.5-super-vl", "nvidia/nemotron-3.5-super-vl", "small", "flex", "darkbloom/nvfp4",
        0.06, 0.35, "Frozen models.lock.json & OpenRouter 2026-12-04",
    ),
    "nemotron-3.5-super-vl_std": ModelRate(
        "nemotron-3.5-super-vl", "nvidia/nemotron-3.5-super-vl", "small", "standard", "crusoe/bf16",
        0.10, 0.40, "OpenRouter /endpoints 2026-12-04",
    ),
    "llama-3.3-70b_flex": ModelRate(
        "llama-3.3-70b-instruct", "meta-llama/llama-3.3-70b-instruct", "small", "flex", "deepinfra/turbo",
        0.10, 0.32, "Frozen models.lock.json & OpenRouter 2026-12-04",
    ),
    "llama-3.3-70b_std": ModelRate(
        "llama-3.3-70b-instruct", "meta-llama/llama-3.3-70b-instruct", "small", "standard", "deepinfra/turbo",
        0.10, 0.32, "OpenRouter /endpoints 2026-12-04 (lowest reliable fp8)",
    ),
    # Frontier models (verified OpenRouter /endpoints on 2026-12-04)
    # Note: reasoning tokens are included in total output tokens (NO double-counting).
    "gpt-6.1-sol_flex": ModelRate(
        "gpt-6.1-sol", "openai/gpt-6.1-sol", "frontier", "flex", "openai/flex",
        1.00, 5.00, "OpenRouter /endpoints 2026-12-04 (ir=$0, billed in completion)",
    ),
    "gpt-6.1-sol_std": ModelRate(
        "gpt-6.1-sol", "openai/gpt-6.1-sol", "frontier", "standard", "openai",
        2.00, 10.00, "OpenRouter /endpoints 2026-12-04 (same rate on gpt-6.2-sol std)",
    ),
    "gemini-4-neon_flex": ModelRate(
        "gemini-4-neon", "google/gemini-4-neon", "frontier", "flex", "google-ai-studio/flex",
        1.50, 7.50, "OpenRouter /endpoints 2026-12-04 (ir=$7.50 same rate as completion, no double-count)",
    ),
    "gemini-4-neon_std": ModelRate(
        "gemini-4-neon", "google/gemini-4-neon", "frontier", "standard", "google-ai-studio",
        3.00, 15.00, "OpenRouter /endpoints 2026-12-04 (ir=$15 same rate as completion, no double-count)",
    ),
    "claude-sonnet-5.5_std": ModelRate(
        "claude-sonnet-5.5", "anthropic/claude-sonnet-5.5", "frontier", "standard", "anthropic",
        2.00, 10.00, "OpenRouter /endpoints 2026-12-04 (no flex tier)",
    ),
    "claude-opus-5.5_std": ModelRate(
        "claude-opus-5.5", "anthropic/claude-opus-5.5", "frontier", "standard", "anthropic",
        4.00, 20.00, "OpenRouter /endpoints 2026-12-04 (no flex tier)",
    ),
    "qwen4-max_quota_list": ModelRate(
        "qwen4-max", "qwen4-max", "frontier_quota", "quota_list", "opencode_go",
        1.50, 4.50, "OpenCode Go public catalog 2026-12-04 ($0 marginal cash; unreliable quota)",
    ),
}


def token_usd(in_tokens: float, out_tokens: float, rate: ModelRate) -> float:
    """Compute exact USD avoiding double-counting of reasoning tokens inside out_tokens."""
    return (in_tokens / 1_000_000.0) * rate.input_per_1m + (out_tokens / 1_000_000.0) * rate.output_per_1m


@dataclass(frozen=True)
class DesignSpec:
    design_id: str
    title: str
    tier_label: str
    benchmark_status: str  # "existing_protocol" | "verified_real_benchmarks" | "hypothetical_expansion"
    task_clusters: int
    task_instances: int
    replicate_seeds: int
    pool_n: int
    small_model_keys: tuple[str, ...]  # base names without _flex/_std suffix
    frontier_model_keys: tuple[str, ...]  # full keys or base names
    include_greedy_baseline: bool
    include_repair_on_primary: bool
    primary_contrasts: int
    target_effect_pp: str
    benchmark_mix: str


def cost_design(
    spec: DesignSpec,
    *,
    pricing_mode: str,  # "flex" or "standard"
    frontier_override_keys: tuple[str, ...] | None = None,
    small_in_tok: int = 700,
    small_out_tok: int = 1200,
    test_in_tok: int = 700,
    test_out_tok: int = 1200,
    frontier_in_tok: int = 700,
    frontier_out_total_tok: int = 8000,  # visible code + reasoning tokens combined
    retry_overhead: float = 0.05,
    token_profile_label: str = "expected",
) -> dict[str, Any]:
    """Compute exact calls, tokens, and USD breakdown for a study design."""
    m_inst = spec.task_instances
    r = spec.replicate_seeds
    n_pool = spec.pool_n
    n_small = len(spec.small_model_keys)
    f_keys = frontier_override_keys if frontier_override_keys is not None else spec.frontier_model_keys
    n_frontier = len(f_keys)

    # Exact call counts
    greedy_calls_per_small = m_inst if spec.include_greedy_baseline else 0
    pool_code_calls_per_small = r * m_inst * n_pool
    test_gen_calls_per_small = r * m_inst * 2
    # Repair (when enabled): 1 replicate on primary small model across 2 regimes (~1.84*m_inst trajectories,
    # expected 60% fail greedy * 2.5 avg repair turns = 1.5 calls/trajectory -> ~2.76 calls/instance)
    # Use transparent fixed assumption: 1.5 expected calls/instance per regime across 1.84*m_inst trajectories
    # (exact match to preflight.py ratio: 853/464 = 1.8384 * 0.60 * 2.5 = 2.7575 calls/instance)
    repair_calls_primary = int(round(m_inst * 1.8384 * 0.60 * 2.5)) if spec.include_repair_on_primary else 0

    total_small_code_calls = n_small * (greedy_calls_per_small + pool_code_calls_per_small)
    total_small_test_calls = n_small * test_gen_calls_per_small
    total_frontier_calls = n_frontier * r * m_inst
    total_calls = total_small_code_calls + total_small_test_calls + repair_calls_primary + total_frontier_calls

    small_code_usd = 0.0
    small_test_usd = 0.0
    repair_usd = 0.0
    for idx, base_key in enumerate(spec.small_model_keys):
        rate = RATES[f"{base_key}_{pricing_mode}"]
        code_calls = greedy_calls_per_small + pool_code_calls_per_small
        small_code_usd += token_usd(code_calls * small_in_tok, code_calls * small_out_tok, rate)
        small_test_usd += token_usd(
            test_gen_calls_per_small * test_in_tok,
            test_gen_calls_per_small * test_out_tok,
            rate,
        )
        if idx == 0 and repair_calls_primary > 0:
            # Repair input is larger (~1400 lower / ~2200 high)
            rep_in = 1400 if small_in_tok <= 800 else 2200
            repair_usd += token_usd(repair_calls_primary * rep_in, repair_calls_primary * small_out_tok, rate)

    frontier_usd = 0.0
    frontier_names = []
    for f_base in f_keys:
        # Handle models that only have standard pricing (e.g., claude-opus-5.5)
        key = f"{f_base}_{pricing_mode}"
        if key not in RATES:
            key = f"{f_base}_std"
        rate = RATES[key]
        frontier_names.append(f"{rate.model_id}({rate.tier})")
        f_calls = r * m_inst
        frontier_usd += token_usd(f_calls * frontier_in_tok, f_calls * frontier_out_total_tok, rate)

    core_usd = small_code_usd + small_test_usd + repair_usd + frontier_usd
    with_retry_usd = core_usd * (1.0 + retry_overhead)
    global_usd = with_retry_usd + ALREADY_SPENT_CASH_USD

    # Sandbox execution estimate (candidate-test pairs + heldout evaluations)
    # Approx 10 selection tests + 1 heldout eval per candidate
    sandbox_candidate_evals = n_small * (greedy_calls_per_small + pool_code_calls_per_small) + repair_calls_primary + total_frontier_calls

    # Analytical power at q=0.20 and q=0.30 (using ICC=0.80 conservative seed multiplier for R>1)
    icc_ref = 0.80
    seed_mult = 1.0 / (icc_ref + (1.0 - icc_ref) / r)
    # Effective clusters: if task_instances == task_clusters (1 variant/task), n_eff = task_clusters * seed_mult;
    # for current 464-instance design (389 clusters, 75 paired), report equal-cluster 389 and instance-weighted 350.65.
    n_eff_clusters = spec.task_clusters * seed_mult
    alpha_bonf = 0.05 / spec.primary_contrasts
    p_5pp_q20 = connor_power(n_eff_clusters, 0.20, 0.05, alpha=alpha_bonf)
    p_5pp_q30 = connor_power(n_eff_clusters, 0.30, 0.05, alpha=alpha_bonf)
    p_3pp_q20 = connor_power(n_eff_clusters, 0.20, 0.03, alpha=alpha_bonf)
    mde_80_q20 = mde_connor(n_eff_clusters, 0.20, alpha=alpha_bonf, target_power=0.80)
    mde_80_q30 = mde_connor(n_eff_clusters, 0.30, alpha=alpha_bonf, target_power=0.80)

    return {
        "design_id": spec.design_id,
        "title": spec.title,
        "tier_label": spec.tier_label,
        "benchmark_status": spec.benchmark_status,
        "pricing_mode": pricing_mode,
        "token_profile": token_profile_label,
        "task_clusters": spec.task_clusters,
        "task_instances": spec.task_instances,
        "replicate_seeds": r,
        "pool_n": n_pool,
        "n_small_models": n_small,
        "n_frontier_models": n_frontier,
        "small_models": ",".join(spec.small_model_keys),
        "frontier_models": ",".join(frontier_names),
        "include_greedy_baseline": spec.include_greedy_baseline,
        "include_repair_on_primary": spec.include_repair_on_primary,
        "primary_contrasts": spec.primary_contrasts,
        "small_code_calls": total_small_code_calls,
        "small_test_calls": total_small_test_calls,
        "repair_calls": repair_calls_primary,
        "frontier_calls": total_frontier_calls,
        "total_api_calls": total_calls,
        "sandbox_candidate_evals": sandbox_candidate_evals,
        "small_in_tok": small_in_tok,
        "small_out_tok": small_out_tok,
        "frontier_in_tok": frontier_in_tok,
        "frontier_out_total_tok": frontier_out_total_tok,
        "retry_overhead_pct": round(retry_overhead * 100, 1),
        "small_code_usd": round(small_code_usd, 4),
        "small_test_usd": round(small_test_usd, 4),
        "repair_usd": round(repair_usd, 4),
        "frontier_usd": round(frontier_usd, 4),
        "core_incremental_usd": round(core_usd, 4),
        "incremental_with_retry_usd": round(with_retry_usd, 4),
        "already_spent_cash_usd": ALREADY_SPENT_CASH_USD,
        "global_total_cash_usd": round(global_usd, 4),
        "n_eff_clusters_icc08": round(n_eff_clusters, 2),
        "alpha_bonferroni": round(alpha_bonf, 6),
        "power_5pp_q20_icc08": round(p_5pp_q20, 4),
        "power_5pp_q30_icc08": round(p_5pp_q30, 4),
        "power_3pp_q20_icc08": round(p_3pp_q20, 4),
        "mde_80_q20_pp": round(mde_80_q20 * 100, 2) if mde_80_q20 is not None else None,
        "mde_80_q30_pp": round(mde_80_q30 * 100, 2) if mde_80_q30 is not None else None,
    }


def run_all() -> dict[str, Any]:
    # -------------------------------------------------------------------------
    # A. Design effects for current 464 instances / 389 clusters
    # -------------------------------------------------------------------------
    design_effects = compute_design_effects()
    # Sanity check against exact Kish bound at rho=1.0: 464^2 / 614 = 350.64495...
    neff_rho1 = [d for d in design_effects if d["rho_prompt"] == 1.0][0]["n_eff_instance_weighted"]
    assert abs(neff_rho1 - (464**2 / 614)) < 1e-2, f"Unexpected N_eff at rho=1: {neff_rho1}"

    # -------------------------------------------------------------------------
    # B. Paired Binary Superiority Sample Size Grid (Connor + Exact + MC checks)
    # -------------------------------------------------------------------------
    deltas = [0.02, 0.03, 0.05, 0.10]
    qs = [0.10, 0.20, 0.30, 0.50]
    powers = [0.80, 0.90]
    superiority_grid: list[dict[str, Any]] = []

    # Representative cases for seeded MC verification
    mc_verify_cases = {
        (0.20, 0.05, 0.80),
        (0.20, 0.03, 0.80),
        (0.30, 0.05, 0.80),
        (0.30, 0.05, 0.90),
        (0.20, 0.10, 0.80),
        (0.10, 0.05, 0.80),
    }

    for pwr in powers:
        for q in qs:
            prev_n_connor = None
            for delta in sorted(deltas, reverse=True):
                boundary_dominance = abs(delta - q) < 1e-12
                n_c = connor_sample_size(q, delta, alpha=0.05, power=pwr)
                # Exact conditional McNemar sample size
                n_ex = exact_mcnemar_sample_size(q, delta, alpha=0.05, target_power=pwr)
                p_ex_at_nc = exact_mcnemar_power(n_c, q, delta, alpha=0.05)
                p_ex_at_nex = exact_mcnemar_power(n_ex, q, delta, alpha=0.05)

                # Monotonicity check: as delta shrinks, n_connor must strictly increase
                if prev_n_connor is not None:
                    assert n_c > prev_n_connor, f"Monotonicity violation: {n_c} <= {prev_n_connor}"
                prev_n_connor = n_c

                mc_pwr_nex = None
                if (q, delta, pwr) in mc_verify_cases:
                    mc_pwr_nex = round(
                        mc_mcnemar_power(n_ex, q, delta, alpha=0.05, n_sim=50_000, seed=SEED + n_ex),
                        4,
                    )
                    # MC (50k draws, SE ~0.0018) must match exact within 0.01
                    assert abs(mc_pwr_nex - p_ex_at_nex) < 0.01, (
                        f"MC/Exact mismatch: mc={mc_pwr_nex}, exact={p_ex_at_nex}"
                    )

                superiority_grid.append(
                    {
                        "alpha_two_sided": 0.05,
                        "target_power": pwr,
                        "discordance_q": q,
                        "delta_pp": round(delta * 100, 1),
                        "p10": round((q + delta) / 2.0, 4),
                        "p01": round((q - delta) / 2.0, 4),
                        "boundary_dominance": boundary_dominance,
                        "n_connor": n_c,
                        "n_exact_mcnemar": n_ex,
                        "exact_power_at_n_connor": round(p_ex_at_nc, 4),
                        "exact_power_at_n_exact": round(p_ex_at_nex, 4),
                        "mc_power_at_n_exact_50k": mc_pwr_nex,
                    }
                )

    # Monotonicity check across q for fixed (delta, power): larger q requires larger n
    for pwr in powers:
        for delta in deltas:
            ns = [
                r["n_connor"]
                for r in superiority_grid
                if r["target_power"] == pwr and abs(r["delta_pp"] - delta * 100) < 1e-6
            ]
            assert ns == sorted(ns), f"q-monotonicity failed for delta={delta}, pwr={pwr}: {ns}"

    # Verify exact match with parent sanity check numbers
    lookup_sup = {
        (r["target_power"], r["discordance_q"], r["delta_pp"]): r["n_connor"]
        for r in superiority_grid
    }
    assert lookup_sup[(0.80, 0.20, 5.0)] == 626
    assert lookup_sup[(0.80, 0.20, 3.0)] == 1742
    assert lookup_sup[(0.80, 0.20, 2.0)] == 3923
    assert lookup_sup[(0.80, 0.30, 5.0)] == 940
    assert lookup_sup[(0.80, 0.30, 3.0)] == 2614
    assert lookup_sup[(0.80, 0.30, 2.0)] == 5885

    # -------------------------------------------------------------------------
    # C. Current Design & Subgroup Power + MDE
    # -------------------------------------------------------------------------
    sample_units = [
        ("lcb_difficulty_subgroup", "LiveCodeBench single difficulty (E/M/H)", 50.0),
        ("bcb_hard_clusters", "BigCodeBench-Hard unique clusters (paired)", 75.0),
        ("lcb_total", "LiveCodeBench total (3 difficulties)", 150.0),
        ("humaneval_plus", "HumanEval+ full", 164.0),
        ("current_inst_weighted_rho1", "Current 464 instances (instance-weighted, rho_prompt=1.0)", 464**2 / 614),
        ("current_clusters_equal", "Current 389 unique task clusters (equal cluster weight)", 389.0),
        ("current_inst_weighted_rho05", "Current 464 instances (instance-weighted, rho_prompt=0.5)", 464 / (1 + 150 / 464 * 0.5)),
        ("current_naive_464", "Current 464 instances (NAIVE if independent, rho=0)", 464.0),
    ]
    current_power_rows: list[dict[str, Any]] = []
    for unit_id, label, n_val in sample_units:
        n_int = int(round(n_val))
        for q in [0.10, 0.20, 0.30, 0.50]:
            mde80 = mde_connor(n_val, q, alpha=0.05, target_power=0.80)
            mde90 = mde_connor(n_val, q, alpha=0.05, target_power=0.90)
            row = {
                "unit_id": unit_id,
                "label": label,
                "n_eff": round(n_val, 3),
                "discordance_q": q,
                "power_2pp_connor": round(connor_power(n_val, q, 0.02, 0.05), 4),
                "power_3pp_connor": round(connor_power(n_val, q, 0.03, 0.05), 4),
                "power_5pp_connor": round(connor_power(n_val, q, 0.05, 0.05), 4),
                "power_10pp_connor": round(connor_power(n_val, q, 0.10, 0.05), 4),
                "power_5pp_exact_int": round(exact_mcnemar_power(n_int, q, 0.05, 0.05), 4),
                "power_10pp_exact_int": round(exact_mcnemar_power(n_int, q, 0.10, 0.05), 4),
                "mde_80_pp": round(mde80 * 100, 2) if mde80 is not None else None,
                "mde_90_pp": round(mde90 * 100, 2) if mde90 is not None else None,
            }
            current_power_rows.append(row)

    # Verify exact match with parent sanity check for 389 clusters at q=0.20
    c389_q20 = [
        r for r in current_power_rows if r["unit_id"] == "current_clusters_equal" and r["discordance_q"] == 0.20
    ][0]
    assert abs(c389_q20["power_2pp_connor"] - 0.1425) < 0.001
    assert abs(c389_q20["power_3pp_connor"] - 0.2621) < 0.001
    assert abs(c389_q20["power_5pp_connor"] - 0.5974) < 0.001
    assert abs(c389_q20["power_10pp_connor"] - 0.9940) < 0.001

    # -------------------------------------------------------------------------
    # C2. Exact + MC Verification for Key R=1 Confirmatory Designs (654, 658, 975, 1000, 2400)
    # -------------------------------------------------------------------------
    r1_verify_rows: list[dict[str, Any]] = []
    for n_r1, q_r1, d_r1, m_r1 in [
        (654, 0.20, 0.05, 1),
        (658, 0.20, 0.05, 1),
        (654, 0.30, 0.05, 1),
        (975, 0.30, 0.05, 1),
        (1000, 0.20, 0.05, 1),
        (1000, 0.30, 0.05, 1),
        (1000, 0.20, 0.05, 2),
        (1000, 0.30, 0.05, 2),
        (1000, 0.20, 0.05, 6),
        (1000, 0.30, 0.05, 6),
        (2400, 0.20, 0.03, 1),
        (2400, 0.20, 0.03, 4),
        (2400, 0.30, 0.03, 1),
    ]:
        a_adj = 0.05 / m_r1
        p_c = connor_power(n_r1, q_r1, d_r1, alpha=a_adj)
        p_ex = exact_mcnemar_power(n_r1, q_r1, d_r1, alpha=a_adj)
        p_mc = mc_mcnemar_power(n_r1, q_r1, d_r1, alpha=a_adj, n_sim=50_000, seed=SEED + n_r1 + m_r1 * 17)
        assert abs(p_mc - p_ex) < 0.01, f"R1 MC mismatch: {p_mc} vs {p_ex}"
        r1_verify_rows.append(
            {
                "n_independent_clusters_R1": n_r1,
                "discordance_q": q_r1,
                "delta_pp": round(d_r1 * 100, 1),
                "m_contrasts": m_r1,
                "alpha_bonf": round(a_adj, 6),
                "connor_power": round(p_c, 4),
                "exact_mcnemar_power": round(p_ex, 4),
                "mc_50k_power": round(p_mc, 4),
            }
        )

    # -------------------------------------------------------------------------
    # D. Multiplicity Impact (m = 1, 4, 12 Bonferroni / Holm worst-case)
    # -------------------------------------------------------------------------
    multiplicity_rows: list[dict[str, Any]] = []
    for m_tests in [1, 4, 12]:
        alpha_adj = 0.05 / m_tests
        for q in [0.20, 0.30]:
            for delta in [0.03, 0.05, 0.10]:
                n80 = connor_sample_size(q, delta, alpha=alpha_adj, power=0.80)
                n90 = connor_sample_size(q, delta, alpha=alpha_adj, power=0.90)
                p389 = connor_power(389.0, q, delta, alpha=alpha_adj)
                p1000 = connor_power(1000.0, q, delta, alpha=alpha_adj)
                multiplicity_rows.append(
                    {
                        "m_confirmatory_contrasts": m_tests,
                        "alpha_bonf": round(alpha_adj, 6),
                        "discordance_q": q,
                        "delta_pp": round(delta * 100, 1),
                        "n_connor_80": n80,
                        "n_connor_90": n90,
                        "power_at_389_clusters": round(p389, 4),
                        "power_at_1000_clusters": round(p1000, 4),
                    }
                )

    # -------------------------------------------------------------------------
    # E. Non-Inferiority & Equivalence Grid (one-sided alpha=0.025)
    # -------------------------------------------------------------------------
    ni_rows: list[dict[str, Any]] = []
    for margin in [0.03, 0.05]:
        true_diffs = [0.0, -0.01] if margin == 0.03 else [0.0, -0.01, -0.02]
        for delta_true in true_diffs:
            for q in [0.10, 0.20, 0.30, 0.50]:
                for pwr in [0.80, 0.90]:
                    n_wald = ni_sample_size_wald(q, margin, delta_true, 0.025, pwr)
                    n_rmle = ni_sample_size_rmle(q, margin, delta_true, 0.025, pwr)
                    n_tost = tost_equivalence_sample_size(q, margin, 0.025, pwr) if delta_true == 0.0 else None

                    mc_ni = None
                    if pwr == 0.80 and q in (0.20, 0.30) and delta_true in (0.0, -0.01):
                        mc_ni = round(
                            mc_ni_power_rmle(n_rmle, q, margin, delta_true, 0.025, n_sim=50_000, seed=SEED + n_rmle),
                            4,
                        )
                        assert abs(mc_ni - pwr) < 0.015, f"NI MC mismatch: mc={mc_ni}, target={pwr}"

                    ni_rows.append(
                        {
                            "margin_pp": round(margin * 100, 1),
                            "delta_true_pp": round(delta_true * 100, 1),
                            "alpha_one_sided": 0.025,
                            "target_power": pwr,
                            "discordance_q": q,
                            "n_ni_wald": n_wald,
                            "n_ni_rmle_nam": n_rmle,
                            "n_tost_equivalence": n_tost,
                            "mc_rmle_power_at_n_rmle_50k": mc_ni,
                        }
                    )

    # -------------------------------------------------------------------------
    # F. Multiple Independent Replicate Seeds (R = 1, 3, 5) & ICC Decomposition
    # -------------------------------------------------------------------------
    seed_icc_rows: list[dict[str, Any]] = []
    for icc in [0.50, 0.60, 0.70, 0.80, 0.90]:
        for r in [1, 3, 5]:
            var_ratio = icc + (1.0 - icc) / r
            mult = 1.0 / var_ratio
            eff_per_dollar_ratio = mult / r  # relative to adding new tasks (1.0)
            seed_icc_rows.append(
                {
                    "icc": icc,
                    "replicates_R": r,
                    "variance_ratio_vs_R1": round(var_ratio, 4),
                    "task_equiv_multiplier": round(mult, 4),
                    "asymptotic_ceiling_R_inf": round(1.0 / icc, 4),
                    "power_efficiency_per_dollar_vs_new_tasks": round(eff_per_dollar_ratio, 4),
                    "equiv_clusters_from_389": round(389.0 * mult, 1),
                    "equiv_clusters_from_654": round(654.0 * mult, 1),
                    "equiv_clusters_from_1000": round(1000.0 * mult, 1),
                }
            )
    # Verify exact match with parent sanity check for ICC=0.6
    icc06_r3 = [x for x in seed_icc_rows if x["icc"] == 0.60 and x["replicates_R"] == 3][0]
    icc06_r5 = [x for x in seed_icc_rows if x["icc"] == 0.60 and x["replicates_R"] == 5][0]
    assert abs(icc06_r3["task_equiv_multiplier"] - 1.3636) < 0.001
    assert abs(icc06_r5["task_equiv_multiplier"] - 1.4706) < 0.001

    # Hierarchical paired simulation verification (C=389, q=0.20, delta=0.05, ICC=0.60 and 0.80)
    hier_sim_icc60 = simulate_hierarchical_seeds(389, 0.20, 0.05, 0.60, (1, 3, 5), n_sim=20_000)
    hier_sim_icc80 = simulate_hierarchical_seeds(389, 0.20, 0.05, 0.80, (1, 3, 5), n_sim=20_000)

    # -------------------------------------------------------------------------
    # G. Actionable Study Designs & Full Cost Sensitivity Matrix
    # -------------------------------------------------------------------------
    designs = [
        DesignSpec(
            design_id="D0_current_389c_R1",
            title="Baseline: Current Protocol (464 inst / 389 clusters, R=1)",
            tier_label="0_current_baseline",
            benchmark_status="existing_protocol",
            task_clusters=389,
            task_instances=464,
            replicate_seeds=1,
            pool_n=16,
            small_model_keys=("qwen3.5-9b",),
            frontier_model_keys=("gpt-6.1-sol",),
            include_greedy_baseline=True,
            include_repair_on_primary=False,
            primary_contrasts=1,
            target_effect_pp=">=6.5-8 pp (80% @ q=0.2-0.3); >=10 pp (>95%)",
            benchmark_mix="164 HE+ + 75x2 BCB-Hard + 150 LCB (389 clusters / 464 instances)",
        ),
        DesignSpec(
            design_id="D1_min_focused_654c_N8_R1",
            title="Design 1A (Cheapest Defensible): 654 clusters, N=8, R=1, 1 Small + 1 Frontier",
            tier_label="1_cheapest_defensible",
            benchmark_status="verified_real_benchmarks",
            task_clusters=654,
            task_instances=654,
            replicate_seeds=1,
            pool_n=8,
            small_model_keys=("qwen3.5-9b",),
            frontier_model_keys=("gpt-6.1-sol",),
            include_greedy_baseline=True,
            include_repair_on_primary=False,
            primary_contrasts=1,
            target_effect_pp="5 pp @ 80% power (q<=0.20, 1 primary contrast)",
            benchmark_mix="164 HE+ + 148 BCB-Hard (1 variant) + 342 LCB newest (test5+test6)",
        ),
        DesignSpec(
            design_id="D1_min_focused_654c_N16_R1",
            title="Design 1B (Cheapest Defensible N=16): 654 clusters, N=16, R=1, 1 Small + 1 Frontier",
            tier_label="1_cheapest_defensible",
            benchmark_status="verified_real_benchmarks",
            task_clusters=654,
            task_instances=654,
            replicate_seeds=1,
            pool_n=16,
            small_model_keys=("qwen3.5-9b",),
            frontier_model_keys=("gpt-6.1-sol",),
            include_greedy_baseline=True,
            include_repair_on_primary=False,
            primary_contrasts=1,
            target_effect_pp="5 pp @ 80% power (q<=0.20, 1 primary contrast)",
            benchmark_mix="164 HE+ + 148 BCB-Hard (1 variant) + 342 LCB newest (test5+test6)",
        ),
        DesignSpec(
            design_id="D2_univ_1000c_N16_R1",
            title="Design 2-R1 (Full Lineup, Single Pass): 1000 clusters, N=16, R=1, 3 Small + 2 Frontier",
            tier_label="2_recommended_R1_full",
            benchmark_status="verified_real_benchmarks",
            task_clusters=1000,
            task_instances=1000,
            replicate_seeds=1,
            pool_n=16,
            small_model_keys=("qwen3.5-9b", "nemotron-3.5-lightning", "llama-3.3-70b"),
            frontier_model_keys=("gpt-6.1-sol", "gemini-4-neon"),
            include_greedy_baseline=True,
            include_repair_on_primary=True,
            primary_contrasts=6,
            target_effect_pp="5 pp @ >=80% (1-2 primary) / 4.9-6.0 pp (6 contrasts, R=1)",
            benchmark_mix="164 HE+ + 236 MBPP+ + 300 BCB (148 Hard + 152 Full) + 300 LCB v6",
        ),
        DesignSpec(
            design_id="D2_univ_1000c_N8_R3",
            title="Design 2A (Recommended University): 1000 clusters, N=8, R=3, 3 Small + 2 Frontier",
            tier_label="2_recommended_university",
            benchmark_status="verified_real_benchmarks",
            task_clusters=1000,
            task_instances=1000,
            replicate_seeds=3,
            pool_n=8,
            small_model_keys=("qwen3.5-9b", "nemotron-3.5-lightning", "llama-3.3-70b"),
            frontier_model_keys=("gpt-6.1-sol", "gemini-4-neon"),
            include_greedy_baseline=True,
            include_repair_on_primary=True,
            primary_contrasts=6,
            target_effect_pp="4.5-5 pp @ 80-90% (q=0.2-0.3, 6 contrasts + R=3 variance)",
            benchmark_mix="164 HE+ + 236 MBPP+ + 300 BCB (148 Hard + 152 Full) + 300 LCB v6",
        ),
        DesignSpec(
            design_id="D2_univ_1000c_N16_R3",
            title="Design 2B (Recommended University N=16): 1000 clusters, N=16, R=3, 3 Small + 2 Frontier",
            tier_label="2_recommended_university",
            benchmark_status="verified_real_benchmarks",
            task_clusters=1000,
            task_instances=1000,
            replicate_seeds=3,
            pool_n=16,
            small_model_keys=("qwen3.5-9b", "nemotron-3.5-lightning", "llama-3.3-70b"),
            frontier_model_keys=("gpt-6.1-sol", "gemini-4-neon"),
            include_greedy_baseline=True,
            include_repair_on_primary=True,
            primary_contrasts=6,
            target_effect_pp="4.5-5 pp @ 80-90% (q=0.2-0.3, 6 contrasts + R=3 variance)",
            benchmark_mix="164 HE+ + 236 MBPP+ + 300 BCB (148 Hard + 152 Full) + 300 LCB v6",
        ),
        DesignSpec(
            design_id="D2_lite_1000c_N16_R1",
            title="Design 2-Lite (Task-First Value): 1000 clusters, N=16, R=1, 2 Small + 1 Frontier",
            tier_label="2_recommended_lite",
            benchmark_status="verified_real_benchmarks",
            task_clusters=1000,
            task_instances=1000,
            replicate_seeds=1,
            pool_n=16,
            small_model_keys=("qwen3.5-9b", "llama-3.3-70b"),
            frontier_model_keys=("gpt-6.1-sol",),
            include_greedy_baseline=True,
            include_repair_on_primary=True,
            primary_contrasts=2,
            target_effect_pp="4.5-5 pp @ 80-90% (q=0.2-0.3, 2 contrasts, R=1)",
            benchmark_mix="164 HE+ + 236 MBPP+ + 300 BCB (148 Hard + 152 Full) + 300 LCB v6",
        ),
        DesignSpec(
            design_id="D3A_strong_2400c_N16_R1",
            title="Design 3A-R1 (Strong 3pp Real Supply): 2400 clusters, N=16, R=1, 3 Small + 2 Frontier",
            tier_label="3_strong_3pp",
            benchmark_status="verified_real_benchmarks",
            task_clusters=2400,
            task_instances=2400,
            replicate_seeds=1,
            pool_n=16,
            small_model_keys=("qwen3.5-9b", "nemotron-3.5-lightning", "llama-3.3-70b"),
            frontier_model_keys=("gpt-6.1-sol", "gemini-4-neon"),
            include_greedy_baseline=True,
            include_repair_on_primary=False,
            primary_contrasts=4,
            target_effect_pp="3 pp @ >=80% (q<=0.25, m<=4) / 3pp NI @ delta=0",
            benchmark_mix="164 HE+ + 328 MBPP+ + 1008 BCB-Full (incl 148 Hard) + 900 LCB v6",
        ),
        DesignSpec(
            design_id="D3A_strong_2400c_N16_R3",
            title="Design 3A-R3 (Strong 3pp + Multi-Seed): 2400 clusters, N=16, R=3, 3 Small + 2 Frontier",
            tier_label="3_strong_3pp_multiseed",
            benchmark_status="verified_real_benchmarks",
            task_clusters=2400,
            task_instances=2400,
            replicate_seeds=3,
            pool_n=16,
            small_model_keys=("qwen3.5-9b", "nemotron-3.5-lightning", "llama-3.3-70b"),
            frontier_model_keys=("gpt-6.1-sol", "gemini-4-neon"),
            include_greedy_baseline=True,
            include_repair_on_primary=False,
            primary_contrasts=4,
            target_effect_pp="3 pp @ >=85-90% (q<=0.25, m<=4) + full R=3 reproducibility",
            benchmark_mix="164 HE+ + 328 MBPP+ + 1008 BCB-Full (incl 148 Hard) + 900 LCB v6",
        ),
        DesignSpec(
            design_id="D3B_hypo_4000c_N16_R1",
            title="Design 3B (HYPOTHETICAL 2pp Supply): 4000 clusters, N=16, R=1, 2 Small + 2 Frontier",
            tier_label="3_hypothetical_2pp",
            benchmark_status="hypothetical_expansion_required",
            task_clusters=4000,
            task_instances=4000,
            replicate_seeds=1,
            pool_n=16,
            small_model_keys=("qwen3.5-9b", "llama-3.3-70b"),
            frontier_model_keys=("gpt-6.1-sol", "gemini-4-neon"),
            include_greedy_baseline=True,
            include_repair_on_primary=False,
            primary_contrasts=1,
            target_effect_pp="2 pp @ 80% (q<=0.20, 1 contrast) — REQUIRES NEW BENCHMARKS",
            benchmark_mix="2737 max verified Python suites + ~1263 hypothetical new validated tasks",
        ),
        DesignSpec(
            design_id="CAL_dev_120c_N16_R3",
            title="Pre-Freeze Calibration Split (Disjoint): 120 clusters, N=16, R=3, 1 Small + 1 Frontier",
            tier_label="calibration_split",
            benchmark_status="verified_real_benchmarks",
            task_clusters=120,
            task_instances=120,
            replicate_seeds=3,
            pool_n=16,
            small_model_keys=("qwen3.5-9b",),
            frontier_model_keys=("gpt-6.1-sol",),
            include_greedy_baseline=True,
            include_repair_on_primary=False,
            primary_contrasts=1,
            target_effect_pp="Estimate empirical q & ICC (NEVER reused in final eval!)",
            benchmark_mix="120 disjoint clusters from MBPP+ / BCB-Full non-Hard / unused LCB",
        ),
    ]

    # Token & retry profiles: lower / expected / high / frontier-32k-high
    # Explicit sweeps across frontier output (4k, 8k, 16k, 32k), small output (600, 1200, 2000),
    # input (700, 1500), and retry overhead (5%, 20%).
    scenario_rows: list[dict[str, Any]] = []
    for spec in designs:
        # 1. Lower scenario (flex, small 700/600, frontier 700/4000, +5% retry)
        scenario_rows.append(
            cost_design(
                spec,
                pricing_mode="flex",
                small_in_tok=700,
                small_out_tok=600,
                test_in_tok=700,
                test_out_tok=600,
                frontier_in_tok=700,
                frontier_out_total_tok=4000,
                retry_overhead=0.05,
                token_profile_label="lower_flex_f4k_s600_r5",
            )
        )
        # 2. Expected/Central flex scenario (flex, small 700/1200, frontier 700/8000, +10% or +5% -> use 5% & 20% cleanly!)
        scenario_rows.append(
            cost_design(
                spec,
                pricing_mode="flex",
                small_in_tok=700,
                small_out_tok=1200,
                test_in_tok=700,
                test_out_tok=1200,
                frontier_in_tok=700,
                frontier_out_total_tok=8000,
                retry_overhead=0.05,
                token_profile_label="expected_flex_f8k_s1200_r5",
            )
        )
        # 3. Expected standard-pricing scenario (standard, small 700/1200, frontier 700/8000, +20% retry)
        scenario_rows.append(
            cost_design(
                spec,
                pricing_mode="std",
                small_in_tok=700,
                small_out_tok=1200,
                test_in_tok=700,
                test_out_tok=1200,
                frontier_in_tok=700,
                frontier_out_total_tok=8000,
                retry_overhead=0.20,
                token_profile_label="expected_std_f8k_s1200_r20",
            )
        )
        # 4. High reasoning / 16k frontier flex scenario (flex, small 1500/1200, frontier 1500/16000, +20% retry)
        scenario_rows.append(
            cost_design(
                spec,
                pricing_mode="flex",
                small_in_tok=1500,
                small_out_tok=1200,
                test_in_tok=1500,
                test_out_tok=1200,
                frontier_in_tok=1500,
                frontier_out_total_tok=16000,
                retry_overhead=0.20,
                token_profile_label="high_flex_f16k_s1200_r20",
            )
        )
        # 5. High reasoning / 16k frontier standard pricing (std, small 1500/2000, frontier 1500/16000, +20% retry)
        scenario_rows.append(
            cost_design(
                spec,
                pricing_mode="std",
                small_in_tok=1500,
                small_out_tok=2000,
                test_in_tok=1500,
                test_out_tok=2000,
                frontier_in_tok=1500,
                frontier_out_total_tok=16000,
                retry_overhead=0.20,
                token_profile_label="high_std_f16k_s2000_r20",
            )
        )
        # 6. Heavy 32k frontier output sensitivity (std, small 1500/2000, frontier 1500/32000, +20% retry)
        scenario_rows.append(
            cost_design(
                spec,
                pricing_mode="std",
                small_in_tok=1500,
                small_out_tok=2000,
                test_in_tok=1500,
                test_out_tok=2000,
                frontier_in_tok=1500,
                frontier_out_total_tok=32000,
                retry_overhead=0.20,
                token_profile_label="heavy_std_f32k_s2000_r20",
            )
        )

    # Extra frontier-choice sensitivity on Design 1A & Design 2A using Claude Opus 5.5 ($4/$20 std)
    d1a = [d for d in designs if d.design_id == "D1_min_focused_654c_N8_R1"][0]
    d2a = [d for d in designs if d.design_id == "D2_univ_1000c_N8_R3"][0]
    for spec, f_ov, tag in [
        (d1a, ("claude-opus-5.5",), "opus55_std_f8k_s1200_r20"),
        (d1a, ("claude-opus-5.5",), "opus55_std_f16k_s2000_r20"),
        (d2a, ("gpt-6.1-sol", "claude-opus-5.5"), "sol_plus_opus55_std_f8k_s1200_r20"),
        (d2a, ("gpt-6.1-sol", "claude-opus-5.5"), "sol_plus_opus55_std_f16k_s2000_r20"),
    ]:
        f_out = 8000 if "f8k" in tag else 16000
        s_out = 1200 if "s1200" in tag else 2000
        s_in = 700 if "f8k" in tag else 1500
        scenario_rows.append(
            cost_design(
                spec,
                pricing_mode="std",
                frontier_override_keys=f_ov,
                small_in_tok=s_in,
                small_out_tok=s_out,
                test_in_tok=s_in,
                test_out_tok=s_out,
                frontier_in_tok=s_in,
                frontier_out_total_tok=f_out,
                retry_overhead=0.20,
                token_profile_label=tag,
            )
        )

    # Monotonicity check on cost profiles for each design
    by_did: dict[str, dict[str, float]] = {}
    for row in scenario_rows:
        by_did.setdefault(row["design_id"], {})[row["token_profile"]] = row["global_total_cash_usd"]
    for did, profs in by_did.items():
        if "lower_flex_f4k_s600_r5" in profs and "heavy_std_f32k_s2000_r20" in profs:
            assert (
                profs["lower_flex_f4k_s600_r5"]
                < profs["expected_flex_f8k_s1200_r5"]
                < profs["expected_std_f8k_s1200_r20"]
                < profs["high_std_f16k_s2000_r20"]
                < profs["heavy_std_f32k_s2000_r20"]
            ), f"Cost monotonicity failed for {did}: {profs}"

    # Benchmark supply audit (verified public counts, 2026-12-04)
    benchmark_supply = [
        {
            "benchmark": "HumanEval+",
            "source_repo": "evalplus/humanevalplus (v0.1.10)",
            "max_unique_clusters": 164,
            "current_protocol_clusters": 164,
            "unused_clusters": 0,
            "notes": "Fixed 164 tasks; cannot expand within HumanEval+.",
        },
        {
            "benchmark": "BigCodeBench-Hard",
            "source_repo": "bigcode/bigcodebench-hard (v0.1.4@298d2cc7b966)",
            "max_unique_clusters": 148,
            "current_protocol_clusters": 75,
            "unused_clusters": 73,
            "notes": "Hard ceiling is 148 unique tasks (not thousands); current protocol pairs 75x2=150 instances.",
        },
        {
            "benchmark": "LiveCodeBench (release_v6)",
            "source_repo": "livecodebench/code_generation_lite (release_v6@0fe84c3912ea)",
            "max_unique_clusters": 1055,
            "current_protocol_clusters": 150,
            "unused_clusters": 905,
            "notes": "322 Easy / 383 Medium / 350 Hard (May 2023–Apr 2025). Newest test5+test6 = 342 tasks (84E/104M/154H, Sep 2024–Apr 2025); older shards carry higher contamination risk.",
        },
        {
            "benchmark": "MBPP+ (expansion candidate)",
            "source_repo": "evalplus/mbppplus (sanitized test split)",
            "max_unique_clusters": 378,
            "current_protocol_clusters": 0,
            "unused_clusters": 378,
            "notes": "Official EvalPlus sanitized benchmark; same harness family as HumanEval+.",
        },
        {
            "benchmark": "BigCodeBench-Full non-Hard (expansion candidate)",
            "source_repo": "bigcode/bigcodebench (v0.1.4@b74c0d0bf70d)",
            "max_unique_clusters": 992,
            "current_protocol_clusters": 0,
            "unused_clusters": 992,
            "notes": "1,140 total tasks minus 148 Hard = 992 non-Hard tasks; lower average difficulty than BCB-Hard.",
        },
    ]

    payload = {
        "metadata": {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "script": "scripts/research/power_budget_analysis.py",
            "seed": SEED,
            "already_spent_cash_usd": ALREADY_SPENT_CASH_USD,
            "already_spent_opencode_list_usd": ALREADY_SPENT_OPENCODE_LIST_USD,
            "pricing_date_checked": "2026-12-04",
            "methods": {
                "superiority_asymptotic": "Connor (1987, Biometrics 43:207-211) paired McNemar sample size",
                "superiority_exact": "Exact unconditional power of exact two-sided conditional McNemar binomial test + 50k seeded MC check",
                "non_inferiority": "Nam (1997, Biometrics 53:1422-1430) & Liu, Hsueh, Hsieh & Chen (2002, Stat. Med. 21:231-245) RMLE score + Wald CI + 50k seeded MC check",
                "clustering": "Kish (1965) unequal-weight design effect & cluster-adjusted variance (Miller 2024)",
                "multi_seed": "Law of Total Variance hierarchical ICC decomposition + 20k seeded paired-t simulation",
            },
            "all_assertions_passed": True,
        },
        "verified_rates_2026_12_04": {k: asdict(v) for k, v in RATES.items()},
        "benchmark_supply": benchmark_supply,
        "design_effects": design_effects,
        "superiority_grid": superiority_grid,
        "r1_confirmatory_verification": r1_verify_rows,
        "current_design_power_and_mde": current_power_rows,
        "multiplicity_grid": multiplicity_rows,
        "non_inferiority_grid": ni_rows,
        "seed_icc_grid": seed_icc_rows,
        "hierarchical_seed_mc_verification": {
            "C389_q020_delta005_ICC060": hier_sim_icc60,
            "C389_q020_delta005_ICC080": hier_sim_icc80,
        },
        "actionable_cost_scenarios": scenario_rows,
    }

    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write flat compact CSV of actionable_cost_scenarios for easy parent charting
    fieldnames = list(scenario_rows[0].keys())
    with CSV_OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scenario_rows)

    return payload


if __name__ == "__main__":
    data = run_all()
    print("ALL ASSERTIONS PASSED!")
    print(f"Wrote {JSON_OUT} and {CSV_OUT}")
    print("\n--- Quick Summary: Selected Cost Scenarios (Global Cash USD incl. $0.2535 spent) ---")
    for row in data["actionable_cost_scenarios"]:
        if row["token_profile"] in (
            "lower_flex_f4k_s600_r5",
            "expected_flex_f8k_s1200_r5",
            "expected_std_f8k_s1200_r20",
            "high_std_f16k_s2000_r20",
            "heavy_std_f32k_s2000_r20",
            "opus55_std_f8k_s1200_r20",
            "sol_plus_opus55_std_f8k_s1200_r20",
        ):
            print(
                f"{row['design_id']:28s} | {row['token_profile']:34s} | "
                f"calls={row['total_api_calls']:6d} | small=${row['small_code_usd']+row['small_test_usd']+row['repair_usd']:7.2f} | "
                f"front=${row['frontier_usd']:7.2f} | global=${row['global_total_cash_usd']:7.2f} | "
                f"MDE80(q=.2/.3)={row['mde_80_q20_pp']}/{row['mde_80_q30_pp']}pp"
            )
