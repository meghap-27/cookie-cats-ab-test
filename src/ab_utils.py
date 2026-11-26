"""Reusable A/B testing helpers for the Cookie Cats project."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportions_ztest


def retention_summary(df: pd.DataFrame, group_col: str = "version") -> pd.DataFrame:
    """Players, 1-day and 7-day retention rates per group."""
    return (
        df.groupby(group_col)
        .agg(
            players=("userid", "count"),
            retention_1=("retention_1", "mean"),
            retention_7=("retention_7", "mean"),
            median_rounds=("sum_gamerounds", "median"),
        )
        .round(4)
    )


def two_proportion_test(df: pd.DataFrame, metric: str, control: str, treatment: str,
                        group_col: str = "version") -> dict:
    """Two-sided z-test for a difference in proportions (treatment - control)."""
    a = df.loc[df[group_col] == control, metric]
    b = df.loc[df[group_col] == treatment, metric]
    counts = np.array([b.sum(), a.sum()])
    nobs = np.array([len(b), len(a)])
    z, p = proportions_ztest(counts, nobs)
    p_a, p_b = a.mean(), b.mean()
    se = np.sqrt(p_a * (1 - p_a) / len(a) + p_b * (1 - p_b) / len(b))
    diff = p_b - p_a
    return {
        "metric": metric,
        "control_rate": p_a,
        "treatment_rate": p_b,
        "abs_diff": diff,
        "rel_lift": diff / p_a,
        "ci_95": (diff - 1.96 * se, diff + 1.96 * se),
        "z": z,
        "p_value": p,
    }


def bootstrap_diff(df: pd.DataFrame, metric: str, control: str, treatment: str,
                   n_boot: int = 2000, group_col: str = "version", seed: int = 42) -> np.ndarray:
    """Bootstrap distribution of (treatment - control) mean for a metric."""
    rng = np.random.default_rng(seed)
    a = df.loc[df[group_col] == control, metric].to_numpy()
    b = df.loc[df[group_col] == treatment, metric].to_numpy()
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean()
    return diffs


def required_sample_size(baseline: float, mde_abs: float, alpha: float = 0.05,
                         power: float = 0.8) -> int:
    """Players needed PER GROUP to detect an absolute change of `mde_abs`."""
    effect = proportion_effectsize(baseline + mde_abs, baseline)
    n = NormalIndPower().solve_power(effect_size=abs(effect), alpha=alpha, power=power,
                                     ratio=1.0, alternative="two-sided")
    return int(np.ceil(n))


def simulate_peeking(p: float = 0.19, n_per_day: int = 500, days: int = 14,
                     n_experiments: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    """A/A simulation: both groups share the SAME true rate `p`.

    Any 'significant' result is a false positive. Compares:
      - peeking: check every day, stop at the first p < alpha
      - fixed horizon: test once at the end
    """
    rng = np.random.default_rng(seed)
    peek_fp = fixed_fp = 0
    stop_days = []
    for _ in range(n_experiments):
        # cumulative successes per day
        a_succ = rng.binomial(n_per_day, p, size=days).cumsum()
        b_succ = rng.binomial(n_per_day, p, size=days).cumsum()
        n = n_per_day * np.arange(1, days + 1)
        stopped = False
        for d in range(days):
            pooled = (a_succ[d] + b_succ[d]) / (2 * n[d])
            se = np.sqrt(pooled * (1 - pooled) * 2 / n[d])
            z = (b_succ[d] - a_succ[d]) / n[d] / se if se > 0 else 0
            pval = 2 * (1 - stats.norm.cdf(abs(z)))
            if pval < alpha and not stopped:
                peek_fp += 1
                stop_days.append(d + 1)
                stopped = True
            if d == days - 1 and pval < alpha:
                fixed_fp += 1
    return {
        "peeking_false_positive_rate": peek_fp / n_experiments,
        "fixed_horizon_false_positive_rate": fixed_fp / n_experiments,
        "stop_days": stop_days,
    }


def simulate_novelty(true_lift: float = 0.0, novelty_boost: float = 0.05, decay_days: float = 3.0,
                     base: float = 0.10, days: int = 28) -> pd.DataFrame:
    """Daily conversion for control vs treatment where the treatment's lift decays.

    lift(t) = true_lift + novelty_boost * exp(-t / decay_days)
    """
    t = np.arange(days)
    lift = true_lift + novelty_boost * np.exp(-t / decay_days)
    return pd.DataFrame({
        "day": t + 1,
        "control": base,
        "treatment": base * (1 + lift),
        "relative_lift": lift,
    })
