"""
E3 -- paired statistics for Phase 4: differences between two pricing policies on the SAME books.

    python src/environment/paired_stats.py        (runs the E3 coverage checks, about 1 minute)

Every Phase 4 comparison is paired: both policies are run on identical books (the same seeds give
identical deaths, protocol A10), so each book yields one difference d_j and the comparison is a
one-sample problem on the d_j (§10.5: >= 1,000 books per scenario, with confidence intervals).

  paired_mean_ci(x, y)        for a money metric (terminal surplus, PV policyholder cost, ...):
                              mean of d = x - y with a 95% t interval, mean(d) +- t_{B-1} sd(d)/sqrt(B)
  paired_proportion_ci(x, y)  for a 0/1 metric (insolvent): difference of the two proportions with
                              Newcombe's hybrid score interval for paired proportions (Newcombe 1998,
                              Statistics in Medicine 17:2635-2650, method 10): Wilson intervals for each
                              proportion, combined with the estimated correlation of the pair
                              (corrected towards 0 by n/2 when positive, as in method 10). Ruin
                              rates here are small (0.5% at the capital level), where the simple Wald
                              interval is known to cover too rarely; the check below measures both.

Checks (pass criteria fixed before the first run): (0) the Newcombe interval reproduces the
method 10 column of Newcombe's Table III to 4 decimals for 8 of its published examples; on synthetic
paired data with a known difference, 4,000 replications of B = 1,000 books each,
  (1) the t interval for a skewed money metric covers the true difference in 95% +- 1.5 points;
  (2) the Newcombe interval covers the true difference of two small, correlated ruin rates
      (0.5% and 2%, and 0.5% and 0.3%) in at least 93% of replications, and never gives an interval
      outside [-1, 1]; the Wald interval's coverage is reported for comparison;
  (3) edge cases: identical policies give exactly 0 with a zero-width (mean) or [0, 0]-containing
      (proportion) interval; inputs of different length or non-0/1 values are refused.
Protocol: docs/environment_protocol.md §10, §12 and the Stage E notes.
"""

import numpy as np
from scipy import stats

Z95 = stats.norm.ppf(0.975)


def paired_mean_ci(x, y, level=0.95):
    """Mean of x - y over paired books with a t confidence interval. Returns a dict."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 2:
        raise ValueError("paired samples must be 1-d arrays of the same length (at least 2)")
    d = x - y
    B = len(d)
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(B))
    t = stats.t.ppf(0.5 + level / 2, B - 1)
    return {"diff": m, "se": se, "low": m - t * se, "high": m + t * se, "books": B}


def wilson(k, n, z=Z95):
    """Wilson score interval for a binomial proportion k / n."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def paired_proportion_ci(x, y, z=Z95):
    """Difference of two paired proportions, p_x - p_y, with Newcombe's method 10 interval."""
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 2:
        raise ValueError("paired samples must be 1-d arrays of the same length (at least 2)")
    if not (np.isin(x, (0, 1)).all() and np.isin(y, (0, 1)).all()):
        raise ValueError("paired proportions need 0/1 indicators")
    x, y = x.astype(bool), y.astype(bool)
    n = len(x)
    a = int(np.sum(x & y)); b = int(np.sum(x & ~y)); c = int(np.sum(~x & y)); d = n - a - b - c
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    num = a * d - b * c
    if num > 0:                                   # Newcombe's correction of phi (method 10)
        num = max(num - n / 2, 0.0)
    phi = 0.0 if denom == 0 else num / np.sqrt(denom)
    delta = np.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    eps = np.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    diff = p1 - p2
    return {"diff": diff, "low": max(-1.0, diff - delta), "high": min(1.0, diff + eps),
            "p_x": p1, "p_y": p2, "x_only": b, "y_only": c, "both": a, "books": n}


def wald_paired(x, y, z=Z95):
    """Simple Wald interval for the same difference (for comparison in the checks only)."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    se = d.std(ddof=1) / np.sqrt(len(d)) if d.std() > 0 else 0.0
    return d.mean() - z * se, d.mean() + z * se


# ---------------------------------------------------------------------------------------------
# E3 checks
# ---------------------------------------------------------------------------------------------

def correlated_ruin(rng, B, p_static, p_dynamic):
    """Paired ruin indicators like Phase 4's: books ruined under the better-funded policy are a
    subset of those ruined under the other (same deaths), plus nothing else."""
    u = rng.random(B)
    return u < p_static, u < p_dynamic


def check_e3(reps=4_000, B=1_000):
    rng = np.random.default_rng(np.random.SeedSequence((20261105, 3, 90)))
    res = {}
    # (0) Newcombe (1998) Table III, method 10: (both, x only, y only, neither) -> 95% interval
    published = [((36, 12, 2, 0), (0.0569, 0.3404)), ((20, 12, 2, 16), (0.0562, 0.3292)),
                 ((36, 14, 0, 0), (0.1528, 0.4167)), ((18, 14, 0, 18), (0.1441, 0.3963)),
                 ((2, 97, 1, 0), (0.8721, 0.9854)), ((0, 29, 1, 0), (0.6666, 0.9882)),
                 ((54, 0, 0, 0), (-0.0664, 0.0664)), ((27, 0, 0, 27), (-0.0351, 0.0351))]
    for (e, f, g, h), (lo, hi) in published:
        x = np.array([1] * e + [1] * f + [0] * g + [0] * h)
        y = np.array([1] * e + [0] * f + [1] * g + [0] * h)
        ci = paired_proportion_ci(x, y)
        assert abs(ci["low"] - lo) < 6e-5 and abs(ci["high"] - hi) < 6e-5, \
            f"Newcombe example {(e, f, g, h)}: got ({ci['low']:.4f}, {ci['high']:.4f}), published ({lo}, {hi})"
    res["published"] = len(published)
    # (1) money metric: skewed (lognormal) common component, normal noise, true difference 2.0
    cover = 0
    for _ in range(reps):
        common = rng.lognormal(3.0, 1.0, size=B)
        x = common + rng.normal(2.0, 5.0, size=B) + rng.exponential(3.0, size=B) - 3.0
        y = common + rng.normal(0.0, 5.0, size=B)
        ci = paired_mean_ci(x, y)
        cover += ci["low"] <= 2.0 <= ci["high"]
    res["mean"] = cover / reps
    assert abs(res["mean"] - 0.95) <= 0.015, f"t interval coverage {res['mean']:.3f}"
    # (2) small, correlated ruin rates
    for p_s, p_d in ((0.005, 0.02), (0.005, 0.003)):
        cn = cw = 0
        for _ in range(reps):
            s, dyn = correlated_ruin(rng, B, p_s, p_d)
            ci = paired_proportion_ci(dyn, s)
            assert -1.0 <= ci["low"] <= ci["diff"] <= ci["high"] <= 1.0
            cn += ci["low"] <= p_d - p_s <= ci["high"]
            lo, hi = wald_paired(dyn, s)
            cw += lo <= p_d - p_s <= hi
        res[(p_s, p_d)] = (cn / reps, cw / reps)
        assert cn / reps >= 0.93, f"Newcombe coverage {cn / reps:.3f} for {p_s} vs {p_d}"
    # (3) edge cases
    x = rng.normal(size=50)
    ci = paired_mean_ci(x, x)
    assert ci["diff"] == 0.0 and ci["low"] == ci["high"] == 0.0
    r = (rng.random(1_000) < 0.01).astype(int)
    ci = paired_proportion_ci(r, r)
    assert ci["diff"] == 0.0 and ci["low"] <= 0.0 <= ci["high"]
    ci = paired_proportion_ci(np.zeros(1_000, int), np.zeros(1_000, int))
    assert ci["diff"] == 0.0 and ci["low"] <= 0.0 <= ci["high"]
    for bad in ((np.ones(3), np.ones(4)), (np.array([0, 1, 2]), np.array([0, 1, 1]))):
        try:
            paired_proportion_ci(*bad)
            raise AssertionError("bad paired input NOT refused")
        except ValueError:
            pass
    try:
        paired_mean_ci(np.ones(3), np.ones(4))
        raise AssertionError("unequal lengths NOT refused")
    except ValueError:
        pass
    return res


def main():
    r = check_e3()
    print(f"E3 paired statistics:")
    print(f"  Newcombe paired-proportion interval reproduces {r['published']} published examples (Newcombe 1998, "
          "Table III, method 10) to 4 decimals")
    print("  coverage on 4,000 replications of 1,000 paired books with a known difference:")
    print(f"  money metric (skewed), 95% t interval: coverage {r['mean']:.3f} (criterion 0.95 +- 0.015)")
    for key in ((0.005, 0.02), (0.005, 0.003)):
        cn, cw = r[key]
        print(f"  ruin {key[0]:.1%} vs {key[1]:.1%} (paired, correlated): Newcombe coverage {cn:.3f} (criterion >= 0.93); "
              f"Wald {cw:.3f} (for comparison)")
    print("  identical policies give a difference of exactly 0; bad inputs refused")
    print("E3 paired statistics: PASS")


if __name__ == "__main__":
    main()
