"""
F1 -- variance of the loss at issue, portfolio noise, and shock loss against noise.

    python src/baseline/loss_distribution.py

For one policy, L0 = S v^(K+1) 1{K < n} - P a_due(min(K+1, n)), K the curtate future lifetime.
Under the basis E[L0] = 0 (net premium). Var(L0) is computed two ways:
  direct      -- enumerate K = 0..n-1 (probability kpx q_K) and survival (npx), from
                 life_functions.loss_distribution;
  Hattendorf  -- Var(L0) = sum_{t=0}^{n-1} v^{2(t+1)} tpx q_t (1 - q_t) (S - V_{t+1})^2, with the
                 basis reserves of D1.
The two must agree to 1e-10 (relative). For N independent lives the portfolio SD is sqrt(N) SD(L0).

Decisions (3 Nov 2026):
  - scope: the 40 adopted-basis frozen premiums (10 grid policies x alpha 0.5/0.6/0.7/1.0, i = 9%);
  - the mean is 0, so a coefficient of variation is undefined: portfolio noise is reported as
    SD / EPV(premiums) (= EPV(benefits) under the equivalence principle);
  - portfolio sizes N = 100, 1,000, 10,000, 100,000, 1,000,000;
  - INDICATIVE signal-to-noise table: the E1 shock loss grows like N, the noise like sqrt(N), so the
    shock loss equals k SD of noise at N = k^2 Var(L0) / L(theta)^2. This is an issue-date
    present-value comparison only; it is NOT how an agent (or an actuary) would detect a shock
    year by year, which F2/F3 and the environment phase address.
Writes results/tables/loss_variance.csv (40 rows), portfolio_noise.csv (200 rows) and
shock_vs_noise.csv (160 rows).
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumptions as A
import life_functions as L
import static_failure_check as E
from check_static_failure import curves, e2_0_file_is_current, load_table
from freeze_baseline import load_static_baseline, static_premium
from mortality_input import REPO_ROOT
from portfolio_cashflows import SUM_ASSURED_LKR
from reserves import prospective_reserve

TAB_DIR = REPO_ROOT / "results" / "tables"
VAR_PATH = TAB_DIR / "loss_variance.csv"
NOISE_PATH = TAB_DIR / "portfolio_noise.csv"
SNR_PATH = TAB_DIR / "shock_vs_noise.csv"
PORTFOLIO_SIZES = [100, 1_000, 10_000, 100_000, 1_000_000]
SNR_THETAS = [E.THETA_EVIDENCE, E.THETA_STRESS]
VAR_TOL = 1e-10
KEY = ["sex", "basis", "alpha", "i", "x", "n"]
VAR_COLUMNS = KEY + ["P", "EPV_premiums", "mean_L0", "var_direct", "var_hattendorf", "rel_diff", "sd_L0_per_1000",
                     "sd_over_EPV_premiums_one_life"]
NOISE_COLUMNS = KEY + ["N", "portfolio_sd_per_1000_each", "portfolio_sd_LKR_m_at_1m_each", "sd_over_EPV_premiums"]
SNR_COLUMNS = KEY + ["window", "theta", "theta_label", "L_per_1000", "sd_L0_per_1000", "N_for_1_sd", "N_for_2_sd",
                     "signal_over_noise_at_10000"]


def variance_direct(q, i, P, S=A.SUM_ASSURED):
    vals, probs = L.loss_distribution(q, i, P, S)
    assert abs(probs.sum() - 1) < 1e-14, "loss outcome probabilities must sum to 1"
    mean = float(np.sum(probs * vals))
    return mean, float(np.sum(probs * (vals - mean) ** 2))


def variance_hattendorf(q, i, P, S=A.SUM_ASSURED):
    q = np.asarray(q, dtype=float)
    t = np.arange(len(q))
    v = L._v(i)
    p = L.survival(q)
    V = prospective_reserve(q, i, P, S)                 # V[0..n], V[n] = 0
    return float(np.sum(v ** (2 * (t + 1)) * p[:-1] * q * (1 - q) * (S - V[1:]) ** 2))


def compute():
    record = load_static_baseline()
    var_rows, noise_rows = [], []
    for sex in A.SEXES:
        for alpha in E.E1_ALPHAS:
            for x, n in A.POLICY_GRID:
                P = static_premium(sex, E.E1_BASIS, alpha, x, n, record=record)
                q = L.insured_cohort_q(sex, E.E1_BASIS, x, n, alpha)
                i = A.INTEREST_CENTRAL
                mean, vd = variance_direct(q, i, P)
                vh = variance_hattendorf(q, i, P)
                epv = P * L.annuity_due_apv(q, i)
                key = {"sex": sex, "basis": E.E1_BASIS, "alpha": alpha, "i": i, "x": x, "n": n}
                var_rows.append({**key, "P": P, "EPV_premiums": epv, "mean_L0": mean, "var_direct": vd,
                                 "var_hattendorf": vh, "rel_diff": vh / vd - 1,
                                 "sd_L0_per_1000": np.sqrt(vd) * A.REPORT_PER / A.SUM_ASSURED,
                                 "sd_over_EPV_premiums_one_life": np.sqrt(vd) / epv})
                for N in PORTFOLIO_SIZES:
                    sd = np.sqrt(N * vd)                                    # per unit sum assured, whole book
                    noise_rows.append({**key, "N": N,
                                       "portfolio_sd_per_1000_each": sd * A.REPORT_PER / A.SUM_ASSURED,
                                       "portfolio_sd_LKR_m_at_1m_each": sd * SUM_ASSURED_LKR / A.SUM_ASSURED / 1e6,
                                       "sd_over_EPV_premiums": sd / (N * epv)})
    return var_rows, noise_rows


def snr_rows(var_rows, cv):
    out = []
    for r in var_rows:
        for window in E.WINDOWS:
            for theta in SNR_THETAS:
                e1 = next(e for e in cv[(r["sex"], r["alpha"], r["x"], r["n"], window)] if e["theta"] == theta)
                Lt, var = e1["L"], r["var_direct"]
                out.append({**{k: r[k] for k in KEY}, "window": window, "theta": theta,
                            "theta_label": E.THETA_LABELS[theta], "L_per_1000": e1["L_per_1000"],
                            "sd_L0_per_1000": r["sd_L0_per_1000"], "N_for_1_sd": var / Lt ** 2,
                            "N_for_2_sd": 4 * var / Lt ** 2,
                            "signal_over_noise_at_10000": 10_000 * Lt / np.sqrt(10_000 * var)})
    return out


def check_f1(var_rows, noise_rows, snr):
    """F1 checks: 40 policies; E[L0] = 0 under the basis; direct and Hattendorf variances agree to
    1e-10; portfolio SD is exactly sqrt(N) x one-life SD; signal-to-noise rows are consistent
    (at N_for_1_sd the shock loss equals one SD)."""
    assert len(var_rows) == len(A.SEXES) * len(E.E1_ALPHAS) * len(A.POLICY_GRID) == 40, "expected 40 policies"
    worst_mean = max(abs(r["mean_L0"]) for r in var_rows)
    worst_rel = max(abs(r["rel_diff"]) for r in var_rows)
    assert worst_mean < A.EQUIVALENCE_TOL, f"E[L0] = {worst_mean:.1e} under the basis, should be 0"
    assert worst_rel < VAR_TOL, f"direct and Hattendorf variances differ by {worst_rel:.1e}"
    assert all(r["var_direct"] > 0 for r in var_rows), "variance must be positive"
    assert len(noise_rows) == 40 * len(PORTFOLIO_SIZES) and len(snr) == 40 * len(E.WINDOWS) * len(SNR_THETAS)
    for r in noise_rows:
        one = next(v for v in var_rows if all(v[k] == r[k] for k in KEY))
        assert abs(r["portfolio_sd_per_1000_each"] / (np.sqrt(r["N"]) * one["sd_L0_per_1000"]) - 1) < 1e-14
    for r in snr:
        sd_at_n1 = np.sqrt(r["N_for_1_sd"]) * r["sd_L0_per_1000"]
        assert abs(r["N_for_1_sd"] * r["L_per_1000"] / sd_at_n1 - 1) < 1e-12, "signal-to-noise rows inconsistent"
    print(f"  40 policies: E[L0] = 0 under the basis (largest |mean| {worst_mean:.1e}); direct and Hattendorf "
          f"variances agree (largest rel. difference {worst_rel:.1e} < {VAR_TOL:g})")
    print(f"  portfolio SD = sqrt(N) x one-life SD for N = {', '.join(f'{N:,}' for N in PORTFOLIO_SIZES)}")


def print_summary(var_rows, noise_rows, snr):
    sex, x, n = A.HEADLINE
    a = A.ALPHA_HEADLINE
    v = next(r for r in var_rows if (r["sex"], r["alpha"], r["x"], r["n"]) == (sex, a, x, n))
    print(f"  {sex} {x}/{n}, alpha {a}: SD(L0) one life = {v['sd_L0_per_1000']:.2f} per 1,000 sum assured "
          f"= {v['sd_over_EPV_premiums_one_life']:.1f} x its EPV of premiums ({v['EPV_premiums'] * A.REPORT_PER:.2f} per 1,000)")
    print("    N            " + "".join(f"{N:>11,}" for N in PORTFOLIO_SIZES))
    cells = [next(r for r in noise_rows if (r["sex"], r["alpha"], r["x"], r["n"], r["N"]) == (sex, a, x, n, N))
             for N in PORTFOLIO_SIZES]
    print("    SD / EPV prem " + "".join(f"{c['sd_over_EPV_premiums']:>11.1%}" for c in cells))
    print("  indicative signal-to-noise (issue-date PV only): N at which the shock loss = 1 SD | 2 SD of noise")
    for window in E.WINDOWS:
        for theta in SNR_THETAS:
            r = next(r for r in snr if (r["sex"], r["alpha"], r["x"], r["n"], r["window"], r["theta"])
                     == (sex, a, x, n, window, theta))
            print(f"    {window:<10} theta {theta}: {r['N_for_1_sd']:>12,.0f} | {r['N_for_2_sd']:>12,.0f}   "
                  f"(at N = 10,000 the loss is {r['signal_over_noise_at_10000']:.2f} SD)")
    sub = [r for r in snr if r["alpha"] in A.ALPHAS and r["window"] == "2021" and r["theta"] == E.THETA_EVIDENCE]
    lo, hi = min(sub, key=lambda r: r["N_for_2_sd"]), max(sub, key=lambda r: r["N_for_2_sd"])
    print(f"  2021-only, theta 1.08, alpha 0.5-0.7, all 10 policies: N for 2 SD ranges {lo['N_for_2_sd']:,.0f} "
          f"({lo['sex']} {lo['x']}/{lo['n']}) to {hi['N_for_2_sd']:,.0f} ({hi['sex']} {hi['x']}/{hi['n']})")


def write(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(float(r[c])) if isinstance(r[c], (float, np.floating)) else r[c]) for c in columns})
    return path


if __name__ == "__main__":
    print("F1 loss variance and portfolio noise:")
    e1 = load_table()
    e2_0_file_is_current(e1)                     # the E1 table must equal a fresh calculation
    var_rows, noise_rows = compute()
    snr = snr_rows(var_rows, curves(e1))
    check_f1(var_rows, noise_rows, snr)
    print_summary(var_rows, noise_rows, snr)
    for path, cols, rows in ((VAR_PATH, VAR_COLUMNS, var_rows), (NOISE_PATH, NOISE_COLUMNS, noise_rows),
                             (SNR_PATH, SNR_COLUMNS, snr)):
        write(path, cols, rows)
        print(f"  written: {path.relative_to(REPO_ROOT).as_posix()} ({len(rows)} rows)")
    print("F1 loss variance and portfolio noise: PASS")
