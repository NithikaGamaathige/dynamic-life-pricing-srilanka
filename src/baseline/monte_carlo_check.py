"""
F2 -- Monte Carlo check of the claims simulation (prototype of the environment's claims module).

    python src/baseline/monte_carlo_check.py

N identical policies are issued on 1 January 2019 at the frozen static premium P. In each run, each
policy year t: premiums P are received from the IN_t lives in force, deaths are drawn as
        D_t ~ Binomial(IN_t, q_t),        IN_{t+1} = IN_t - D_t,
and each death pays S at the end of the year. The portfolio loss at issue in one run is
        PV = sum_t v^{t+1} D_t S  -  sum_t v^t IN_t P.
For independent identical lives the binomial count has exactly the distribution of the number of
deaths from N separate Bernoulli(q_t) lives, so the two methods are statistically identical.

Exact targets for each case (mortality q' = shocked or basis, premium fixed at P):
        mean = N * E[L0 | q'] (= 0 on the basis, = N L(theta) under a shock -- E1),
        SD   = sqrt(N Var[L0 | q']) (F1 method, enumeration over K).
Pass rule (plan): simulated mean within 3 standard errors of the exact mean; simulated SD within 2%
of the exact SD. The rule is statistical: with a fixed seed the result is reproducible.

Decisions (3 Nov 2026): binomial deaths per year; 20,000 runs x N = 10,000 policies (the D4/E4
book, LKR 1,000,000 each); 10 cases = Male 40/20 and Male 60/10 (highest q on the grid), alpha 0.6,
adopted basis, i = 9%, under no shock and theta 1.08 / 1.48 in both E1 windows. Seed 20261103
(fixed, logged), one independent stream per case from numpy SeedSequence.
Writes results/tables/monte_carlo_check.csv (10 rows).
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
from loss_distribution import variance_direct
from mortality_input import REPO_ROOT
from portfolio_cashflows import PORTFOLIO_POLICIES, SUM_ASSURED_LKR

F2_SEED = 20261103                    # fixed and logged: rerunning gives identical numbers
RUNS = 20_000
N = PORTFOLIO_POLICIES                # 10,000
POLICIES = [("Male", 40, 20), ("Male", 60, 10)]
ALPHA = A.ALPHA_HEADLINE
SCENARIOS = [("none", 1.0)] + [(w, t) for w in E.WINDOWS for t in (E.THETA_EVIDENCE, E.THETA_STRESS)]
MEAN_Z_MAX = 3.0
SD_TOL = 0.02
OUT_PATH = REPO_ROOT / "results" / "tables" / "monte_carlo_check.csv"
LKR_M = SUM_ASSURED_LKR / A.SUM_ASSURED / 1e6          # per-unit value -> LKR million
COLUMNS = ["case", "sex", "basis", "alpha", "i", "x", "n", "window", "theta", "theta_label", "N", "runs", "seed",
           "mean_exact_LKR_m", "mean_sim_LKR_m", "se_mean_LKR_m", "z_mean", "sd_exact_LKR_m", "sd_sim_LKR_m",
           "sd_ratio_minus_1", "mean_deaths_exact", "mean_deaths_sim"]


def simulate_pv(q, P, rng, n_lives=N, runs=RUNS, i=A.INTEREST_CENTRAL, S=A.SUM_ASSURED):
    """PV at issue of the portfolio loss in each run (per unit sum assured), and total deaths per run."""
    v = L._v(i)
    in_force = np.full(runs, n_lives, dtype=np.int64)
    pv = np.zeros(runs)
    deaths_total = np.zeros(runs, dtype=np.int64)
    for t, qt in enumerate(q):
        pv -= v ** t * in_force * P                     # premiums at the start of year t
        d = rng.binomial(in_force, qt)                  # deaths during year t
        pv += v ** (t + 1) * d * S                      # claims at the end of year t
        in_force -= d
        deaths_total += d
    return pv, deaths_total


def run_cases(cv):
    record = load_static_baseline()
    streams = np.random.SeedSequence(F2_SEED).spawn(len(POLICIES) * len(SCENARIOS))
    rows, case = [], 0
    for sex, x, n in POLICIES:
        P = static_premium(sex, E.E1_BASIS, ALPHA, x, n, record=record)
        q = L.insured_cohort_q(sex, E.E1_BASIS, x, n, ALPHA)
        for window, theta in SCENARIOS:
            qs = q if window == "none" else E.shocked_q(q, theta, E.window_mask(n, window))[0]
            mean1, var1 = variance_direct(qs, A.INTEREST_CENTRAL, P)          # one policy, exact
            if window == "none":
                assert abs(mean1) < A.EQUIVALENCE_TOL, "basis case must have zero expected loss"
            else:
                e1 = next(r for r in cv[(sex, ALPHA, x, n, window)] if r["theta"] == theta)
                assert abs(mean1 / e1["L"] - 1) < 1e-12, f"{sex} {x}/{n} {window} {theta}: exact mean != E1 L"
            pv, deaths = simulate_pv(qs, P, np.random.default_rng(streams[case]))
            m_ex, sd_ex = N * mean1, np.sqrt(N * var1)
            m_sim, sd_sim = float(pv.mean()), float(pv.std(ddof=1))
            se = sd_sim / np.sqrt(RUNS)
            d_ex = N * (1 - L.survival(qs)[-1])
            rows.append({"case": case, "sex": sex, "basis": E.E1_BASIS, "alpha": ALPHA, "i": A.INTEREST_CENTRAL,
                         "x": x, "n": n, "window": window, "theta": theta,
                         "theta_label": E.THETA_LABELS.get(theta, "no_shock"), "N": N, "runs": RUNS,
                         "seed": F2_SEED, "mean_exact_LKR_m": m_ex * LKR_M, "mean_sim_LKR_m": m_sim * LKR_M,
                         "se_mean_LKR_m": se * LKR_M, "z_mean": (m_sim - m_ex) / se,
                         "sd_exact_LKR_m": sd_ex * LKR_M, "sd_sim_LKR_m": sd_sim * LKR_M,
                         "sd_ratio_minus_1": sd_sim / sd_ex - 1, "mean_deaths_exact": d_ex,
                         "mean_deaths_sim": float(deaths.mean())})
            case += 1
    return rows


def check_f2(rows):
    """F2 pass rule on every case: |z| of the mean < 3 and |SD ratio - 1| < 2%."""
    assert len(rows) == len(POLICIES) * len(SCENARIOS), f"expected {len(POLICIES) * len(SCENARIOS)} cases"
    for r in rows:
        tag = f"{r['sex']} {r['x']}/{r['n']} {r['window']} theta={r['theta']}"
        assert abs(r["z_mean"]) < MEAN_Z_MAX, f"{tag}: simulated mean is {r['z_mean']:.2f} SE from the exact mean"
        assert abs(r["sd_ratio_minus_1"]) < SD_TOL, f"{tag}: simulated SD off by {r['sd_ratio_minus_1']:+.2%}"
    print(f"  {len(rows)} cases x {RUNS:,} runs x {N:,} policies, binomial deaths, seed {F2_SEED}")
    print(f"  every case: simulated mean within {MEAN_Z_MAX:g} SE of the exact mean (largest |z| "
          f"{max(abs(r['z_mean']) for r in rows):.2f}); simulated SD within {SD_TOL:.0%} of exact (largest "
          f"{max(abs(r['sd_ratio_minus_1']) for r in rows):.2%})")


def print_table(rows):
    print(f"  portfolio PV loss at issue, LKR m ({N:,} policies x LKR {SUM_ASSURED_LKR:,}), alpha {ALPHA}:")
    print("    policy  window     theta   mean exact   mean sim (SE)        z   SD exact   SD sim   SD diff")
    for r in rows:
        z0 = lambda v: round(v, 2) + 0.0                                    # no "-0.00"
        print(f"    {r['x']}/{r['n']:<4} {r['window']:<10} {r['theta']:<5}  {z0(r['mean_exact_LKR_m']):+10.2f}  "
              f"{r['mean_sim_LKR_m']:+10.2f} ({r['se_mean_LKR_m']:.2f})  {r['z_mean']:+6.2f}  "
              f"{r['sd_exact_LKR_m']:9.2f}  {r['sd_sim_LKR_m']:7.2f}  {r['sd_ratio_minus_1']:+7.2%}")


def write_rows(rows):
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(float(r[c])) if isinstance(r[c], (float, np.floating)) else r[c]) for c in COLUMNS})
    return OUT_PATH


if __name__ == "__main__":
    print("F2 Monte Carlo check of the claims simulation:")
    e1 = load_table()
    e2_0_file_is_current(e1)                     # the E1 table must equal a fresh calculation
    rows = run_cases(curves(e1))
    check_f2(rows)
    print_table(rows)
    path = write_rows(rows)
    print(f"  written: {path.relative_to(REPO_ROOT).as_posix()} ({len(rows)} rows)")
    print("F2 Monte Carlo check of the claims simulation: PASS")
