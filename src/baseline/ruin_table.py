"""
F3 -- no-shock ruin table and capital levels (an INPUT for the environment phase, not a decision).

    python src/baseline/ruin_table.py

N identical policies issued on 1 January 2019 at the frozen static premium P, basis mortality, NO
shock. Deaths are binomial per year (as in F2). The insurer starts with capital u, invested with the
fund at 9% and held to expiry. At each year-end t = 1..n, after claims,
        surplus_t = u (1+i)^t + F_t - IN_t * tV,
F_t the fund from premiums and claims alone (F_0 = 0), IN_t the lives still in force, tV the basis
reserve per policy. RUIN = surplus_t < 0 at any year-end (assets below the booked reserve).
Because u grows at the same rate i, ruin happens exactly when u < U, with
        U = max_t ( - (F_t - IN_t tV) v^t )        (the capital at issue this run would need),
so one simulation per case gives the whole ruin curve: P(ruin | u) = P(U > u), and the capital for
ruin probability p is the (1 - p) quantile of U. The script checks this shortcut against the
explicit year-by-year test on a subsample.

Decisions (3 Nov 2026): ruin = surplus < 0; output = ruin-probability grid at u = 0, 1, 2, 2.5, 3,
3.5 portfolio SDs (SD of the PV loss at issue, F1) plus the solved capital for 5%, 1% and 0.5% ruin
(99.5% = the familiar risk-based-capital level), each in LKR m and % of EPV premiums; N = 1,000,
10,000, 100,000; 100,000 runs per case; the two F2 policies (Male 40/20, Male 60/10), alpha 0.6,
adopted basis, i = 9%; capital invested at 9% and held to expiry. Seed: SeedSequence((20261103, 3)),
one stream per case. The capital LEVEL for the environment is decided later with the supervisor.
Writes results/tables/ruin_no_shock.csv (36 rows) and capital_no_shock.csv (18 rows).
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumptions as A
import life_functions as L
from freeze_baseline import load_static_baseline, static_premium
from loss_distribution import variance_direct
from monte_carlo_check import ALPHA, F2_SEED, POLICIES
from mortality_input import REPO_ROOT
from portfolio_cashflows import SUM_ASSURED_LKR
from reserves import prospective_reserve

F3_SEED = (F2_SEED, 3)                  # fixed and logged; distinct from the F2 streams
RUNS = 100_000
SIZES = [1_000, 10_000, 100_000]
U_IN_SD = [0.0, 1.0, 2.0, 2.5, 3.0, 3.5]
RUIN_LEVELS = [0.05, 0.01, 0.005]
CHECK_RUNS = 2_000                      # subsample for the explicit year-by-year ruin test
TAB_DIR = REPO_ROOT / "results" / "tables"
RUIN_PATH = TAB_DIR / "ruin_no_shock.csv"
CAP_PATH = TAB_DIR / "capital_no_shock.csv"
LKR_M = SUM_ASSURED_LKR / A.SUM_ASSURED / 1e6
KEY = ["sex", "basis", "alpha", "i", "x", "n", "N", "runs"]
RUIN_COLUMNS = KEY + ["u_in_sd", "u_LKR_m", "u_pct_EPV_premiums", "u_per_1000_per_policy", "ruin_prob", "ruin_se"]
CAP_COLUMNS = KEY + ["ruin_level", "u_LKR_m", "u_ci95_low_LKR_m", "u_ci95_high_LKR_m", "u_in_sd",
                     "u_pct_EPV_premiums", "u_per_1000_per_policy"]


def simulate(q, P, V, n_lives, rng, runs=RUNS, i=A.INTEREST_CENTRAL, S=A.SUM_ASSURED):
    """Year-end paths (runs x n) of F_t - IN_t tV (surplus before capital), and PV of the loss at issue."""
    v = L._v(i)
    in_force = np.full(runs, n_lives, dtype=np.int64)
    F = np.zeros(runs)
    pre = np.empty((runs, len(q)))
    for t, qt in enumerate(q):
        F = (F + in_force * P) * (1 + i)
        d = rng.binomial(in_force, qt)
        F -= d * S
        in_force -= d
        pre[:, t] = F - in_force * V[t + 1]
    pv_loss = -F * v ** len(q)              # V_n = 0: the final fund, discounted, is minus the PV loss
    return pre, pv_loss


def required_capital(pre, i=A.INTEREST_CENTRAL):
    """U per run: the smallest capital at issue that keeps every year-end surplus >= 0."""
    v = L._v(i)
    disc = v ** np.arange(1, pre.shape[1] + 1)
    return np.maximum(0.0, (-pre * disc).max(axis=1))


def explicit_ruin(pre, u, i=A.INTEREST_CENTRAL):
    """Ruin by the direct definition: any year-end with u (1+i)^t + (F_t - IN_t tV) < 0."""
    grow = (1 + i) ** np.arange(1, pre.shape[1] + 1)
    return (u * grow + pre < 0).any(axis=1)


def quantile_ci(U_sorted, level):
    """(1 - level) quantile of U and a 95% distribution-free interval from order statistics."""
    R = len(U_sorted)
    k = (1 - level) * R
    half = 1.96 * np.sqrt(R * level * (1 - level))
    pick = lambda j: U_sorted[int(min(R - 1, max(0, np.ceil(j) - 1)))]
    return float(np.quantile(U_sorted, 1 - level)), pick(k - half), pick(k + half)


def run():
    record = load_static_baseline()
    streams = np.random.SeedSequence(F3_SEED).spawn(len(POLICIES) * len(SIZES))
    ruin_rows, cap_rows, sim_checks, case = [], [], [], 0
    i = A.INTEREST_CENTRAL
    for sex, x, n in POLICIES:
        P = static_premium(sex, A.BASIS_HEADLINE, ALPHA, x, n, record=record)
        q = L.insured_cohort_q(sex, A.BASIS_HEADLINE, x, n, ALPHA)
        V = prospective_reserve(q, i, P)
        _, var1 = variance_direct(q, i, P)
        epv1 = P * L.annuity_due_apv(q, i)
        for N in SIZES:
            pre, pv = simulate(q, P, V, N, np.random.default_rng(streams[case]))
            case += 1
            U = required_capital(pre)
            Us = np.sort(U)
            sd_N, epv_N = np.sqrt(N * var1), N * epv1
            key = {"sex": sex, "basis": A.BASIS_HEADLINE, "alpha": ALPHA, "i": i, "x": x, "n": n, "N": N, "runs": RUNS}
            sim_checks.append((key, pv, sd_N, pre, U))
            for k in U_IN_SD:
                u = k * sd_N
                p = float((U > u).mean())
                ruin_rows.append({**key, "u_in_sd": k, "u_LKR_m": u * LKR_M, "u_pct_EPV_premiums": u / epv_N,
                                  "u_per_1000_per_policy": u / N * A.REPORT_PER / A.SUM_ASSURED, "ruin_prob": p,
                                  "ruin_se": np.sqrt(p * (1 - p) / RUNS)})
            for level in RUIN_LEVELS:
                u, lo, hi = quantile_ci(Us, level)
                cap_rows.append({**key, "ruin_level": level, "u_LKR_m": u * LKR_M, "u_ci95_low_LKR_m": lo * LKR_M,
                                 "u_ci95_high_LKR_m": hi * LKR_M, "u_in_sd": u / sd_N, "u_pct_EPV_premiums": u / epv_N,
                                 "u_per_1000_per_policy": u / N * A.REPORT_PER / A.SUM_ASSURED})
    return ruin_rows, cap_rows, sim_checks


def check_f3(ruin_rows, cap_rows, sim_checks):
    """F3 checks: (1) the simulator still reproduces F1 (mean PV loss within 3 SE of 0, SD within 2%);
    (2) the U shortcut equals the explicit year-by-year ruin test on a subsample, at every grid u;
    (3) ruin probability never rises with more capital; (4) the solved capital gives its ruin level
    (P(U > u_p) within 3 SE of p); (5) row counts."""
    assert len(ruin_rows) == len(POLICIES) * len(SIZES) * len(U_IN_SD)
    assert len(cap_rows) == len(POLICIES) * len(SIZES) * len(RUIN_LEVELS)
    worst_z, worst_sd = 0.0, 0.0
    for key, pv, sd_N, pre, U in sim_checks:
        tag = f"{key['sex']} {key['x']}/{key['n']} N={key['N']:,}"
        z = pv.mean() / (pv.std(ddof=1) / np.sqrt(RUNS))
        sd_diff = pv.std(ddof=1) / sd_N - 1
        assert abs(z) < 3 and abs(sd_diff) < 0.02, f"{tag}: simulator disagrees with F1 (z {z:.2f}, SD {sd_diff:+.2%})"
        worst_z, worst_sd = max(worst_z, abs(z)), max(worst_sd, abs(sd_diff))
        for k in U_IN_SD:
            u = k * sd_N
            assert np.array_equal(explicit_ruin(pre[:CHECK_RUNS], u), U[:CHECK_RUNS] > u), \
                f"{tag}: shortcut and explicit ruin test disagree at u = {k} SD"
        probs = [r["ruin_prob"] for r in ruin_rows if all(r[c] == key[c] for c in KEY)]
        assert all(b <= a for a, b in zip(probs, probs[1:])), f"{tag}: ruin probability rose with more capital"
        for r in (c for c in cap_rows if all(c[k2] == key[k2] for k2 in KEY)):
            u = r["u_LKR_m"] / LKR_M
            p_hat = float((U > u).mean())
            se = np.sqrt(r["ruin_level"] * (1 - r["ruin_level"]) / RUNS)
            assert abs(p_hat - r["ruin_level"]) < 3 * se, f"{tag}: solved capital gives ruin {p_hat:.4f}"
    print(f"  {len(sim_checks)} cases x {RUNS:,} runs, no shock, seed {F3_SEED}: simulated PV loss agrees with F1 "
          f"(largest |z| {worst_z:.2f}, largest SD difference {worst_sd:.2%})")
    print(f"  ruin shortcut P(U > u) equals the explicit year-by-year test on {CHECK_RUNS:,} runs per case at every u; "
          f"ruin probability never rises with capital; solved capital reproduces its ruin level")


def print_summary(ruin_rows, cap_rows):
    print("  probability of ruin (surplus < 0 at some year-end), no shock, by capital u in portfolio SDs:")
    print("    policy  N          " + "".join(f"{k:>8g} SD" for k in U_IN_SD))
    for sex, x, n in POLICIES:
        for N in SIZES:
            ps = [r["ruin_prob"] for r in ruin_rows if (r["x"], r["n"], r["N"]) == (x, n, N)]
            print(f"    {x}/{n:<4} {N:>9,}  " + "".join(f"{p:>11.2%}" for p in ps))
    print("  capital at issue for a given ruin probability (LKR m for N x LKR 1m; % of EPV premiums; SDs):")
    print("    policy  N          " + "".join(f"{'ruin ' + format(l, '.1%'):>27}" for l in RUIN_LEVELS))
    for sex, x, n in POLICIES:
        for N in SIZES:
            cs = [r for r in cap_rows if (r["x"], r["n"], r["N"]) == (x, n, N)]
            print(f"    {x}/{n:<4} {N:>9,}  " + "".join(
                f"{c['u_LKR_m']:>9.2f}m {c['u_pct_EPV_premiums']:>6.1%} {c['u_in_sd']:>5.2f} SD   " for c in cs))


def write(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(float(r[c])) if isinstance(r[c], (float, np.floating)) else r[c]) for c in columns})
    return path


if __name__ == "__main__":
    print("F3 no-shock ruin table and capital levels:")
    ruin_rows, cap_rows, sim_checks = run()
    check_f3(ruin_rows, cap_rows, sim_checks)
    print_summary(ruin_rows, cap_rows)
    for path, cols, rows in ((RUIN_PATH, RUIN_COLUMNS, ruin_rows), (CAP_PATH, CAP_COLUMNS, cap_rows)):
        write(path, cols, rows)
        print(f"  written: {path.relative_to(REPO_ROOT).as_posix()} ({len(rows)} rows)")
    print("F3 no-shock ruin table and capital levels: PASS")
