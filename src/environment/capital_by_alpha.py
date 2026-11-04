"""
B1a -- 99.5% no-shock capital for every alpha used in training (Phase 3 input).

    python src/environment/capital_by_alpha.py

Phase 2 (F3) computed the 99.5% no-shock capital only for alpha = 0.6. Training runs 6 and 7 use
alpha = 0.5 and 0.7. Decision (4 Nov 2026): compute the same quantity for those alphas with the
F3 method, so that every run starts with capital at the 99.5% no-shock level and the alpha runs
are comparable. Phase 2 is not changed: the alpha = 0.6 capital used by the environment is still
the frozen F3 value (capital_no_shock.csv); here alpha = 0.6 is recomputed with a new seed only
as a check of this script against F3.

Method (identical to F3, reusing its functions unchanged): N policies at the frozen static premium,
basis mortality, no shock, binomial deaths per year; capital u invested at 9% and held to expiry;
ruin = assets below the booked reserve at any year-end; U = the capital each run would need;
the capital for 0.5% ruin is the 99.5% quantile of U, with a 95% distribution-free interval.

Scope: Male 40/20 and Male 60/10 (protocol A1-a), alpha 0.5 / 0.6 / 0.7, adopted basis, i = 9%,
N = 10,000, 100,000 runs per case, ruin levels 5%, 1%, 0.5%.
Seed: SeedSequence((20261104, 1)), one stream per case (distinct from every Phase 2 stream).
Writes results/tables/capital_by_alpha.csv (18 rows).
Protocol: docs/environment_protocol.md sections 0 and 6.
"""

import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "baseline"))
import assumptions as A
import life_functions as L
from freeze_baseline import load_static_baseline, static_premium
from loss_distribution import variance_direct
from reserves import prospective_reserve
from ruin_table import explicit_ruin, quantile_ci, required_capital, simulate

SEED = (20261104, 1)
POLICIES = [("Male", 40, 20), ("Male", 60, 10)]
ALPHAS = [0.5, 0.6, 0.7]
N_LIVES = 10_000
RUNS = 100_000
RUIN_LEVELS = [0.05, 0.01, 0.005]
CHECK_RUNS = 2_000
OUT_PATH = REPO_ROOT / "results" / "tables" / "capital_by_alpha.csv"
F3_PATH = REPO_ROOT / "results" / "tables" / "capital_no_shock.csv"
COLUMNS = ["sex", "basis", "alpha", "i", "x", "n", "N", "runs", "ruin_level", "u_LKR_m",
           "u_ci95_low_LKR_m", "u_ci95_high_LKR_m", "u_in_sd", "u_pct_EPV_premiums"]


def run():
    record = load_static_baseline()
    i = A.INTEREST_CENTRAL
    streams = np.random.SeedSequence(SEED).spawn(len(POLICIES) * len(ALPHAS))
    rows, shortcut_ok, case = [], True, 0
    for sex, x, n in POLICIES:
        for alpha in ALPHAS:
            P = static_premium(sex, A.BASIS_HEADLINE, alpha, x, n, record=record)
            q = L.insured_cohort_q(sex, A.BASIS_HEADLINE, x, n, alpha)
            V = prospective_reserve(q, i, P)
            _, var1 = variance_direct(q, i, P)
            sd_book = np.sqrt(N_LIVES * var1)
            epv_book = N_LIVES * P * L.annuity_due_apv(q, i)
            pre, _ = simulate(q, P, V, N_LIVES, np.random.default_rng(streams[case]), runs=RUNS, i=i)
            case += 1
            U = required_capital(pre, i)
            U_sorted = np.sort(U)
            for level in RUIN_LEVELS:
                u, lo, hi = quantile_ci(U_sorted, level)
                # shortcut check: ruin by the explicit year-by-year test on a subsample equals U > u
                sub = slice(0, CHECK_RUNS)
                if not np.array_equal(explicit_ruin(pre[sub], u, i), U[sub] > u):
                    shortcut_ok = False
                rows.append({"sex": sex, "basis": A.BASIS_HEADLINE, "alpha": alpha, "i": i, "x": x,
                             "n": n, "N": N_LIVES, "runs": RUNS, "ruin_level": level, "u_LKR_m": u,
                             "u_ci95_low_LKR_m": lo, "u_ci95_high_LKR_m": hi, "u_in_sd": u / sd_book,
                             "u_pct_EPV_premiums": u / epv_book})
    return rows, shortcut_ok


def read_f3():
    """F3 99.5% capital and its 95% interval for alpha = 0.6, N = 10,000, keyed by (x, n)."""
    out = {}
    with open(F3_PATH, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if float(r["alpha"]) == 0.6 and int(r["N"]) == N_LIVES and float(r["ruin_level"]) == 0.005:
                out[(int(r["x"]), int(r["n"]))] = (float(r["u_LKR_m"]), float(r["u_ci95_low_LKR_m"]),
                                                   float(r["u_ci95_high_LKR_m"]))
    return out


def check(rows, shortcut_ok):
    assert len(rows) == len(POLICIES) * len(ALPHAS) * len(RUIN_LEVELS), "wrong row count"
    assert shortcut_ok, "shortcut U > u disagrees with the explicit year-by-year ruin test"
    f3 = read_f3()
    for sex, x, n in POLICIES:
        caps = {r["alpha"]: r["u_LKR_m"] for r in rows if r["x"] == x and r["ruin_level"] == 0.005}
        # (1) alpha = 0.6 recomputed with a new seed agrees with F3. Both are simulation estimates,
        #     so compare the difference with the combined uncertainty of the two (SE from each
        #     95% interval's half-width), not one estimate against the other's interval.
        u_f3, lo_f3, hi_f3 = f3[(x, n)]
        new = next(r for r in rows if r["x"] == x and r["alpha"] == 0.6 and r["ruin_level"] == 0.005)
        se_f3 = (hi_f3 - lo_f3) / (2 * 1.96)
        se_new = (new["u_ci95_high_LKR_m"] - new["u_ci95_low_LKR_m"]) / (2 * 1.96)
        z = (new["u_LKR_m"] - u_f3) / np.hypot(se_f3, se_new)
        assert abs(z) < 3, f"{x}/{n}: alpha 0.6 capital {new['u_LKR_m']:.2f} vs F3 {u_f3:.2f}, z = {z:.2f}"
        f3[(x, n)] = (u_f3, lo_f3, hi_f3, z)
        # (2) more mortality, more claims noise: capital rises with alpha
        assert caps[0.5] < caps[0.6] < caps[0.7], f"{x}/{n}: capital does not rise with alpha"
        for r in rows:
            if r["x"] == x:
                # (3) capital rises as the ruin level falls, and the interval contains the estimate
                assert r["u_ci95_low_LKR_m"] <= r["u_LKR_m"] <= r["u_ci95_high_LKR_m"]
        for alpha in ALPHAS:
            u = [r["u_LKR_m"] for r in rows if r["x"] == x and r["alpha"] == alpha]
            assert u[0] < u[1] < u[2], f"{x}/{n} alpha {alpha}: capital does not rise as ruin level falls"
    return f3


def write(rows):
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    rows, shortcut_ok = run()
    f3 = check(rows, shortcut_ok)
    write(rows)
    print(f"B1a 99.5% no-shock capital by alpha (N = {N_LIVES:,}, {RUNS:,} runs, seed {SEED}):")
    for sex, x, n in POLICIES:
        print(f"  {sex} {x}/{n}   (F3 alpha 0.6: LKR {f3[(x, n)][0]:.2f}m; this run vs F3: z = {f3[(x, n)][3]:+.2f})")
        for r in rows:
            if r["x"] == x and r["ruin_level"] == 0.005:
                print(f"    alpha {r['alpha']}: LKR {r['u_LKR_m']:6.2f}m  [{r['u_ci95_low_LKR_m']:.2f}, "
                      f"{r['u_ci95_high_LKR_m']:.2f}]  = {r['u_in_sd']:.2f} SD, "
                      f"{100 * r['u_pct_EPV_premiums']:.1f}% of EPV premiums")
    print("  checks: alpha 0.6 agrees with F3 (|z| < 3); capital rises with alpha and as the ruin level "
          "falls; shortcut = explicit ruin test")
    print(f"  written: {OUT_PATH.relative_to(REPO_ROOT).as_posix()} ({len(rows)} rows)")
    print("B1a capital by alpha: PASS")


if __name__ == "__main__":
    main()