"""
D4 -- portfolio view of the static insurer: expected cash flows and asset share = reserve.

    python src/baseline/portfolio_cashflows.py

For N policies issued together on 1 January 2019, each policy year has premiums in at the
start, interest on (fund + premiums), and expected death claims out at the end. An expected
fund rolled forward from F_0 = 0,
        F_{t+1} = (F_t + N tpx P S)(1 + i) - N tpx q_t S,
equals the aggregate reserve N tpx tV S at every t under the basis (asset share = reserve).
This is the deterministic skeleton of the RL environment's yearly accounting: the environment
will replace expected deaths by simulated deaths and add the shocks.

Decision (1 Nov 2026): tables shown for N = 10,000 policies of LKR 1,000,000 each
(presentation only -- every check runs per unit sum assured).
Writes results/tables/expected_cashflows.csv: one row per (frozen premium, policy year).
Protocol: docs/static_baseline_protocol.md section 9.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumptions as A
import life_functions as L
from mortality_input import REPO_ROOT
from reserves import reserve_paths

PORTFOLIO_POLICIES = 10_000             # presentation only (decision D4)
SUM_ASSURED_LKR = 1_000_000             # presentation only (decision D4)
CASHFLOW_PATH = REPO_ROOT / "results" / "tables" / "expected_cashflows.csv"
CASHFLOW_COLUMNS = ["grid", "sex", "basis", "alpha", "i", "x", "n", "policy_year", "year", "age",
                    "in_force_start", "expected_deaths", "premiums_LKR", "interest_LKR", "claims_LKR",
                    "fund_end_LKR", "reserve_end_LKR"]


def expected_fund(q, i, P, S=A.SUM_ASSURED):
    """Per policy issued (N = 1): expected fund F_t for t = 0..n, rolled forward from F_0 = 0 with
    expected cash flows: F_{t+1} = (F_t + tpx P)(1 + i) - tpx q_t S."""
    q = np.asarray(q, dtype=float)
    p = L.survival(q)
    F = np.zeros(len(q) + 1)
    for t in range(len(q)):
        F[t + 1] = (F[t] + p[t] * P) * (1 + i) - p[t] * q[t] * S
    return F


def cashflow_rows(p, q, V):
    """Expected yearly cash flows for one frozen premium, scaled to N policies of LKR S each."""
    N, S_lkr, i, P = PORTFOLIO_POLICIES, SUM_ASSURED_LKR, p["i"], p["P"]
    surv, F = L.survival(q), expected_fund(q, i, P)
    rows = []
    for t in range(p["n"]):
        prem = N * surv[t] * P * S_lkr
        rows.append({"grid": p["grid"], "sex": p["sex"], "basis": p["basis"], "alpha": p["alpha"], "i": i,
                     "x": p["x"], "n": p["n"], "policy_year": t, "year": A.ISSUE_YEAR + t, "age": p["x"] + t,
                     "in_force_start": N * surv[t], "expected_deaths": N * surv[t] * q[t],
                     "premiums_LKR": prem, "interest_LKR": (N * F[t] * S_lkr + prem) * i,
                     "claims_LKR": N * surv[t] * q[t] * S_lkr, "fund_end_LKR": N * F[t + 1] * S_lkr,
                     "reserve_end_LKR": N * surv[t + 1] * V[t + 1] * S_lkr})
    return rows


def check_d4(paths):
    """D4 checks, per unit sum assured for every frozen premium: (1) the expected fund equals the
    aggregate reserve tpx * tV at every t (asset share = reserve under the basis); (2) the fund is
    0 at issue and at expiry; (3) the LKR table adds up: fund_end = (fund_start + premiums)
    (1 + i) - claims, each year."""
    worst = 0.0
    for p, q, V in paths:
        tag = f"{p['grid']} {p['sex']} {p['basis']} a={p['alpha']} i={p['i']:.0%} {p['x']}/{p['n']}"
        F = expected_fund(q, p["i"], p["P"])
        gap = np.abs(F - L.survival(q) * V).max()
        assert gap < 1e-15, f"{tag}: expected fund differs from tpx * tV by {gap:.1e}"
        assert F[0] == 0.0 and abs(F[-1]) < 1e-15, f"{tag}: fund must be 0 at issue and at expiry"
        worst = max(worst, gap)
        prev = 0.0
        for r in cashflow_rows(p, q, V):
            roll = (prev + r["premiums_LKR"]) * (1 + p["i"]) - r["claims_LKR"]
            assert abs(roll - r["fund_end_LKR"]) < 1e-6, f"{tag} year {r['policy_year']}: LKR table does not add up"
            prev = r["fund_end_LKR"]
    print(f"  {len(paths)} paths: expected fund = aggregate reserve tpx * tV at every t (max gap {worst:.1e} "
          f"per unit sum assured); fund 0 at issue and expiry; LKR table adds up year by year")
    return True


def write_cashflows(paths):
    CASHFLOW_PATH.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with open(CASHFLOW_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CASHFLOW_COLUMNS)
        w.writeheader()
        for p, q, V in paths:
            for r in cashflow_rows(p, q, V):
                w.writerow({c: (repr(float(r[c])) if isinstance(r[c], float) else r[c]) for c in CASHFLOW_COLUMNS})
                n_rows += 1
    return CASHFLOW_PATH, n_rows


def print_cashflows(paths):
    sex, x, n = A.HEADLINE
    p, q, V = next(r for r in paths if (r[0]["grid"], r[0]["sex"], r[0]["basis"], r[0]["alpha"], r[0]["x"], r[0]["n"])
                   == ("central", sex, A.BASIS_HEADLINE, A.ALPHA_HEADLINE, x, n))
    print(f"  {sex} {x}/{n}, alpha {A.ALPHA_HEADLINE}, {A.BASIS_HEADLINE}, i = {p['i']:.0%}: "
          f"{PORTFOLIO_POLICIES:,} policies x LKR {SUM_ASSURED_LKR:,} (LKR millions):")
    m = lambda v, w: f"{round(v / 1e6, 3) + 0.0:{w}.3f}"          # LKR millions, no '-0.000'
    print("    year  in force  deaths  premiums  interest  claims  fund end  reserve end")
    for r in cashflow_rows(p, q, V):
        if r["policy_year"] in (0, 1, 2, 3, 5, 10, 15, 19):
            print(f"    {r['year']}  {r['in_force_start']:8.1f}  {r['expected_deaths']:6.2f}  "
                  f"{m(r['premiums_LKR'], 8)}  {m(r['interest_LKR'], 8)}  {m(r['claims_LKR'], 6)}  "
                  f"{m(r['fund_end_LKR'], 8)}  {m(r['reserve_end_LKR'], 11)}")


if __name__ == "__main__":
    print("D4 portfolio cash flows (asset share = reserve):")
    paths = reserve_paths()
    check_d4(paths)
    cf_path, n_cf = write_cashflows(paths)
    print_cashflows(paths)
    print(f"  written: {cf_path.relative_to(REPO_ROOT).as_posix()} ({n_cf} rows)")
    print("D4 portfolio cash flows: PASS")
