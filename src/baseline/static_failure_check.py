"""
E1 -- numerical companion to the Static-Failure Proposition: the shocked basis and L(theta).

    python src/baseline/static_failure_check.py

Mortality is shocked to q'_k = min(theta * q_k, 1) for the policy years k inside a window W and
left at q_k outside it. The premium stays at the FROZEN static value P (C7). The insurer's
expected loss at issue is
        L(theta) = S * A1' - P * a'  =  S * dA + P * |da|      (because S * A1 = P * a on the basis)
with dA = A1' - A1 (extra death benefits) and da = a' - a < 0 (premiums lost to extra deaths).

Decisions (1 Nov 2026):
  - two windows: "full_term" (sustained shock, the setting of the proposition) and "2021"
    (policy year k = 2 only -- the Delta-wave year; 2020 mortality FELL, so it is not shocked);
  - theta grid 1.00 to 2.00 in steps of 0.01 (101 points). Two values are labelled:
      1.08 = evidence: annual 2021 all-cause multiplier (1.077 vs trend to 1.102 vs 2019);
      1.48 = STRESS: the peak-week (Aug 2021) multiplier, a floor, applied here to a whole year
             or the whole term -- a hypothetical severe stress, not an observed annual rate;
  - scope: adopted basis, alpha 0.5 / 0.6 / 0.7 and the 1.0 population reference, all 10 grid
    policies, i = 9% (40 frozen premiums).
Writes results/tables/static_failure_L_theta.csv. E2 (sign, channels, monotonicity), E3 (first-
order bound) and E4 (shortfall path) build on this file. Epistemic label: these numbers prove
nothing beyond the proposition; they check the code against it and measure the size of the effect
in the deterministic model. H1 is tested in Phase 4.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumptions as A
import life_functions as L
from freeze_baseline import load_static_baseline, static_premium
from mortality_input import REPO_ROOT

THETA_GRID = [k / 100 for k in range(100, 201)]          # 1.00, 1.01, ..., 2.00 (exact decimals)
THETA_EVIDENCE = 1.08                                    # annual 2021 all-cause multiplier
THETA_STRESS = 1.48                                      # peak-week multiplier sustained (stress only)
THETA_LABELS = {THETA_EVIDENCE: "evidence_2021_annual", THETA_STRESS: "stress_peak_week_sustained"}
WINDOWS = {"full_term": None, "2021": (2021, 2021)}      # calendar years shocked (None = every policy year)
E1_ALPHAS = A.ALPHAS + [A.ALPHA_REFERENCE]
E1_BASIS = A.BASIS_HEADLINE
OUT_PATH = REPO_ROOT / "results" / "tables" / "static_failure_L_theta.csv"
COLUMNS = ["sex", "basis", "alpha", "i", "x", "n", "window", "theta", "theta_label", "P", "A1", "a_due",
           "A1_shock", "a_due_shock", "dA", "da", "benefit_channel", "premium_channel", "L", "L_per_1000",
           "L_share_of_premium_EPV", "max_theta_q"]


def window_mask(n, window, issue_year=A.ISSUE_YEAR):
    """Boolean vector over policy years k = 0..n-1: True where calendar year issue_year + k is shocked."""
    years = issue_year + np.arange(n)
    span = WINDOWS[window]
    if span is None:
        return np.ones(n, dtype=bool)
    return (years >= span[0]) & (years <= span[1])


def shocked_q(q, theta, mask):
    """q'_k = min(theta * q_k, 1) inside the window, q_k outside. Also returns max theta * q_k inside
    the window, so the caller can confirm the cap at 1 was never needed."""
    q = np.asarray(q, dtype=float)
    raw = np.where(mask, theta * q, q)
    return np.minimum(raw, 1.0), float(raw[mask].max())


def loss_row(sex, x, n, alpha, window, theta, P, q, i=A.INTEREST_CENTRAL, S=A.SUM_ASSURED):
    """Expected loss at issue L(theta) and its two channels, for one policy, window and theta."""
    mask = window_mask(n, window)
    qs, max_tq = shocked_q(q, theta, mask)
    A1, ad = L.term_assurance_apv(q, i), L.annuity_due_apv(q, i)
    A1s, ads = L.term_assurance_apv(qs, i), L.annuity_due_apv(qs, i)
    loss = S * A1s - P * ads
    return {"sex": sex, "basis": E1_BASIS, "alpha": alpha, "i": i, "x": x, "n": n, "window": window,
            "theta": theta, "theta_label": THETA_LABELS.get(theta, ""), "P": P, "A1": A1, "a_due": ad,
            "A1_shock": A1s, "a_due_shock": ads, "dA": A1s - A1, "da": ads - ad,
            "benefit_channel": S * (A1s - A1), "premium_channel": P * abs(ads - ad), "L": loss,
            "L_per_1000": loss * A.REPORT_PER / S, "L_share_of_premium_EPV": loss / (P * ad),
            "max_theta_q": max_tq}


def compute_rows():
    record = load_static_baseline()               # refuses to run if the mortality basis has changed
    rows = []
    for sex in A.SEXES:
        for alpha in E1_ALPHAS:
            for x, n in A.POLICY_GRID:
                P = static_premium(sex, E1_BASIS, alpha, x, n, record=record)
                q = L.insured_cohort_q(sex, E1_BASIS, x, n, alpha)
                for window in WINDOWS:
                    for theta in THETA_GRID:
                        rows.append(loss_row(sex, x, n, alpha, window, theta, P, q))
    return rows


def check_e1(rows):
    """E1 checks: (1) one row per (sex, alpha, policy, window, theta) -- 2 x 4 x 5 x 2 x 101;
    (2) both labelled theta values are on the grid; (3) the cap at 1 is never reached (theta * q < 1
    everywhere), so the multiplicative shock is exact; (4) at theta = 1 nothing changes and L = 0;
    (5) the 2021 window shocks exactly one policy year and leaves the other years unchanged;
    (6) L computed directly equals the sum of the two channels."""
    expected = len(A.SEXES) * len(E1_ALPHAS) * len(A.POLICY_GRID) * len(WINDOWS) * len(THETA_GRID)
    assert len(rows) == expected, f"expected {expected} rows, found {len(rows)}"
    assert len({(r["sex"], r["alpha"], r["x"], r["n"], r["window"], r["theta"]) for r in rows}) == expected, \
        "duplicate rows"
    assert all(t in THETA_GRID for t in THETA_LABELS), "a labelled theta is not on the grid"
    worst_tq = max(r["max_theta_q"] for r in rows)
    assert worst_tq < 1.0, f"cap at 1 reached (theta * q = {worst_tq:.3f}): multiplicative form breaks down"
    for r in rows:
        tag = f"{r['sex']} a={r['alpha']} {r['x']}/{r['n']} {r['window']} theta={r['theta']}"
        if r["theta"] == 1.0:
            assert r["A1_shock"] == r["A1"] and r["a_due_shock"] == r["a_due"], f"{tag}: theta = 1 changed the basis"
            assert abs(r["L"]) < A.EQUIVALENCE_TOL, f"{tag}: L(1) = {r['L']:.1e}, should be 0"
        assert abs(r["L"] - (r["benefit_channel"] + r["premium_channel"])) < 1e-15, f"{tag}: channels do not add up"
    for x, n in A.POLICY_GRID:
        mask = window_mask(n, "2021")
        assert mask.sum() == 1 and mask[2], f"{x}/{n}: the 2021 window must be policy year k = 2 only"
        q = np.linspace(0.001, 0.01, n)
        qs, _ = shocked_q(q, 1.5, mask)
        assert np.array_equal(qs[~mask], q[~mask]) and qs[2] == 1.5 * q[2], f"{x}/{n}: 2021 window shocks wrong years"
    print(f"  {len(rows)} rows = 2 sexes x {len(E1_ALPHAS)} alphas x {len(A.POLICY_GRID)} policies x "
          f"{len(WINDOWS)} windows x {len(THETA_GRID)} theta values; no duplicates")
    print(f"  cap never reached: largest theta * q on the grid = {worst_tq:.4f} (< 1)")
    print(f"  theta = 1: basis unchanged and |L| < {A.EQUIVALENCE_TOL:g} for every policy; "
          f"L = benefit channel + premium channel on every row; 2021 window = policy year k = 2 only")
    return True


def write_rows(rows):
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(float(r[c])) if isinstance(r[c], (float, np.floating)) else r[c]) for c in COLUMNS})
    return OUT_PATH


def print_headline(rows):
    sex, x, n = A.HEADLINE
    print(f"  {sex} {x}/{n}, {E1_BASIS} basis, i = {A.INTEREST_CENTRAL:.0%}: expected loss at issue L(theta) "
          f"per {A.REPORT_PER:,} sum assured (share of expected premiums)")
    print("    alpha  window      theta 1.08 (evidence)   theta 1.48 (stress)")
    for alpha in E1_ALPHAS:
        for window in WINDOWS:
            cells = []
            for theta in (THETA_EVIDENCE, THETA_STRESS):
                r = next(r for r in rows if (r["sex"], r["alpha"], r["x"], r["n"], r["window"], r["theta"])
                         == (sex, alpha, x, n, window, theta))
                cells.append(f"{r['L_per_1000']:7.4f} ({r['L_share_of_premium_EPV']:6.1%})")
            print(f"    {alpha:<5}  {window:<10}  {cells[0]:>20}   {cells[1]:>20}")


if __name__ == "__main__":
    print("E1 shocked basis and L(theta):")
    rows = compute_rows()
    check_e1(rows)
    path = write_rows(rows)
    print_headline(rows)
    print(f"  written: {path.relative_to(REPO_ROOT).as_posix()} ({len(rows)} rows)")
    print("E1 shocked basis and L(theta): PASS")
