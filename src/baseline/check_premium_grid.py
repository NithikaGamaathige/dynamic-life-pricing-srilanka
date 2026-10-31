"""
C2 -- sanity checks on the static premium grid.

    python src/baseline/check_premium_grid.py

Reads results/tables/static_premium_grid.csv (written by C1) and checks that the premiums
behave as actuarial theory says they must. Nothing is written. A failure means either a bug
or a genuine feature of the basis that must be explained in the protocol before moving on.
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

GRID_PATH = REPO_ROOT / "results" / "tables" / "static_premium_grid.csv"
ALPHAS_ALL = A.ALPHAS + [A.ALPHA_REFERENCE]
FIXED_TERM = 10                              # C2.2: entry ages 20..60 all with a 10-year term
FIXED_AGES = [20, 30, 40, 50, 60]


def load_grid():
    with open(GRID_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for c in ("alpha", "i", "A1", "a_due", "P", "P_per_1000", "prob_death_in_term",
                  "P_mc_per_1000", "mc_ratio", "mc_ratio_se"):
            r[c] = float(r[c])
        r["x"], r["n"] = int(r["x"]), int(r["n"])
    return rows


def get(rows, **kw):
    out = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    assert len(out) == 1, f"expected exactly one grid row for {kw}, found {len(out)}"
    return out[0]


def c2_1_file_is_current(rows):
    """The CSV equals a fresh calculation (catches a stale file left from an older run)."""
    assert len(rows) == 100, f"expected 100 rows, found {len(rows)}"
    for r in rows:
        fresh = L.price_policy(r["sex"], r["basis"], r["x"], r["n"], r["alpha"], r["i"])["P"]
        assert abs(r["P"] / fresh - 1) < 1e-14, f"{r['sex']} {r['basis']} {r['x']}/{r['n']}: CSV is stale"
    print("  C2.1 file is current: all 100 premiums equal a fresh calculation")


def c2_2_age(rows):
    """P rises with entry age: (a) along the grid; (b) for a FIXED 10-year term at ages
    20, 30, 40, 50, 60 -- the clean test, because the grid terms differ."""
    for sex in A.SEXES:
        for basis in A.BASES:
            for a in ALPHAS_ALL:
                grid_P = [get(rows, grid="central", sex=sex, basis=basis, alpha=a, x=x, n=n)["P"]
                          for x, n in A.POLICY_GRID]
                assert all(np.diff(grid_P) > 0), f"{sex} {basis} a={a}: grid P does not rise with age"
                fixed = [L.price_policy(sex, basis, x, FIXED_TERM, a)["P"] for x in FIXED_AGES]
                assert all(np.diff(fixed) > 0), f"{sex} {basis} a={a}: 10-year P does not rise with age"
    ex = [L.price_policy("Male", A.BASIS_HEADLINE, x, FIXED_TERM, A.ALPHA_HEADLINE)["P_per_1000"]
          for x in FIXED_AGES]
    print(f"  C2.2 age: P rises with entry age on the grid and for a fixed {FIXED_TERM}-year term "
          f"(Male, adopted, alpha 0.6: " + ", ".join(f"{x}: {p:.3f}" for x, p in zip(FIXED_AGES, ex)) + ")")


def c2_3_sex(rows):
    """Male P > female P at every grid point; report the female/male ratio range."""
    ratios = []
    for basis in A.BASES:
        for a in ALPHAS_ALL:
            for x, n in A.POLICY_GRID:
                m = get(rows, grid="central", sex="Male", basis=basis, alpha=a, x=x, n=n)["P"]
                f = get(rows, grid="central", sex="Female", basis=basis, alpha=a, x=x, n=n)["P"]
                assert m > f, f"{basis} a={a} {x}/{n}: male P not above female P"
                ratios.append(f / m)
    print(f"  C2.3 sex: male P > female P at all 40 points; female/male = "
          f"{min(ratios):.2f} to {max(ratios):.2f}")


def c2_4_alpha(rows):
    """P rises with alpha, close to proportionally: P(0.7)/P(0.5) within 1.35-1.45 (exactly 1.4
    would need survival unchanged; a higher alpha also lowers survival)."""
    lo, hi = 9.0, 0.0
    for sex in A.SEXES:
        for basis in A.BASES:
            for x, n in A.POLICY_GRID:
                P = [get(rows, grid="central", sex=sex, basis=basis, alpha=a, x=x, n=n)["P"] for a in ALPHAS_ALL]
                assert all(np.diff(P) > 0), f"{sex} {basis} {x}/{n}: P does not rise with alpha"
                ratio = P[2] / P[0]
                assert 1.35 < ratio < 1.45, f"{sex} {basis} {x}/{n}: P(0.7)/P(0.5) = {ratio:.3f}"
                lo, hi = min(lo, ratio), max(hi, ratio)
    print(f"  C2.4 alpha: P rises with alpha; P(0.7)/P(0.5) = {lo:.4f} to {hi:.4f} (proportional would be 1.4)")


def c2_5_interest(rows):
    """For term assurance P falls as i rises (6% > 9% > 12%); report the size of the effect."""
    changes = []
    for sex in A.SEXES:
        for x, n in A.POLICY_GRID:
            P = {}
            for i in sorted(A.INTEREST_SENSITIVITY + [A.INTEREST_CENTRAL]):
                g = "central" if i == A.INTEREST_CENTRAL else "interest"
                P[i] = get(rows, grid=g, sex=sex, basis=A.BASIS_HEADLINE, alpha=A.ALPHA_HEADLINE, x=x, n=n, i=i)["P"]
            vals = [P[i] for i in sorted(P)]
            assert vals[0] > vals[1] > vals[2], f"{sex} {x}/{n}: P does not fall as i rises"
            changes.append(vals[0] / vals[1] - 1)
    print(f"  C2.5 interest: P falls as i rises; moving from 9% to 6% raises P by "
          f"{min(changes):.1%} to {max(changes):.1%}")


def c2_6_weighted_average_bound(rows):
    """Exact bound: P = v * (weighted average of q, weights v^k kpx), so
    v * min(q) <= P <= v * max(q) on every row."""
    for r in rows:
        q = L.insured_cohort_q(r["sex"], r["basis"], r["x"], r["n"], r["alpha"])
        v = A.discount(r["i"])[0]
        assert v * q.min() <= r["P"] <= v * q.max(), f"{r['sex']} {r['basis']} {r['x']}/{r['n']}: P outside v*[min q, max q]"
    print("  C2.6 bound: v*min(q) <= P <= v*max(q) on all 100 rows (P is v times a weighted average of q)")


def c2_7_bases(rows):
    """The two mortality bases give close premiums (A6 found <= 4.8% in q); report the gap."""
    gaps = []
    for sex in A.SEXES:
        for a in ALPHAS_ALL:
            for x, n in A.POLICY_GRID:
                pa = get(rows, grid="central", sex=sex, basis="adopted", alpha=a, x=x, n=n)["P"]
                ps = get(rows, grid="central", sex=sex, basis="sensitivity", alpha=a, x=x, n=n)["P"]
                gaps.append((abs(ps / pa - 1), sex, x, n))
                assert abs(ps / pa - 1) < A.BASIS_Q_GUARD, f"{sex} a={a} {x}/{n}: bases differ by > 10% in P"
    g, sex, x, n = max(gaps)
    print(f"  C2.7 bases: sensitivity vs adopted premium differ by at most {g:.2%} ({sex} {x}/{n})")


def c2_8_prototype():
    """Reproduces the indicative values computed by an independent prototype before the engine
    existed (plan document, C2): Male 40/20, adopted, i = 8%: 2.36 (alpha 0.6), 3.92 (alpha 1)."""
    for a, expected in [(0.6, 2.36), (1.0, 3.92)]:
        got = L.price_policy("Male", "adopted", 40, 20, a, 0.08)["P_per_1000"]
        assert abs(got - expected) < 0.005, f"alpha {a}: {got:.3f} vs prototype {expected}"
    print("  C2.8 prototype: Male 40/20 at i = 8% gives 2.361 (alpha 0.6) and 3.918 (alpha 1.0), "
          "matching the pre-engine prototype (2.36, 3.92)")


if __name__ == "__main__":
    print("C2 premium sanity checks:")
    rows = load_grid()
    c2_1_file_is_current(rows)
    c2_2_age(rows)
    c2_3_sex(rows)
    c2_4_alpha(rows)
    c2_5_interest(rows)
    c2_6_weighted_average_bound(rows)
    c2_7_bases(rows)
    c2_8_prototype()
    print("C2 premium sanity checks: PASS")
