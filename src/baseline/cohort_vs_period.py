"""
C3 -- cohort versus period premium.

    python src/baseline/cohort_vs_period.py

The static baseline reads mortality along the cohort DIAGONAL, so it assumes mortality keeps
improving after issue. A PERIOD premium uses one table for every policy year -- here the
actual 2018 rates (the last observed table before the 1 January 2019 issue date), i.e. what an
insurer that does not project improvement would charge. The gap shows how much projected
improvement is already priced into the static baseline.

Decisions (31 Oct 2026, protocol section 9): period table = actual 2018 rates; the period
premium is a COMPARISON ONLY -- the cohort premium remains the only static baseline.

Writes results/tables/cohort_vs_period_premium.csv (alpha 0.6, adopted basis, i = 9%).
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumptions as A
import life_functions as L
from mortality_input import REPO_ROOT, load_surface

PERIOD_YEAR = A.ISSUE_YEAR - 1          # 2018: actual rates, the last observed table before issue
OUT_PATH = REPO_ROOT / "results" / "tables" / "cohort_vs_period_premium.csv"
COLUMNS = ["sex", "x", "n", "P_cohort_per_1000", "P_period2018_per_1000", "period_over_cohort",
           "prob_death_cohort", "prob_death_period2018"]


def period_q(sex, basis, x, n, alpha, year=PERIOD_YEAR):
    """Insured q for policy years 0..n-1 from ONE calendar-year column: alpha * q_pop(x + k, year).
    Raises an error if the ages or the year are outside the surface."""
    S = load_surface(sex, basis)
    ages, years = S["ages"], S["years"]
    if not (ages[0] <= x and x + n - 1 <= ages[-1]):
        raise ValueError(f"ages {x}-{x + n - 1} are outside the surface")
    if year not in years:
        raise ValueError(f"year {year} is not on the surface")
    q_pop = S["Q"][x - ages[0] + np.arange(n), year - years[0]].copy()
    return A.insured_q(q_pop, alpha)


def build_table(alpha=A.ALPHA_HEADLINE, basis=A.BASIS_HEADLINE, i=A.INTEREST_CENTRAL):
    rows = []
    for sex in A.SEXES:
        for x, n in A.POLICY_GRID:
            q_c, q_p = L.insured_cohort_q(sex, basis, x, n, alpha), period_q(sex, basis, x, n, alpha)
            P_c, P_p = L.net_premium(q_c, i), L.net_premium(q_p, i)
            rows.append({"sex": sex, "x": x, "n": n,
                         "P_cohort_per_1000": P_c * A.REPORT_PER / A.SUM_ASSURED,
                         "P_period2018_per_1000": P_p * A.REPORT_PER / A.SUM_ASSURED,
                         "period_over_cohort": P_p / P_c,
                         "prob_death_cohort": 1 - L.survival(q_c)[-1],
                         "prob_death_period2018": 1 - L.survival(q_p)[-1]})
    return rows


def check_table(rows):
    """C3 checks: (1) the period vector is the 2018 column, read independently by label;
    (2) the cohort premium equals the C1 grid value; (3) the period premium is above the cohort
    premium for every policy (mortality improves along the diagonal); (4) the gap narrows as
    entry age rises, for both sexes; (5) the gap hardly depends on alpha (0.5 vs 0.7)."""
    from mortality_input import basis_path
    for sex in A.SEXES:
        with np.load(basis_path(sex), allow_pickle=False) as z:
            ages, years, Q = list(z["q_ages"]), list(z["q_years"]), z[f"Q_{A.BASIS_HEADLINE}"]
        for x, n in A.POLICY_GRID:
            hand = np.array([Q[ages.index(x + k), years.index(PERIOD_YEAR)] for k in range(n)])
            assert np.array_equal(period_q(sex, A.BASIS_HEADLINE, x, n, 1.0), hand), \
                f"{sex} {x}/{n}: period q is not the 2018 column"
    print(f"  period q = the {PERIOD_YEAR} column, read independently by label (10 policies)")

    import check_premium_grid as G
    grid = G.load_grid()
    for r in rows:
        g = G.get(grid, grid="central", sex=r["sex"], basis=A.BASIS_HEADLINE, alpha=A.ALPHA_HEADLINE,
                  x=r["x"], n=r["n"])
        assert abs(r["P_cohort_per_1000"] / g["P_per_1000"] - 1) < 1e-14, \
            f"{r['sex']} {r['x']}/{r['n']}: cohort premium differs from the C1 grid"
        assert r["period_over_cohort"] > 1, f"{r['sex']} {r['x']}/{r['n']}: period premium not above cohort"
    print("  cohort premiums equal the C1 grid; period premium > cohort premium for all 10 policies")

    for sex in A.SEXES:
        gaps = [r["period_over_cohort"] for r in rows if r["sex"] == sex]
        assert all(np.diff(gaps) < 0), f"{sex}: the period/cohort gap does not narrow with entry age"
    print("  the gap narrows as entry age rises (both sexes)")

    spread = 0.0
    for sex in A.SEXES:
        for x, n in A.POLICY_GRID:
            g = [L.net_premium(period_q(sex, A.BASIS_HEADLINE, x, n, a), A.INTEREST_CENTRAL)
                 / L.net_premium(L.insured_cohort_q(sex, A.BASIS_HEADLINE, x, n, a), A.INTEREST_CENTRAL)
                 for a in (A.ALPHAS[0], A.ALPHAS[-1])]
            spread = max(spread, abs(g[1] / g[0] - 1))
    assert spread < 0.01, f"period/cohort gap changes by {spread:.2%} between alpha 0.5 and 0.7"
    print(f"  the gap hardly depends on alpha: it changes by at most {spread:.2%} between alpha 0.5 and 0.7")
    return True


def write_table(rows):
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(float(r[c])) if isinstance(r[c], float) else r[c]) for c in COLUMNS})
    return OUT_PATH


if __name__ == "__main__":
    print("C3 cohort versus period premium:")
    rows = build_table()
    check_table(rows)
    path = write_table(rows)
    print(f"  per {A.REPORT_PER} sum assured -- alpha {A.ALPHA_HEADLINE}, {A.BASIS_HEADLINE} basis, "
          f"i = {A.INTEREST_CENTRAL:.0%}; period table = actual {PERIOD_YEAR} rates:")
    print(f"    {'sex':6s} policy  cohort  period  period/cohort   P(death in term) cohort / period")
    for r in rows:
        print(f"    {r['sex']:6s} {r['x']}/{r['n']:<4} {r['P_cohort_per_1000']:7.3f} "
              f"{r['P_period2018_per_1000']:7.3f}   {r['period_over_cohort'] - 1:+7.1%}         "
              f"{r['prob_death_cohort']:.4f} / {r['prob_death_period2018']:.4f}")
    print(f"  written: {path.relative_to(REPO_ROOT).as_posix()}")
    print("C3 cohort versus period premium: PASS")
