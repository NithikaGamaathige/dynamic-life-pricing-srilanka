"""
Phase 2 pricing assumptions -- single source of truth.
Every Phase 2 script imports from here; no assumption is hard-coded elsewhere.
Decisions and reasons: docs/static_baseline_protocol.md
"""

import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- A1: product (protocol §1)
PRODUCT = "n-year term assurance, single life"
SUM_ASSURED = 1.0            # S; results are reported per REPORT_PER units of sum assured
REPORT_PER = 1000            # premiums shown per LKR 1,000 sum assured
PREMIUM_TIMING = "annual in advance, level, while alive, for n years"
BENEFIT_TIMING = "end of policy year of death"
LAPSES = False               # no lapses, no surrender value (scope rule)
EXPENSE_LOADING = 0.0        # net premium basis (A4)
SELECT_PERIOD = False        # no select effect (A5)
ISSUE_MONTH_DAY = (1, 1)     # issue on 1 January -> policy year k = calendar year issue_year + k

# ---------------------------------------------------------------- A2: policies (protocol §2)
SEXES = ["Male", "Female"]
POLICY_GRID = [(20, 30), (30, 20), (40, 20), (50, 15), (60, 10)]   # (entry age x, term n)
HEADLINE = ("Male", 40, 20)                                         # (sex, x, n)
ISSUE_YEAR = 2019                                                   # issue on 1 January 2019
MAX_MATURITY_AGE = 70                                               # every policy ends by this age
CLOSURE_START_AGE = 100                                             # Kannisto tail starts here (basis meta)

# A3 (interest), A5 (alpha), A6 (bases) are added in later steps.


def check_policy_grid():
    """A2 check: every policy fits the saved surface, avoids the closure, and cohort_q reads
    the diagonal defined in A1 (policy year k = calendar year ISSUE_YEAR + k, age x + k)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mortality"))
    from basis import load_basis, cohort_q

    assert HEADLINE[0] in SEXES and HEADLINE[1:] in POLICY_GRID, "headline must be in the grid"
    for sex in SEXES:
        B = load_basis(sex)                       # adopted basis
        Q = B["Q"]
        assert ISSUE_YEAR - 1 == int(Q.columns[0]), "issue year must be the year after the jump-off"
        for x, n in POLICY_GRID:
            assert x + n <= MAX_MATURITY_AGE, f"{x}/{n} matures after age {MAX_MATURITY_AGE}"
            assert x + n - 1 < CLOSURE_START_AGE, f"{x}/{n} reaches the Kannisto closure"
            assert ISSUE_YEAR + n - 1 <= int(Q.columns[-1]), f"{x}/{n} runs past the surface"
            q = np.asarray(cohort_q(B, x, ISSUE_YEAR, n))
            assert len(q) == n, f"{sex} {x}/{n}: expected {n} rates, got {len(q)}"
            assert ((q > 0) & (q < 1)).all(), f"{sex} {x}/{n}: rate outside (0, 1)"
            diag = np.array([Q.loc[x + k, ISSUE_YEAR + k] for k in range(n)])
            assert np.array_equal(q, diag), f"{sex} {x}/{n}: cohort_q is not the diagonal"
            assert q[-1] > q[0], f"{sex} {x}/{n}: q at maturity not above q at entry"
            print(f"  {sex:6s} {x}/{n}: years {ISSUE_YEAR}-{ISSUE_YEAR + n - 1}, "
                  f"ages {x}-{x + n - 1}, q {q[0]:.5f} -> {q[-1]:.5f}")
    return True




def check_assumptions():
    """Fail loudly if a product setting is changed to something Phase 2 does not support."""
    assert SUM_ASSURED > 0, "sum assured must be positive"
    assert LAPSES is False, "lapses are out of scope (protocol §1)"
    assert EXPENSE_LOADING == 0.0, "Phase 2 prices net premiums only (protocol §4)"
    assert ISSUE_MONTH_DAY == (1, 1), "cohort_q alignment assumes issue on 1 January"
    return True


if __name__ == "__main__":
    check_assumptions()
    print("A1 product assumptions: PASS")
    print(f"  {PRODUCT}; S = {SUM_ASSURED}; premiums {PREMIUM_TIMING}; benefit {BENEFIT_TIMING}")
    print("A2 policy grid:")
    check_policy_grid()
    print("A2 policy grid: PASS")