"""
Phase 2 pricing assumptions -- single source of truth.
Every Phase 2 script imports from here; no assumption is hard-coded elsewhere.
Decisions and reasons: docs/static_baseline_protocol.md
"""

import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- A1: product (protocol section 1)
PRODUCT = "n-year term assurance, single life"
SUM_ASSURED = 1.0            # S; results are reported per REPORT_PER units of sum assured
REPORT_PER = 1000            # premiums shown per LKR 1,000 sum assured
PREMIUM_TIMING = "annual in advance, level, while alive, for n years"
BENEFIT_TIMING = "end of policy year of death"
LAPSES = False               # no lapses, no surrender value (scope rule)
EXPENSE_LOADING = 0.0        # net premium basis (A4)
SELECT_PERIOD = False        # no select effect (A5)
ISSUE_MONTH_DAY = (1, 1)     # issue on 1 January -> policy year k = calendar year issue_year + k

# ---------------------------------------------------------------- A2: policies (protocol section 2)
SEXES = ["Male", "Female"]
POLICY_GRID = [(20, 30), (30, 20), (40, 20), (50, 15), (60, 10)]   # (entry age x, term n)
HEADLINE = ("Male", 40, 20)                                         # (sex, x, n)
ISSUE_YEAR = 2019                                                   # issue on 1 January 2019
MAX_MATURITY_AGE = 70                                               # every policy ends by this age
CLOSURE_START_AGE = 100                                             # Kannisto tail starts here (basis meta)

# ---------------------------------------------------------------- A3: interest (protocol section 3)
INTEREST_CENTRAL = 0.09                 # best estimate: 2010-2018 T-bill mean, rounded (pending approval)
INTEREST_SENSITIVITY = [0.06, 0.12]     # about the window's min and max; alpha = 0.6, adopted basis only
TBILL_EVIDENCE_YEARS = (2010, 2018)     # peacetime window, ends at the basis jump-off
MACRO_PATH = Path("data/raw/cbsl/cbsl_macro_annual_2000_2023.csv")

# ---------------------------------------------------------------- A4: premium basis (protocol section 4)
PREMIUM_BASIS = "net"        # equivalence principle: EPV(premiums) = EPV(benefits) on the basis
COMMISSION = 0.0             # no commission
PROFIT_LOADING = 0.0         # no profit loading
CONTINGENCY_MARGIN = 0.0     # no risk / contingency margin
EQUIVALENCE_TOL = 1e-12      # |EPV(benefits) - EPV(premiums)| must be below this (checked in B8)

# A5 (alpha), A6 (bases) are added in later steps.


def discount(i):
    """Return (v, d) for a flat annual effective rate i."""
    return 1.0 / (1.0 + i), i / (1.0 + i)


def check_assumptions():
    """Fail loudly if a product setting is changed to something Phase 2 does not support."""
    assert SUM_ASSURED > 0, "sum assured must be positive"
    assert LAPSES is False, "lapses are out of scope (protocol section 1)"
    assert EXPENSE_LOADING == 0.0, "Phase 2 prices net premiums only (protocol section 4)"
    assert ISSUE_MONTH_DAY == (1, 1), "cohort_q alignment assumes issue on 1 January"
    return True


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


def check_interest():
    """A3 check: rates are sensible, the central rate is the rounded T-bill mean,
    and the sensitivities span the observed range in the evidence window."""
    import pandas as pd

    rates = [INTEREST_CENTRAL] + INTEREST_SENSITIVITY
    assert all(0 < r < 0.20 for r in rates), "interest rates must be in (0, 20%)"
    assert min(INTEREST_SENSITIVITY) < INTEREST_CENTRAL < max(INTEREST_SENSITIVITY), \
        "central rate must lie between the sensitivities"

    macro = pd.read_csv(MACRO_PATH)
    y0, y1 = TBILL_EVIDENCE_YEARS
    tb = macro[(macro.year >= y0) & (macro.year <= y1)].tbill_364d_pct
    assert len(tb) == y1 - y0 + 1, "missing T-bill years in the evidence window"
    mean_tb = tb.mean() / 100
    assert abs(INTEREST_CENTRAL - mean_tb) < 0.005, "central rate should be the rounded T-bill mean"
    assert tb.min() / 100 - 0.005 <= min(INTEREST_SENSITIVITY) and \
        max(INTEREST_SENSITIVITY) <= tb.max() / 100 + 0.005, \
        "sensitivities should span the window range"

    v, d = discount(INTEREST_CENTRAL)
    print(f"  T-bill {y0}-{y1}: mean {mean_tb:.2%}, range {tb.min():.2f}%-{tb.max():.2f}%")
    print(f"  central i = {INTEREST_CENTRAL:.0%} (v = {v:.6f}, d = {d:.6f}); "
          f"sensitivities {', '.join(f'{r:.0%}' for r in INTEREST_SENSITIVITY)}")
    return True


def check_premium_basis():
    """A4 check: the premium is a pure net premium -- every loading and margin is zero."""
    assert PREMIUM_BASIS == "net", "Phase 2 prices net premiums only (protocol section 4)"
    loadings = {"expense": EXPENSE_LOADING, "commission": COMMISSION,
                "profit": PROFIT_LOADING, "contingency": CONTINGENCY_MARGIN}
    for name, value in loadings.items():
        assert value == 0.0, f"{name} loading must be zero on the net basis"
    assert 0 < EQUIVALENCE_TOL <= 1e-10, "equivalence tolerance must be tight"
    print(f"  basis = {PREMIUM_BASIS}; loadings {', '.join(f'{k} {v:g}' for k, v in loadings.items())}")
    print(f"  equivalence principle to be checked to {EQUIVALENCE_TOL:g} in B8")
    print("  consequence: expected portfolio loss under the basis = 0, so a loss occurs in about")
    print("  half of large-portfolio outcomes with no shock -> capital set from Stage F")
    return True


if __name__ == "__main__":
    check_assumptions()
    print("A1 product assumptions: PASS")
    print(f"  {PRODUCT}; S = {SUM_ASSURED}; premiums {PREMIUM_TIMING}; benefit {BENEFIT_TIMING}")
    print("A2 policy grid:")
    check_policy_grid()
    print("A2 policy grid: PASS")
    print("A3 interest:")
    check_interest()
    print("A3 interest: PASS")
    print("A4 premium basis:")
    check_premium_basis()
    print("A4 premium basis: PASS")
