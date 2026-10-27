"""
Phase 2 pricing assumptions -- single source of truth.
Every Phase 2 script imports from here; no assumption is hard-coded elsewhere.
Decisions and reasons: docs/static_baseline_protocol.md
"""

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

# A2 (policy grid, issue year), A3 (interest), A5 (alpha), A6 (bases) are added in later steps.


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