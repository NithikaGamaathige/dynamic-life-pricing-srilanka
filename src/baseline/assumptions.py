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
INTEREST_CENTRAL = 0.09                 # best estimate: 2010-2018 T-bill mean, rounded (supervisor-approved 30 Oct 2026)
INTEREST_SENSITIVITY = [0.06, 0.12]     # about the window's min and max; alpha = 0.6, adopted basis only
TBILL_EVIDENCE_YEARS = (2010, 2018)     # peacetime window, ends at the basis jump-off
MACRO_PATH = Path("data/raw/cbsl/cbsl_macro_annual_2000_2023.csv")

# ---------------------------------------------------------------- A4: premium basis (protocol section 4)
PREMIUM_BASIS = "net"        # equivalence principle: EPV(premiums) = EPV(benefits) on the basis
COMMISSION = 0.0             # no commission
PROFIT_LOADING = 0.0         # no profit loading
CONTINGENCY_MARGIN = 0.0     # no risk / contingency margin
EQUIVALENCE_TOL = 1e-12      # |EPV(benefits) - EPV(premiums)| must be below this (checked in B8)

# ---------------------------------------------------------------- A5: insured lives (protocol section 5)
ALPHA_SCALES = "q"           # q_ins = alpha * q_pop (not the force of mortality)
ALPHAS = [0.5, 0.6, 0.7]     # assumed range: used for pricing, PPO training and stress tests
ALPHA_HEADLINE = 0.6         # middle of the range
ALPHA_REFERENCE = 1.0        # population mortality as-is: Phase 2 tables only, no PPO agent
# Same alpha for all ages and durations, and for pricing and simulated experience.
# q = 1 at the terminal age (110) is kept unscaled so the table still closes.

# ---------------------------------------------------------------- A6: mortality bases (protocol section 6)
BASES = ["adopted", "sensitivity"]   # adopted: drift/sigma from 2010-2018; sensitivity: full window 2001-2018
BASIS_HEADLINE = "adopted"
BASIS_Q_GUARD = 0.10         # if the two bases differ by more than 10% in q on the grid, stop and investigate
# Static premiums use each basis's CENTRAL k path only; sigma matters for the simulation (Phase 3+).


def discount(i):
    """Return (v, d) for a flat annual effective rate i."""
    return 1.0 / (1.0 + i), i / (1.0 + i)


def insured_q(q_pop, alpha):
    """Insured-lives mortality: alpha * population q, applied uniformly.
    The ONLY place in the project where alpha is applied. Rates equal to 1
    (the terminal-age closure) are kept at 1. Loads no data."""
    q_pop = np.asarray(q_pop, dtype=float)
    if not 0 < alpha <= 1:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    if not ((q_pop > 0) & (q_pop <= 1)).all():
        raise ValueError("population q must be in (0, 1]")
    q_ins = alpha * q_pop
    q_ins[q_pop >= 1.0] = 1.0
    return q_ins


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


def check_alpha():
    """A5 check: alpha values valid; scaling keeps q in (0, 1], never raises q, keeps the
    closure at 1; shock and alpha commute (theta*alpha*q); q- vs force-scaling difference."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mortality"))
    from basis import load_basis, cohort_q

    assert ALPHA_SCALES == "q", "alpha must scale q (protocol section 5)"
    assert all(0 < a < 1 for a in ALPHAS), "training alphas must be in (0, 1)"
    assert ALPHA_HEADLINE in ALPHAS, "headline alpha must be one of ALPHAS"
    assert ALPHA_REFERENCE == 1.0 and ALPHA_REFERENCE not in ALPHAS, "reference alpha is 1.0, separate"
    for bad in (0.0, -0.1, 1.2):
        try:
            insured_q([0.01], bad)
            raise AssertionError(f"alpha = {bad} was not rejected")
        except ValueError:
            pass

    max_diff = 0.0
    for sex in SEXES:
        for basis in BASES:
            B = load_basis(sex, basis)
            col = B["Q"][ISSUE_YEAR].to_numpy()           # full 2019 column, ages 0-110
            assert col[-1] == 1.0, "surface must close with q(110) = 1"
            assert np.array_equal(insured_q(col, ALPHA_REFERENCE), col), "alpha = 1 must change nothing"
            for a in ALPHAS:
                qi = insured_q(col, a)
                assert ((qi > 0) & (qi <= 1)).all(), f"{sex} {basis} alpha {a}: q outside (0, 1]"
                assert (qi[:-1] < col[:-1]).all(), f"{sex} {basis} alpha {a}: scaling did not lower q"
                assert qi[-1] == 1.0, f"{sex} {basis} alpha {a}: closure q(110) not kept at 1"
                for x, n in POLICY_GRID:
                    q = np.asarray(cohort_q(B, x, ISSUE_YEAR, n))
                    theta = 1.2
                    assert np.allclose(theta * insured_q(q, a), insured_q(theta * q, a), rtol=1e-14), \
                        "shock and alpha must commute"
                    force = 1 - (1 - q) ** a                    # alternative: scale the force
                    max_diff = max(max_diff, (force / insured_q(q, a) - 1).max())
    assert max_diff < 0.01, f"q- vs force-scaling differ by {max_diff:.2%} (> 1%): revisit decision 1"
    print(f"  alphas {ALPHAS} (headline {ALPHA_HEADLINE}); reference {ALPHA_REFERENCE} (tables only)")
    print("  checks: q in (0,1], alpha*q < q, q(110) = 1 kept, alpha = 1 unchanged, bad alpha rejected,")
    print("          theta*alpha*q order-free -- both bases, both sexes")
    print(f"  q- vs force-scaling on the policy grid: max relative difference {max_diff:.2%}")
    return True


def check_bases():
    """A6 check: both bases load, share the same layout and 2018 jump-off, differ only in the
    forecast, and give close central q along every policy diagonal."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mortality"))
    from basis import load_basis, cohort_q

    assert BASES == ["adopted", "sensitivity"] and BASIS_HEADLINE in BASES, "bases must be adopted + sensitivity"
    for sex in SEXES:
        A, S = load_basis(sex, "adopted"), load_basis(sex, "sensitivity")
        assert A["basis"] == "adopted" and S["basis"] == "sensitivity", "load_basis returned the wrong basis"
        assert A["Q"].shape == S["Q"].shape, f"{sex}: surfaces differ in shape"
        assert np.array_equal(A["Q"].index, S["Q"].index) and np.array_equal(A["Q"].columns, S["Q"].columns), \
            f"{sex}: surfaces differ in ages or years"
        assert np.array_equal(A["Q"][ISSUE_YEAR - 1].to_numpy(), S["Q"][ISSUE_YEAR - 1].to_numpy()), \
            f"{sex}: bases must share the 2018 jump-off rates"
        assert not np.array_equal(A["Q"].to_numpy(), S["Q"].to_numpy()), \
            f"{sex}: adopted and sensitivity surfaces are identical -- wrong basis loaded"
        print(f"  {sex}: drift adopted {float(A['drift_adopted']):.4f} / sensitivity {float(A['drift_sensitivity']):.4f};"
              f" sigma adopted {float(A['sigma_adopted']):.3f} / sensitivity {float(A['sigma_sensitivity']):.3f}")
        worst = 0.0
        for x, n in POLICY_GRID:
            qa = np.asarray(cohort_q(A, x, ISSUE_YEAR, n))
            qs = np.asarray(cohort_q(S, x, ISSUE_YEAR, n))
            d = float(np.abs(qs / qa - 1).max())
            assert d < BASIS_Q_GUARD, f"{sex} {x}/{n}: bases differ by {d:.1%} in q (> {BASIS_Q_GUARD:.0%})"
            worst = max(worst, d)
            print(f"    {x}/{n}: max |q_sensitivity / q_adopted - 1| = {d:.2%}")
        print(f"    {sex} worst case on the grid: {worst:.2%}")
    print("  note: premiums use the central path of each basis; sigma affects only the simulation")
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
    print("A5 insured lives (alpha):")
    check_alpha()
    print("A5 insured lives (alpha): PASS")
    print("A6 mortality bases:")
    check_bases()
    print("A6 mortality bases: PASS")
