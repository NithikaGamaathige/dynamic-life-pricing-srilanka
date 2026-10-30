"""
Phase 2 life-function engine: insured mortality, survival, APVs, premiums, reserves.
Built step by step (B2 onwards). Mortality comes only from mortality_input; alpha is
applied only through assumptions.insured_q. Protocol: docs/static_baseline_protocol.md

    from life_functions import insured_cohort_q, survival
    q = insured_cohort_q("Male", "adopted", x=40, n=20, alpha=0.6)
    p = survival(q)                    # p[k] = kpx, k = 0..n
"""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumptions as A
from mortality_input import load_surface, cohort_q


# ---------------------------------------------------------------- B2: insured cohort mortality
def insured_cohort_q(sex, basis, x, n, alpha, issue_year=A.ISSUE_YEAR):
    """Insured-lives q for policy years k = 0..n-1 of a life aged x on 1 January of
    issue_year: q_k = alpha * q_pop(x + k, issue_year + k)  (protocol sections 1, 2, 5)."""
    q_pop = cohort_q(load_surface(sex, basis), x, issue_year, n)
    return A.insured_q(q_pop, alpha)


def check_b2():
    """B2 check, for both sexes, both bases, every alpha (incl. the 1.0 reference) and every
    grid policy: n values in (0, 1); each value equals alpha x the surface entry at
    (age x + k, year 2019 + k), read independently from the .npz by label; alpha = 1 gives
    population q; the insured/population ratio is exactly alpha."""
    from mortality_input import basis_path

    alphas = A.ALPHAS + [A.ALPHA_REFERENCE]
    n_checked = 0
    for sex in A.SEXES:
        with np.load(basis_path(sex), allow_pickle=False) as z:
            ages, years = list(z["q_ages"]), list(z["q_years"])
            raw = {b: z[f"Q_{b}"] for b in A.BASES}
        for basis in A.BASES:
            for x, n in A.POLICY_GRID:
                hand = np.array([raw[basis][ages.index(x + k), years.index(A.ISSUE_YEAR + k)]
                                 for k in range(n)])
                for a in alphas:
                    q = insured_cohort_q(sex, basis, x, n, a)
                    assert q.shape == (n,), f"{sex} {basis} {x}/{n} a={a}: expected {n} values"
                    assert ((q > 0) & (q < 1)).all(), f"{sex} {basis} {x}/{n} a={a}: q outside (0, 1)"
                    assert np.allclose(q, a * hand, rtol=0, atol=1e-15), \
                        f"{sex} {basis} {x}/{n} a={a}: does not match the hand-read diagonal"
                    assert np.allclose(q / hand, a, rtol=1e-14), f"{sex} {basis} {x}/{n}: ratio is not alpha"
                    n_checked += 1
                assert np.array_equal(insured_cohort_q(sex, basis, x, n, 1.0), hand), \
                    f"{sex} {basis} {x}/{n}: alpha = 1 must return population q exactly"
    print(f"  {n_checked} vectors checked (2 sexes x 2 bases x {len(alphas)} alphas x "
          f"{len(A.POLICY_GRID)} policies): length n, in (0,1), = alpha x hand-read diagonal")

    sex, x, n = A.HEADLINE
    q = insured_cohort_q(sex, A.BASIS_HEADLINE, x, n, A.ALPHA_HEADLINE)
    print(f"  headline {sex} {x}/{n}, {A.BASIS_HEADLINE}, alpha {A.ALPHA_HEADLINE}: "
          f"q_0 = {q[0]:.5f} (age {x}, {A.ISSUE_YEAR}) ... q_{n - 1} = {q[-1]:.5f} "
          f"(age {x + n - 1}, {A.ISSUE_YEAR + n - 1})")
    return True


# ---------------------------------------------------------------- B3: survival probabilities
def survival(q):
    """Survival probabilities along the policy: p[k] = kpx for k = 0..n,
    with p[0] = 1 and p[k+1] = p[k] * (1 - q[k]). Length n + 1."""
    q = np.asarray(q, dtype=float)
    if q.ndim != 1 or len(q) < 1:
        raise ValueError("q must be a non-empty 1-D vector")
    if not ((q >= 0) & (q <= 1)).all():
        raise ValueError("q must lie in [0, 1]")
    return np.concatenate([[1.0], np.cumprod(1.0 - q)])


def check_b3():
    """B3 check: (1) structure -- p[0] = 1, length n + 1, strictly decreasing, in (0, 1],
    p[k+1] / p[k] = 1 - q[k]; (2) exact reproduction of Phase 1 -- with alpha = 1 on the
    adopted basis, 1 - npx equals prob_death_in_term_cohort in
    results/tables/qx_cohort_examples_<sex>.csv to 1e-12 (also the 2019 period column)."""
    import csv
    from mortality_input import basis_path

    alphas = A.ALPHAS + [A.ALPHA_REFERENCE]
    n_checked = 0
    for sex in A.SEXES:
        for basis in A.BASES:
            for x, n in A.POLICY_GRID:
                for a in alphas:
                    q = insured_cohort_q(sex, basis, x, n, a)
                    p = survival(q)
                    assert len(p) == n + 1 and p[0] == 1.0, f"{sex} {basis} {x}/{n}: p must start at 1, length n+1"
                    assert (np.diff(p) < 0).all(), f"{sex} {basis} {x}/{n}: survival must strictly decrease"
                    assert ((p > 0) & (p <= 1)).all(), f"{sex} {basis} {x}/{n}: survival outside (0, 1]"
                    assert np.allclose(p[1:] / p[:-1], 1 - q, rtol=1e-13), f"{sex} {basis} {x}/{n}: ratio != 1 - q"
                    n_checked += 1
    print(f"  structure: {n_checked} survival vectors -- p[0] = 1, strictly decreasing, p[k+1]/p[k] = 1 - q[k]")

    worst = 0.0
    for sex in A.SEXES:
        path = REPO_ROOT / "results" / "tables" / f"qx_cohort_examples_{sex.lower()}.csv"
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3, f"{path.name}: expected 3 example policies"
        with np.load(basis_path(sex), allow_pickle=False) as z:
            Q, years = z["Q_adopted"], list(z["q_years"])
        for r in rows:
            x, n = int(r["entry_age"]), int(r["term"])
            p = survival(insured_cohort_q(sex, "adopted", x, n, 1.0))
            d_cohort = abs((1 - p[-1]) - float(r["prob_death_in_term_cohort"]))
            q_col = Q[x:x + n, years.index(A.ISSUE_YEAR)]
            d_period = abs((1 - survival(q_col)[-1]) - float(r["prob_death_in_term_period2019"]))
            assert d_cohort < 1e-12, f"{sex} {x}/{n}: cohort death probability differs from Phase 1 by {d_cohort:.1e}"
            assert d_period < 1e-12, f"{sex} {x}/{n}: period death probability differs from Phase 1 by {d_period:.1e}"
            worst = max(worst, d_cohort, d_period)
            print(f"    {sex:6s} {x}/{n}: P(death in term) cohort {1 - p[-1]:.6f} = Phase 1 "
                  f"{float(r['prob_death_in_term_cohort']):.6f}  (period 2019 column "
                  f"{float(r['prob_death_in_term_period2019']):.6f})")
    print(f"  Phase 1 reproduction (alpha = 1, adopted): 6 policies, max difference {worst:.1e}")

    sex, x, n = A.HEADLINE
    p = survival(insured_cohort_q(sex, A.BASIS_HEADLINE, x, n, A.ALPHA_HEADLINE))
    print(f"  headline {sex} {x}/{n}, {A.BASIS_HEADLINE}, alpha {A.ALPHA_HEADLINE}: "
          f"{n}p{x} = {p[-1]:.6f}, P(death in term) = {1 - p[-1]:.6f}")
    return True


if __name__ == "__main__":
    print("B2 insured cohort mortality:")
    check_b2()
    print("B2 insured cohort mortality: PASS")
    print("B3 survival probabilities:")
    check_b3()
    print("B3 survival probabilities: PASS")
