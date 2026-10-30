"""
Phase 2 life-function engine: insured mortality, survival, APVs, premiums, reserves.
Built step by step (B2 onwards). Mortality comes only from mortality_input; alpha is
applied only through assumptions.insured_q. Protocol: docs/static_baseline_protocol.md

    from life_functions import insured_cohort_q
    q = insured_cohort_q("Male", "adopted", x=40, n=20, alpha=0.6)
"""

import sys
from pathlib import Path

import numpy as np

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


if __name__ == "__main__":
    print("B2 insured cohort mortality:")
    check_b2()
    print("B2 insured cohort mortality: PASS")
