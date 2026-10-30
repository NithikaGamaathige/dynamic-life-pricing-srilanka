"""
Phase 2 life-function engine: insured mortality, survival, APVs, premiums, reserves.
Built step by step (B2 onwards). Mortality comes only from mortality_input; alpha is
applied only through assumptions.insured_q. Protocol: docs/static_baseline_protocol.md

    from life_functions import insured_cohort_q, survival
    q = insured_cohort_q("Male", "adopted", x=40, n=20, alpha=0.6)
    p = survival(q)                    # p[k] = kpx, k = 0..n
    A1 = term_assurance_apv(q, 0.09)   # EPV of 1 paid at end of year of death within n years
    ad = annuity_due_apv(q, 0.09)      # EPV of 1 a year in advance while alive, n years
    P = net_premium(q, 0.09)           # S * A1 / ad
    E = expected_loss(q, 0.09, P)      # S * A1 - P * ad  (= 0 at the net premium)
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


# ---------------------------------------------------------------- B4-B6: APVs and net premium
def _v(i):
    if not i > -1:
        raise ValueError(f"interest rate must be above -100%, got {i}")
    return A.discount(i)[0]


def term_assurance_apv(q, i):
    """B4: A1 = sum_{k=0}^{n-1} v^(k+1) * kpx * q_k -- EPV of 1 paid at the END of the
    policy year of death, if death occurs within the n-year term."""
    q = np.asarray(q, dtype=float)
    p = survival(q)
    k = np.arange(len(q))
    return float(np.sum(_v(i) ** (k + 1) * p[:-1] * q))


def annuity_due_apv(q, i):
    """B5: a_due = sum_{k=0}^{n-1} v^k * kpx -- EPV of 1 paid at the START of each policy
    year while alive, for at most n years (the premium annuity)."""
    q = np.asarray(q, dtype=float)
    p = survival(q)
    k = np.arange(len(q))
    return float(np.sum(_v(i) ** k * p[:-1]))


def net_premium(q, i, S=A.SUM_ASSURED):
    """B6: level annual net premium by the equivalence principle, P = S * A1 / a_due."""
    return S * term_assurance_apv(q, i) / annuity_due_apv(q, i)


def price_policy(sex, basis, x, n, alpha, i=A.INTEREST_CENTRAL):
    """Convenience wrapper: insured q -> A1, a_due, P for one policy (S = SUM_ASSURED)."""
    q = insured_cohort_q(sex, basis, x, n, alpha)
    A1, ad = term_assurance_apv(q, i), annuity_due_apv(q, i)
    P = A.SUM_ASSURED * A1 / ad
    return {"sex": sex, "basis": basis, "x": x, "n": n, "alpha": alpha, "i": i,
            "A1": A1, "a_due": ad, "P": P, "P_per_1000": P * A.REPORT_PER / A.SUM_ASSURED}


def _apvs_by_loop(q, i):
    """Independent textbook version: explicit year-by-year loop, no NumPy vector tricks."""
    v = 1.0 / (1.0 + i)
    tp, A1, ad = 1.0, 0.0, 0.0
    for k in range(len(q)):
        ad += v ** k * tp                  # premium paid at start of year k if alive
        A1 += v ** (k + 1) * tp * q[k]     # benefit paid at end of year k if death in year k
        tp *= 1.0 - q[k]                   # survive year k
    return A1, ad


def check_b4_b6():
    """B4-B6 check: (1) the vector formulas equal an independent year-by-year loop to 1e-14,
    for every sex, basis, alpha, policy and interest rate used in Phase 2; (2) bounds --
    0 < A1 < 1 - npx (discounting lowers it), 1 < a_due < n, P > 0; (3) a higher interest
    rate lowers A1 and a_due."""
    rates = [A.INTEREST_CENTRAL] + A.INTEREST_SENSITIVITY
    alphas = A.ALPHAS + [A.ALPHA_REFERENCE]
    n_checked = 0
    for sex in A.SEXES:
        for basis in A.BASES:
            for x, n in A.POLICY_GRID:
                for a in alphas:
                    q = insured_cohort_q(sex, basis, x, n, a)
                    p_n = survival(q)[-1]
                    prev = None
                    for i in sorted(rates):
                        A1, ad = term_assurance_apv(q, i), annuity_due_apv(q, i)
                        A1_loop, ad_loop = _apvs_by_loop(q, i)
                        tag = f"{sex} {basis} {x}/{n} a={a} i={i:.0%}"
                        assert abs(A1 - A1_loop) < 1e-14 and abs(ad - ad_loop) < 1e-13, \
                            f"{tag}: vector and loop APVs differ"
                        assert 0 < A1 < 1 - p_n, f"{tag}: A1 must lie in (0, 1 - npx)"
                        assert 1 < ad < n, f"{tag}: a_due must lie in (1, n)"
                        assert net_premium(q, i) > 0, f"{tag}: premium must be positive"
                        if prev is not None:
                            assert A1 < prev[0] and ad < prev[1], f"{tag}: higher i must lower A1 and a_due"
                        prev = (A1, ad)
                        n_checked += 1
    print(f"  {n_checked} policy/rate combinations: vector = year-by-year loop (< 1e-14); "
          f"0 < A1 < 1 - npx; 1 < a_due < n; P > 0; higher i lowers A1 and a_due")

    print(f"  net premium per {A.REPORT_PER} sum assured -- {A.BASIS_HEADLINE} basis, "
          f"alpha {A.ALPHA_HEADLINE}, i = {A.INTEREST_CENTRAL:.0%}:")
    for sex in A.SEXES:
        cells = []
        for x, n in A.POLICY_GRID:
            r = price_policy(sex, A.BASIS_HEADLINE, x, n, A.ALPHA_HEADLINE)
            cells.append(f"{x}/{n} {r['P_per_1000']:.3f}")
        print(f"    {sex:6s} " + "   ".join(cells))
    sex, x, n = A.HEADLINE
    r = price_policy(sex, A.BASIS_HEADLINE, x, n, A.ALPHA_HEADLINE)
    print(f"  headline {sex} {x}/{n}: A1 = {r['A1']:.6f}, a_due = {r['a_due']:.6f}, "
          f"P = {r['P']:.7f} (= {r['P_per_1000']:.3f} per {A.REPORT_PER})")
    return True


# ---------------------------------------------------------------- B8: loss at issue
def expected_loss(q, i, P, S=A.SUM_ASSURED):
    """Expected present value of the insurer's loss at issue for premium P:
    E[L0] = S * A1 - P * a_due. Zero at the net premium (B8); with a FIXED premium and shocked
    mortality this is L(theta) in the Static-Failure Proposition (Stage E)."""
    return S * term_assurance_apv(q, i) - P * annuity_due_apv(q, i)


def loss_distribution(q, i, P, S=A.SUM_ASSURED):
    """Every possible outcome of the loss at issue L0 and its probability.
    Death in policy year K (K = 0..n-1), probability kpx * q_K:
        L0 = S v^(K+1) - P * (1 + v + ... + v^K)      (K + 1 premiums paid)
    Survival to the end of the term, probability npx:
        L0 = - P * (1 + v + ... + v^(n-1))            (n premiums, no benefit)
    Returns (values, probabilities), each of length n + 1."""
    q = np.asarray(q, dtype=float)
    n, v, p = len(q), _v(i), survival(q)
    annuity_certain = np.cumsum(v ** np.arange(n))           # a_due certain for 1..n payments
    K = np.arange(n)
    values = np.append(S * v ** (K + 1) - P * annuity_certain, -P * annuity_certain[-1])
    probs = np.append(p[:-1] * q, p[-1])
    return values, probs


if __name__ == "__main__":
    print("B2 insured cohort mortality:")
    check_b2()
    print("B2 insured cohort mortality: PASS")
    print("B3 survival probabilities:")
    check_b3()
    print("B3 survival probabilities: PASS")
    print("B4-B6 APVs and net premium:")
    check_b4_b6()
    print("B4-B6 APVs and net premium: PASS")
