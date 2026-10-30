"""
B7-B8 -- closed-form, identity and equivalence checks for the Phase 2 life-function engine.
The repo has no test suite (CLAUDE.md), so this script is the engine's test suite:
run it after ANY change to life_functions.py. It prints PASS or stops at the first failure.

    python src/baseline/check_life_functions.py

The checks below do not depend on the Sri Lankan basis being right -- they test the code
against answers known exactly from actuarial mathematics. If one fails, the error is in the
code, not the data. Protocol: docs/static_baseline_protocol.md section 9.
"""

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumptions as A
import life_functions as L

RATES = [A.INTEREST_CENTRAL] + A.INTEREST_SENSITIVITY


def check_hand_example():
    """2-year term, q = (0.1, 0.2), i = 10%, worked by hand in exact fractions:
    A1 = 0.1/1.1 + 0.9*0.2/1.1^2 = 29/121;  a_due = 1 + 0.9/1.1 = 20/11;  P = 29/220."""
    q, i = [0.1, 0.2], 0.10
    A1_exact, ad_exact = Fraction(29, 121), Fraction(20, 11)
    P_exact = A1_exact / ad_exact
    assert P_exact == Fraction(29, 220)
    A1, ad, P = L.term_assurance_apv(q, i), L.annuity_due_apv(q, i), L.net_premium(q, i)
    assert abs(A1 - float(A1_exact)) < 1e-15, f"hand example: A1 {A1} != 29/121"
    assert abs(ad - float(ad_exact)) < 1e-15, f"hand example: a_due {ad} != 20/11"
    assert abs(P - float(P_exact)) < 1e-15, f"hand example: P {P} != 29/220"
    print(f"  hand example (n=2, q=0.1,0.2, i=10%): A1 = 29/121 = {A1:.6f}, "
          f"a_due = 20/11 = {ad:.6f}, P = 29/220 = {P:.6f}")


def check_constant_mortality():
    """If q_k = q for every year: a_due = (1 - (pv)^n) / (1 - pv), A1 = q v a_due, so P = q v
    exactly (each year's premium pays exactly that year's expected discounted claim)."""
    n_checked = 0
    for q in [0.001, 0.01, 0.05, 0.3]:
        for n in [1, 5, 20, 30]:
            for i in [0.0] + RATES:
                v = 1.0 / (1.0 + i)
                pv = (1 - q) * v
                ad_exact = (1 - pv ** n) / (1 - pv)
                qq = np.full(n, q)
                ad, A1, P = L.annuity_due_apv(qq, i), L.term_assurance_apv(qq, i), L.net_premium(qq, i)
                tag = f"constant q={q}, n={n}, i={i:.0%}"
                assert abs(ad - ad_exact) < 1e-12 * ad_exact, f"{tag}: a_due != closed form"
                assert abs(A1 - q * v * ad_exact) < 1e-12 * max(A1, 1e-12), f"{tag}: A1 != q v a_due"
                assert abs(P - q * v) < 1e-14, f"{tag}: P != q v"
                n_checked += 1
    print(f"  constant mortality: P = q v and a_due = (1-(pv)^n)/(1-pv) exactly, {n_checked} cases")


def check_endowment_identity():
    """For the endowment assurance A = A1 + v^n npx, the identity A = 1 - d a_due holds
    exactly (d = i/(1+i)). It fails if any discount power is off by one. Checked on the
    real Sri Lankan basis: 2 sexes x 2 bases x 4 alphas x 5 policies x 3 rates."""
    worst, n_checked = 0.0, 0
    for sex in A.SEXES:
        for basis in A.BASES:
            for x, n in A.POLICY_GRID:
                for a in A.ALPHAS + [A.ALPHA_REFERENCE]:
                    q = L.insured_cohort_q(sex, basis, x, n, a)
                    p_n = L.survival(q)[-1]
                    for i in RATES:
                        v, d = A.discount(i)
                        endow = L.term_assurance_apv(q, i) + v ** n * p_n
                        gap = abs(endow - (1 - d * L.annuity_due_apv(q, i)))
                        assert gap < 1e-13, f"{sex} {basis} {x}/{n} a={a} i={i:.0%}: A != 1 - d a_due ({gap:.1e})"
                        worst, n_checked = max(worst, gap), n_checked + 1
    print(f"  endowment identity A1 + v^n npx = 1 - d a_due: {n_checked} real-basis cases, "
          f"max gap {worst:.1e}")


def check_zero_interest():
    """With i = 0 there is no discounting, so A1 = 1 - npx (probability of death within the
    term) and a_due = sum of kpx (expected number of premiums paid)."""
    n_checked = 0
    for sex in A.SEXES:
        for basis in A.BASES:
            for x, n in A.POLICY_GRID:
                for a in A.ALPHAS + [A.ALPHA_REFERENCE]:
                    q = L.insured_cohort_q(sex, basis, x, n, a)
                    p = L.survival(q)
                    assert abs(L.term_assurance_apv(q, 0.0) - (1 - p[-1])) < 1e-14, \
                        f"{sex} {basis} {x}/{n} a={a}: A1 at i=0 != 1 - npx"
                    assert abs(L.annuity_due_apv(q, 0.0) - p[:-1].sum()) < 1e-12, \
                        f"{sex} {basis} {x}/{n} a={a}: a_due at i=0 != sum of kpx"
                    n_checked += 1
    print(f"  zero interest: A1 = 1 - npx and a_due = sum kpx, {n_checked} real-basis cases")


def check_equivalence():
    """B8: the equivalence principle on the real basis, checked two independent ways for
    every sex, basis, alpha, policy and rate: (1) S*A1 - P*a_due = 0; (2) the mean of the full
    loss distribution (every death year plus survival, probabilities summing to 1) = 0.
    Also: charging m*P gives E[L0] = (1 - m) * P * a_due exactly -- so a premium multiplier
    above 1 is an expected gain and below 1 an expected loss (the meaning of the RL action)."""
    tol = A.EQUIVALENCE_TOL
    worst, n_checked = 0.0, 0
    for sex in A.SEXES:
        for basis in A.BASES:
            for x, n in A.POLICY_GRID:
                for a in A.ALPHAS + [A.ALPHA_REFERENCE]:
                    q = L.insured_cohort_q(sex, basis, x, n, a)
                    for i in RATES:
                        tag = f"{sex} {basis} {x}/{n} a={a} i={i:.0%}"
                        P, ad = L.net_premium(q, i), L.annuity_due_apv(q, i)
                        e1 = L.expected_loss(q, i, P)
                        vals, probs = L.loss_distribution(q, i, P)
                        assert len(vals) == n + 1 and abs(probs.sum() - 1) < 1e-14, f"{tag}: probabilities must sum to 1"
                        e2 = float(np.sum(vals * probs))
                        assert abs(e1) < tol, f"{tag}: S*A1 - P*a_due = {e1:.1e} (not 0)"
                        assert abs(e2) < tol, f"{tag}: mean of loss distribution = {e2:.1e} (not 0)"
                        for m in (0.8, 1.2):
                            em = L.expected_loss(q, i, m * P)
                            assert abs(em - (1 - m) * P * ad) < 1e-14, f"{tag}: E[L0] at {m}P != (1-m) P a_due"
                        worst, n_checked = max(worst, abs(e1), abs(e2)), n_checked + 1
    print(f"  equivalence principle: {n_checked} real-basis cases, E[L0] = 0 by formula and by the full "
          f"loss distribution (max |E[L0]| {worst:.1e} < {tol:g})")
    print("  premium multiplier m: E[L0] = (1 - m) P a_due -- m = 1.2 is an expected gain, m = 0.8 a loss")

    sex, x, n = A.HEADLINE
    q = L.insured_cohort_q(sex, A.BASIS_HEADLINE, x, n, A.ALPHA_HEADLINE)
    P = L.net_premium(q, A.INTEREST_CENTRAL)
    vals, probs = L.loss_distribution(q, A.INTEREST_CENTRAL, P)
    print(f"  headline {sex} {x}/{n}: loss if death in year 0 = {vals[0]:+.4f}, in year {n - 1} = "
          f"{vals[n - 1]:+.4f}, if survives = {vals[-1]:+.4f}; P(loss > 0) = {probs[vals > 0].sum():.4f}")


if __name__ == "__main__":
    print("B7 closed-form and identity checks:")
    check_hand_example()
    check_constant_mortality()
    check_endowment_identity()
    check_zero_interest()
    print("B7 closed-form and identity checks: PASS")
    print("B8 equivalence principle:")
    check_equivalence()
    print("B8 equivalence principle: PASS")
    print("Earlier engine checks (B2-B6), rerun so this script covers the whole engine:")
    L.check_b2()
    L.check_b3()
    L.check_b4_b6()
    print("ALL ENGINE CHECKS (B2-B8): PASS")
