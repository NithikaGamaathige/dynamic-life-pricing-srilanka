"""
C1 -- the static premium grid.

    python src/baseline/static_premium.py

Writes results/tables/static_premium_grid.csv: one row per (sex, basis, alpha, interest, policy).
  Central-rate grid : 2 sexes x 2 bases x 4 alphas (0.5, 0.6, 0.7, 1.0 reference) x 5 policies = 80
  Interest grid     : alpha 0.6, adopted basis, i = 6% and 12%, 2 sexes x 5 policies          = 20
Each row has the net premium on the CENTRAL k path (P, the static baseline) and, as a
diagnostic for protocol open issue #3, the premium when k(t) is random (P_mc): the
equivalence-principle premium averaged over simulated k paths, E[S*A1] / E[a_due].
P_mc is NOT the baseline. Protocol: docs/static_baseline_protocol.md sections 6, 9.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumptions as A
import life_functions as L
from mortality_input import REPO_ROOT, load_k_model

OUT_PATH = REPO_ROOT / "results" / "tables" / "static_premium_grid.csv"
MC_PATHS = 20_000            # simulated k paths per sex and basis (diagnostic only)
MC_SEED = 20261030           # fixed and logged: rerunning gives identical numbers
MC_BATCHES = 20              # batch means for the Monte Carlo standard error
COLUMNS = ["grid", "sex", "basis", "alpha", "i", "x", "n", "A1", "a_due", "P", "P_per_1000",
           "prob_death_in_term", "P_mc_per_1000", "mc_ratio", "mc_ratio_se"]


def simulate_k_paths(K, horizon, n_paths, rng):
    """Random-walk-with-drift paths k(2018 + h), h = 1..horizon, including drift uncertainty:
    k(2018 + h) = k_2018 + h * d + e_1 + ... + e_h,  d ~ N(drift, se^2),  e ~ N(0, sigma^2)."""
    d = rng.normal(K["drift"], K["se_drift"], size=(n_paths, 1))
    e = rng.normal(0.0, K["sigma"], size=(n_paths, horizon))
    h = np.arange(1, horizon + 1)
    return K["k_2018"] + d * h + np.cumsum(e, axis=1)


def mc_premium(K, k_paths, x, n, alpha, i):
    """Premium averaged over random k paths: P_mc = E[S*A1] / E[a_due], where each path's
    q along the policy diagonal is q_k = alpha * (1 - exp(-m_jump(x+k) exp(b(x+k)(k_path - k_2018)))).
    Returns (P_mc, ratio P_mc / P_central, batch-means standard error of the ratio)."""
    ages = x + np.arange(n)
    dk = k_paths[:, :n] - K["k_2018"]                            # policy year k <-> h = k + 1
    q = A.insured_q(1 - np.exp(-K["m_jump"][ages] * np.exp(K["b"][ages] * dk)), alpha)
    v = A.discount(i)[0]
    p = np.concatenate([np.ones((len(q), 1)), np.cumprod(1 - q, axis=1)], axis=1)
    k = np.arange(n)
    A1 = (v ** (k + 1) * p[:, :-1] * q).sum(axis=1)
    ad = (v ** k * p[:, :-1]).sum(axis=1)
    P_mc = A.SUM_ASSURED * A1.mean() / ad.mean()
    q_c = A.insured_q(1 - np.exp(-K["m_jump"][ages] * np.exp(K["b"][ages] * (K["k_central"][:n] - K["k_2018"]))), alpha)
    P_c = L.net_premium(q_c, i)
    batches = [A.SUM_ASSURED * a.mean() / b.mean() / P_c
               for a, b in zip(np.array_split(A1, MC_BATCHES), np.array_split(ad, MC_BATCHES))]
    return P_mc, P_mc / P_c, float(np.std(batches, ddof=1) / np.sqrt(MC_BATCHES))


def build_grid():
    """All 100 rows. The k paths are simulated once per sex and basis (same paths for every
    policy, alpha and rate), from one seeded generator, in a fixed order."""
    rng = np.random.default_rng(MC_SEED)
    horizon = max(n for _, n in A.POLICY_GRID)
    paths = {(s, b): simulate_k_paths(load_k_model(s, b), horizon, MC_PATHS, rng)
             for s in A.SEXES for b in A.BASES}
    specs = [("central", s, b, a, A.INTEREST_CENTRAL)
             for s in A.SEXES for b in A.BASES for a in A.ALPHAS + [A.ALPHA_REFERENCE]]
    specs += [("interest", s, A.BASIS_HEADLINE, A.ALPHA_HEADLINE, i)
              for s in A.SEXES for i in A.INTEREST_SENSITIVITY]
    rows = []
    for grid, sex, basis, alpha, i in specs:
        K = load_k_model(sex, basis)
        for x, n in A.POLICY_GRID:
            r = L.price_policy(sex, basis, x, n, alpha, i)
            P_mc, ratio, se = mc_premium(K, paths[(sex, basis)], x, n, alpha, i)
            p_n = L.survival(L.insured_cohort_q(sex, basis, x, n, alpha))[-1]
            rows.append({"grid": grid, "sex": sex, "basis": basis, "alpha": alpha, "i": i,
                         "x": x, "n": n, "A1": r["A1"], "a_due": r["a_due"], "P": r["P"],
                         "P_per_1000": r["P_per_1000"], "prob_death_in_term": 1 - p_n,
                         "P_mc_per_1000": P_mc * A.REPORT_PER / A.SUM_ASSURED,
                         "mc_ratio": ratio, "mc_ratio_se": se})
    return rows


def check_grid(rows):
    """C1 checks: 100 rows, no duplicates or missing values; every row satisfies the
    equivalence principle; P_mc is computed on the same surface (its 'no randomness' version
    equals P exactly); the Monte Carlo reproduces the analytic mean of m, E[exp(b dk)] =
    exp(b E[dk] + b^2 SD^2 / 2), within 4 standard errors."""
    assert len(rows) == 100, f"expected 100 rows, got {len(rows)}"
    keys = {(r["grid"], r["sex"], r["basis"], r["alpha"], r["i"], r["x"], r["n"]) for r in rows}
    assert len(keys) == 100, "duplicate rows in the grid"
    for r in rows:
        tag = f"{r['sex']} {r['basis']} a={r['alpha']} i={r['i']:.0%} {r['x']}/{r['n']}"
        assert all(np.isfinite(float(r[c])) for c in COLUMNS[3:]), f"{tag}: missing or infinite value"
        q = L.insured_cohort_q(r["sex"], r["basis"], r["x"], r["n"], r["alpha"])
        assert abs(L.expected_loss(q, r["i"], r["P"])) < A.EQUIVALENCE_TOL, f"{tag}: E[L0] != 0"
        assert r["P"] > 0 and r["P_mc_per_1000"] > 0, f"{tag}: premiums must be positive"
    print(f"  {len(rows)} rows (80 central-rate + 20 interest-sensitivity), unique, complete; "
          f"E[L0] = 0 on every row")

    rng = np.random.default_rng(1)
    for sex in A.SEXES:
        for basis in A.BASES:
            K = load_k_model(sex, basis)
            zero = dict(K, sigma=0.0, se_drift=0.0)
            k0 = simulate_k_paths(zero, 30, 2 * MC_BATCHES, rng)
            for x, n in A.POLICY_GRID:
                P0, ratio0, _ = mc_premium(zero, k0, x, n, A.ALPHA_HEADLINE, A.INTEREST_CENTRAL)
                P_grid = L.price_policy(sex, basis, x, n, A.ALPHA_HEADLINE, A.INTEREST_CENTRAL)["P"]
                assert abs(ratio0 - 1) < 1e-12 and abs(P0 / P_grid - 1) < 1e-12, \
                    f"{sex} {basis} {x}/{n}: zero-noise P_mc != grid P ({P0 / P_grid})"
            kp = simulate_k_paths(K, 30, 200_000, rng)
            for age, h in [(20, 30), (40, 20), (60, 10)]:
                g = np.exp(K["b"][age] * (kp[:, h - 1] - K["k_2018"]))
                exact = np.exp(K["b"][age] * (K["k_central"][h - 1] - K["k_2018"])
                               + 0.5 * K["b"][age] ** 2 * K["sd"][h - 1] ** 2)
                z = (g.mean() - exact) / (g.std(ddof=1) / np.sqrt(len(g)))
                assert abs(z) < 4, f"{sex} {basis} age {age} h {h}: MC mean of m off by {z:.1f} SE"
    print("  Monte Carlo: zero-noise version reproduces P exactly; simulated E[m] matches the "
          "analytic lognormal mean (|z| < 4), both sexes and bases")
    return True


def write_grid(rows):
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(float(r[c])) if isinstance(r[c], float) else r[c]) for c in COLUMNS})
    return OUT_PATH


def summarise(rows):
    """Print the headline tables."""
    pick = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]
    pol = "   ".join(f"{x}/{n:<2}" for x, n in A.POLICY_GRID)
    print(f"  net premium per {A.REPORT_PER} sum assured, i = {A.INTEREST_CENTRAL:.0%}, "
          f"central path (the static baseline):")
    print(f"    {'sex':6s} {'basis':11s} alpha   {pol}")
    for sex in A.SEXES:
        for basis in A.BASES:
            for a in A.ALPHAS + [A.ALPHA_REFERENCE]:
                cells = "  ".join(f"{r['P_per_1000']:6.3f}"
                                  for r in pick(grid="central", sex=sex, basis=basis, alpha=a))
                print(f"    {sex:6s} {basis:11s} {a:4.1f}   {cells}")
    print(f"  interest sensitivity (alpha {A.ALPHA_HEADLINE}, {A.BASIS_HEADLINE}), per {A.REPORT_PER}:")
    for sex in A.SEXES:
        for i in sorted(A.INTEREST_SENSITIVITY + [A.INTEREST_CENTRAL]):
            g = "interest" if i != A.INTEREST_CENTRAL else "central"
            cells = "  ".join(f"{r['P_per_1000']:6.3f}" for r in
                              pick(grid=g, sex=sex, basis=A.BASIS_HEADLINE, alpha=A.ALPHA_HEADLINE, i=i))
            print(f"    {sex:6s} i = {i:4.0%}         {cells}")
    print(f"  open issue #3 -- premium with random k(t) / central-path premium "
          f"(alpha {A.ALPHA_HEADLINE}, i = {A.INTEREST_CENTRAL:.0%}; MC s.e. in brackets):")
    for sex in A.SEXES:
        for basis in A.BASES:
            cells = "  ".join(f"{r['mc_ratio']:.4f}({r['mc_ratio_se']:.4f})" for r in
                              pick(grid="central", sex=sex, basis=basis, alpha=A.ALPHA_HEADLINE))
            print(f"    {sex:6s} {basis:11s} {cells}")


if __name__ == "__main__":
    print("C1 static premium grid:")
    rows = build_grid()
    check_grid(rows)
    path = write_grid(rows)
    summarise(rows)
    print(f"  written: {path.relative_to(REPO_ROOT).as_posix()} "
          f"(Monte Carlo: {MC_PATHS} paths per sex and basis, seed {MC_SEED})")
    print("C1 static premium grid: PASS")
