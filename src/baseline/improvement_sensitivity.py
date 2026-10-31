"""
C4 -- mortality-improvement sensitivity (protocol open issue #6).

    python src/baseline/improvement_sensitivity.py

The basis projects mortality improvement at each age at a constant yearly rate,
r(x) = 1 - exp(b(x) * drift), for as long as the policy runs. Phase 1 flagged that at ages
15-29 this rate is faster than observed. Decision (31 Oct 2026): two methods.

  A  Young-age cap: at ages 15-29 the yearly improvement is capped at the rate observed in
     2010-2018 (log-linear fit of WPP deaths / population by single age -- the same peacetime
     window as the adopted drift). Other ages unchanged.
  D  Fading improvement: at every age the yearly improvement moves linearly from r(x) to a
     long-term rate of 1.5% a year over 20 years, then stays there (an assumed rate).

Each method rebuilds the surface as m(x, 2018 + h) = m_2018(x) * prod_{s=1..h} (1 - r(x, s))
and reprices the grid. The adopted basis is NOT changed. Alpha 0.6, adopted basis, i = 9%.
Writes results/tables/improvement_sensitivity.csv.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumptions as A
import life_functions as L
from mortality_input import REPO_ROOT, load_k_model

YOUNG_AGES = range(15, 30)                    # method A: ages 15-29 (Phase 1, provenance 12.9)
OBSERVED_YEARS = np.arange(2010, 2019)        # same peacetime window as the adopted drift
LONG_TERM_RATE = 0.015                        # method D: assumed long-term improvement, 1.5% a year
CONVERGENCE_YEARS = 20                        # method D: reached linearly over 20 years
WPP_DIR = REPO_ROOT / "data" / "raw" / "un_wpp"
OUT_PATH = REPO_ROOT / "results" / "tables" / "improvement_sensitivity.csv"
COLUMNS = ["sex", "x", "n", "P_base_per_1000", "P_A_per_1000", "P_D_per_1000", "change_A", "change_D"]


def read_wpp(name):
    """WPP single-age file -> {(sex, year, age): value}. One row per key is required."""
    out = {}
    with open(WPP_DIR / name, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            key = (r["Sex"], int(r["Time"]), int(r["AgeStart"]))
            assert key not in out, f"{name}: duplicate row {key}"
            out[key] = float(r["Value"])
    return out


def observed_improvement(sex):
    """Yearly improvement observed in 2010-2018 at ages 15-29: 1 - exp(slope of ln m on year),
    with m = WPP deaths / WPP mid-year population."""
    D = read_wpp("deaths_single_age_sri_lanka_2000_2023.csv")
    P = read_wpp("population_single_age_sri_lanka_2000_2023.csv")
    out = {}
    for x in YOUNG_AGES:
        m = np.array([D[(sex, y, x)] / P[(sex, y, x)] for y in OBSERVED_YEARS])
        out[x] = 1 - np.exp(np.polyfit(OBSERVED_YEARS, np.log(m), 1)[0])
    return out


def implied_improvement(K):
    """Yearly improvement the basis assumes at each age 0-99: r(x) = 1 - exp(b(x) * drift)."""
    return 1 - np.exp(K["b"] * K["drift"])


def rates_base(K, obs):
    r = implied_improvement(K)
    return lambda age, s: r[age]


def rates_A(K, obs):
    r = implied_improvement(K)
    return lambda age, s: min(r[age], obs[age]) if age in obs else r[age]


def rates_D(K, obs):
    r = implied_improvement(K)
    return lambda age, s: r[age] + (LONG_TERM_RATE - r[age]) * min(s / CONVERGENCE_YEARS, 1.0)


def policy_q(K, x, n, rate, alpha):
    """Insured q along the policy diagonal when yearly improvement is rate(age, s):
    q_k = alpha * (1 - exp(-m)),  m = m_2018(x+k) * prod_{s=1..k+1} (1 - rate(x+k, s))."""
    q = []
    for k in range(n):
        age = x + k
        m = K["m_jump"][age] * np.prod([1 - rate(age, s) for s in range(1, k + 2)])
        q.append(1 - np.exp(-m))
    return A.insured_q(np.array(q), alpha)


def build_table(alpha=A.ALPHA_HEADLINE, basis=A.BASIS_HEADLINE, i=A.INTEREST_CENTRAL):
    rows, observed = [], {}
    for sex in A.SEXES:
        K, obs = load_k_model(sex, basis), observed_improvement(sex)
        observed[sex] = (implied_improvement(K), obs)
        for x, n in A.POLICY_GRID:
            P = {name: L.net_premium(policy_q(K, x, n, f(K, obs), alpha), i)
                 for name, f in [("base", rates_base), ("A", rates_A), ("D", rates_D)]}
            rows.append({"sex": sex, "x": x, "n": n,
                         "P_base_per_1000": P["base"] * A.REPORT_PER / A.SUM_ASSURED,
                         "P_A_per_1000": P["A"] * A.REPORT_PER / A.SUM_ASSURED,
                         "P_D_per_1000": P["D"] * A.REPORT_PER / A.SUM_ASSURED,
                         "change_A": P["A"] / P["base"] - 1, "change_D": P["D"] / P["base"] - 1})
    return rows, observed


def check_table(rows, observed):
    """C4 checks: (1) the base rates rebuild the adopted basis exactly, so P_base equals the
    C1 premium; (2) observed 2010-18 young-age improvement is positive and plausible (0-15%);
    (3) method A never raises improvement, changes only ages 15-29, so P_A >= P_base and
    P_A = P_base exactly for entry ages 30 and over; (4) method D reaches exactly 1.5% after
    20 years at every age."""
    for r in rows:
        c1 = L.price_policy(r["sex"], A.BASIS_HEADLINE, r["x"], r["n"], A.ALPHA_HEADLINE)["P_per_1000"]
        assert abs(r["P_base_per_1000"] / c1 - 1) < 1e-12, f"{r['sex']} {r['x']}/{r['n']}: base != C1 premium"
    print("  base method rebuilds the adopted basis: P_base = C1 premium for all 10 policies (< 1e-12)")

    for sex, (imp, obs) in observed.items():
        vals = np.array(list(obs.values()))
        assert ((vals > 0) & (vals < 0.15)).all(), f"{sex}: observed improvement outside 0-15%"
        print(f"  {sex}: ages 15-29 yearly improvement -- basis {100 * imp[15:30].min():.1f}-"
              f"{100 * imp[15:30].max():.1f}%, observed 2010-18 {100 * vals.min():.1f}-{100 * vals.max():.1f}%")

    for sex in A.SEXES:
        K, obs = load_k_model(sex, A.BASIS_HEADLINE), observed[sex][1]
        base, capA, fadeD = rates_base(K, obs), rates_A(K, obs), rates_D(K, obs)
        for age in range(100):
            for s in (1, 10, 25):
                assert capA(age, s) <= base(age, s), f"{sex} age {age}: method A raised improvement"
                if age not in obs:
                    assert capA(age, s) == base(age, s), f"{sex} age {age}: method A changed an age outside 15-29"
            assert abs(fadeD(age, CONVERGENCE_YEARS) - LONG_TERM_RATE) < 1e-15, f"{sex} age {age}: D not at 1.5%"
    for r in rows:
        assert r["P_A_per_1000"] >= r["P_base_per_1000"] * (1 - 1e-12), f"{r['sex']} {r['x']}/{r['n']}: P_A < P_base"
        if r["x"] >= 30:
            assert abs(r["change_A"]) < 1e-12, f"{r['sex']} {r['x']}/{r['n']}: method A changed a policy entering at 30+"
    print("  method A: never raises improvement, changes only ages 15-29; P_A = P_base exactly for entry 30+")
    print(f"  method D: every age reaches {LONG_TERM_RATE:.1%} a year after {CONVERGENCE_YEARS} years")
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
    print("C4 improvement sensitivity:")
    rows, observed = build_table()
    check_table(rows, observed)
    path = write_table(rows)
    print(f"  per {A.REPORT_PER} sum assured -- alpha {A.ALPHA_HEADLINE}, {A.BASIS_HEADLINE} basis, "
          f"i = {A.INTEREST_CENTRAL:.0%}:")
    print(f"    {'sex':6s} policy   base   A (cap 15-29)       D (fade to {LONG_TERM_RATE:.1%})")
    for r in rows:
        print(f"    {r['sex']:6s} {r['x']}/{r['n']:<4} {r['P_base_per_1000']:7.3f} "
              f"{r['P_A_per_1000']:7.3f} ({r['change_A']:+6.1%})  {r['P_D_per_1000']:7.3f} ({r['change_D']:+6.1%})")
    print(f"  written: {path.relative_to(REPO_ROOT).as_posix()}")
    print("C4 improvement sensitivity: PASS")
