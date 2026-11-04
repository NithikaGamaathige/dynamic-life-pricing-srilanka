"""
B2 -- mortality module: trend paths, the book's mortality, and national deaths for the population signal.

    python src/environment/mortality.py        (runs the B2 checks)

Trend (protocol A4-a). The Lee-Carter k model from load_k_model (via B1 inputs):
    m(x, 2018 + h) = m_jump(x) * exp(b(x) * (k(2018 + h) - k_2018)),   q_pop = 1 - exp(-m)
Three modes for dk_t = k(2019 + t) - k_2018, t = 0..n-1:
    "central" -- the Phase 1 central forecast (main runs);
    "random"  -- random walk with drift: drift d ~ N(drift, se_drift^2) drawn once per path, then
                 dk_t = (t + 1) d + e_1 + ... + e_{t+1}, e ~ N(0, sigma^2)   (sensitivity run);
    "replay"  -- a given dk path (scenarios).

The book (A4, A7-a). Policy year t, age x + t, calendar year 2019 + t:
    q_book_t = min(theta_ins_t * alpha * q_pop(x + t, t), 1)
alpha is applied ONLY through assumptions.insured_q (static protocol failure mode 3).
The expected deaths the insurer uses for A/E are on the basis: alpha * q_pop on the CENTRAL path.

National signal (B2 decision, 4 Nov 2026). National deaths at the book's current age +/- 5
(11 single ages), male, exposures = WPP 2018 population at those ages, held fixed:
    D_nat_t = sum over ages a of Binomial(Pop_a, min(theta_pop_t * q_pop(a, t), 1))
    E_nat_t = sum over ages a of Pop_a * q_pop_central(a, t)
    national A/E_t = D_nat_t / E_nat_t
The national signal uses theta_pop; the book uses theta_ins (failure mode 4).

Protocol: docs/environment_protocol.md sections 4 and 7.
"""

import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "baseline"))
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
import assumptions as A
import life_functions as L

POP_PATH = REPO_ROOT / "data" / "raw" / "un_wpp" / "population_single_age_sri_lanka_2000_2023.csv"
POP_YEAR = 2018
NATIONAL_HALF_WIDTH = 5            # current age +/- 5
TREND_MODES = ("central", "random", "replay")
_POP_CACHE = {}


def trend_dk(k_model, n, mode="central", rng=None, dk=None):
    """dk_t = k(2019 + t) - k_2018 for t = 0..n-1."""
    if mode not in TREND_MODES:
        raise ValueError(f"trend mode must be one of {TREND_MODES}")
    if mode == "central":
        if k_model["years"][0] != A.ISSUE_YEAR:
            raise ValueError("k forecast must start in the issue year")
        return k_model["k_central"][:n] - k_model["k_2018"]
    if mode == "random":
        d = rng.normal(k_model["drift"], k_model["se_drift"])
        e = rng.normal(0.0, k_model["sigma"], size=n)
        return np.arange(1, n + 1) * d + np.cumsum(e)
    dk = np.asarray(dk, dtype=float)
    if dk.shape != (n,):
        raise ValueError(f"replayed dk must have length {n}")
    return dk.copy()


def q_pop_at(k_model, ages, dk):
    """Population q at the given single ages (array) for one dk value or matching array."""
    ages = np.asarray(ages)
    return 1.0 - np.exp(-k_model["m_jump"][ages] * np.exp(k_model["b"][ages] * dk))


def q_pop_diagonal(k_model, x, dk):
    """Population q along the policy diagonal: q_pop(x + t, 2019 + t), t = 0..n-1."""
    n = len(dk)
    return q_pop_at(k_model, x + np.arange(n), dk)


def book_q(q_pop, alpha, theta_ins):
    """The book's mortality: min(theta_ins * alpha * q_pop, 1); alpha only through insured_q."""
    return np.minimum(np.asarray(theta_ins) * A.insured_q(q_pop, alpha), 1.0)


def national_population(sex="Male", year=POP_YEAR):
    """WPP single-age population (ages 0-100) for one sex and year, as an array indexed by age."""
    key = (sex, year)
    if key not in _POP_CACHE:
        pop = np.zeros(101)
        with open(POP_PATH, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["Sex"] == sex and int(r["Time"]) == year:
                    pop[int(r["AgeStart"])] = float(r["Value"])
        if not np.all(pop[:100] > 0):
            raise ValueError(f"missing WPP population for {sex} {year}")
        _POP_CACHE[key] = pop
    return _POP_CACHE[key]


def national_band(age):
    """Single ages in the national signal band: current age +/- 5."""
    return np.arange(age - NATIONAL_HALF_WIDTH, age + NATIONAL_HALF_WIDTH + 1)


def national_expected(k_model, pop, age, dk_central_t):
    """Expected national deaths in the band on the basis (central path) for one year."""
    band = national_band(age)
    return float(np.sum(pop[band] * q_pop_at(k_model, band, dk_central_t)))


def national_deaths(rng, k_model, pop, age, dk_t, theta_pop_t):
    """Simulated national deaths in the band for one year (actual trend dk_t, population shock)."""
    band = national_band(age)
    q = np.minimum(theta_pop_t * q_pop_at(k_model, band, dk_t), 1.0)
    return int(rng.binomial(pop[band].astype(np.int64), q).sum())


# ---------------------------------------------------------------------------------------------
# B2 checks
# ---------------------------------------------------------------------------------------------

def check_b2():
    from inputs import EnvConfig, load_env_inputs, supported_configs
    results = {}

    # (1) central path reproduces the frozen insured cohort diagonal for every supported config
    worst = 0.0
    for c in supported_configs():
        d = load_env_inputs(c)
        dk = trend_dk(d["k_model"], c.n, "central")
        q = book_q(q_pop_diagonal(d["k_model"], c.x, dk), c.alpha, np.ones(c.n))
        worst = max(worst, float(np.max(np.abs(q - d["q_basis"]))))
    assert worst < 1e-14, f"central path differs from insured_cohort_q by {worst:.2e}"
    results["central_gap"] = worst

    # (2) random mode: mean and variance of dk_h match the random walk with drift
    d = load_env_inputs(EnvConfig())
    K = d["k_model"]
    rng = np.random.default_rng(np.random.SeedSequence((20261104, 2)))
    R, n = 40_000, 20
    sims = np.array([trend_dk(K, n, "random", rng) for _ in range(R)])
    h = np.arange(1, n + 1)
    mean_th = h * K["drift"]
    var_th = h * K["sigma"] ** 2 + h ** 2 * K["se_drift"] ** 2
    z_mean = (sims.mean(0) - mean_th) / np.sqrt(var_th / R)
    z_var = (sims.var(0, ddof=1) - var_th) / (var_th * np.sqrt(2 / (R - 1)))
    assert np.max(np.abs(z_mean)) < 4, f"random dk mean off: max |z| = {np.max(np.abs(z_mean)):.2f}"
    assert np.max(np.abs(z_var)) < 4, f"random dk variance off: max |z| = {np.max(np.abs(z_var)):.2f}"
    # (3) E[exp(b dk)] matches the lognormal mean (the C1 test) at the headline ages
    b = K["b"][40 + np.arange(n)]
    vals = np.exp(b * sims)
    lognorm = np.exp(b * mean_th + 0.5 * b ** 2 * var_th)
    z_ln = (vals.mean(0) - lognorm) / (vals.std(0, ddof=1) / np.sqrt(R))
    assert np.max(np.abs(z_ln)) < 4, f"E[exp(b dk)] off: max |z| = {np.max(np.abs(z_ln)):.2f}"
    results["random_z"] = (np.max(np.abs(z_mean)), np.max(np.abs(z_var)), np.max(np.abs(z_ln)))

    # (4) replay returns the given path exactly; wrong length refused
    path = np.linspace(-0.5, -10.0, n)
    assert np.array_equal(trend_dk(K, n, "replay", dk=path), path)
    try:
        trend_dk(K, n, "replay", dk=path[:-1])
        raise AssertionError("wrong-length replay path was NOT refused")
    except ValueError:
        pass

    # (5) theta scales q, alpha only through insured_q, and the cap at 1 is never reached
    #     on the supported policies even at the largest possible insured shock (1.75)
    qmax = 0.0
    for c in supported_configs():
        dd = load_env_inputs(c)
        dk = trend_dk(dd["k_model"], c.n, "central")
        qp = q_pop_diagonal(dd["k_model"], c.x, dk)
        qb = book_q(qp, c.alpha, np.full(c.n, 1.75))
        assert np.allclose(qb, 1.75 * c.alpha * qp, rtol=0, atol=1e-15)
        qmax = max(qmax, float(qb.max()))
    assert qmax < 1, "cap reached"
    results["qmax"] = qmax

    # (6) national population band and expected deaths
    pop = national_population()
    assert abs(pop[national_band(40)].sum() - 1_663_798) < 1, "WPP male 2018 population, ages 35-45"
    dk_c = trend_dk(K, n, "central")
    E19 = national_expected(K, pop, 40, dk_c[0])
    # (7) national deaths: unbiased for theta = 1 and theta = 1.08, noise about 1/sqrt(E)
    out = {}
    for theta in (1.0, 1.08):
        Dn = np.array([national_deaths(rng, K, pop, 40, dk_c[0], theta) for _ in range(20_000)])
        ae = Dn / E19
        z = (ae.mean() - theta) / (ae.std(ddof=1) / np.sqrt(len(ae)))
        assert abs(z) < 4, f"national A/E biased at theta {theta}: z = {z:.2f}"
        out[theta] = (ae.mean(), ae.std(ddof=1))
    assert abs(out[1.0][1] - 1 / np.sqrt(E19)) / (1 / np.sqrt(E19)) < 0.05, "national noise not ~1/sqrt(E)"
    results["national"] = (E19, out)
    return results


def main():
    r = check_b2()
    print("B2 mortality module:")
    print(f"  central path reproduces the frozen insured cohort q for all 8 configurations "
          f"(max gap {r['central_gap']:.1e})")
    zm, zv, zl = r["random_z"]
    print(f"  random trend (40,000 paths): mean, variance and E[exp(b dk)] match the random walk "
          f"(max |z| {zm:.2f}, {zv:.2f}, {zl:.2f})")
    print("  replay returns the given path; a wrong-length path is refused")
    print(f"  book q = theta_ins * alpha * q_pop; largest q at theta_ins = 1.75: {r['qmax']:.4f} (cap 1 never reached)")
    E19, out = r["national"]
    print(f"  national band ages 35-45 (Male 2019): expected deaths {E19:,.0f}; simulated A/E "
          f"theta 1.00: {out[1.0][0]:.4f} (SD {100 * out[1.0][1]:.2f}%), "
          f"theta 1.08: {out[1.08][0]:.4f} (SD {100 * out[1.08][1]:.2f}%)")
    print("B2 mortality module: PASS")


if __name__ == "__main__":
    main()