"""
Phase 2 mortality input -- the ONLY way Phase 2 reads the Phase 1 basis.

Reads models/lee_carter_basis_<sex>.npz directly with NumPy, so Phase 2 scripts start
quickly (importing src/mortality/basis.py also loads statsmodels via the fitting script).
It never refits anything. The check below proves it returns exactly the same numbers as
Phase 1's load_basis / cohort_q.

    from mortality_input import load_surface, cohort_q
    S = load_surface("Male", "adopted")
    q = cohort_q(S, age=40, year=2019, n=20)      # population q along the cohort diagonal

    K = load_k_model("Male", "adopted")         # what the surface is built from (for C1)

Insured-lives scaling (alpha) is NOT applied here; that happens only in
assumptions.insured_q. Protocol: docs/static_baseline_protocol.md
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "models"
VALID_BASES = ("adopted", "sensitivity")
_CACHE = {}


def basis_path(sex):
    """Path of the saved Phase 1 basis file for one sex."""
    return MODEL_DIR / f"lee_carter_basis_{sex.lower()}.npz"


def basis_sha256(sex):
    """SHA-256 of the basis file: recorded with every Phase 2 output (step C7)."""
    return hashlib.sha256(basis_path(sex).read_bytes()).hexdigest()


def load_surface(sex, basis="adopted"):
    """Return the population q surface for one sex and basis as a dict:
    Q (ages x years array), ages, years, meta. Cached after the first load."""
    if basis not in VALID_BASES:
        raise ValueError(f"basis must be one of {VALID_BASES}, got {basis!r}")
    key = (sex, basis)
    if key not in _CACHE:
        with np.load(basis_path(sex), allow_pickle=False) as z:
            Q = z[f"Q_{basis}"].copy()
            ages = z["q_ages"].astype(int)
            years = z["q_years"].astype(int)
        meta_path = MODEL_DIR / f"lee_carter_basis_{sex.lower()}_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if Q.shape != (len(ages), len(years)):
            raise ValueError(f"{sex} {basis}: surface shape {Q.shape} does not match ages x years")
        if not (np.all(np.diff(ages) == 1) and np.all(np.diff(years) == 1)):
            raise ValueError(f"{sex} {basis}: ages and years must be consecutive")
        _CACHE[key] = {"sex": sex, "basis": basis, "Q": Q, "ages": ages, "years": years, "meta": meta}
    return _CACHE[key]


def cohort_q(S, age, year, n):
    """Population q along the cohort diagonal: q(age, year), q(age+1, year+1), ...,
    exactly n values. Raises an error (never truncates) if the policy runs off the surface."""
    ages, years = S["ages"], S["years"]
    if n < 1:
        raise ValueError("n must be at least 1")
    if not (ages[0] <= age and age + n - 1 <= ages[-1]):
        raise ValueError(f"ages {age}-{age + n - 1} are outside the surface ({ages[0]}-{ages[-1]})")
    if not (years[0] <= year and year + n - 1 <= years[-1]):
        raise ValueError(f"years {year}-{year + n - 1} are outside the surface ({years[0]}-{years[-1]})")
    k = np.arange(n)
    return S["Q"][age - ages[0] + k, year - years[0] + k].copy()


def load_k_model(sex, basis="adopted"):
    """Return the pieces the q surface is built from, for one sex and basis:
    m(x, 2018 + h) = m_jump(x) * exp(b(x) * (k(2018 + h) - k_2018)), q = 1 - exp(-m), ages 0-99,
    and the random walk with drift for k: k(2018 + h) = k_2018 + h * d + e_1 + ... + e_h,
    e ~ N(0, sigma^2), with the drift d itself uncertain, d ~ N(drift, se_drift^2).
    Keys: ages (0-99), m_jump, b, k_2018, years (2019-2120), k_central, sd, drift, sigma, se_drift."""
    if basis not in VALID_BASES:
        raise ValueError(f"basis must be one of {VALID_BASES}, got {basis!r}")
    with np.load(basis_path(sex), allow_pickle=False) as z:
        k_years = list(z["k_years"].astype(int))
        K = {"sex": sex, "basis": basis,
             "ages": z["single_ages"].astype(int), "m_jump": z["m_jump_off"].copy(),
             "b": z["b_single"].copy(), "k_2018": float(z["k_hist"][k_years.index(2018)]),
             "years": z["forecast_years"].astype(int), "k_central": z[f"k_{basis}"].copy(),
             "sd": z[f"sd_{basis}"].copy(), "drift": float(z[f"drift_{basis}"]),
             "sigma": float(z[f"sigma_{basis}"]), "se_drift": float(z[f"se_drift_{basis}"])}
    return K


def check_mortality_input():
    """B1 check: (1) importing this module does not load statsmodels or pandas;
    (2) load_surface / cohort_q give exactly the same numbers as Phase 1's
    load_basis / cohort_q for both sexes, both bases and every policy in the grid;
    (3) running off the surface raises an error instead of truncating;
    (4) the k model rebuilds the saved surface exactly and matches the stored forecast SD."""
    assert "statsmodels" not in sys.modules and "pandas" not in sys.modules, \
        "Phase 2 mortality input must not load statsmodels or pandas"
    print("  light import: statsmodels and pandas not loaded")

    import assumptions as A
    sys.path.insert(0, str(REPO_ROOT / "src" / "mortality"))
    from basis import load_basis, cohort_q as phase1_cohort_q

    n_checked = 0
    for sex in A.SEXES:
        for basis in A.BASES:
            S = load_surface(sex, basis)
            B = load_basis(sex, basis)
            assert np.array_equal(S["Q"], B["Q"].to_numpy()), f"{sex} {basis}: surface differs from Phase 1"
            assert np.array_equal(S["ages"], B["Q"].index.to_numpy()), f"{sex} {basis}: ages differ"
            assert np.array_equal(S["years"], B["Q"].columns.to_numpy()), f"{sex} {basis}: years differ"
            for x, n in A.POLICY_GRID:
                mine = cohort_q(S, x, A.ISSUE_YEAR, n)
                theirs = np.asarray(phase1_cohort_q(B, x, A.ISSUE_YEAR, n))
                assert np.array_equal(mine, theirs), f"{sex} {basis} {x}/{n}: cohort q differs from Phase 1"
                n_checked += 1
        print(f"  {sex}: surfaces {S['Q'].shape[0]} ages x {S['Q'].shape[1]} years "
              f"({S['years'][0]}-{S['years'][-1]}); sha256 {basis_sha256(sex)[:12]}...")
    print(f"  identical to Phase 1 load_basis / cohort_q: {n_checked} policy diagonals, both bases")

    S = load_surface("Male", "adopted")
    for bad in [(105, 2019, 10), (40, 2115, 10), (40, 2019, 0)]:
        try:
            cohort_q(S, *bad)
            raise AssertionError(f"cohort_q{bad} should have raised an error")
        except ValueError:
            pass
    try:
        load_surface("Male", "central")
        raise AssertionError("an unknown basis name should have raised an error")
    except ValueError:
        pass
    print("  off-surface policies and unknown basis names are rejected (no silent truncation)")

    for sex in A.SEXES:
        for basis in A.BASES:
            K, S = load_k_model(sex, basis), load_surface(sex, basis)
            assert np.array_equal(K["ages"], np.arange(100)), f"{sex} {basis}: k model ages must be 0-99"
            assert K["years"][0] == S["years"][0] + 1 and K["years"][-1] == S["years"][-1], \
                f"{sex} {basis}: forecast years must be 2019-2120"
            k_path = np.concatenate([[K["k_2018"]], K["k_central"]])            # 2018-2120
            m = K["m_jump"][:, None] * np.exp(K["b"][:, None] * (k_path[None, :] - K["k_2018"]))
            gap = np.abs((1 - np.exp(-m)) - S["Q"][:100]).max()
            assert gap < 1e-14, f"{sex} {basis}: rebuilt surface differs from the saved one by {gap:.1e}"
            h = np.arange(1, len(K["years"]) + 1)
            sd = np.sqrt(h * K["sigma"] ** 2 + h ** 2 * K["se_drift"] ** 2)
            assert np.allclose(sd, K["sd"], rtol=1e-12), f"{sex} {basis}: stored SD != sqrt(h s^2 + h^2 SE^2)"
            assert np.allclose(K["k_central"], K["k_2018"] + h * K["drift"], rtol=0, atol=1e-10), \
                f"{sex} {basis}: central path != k_2018 + h * drift"
    print("  k model: surface rebuilt from m_jump, b, k exactly (ages 0-99, both bases); central path ="
          " k_2018 + h*drift; SD = sqrt(h sigma^2 + h^2 SE^2)")
    return True


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    print("B1 mortality input:")
    check_mortality_input()
    print("B1 mortality input: PASS")
