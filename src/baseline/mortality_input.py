"""
Phase 2 mortality input -- the ONLY way Phase 2 reads the Phase 1 basis.

Reads models/lee_carter_basis_<sex>.npz directly with NumPy, so Phase 2 scripts start
quickly (importing src/mortality/basis.py also loads statsmodels via the fitting script).
It never refits anything. The check below proves it returns exactly the same numbers as
Phase 1's load_basis / cohort_q.

    from mortality_input import load_surface, cohort_q
    S = load_surface("Male", "adopted")
    q = cohort_q(S, age=40, year=2019, n=20)      # population q along the cohort diagonal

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


def check_mortality_input():
    """B1 check: (1) importing this module does not load statsmodels or pandas;
    (2) load_surface / cohort_q give exactly the same numbers as Phase 1's
    load_basis / cohort_q for both sexes, both bases and every policy in the grid;
    (3) running off the surface raises an error instead of truncating."""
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
    return True


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    print("B1 mortality input:")
    check_mortality_input()
    print("B1 mortality input: PASS")
