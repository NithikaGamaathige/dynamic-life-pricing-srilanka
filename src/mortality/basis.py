"""
Stage H -- save the validated Lee-Carter mortality basis, and load it for pricing.

Run once (from the repository root), after fit_poisson_lee_carter.py and
build_forecast_table.py:
    python src/mortality/basis.py

It writes, for Male and Female:
    models/lee_carter_basis_<sex>.npz        all arrays (parameters, k paths, q surfaces)
    models/lee_carter_basis_<sex>_meta.json  readable metadata: decisions, sources, file hashes

Phase 2 (static premium) and the RL environment then use ONLY these files:
    from basis import load_basis, cohort_q
    B = load_basis("Male")                    # adopted basis
    q = cohort_q(B, age=40, year=2019, n=20)  # q along the cohort diagonal
They never re-fit the mortality model.
"""

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))          # src/mortality
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # src
import build_forecast_table as G
import fit_poisson_lee_carter as P

MODEL_DIR = Path("models")
TAB_DIR = Path("results/tables")
PRICING_SEXES = ["Male", "Female"]
INPUT_FILES = [P.DEATHS_PATH, P.POP_PATH, G.QX_ABR_PATH]


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


# ----------------------------------------------------------------- H1: save
def save_basis(sex):
    tag = sex.lower()
    params = pd.read_csv(TAB_DIR / f"plc_params_{tag}.csv")
    kt = pd.read_csv(TAB_DIR / f"plc_kt_{tag}.csv").set_index("year")
    rwd = pd.read_csv(TAB_DIR / f"plc_rwd_params_{tag}.csv")
    fc = pd.read_csv(TAB_DIR / f"plc_k_forecast_{tag}.csv").set_index("year")
    Q_a = pd.read_csv(TAB_DIR / f"qx_forecast_{tag}_adopted.csv", index_col="age")
    Q_f = pd.read_csv(TAB_DIR / f"qx_forecast_{tag}_sensitivity.csv", index_col="age")

    k18 = kt.k_poisson.loc[P.YEARS].to_numpy()
    _, _, shocks, _ = P.fit_rwd_with_dummies(k18, P.YEARS)
    adopted, sens = rwd.iloc[0], rwd.iloc[1]
    se_full = sens.sd / np.sqrt(len(P.YEARS) - 1)

    arrays = dict(
        age_groups=params.age.to_numpy().astype(str), a_x=params.a_x_poisson.to_numpy(),
        b_x=params.b_x_poisson.to_numpy(),
        single_ages=G.DATA_AGES, b_single=G.single_age_b(params.b_x_poisson.to_numpy(), "linear"),
        m_jump_off=G.jump_off_rates(sex),
        k_years=kt.index.to_numpy(), k_hist=kt.k_poisson.to_numpy(),
        forecast_years=fc.index.to_numpy(),
        k_adopted=fc.k_adopted.to_numpy(), sd_adopted=fc.sd_adopted.to_numpy(),
        k_sensitivity=fc.k_sensitivity.to_numpy(), sd_sensitivity=fc.sd_sensitivity.to_numpy(),
        q_ages=Q_a.index.to_numpy(), q_years=Q_a.columns.astype(int).to_numpy(),
        Q_adopted=Q_a.to_numpy(), Q_sensitivity=Q_f.to_numpy(),
        drift_adopted=adopted.drift, sigma_adopted=adopted.sd, se_drift_adopted=adopted.se_drift,
        sigma_ci_adopted=np.array([adopted.sd_ci_low, adopted.sd_ci_high]),
        drift_sensitivity=sens.drift, sigma_sensitivity=sens.sd, se_drift_sensitivity=se_full,
        gamma_2004=shocks[2004][0], gamma_2009=shocks[2009][0],
    )
    meta = {
        "sex": sex,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit_of_code": _git_commit(),
        "population_mortality": "WPP 2024 Sri Lanka population mortality; insured-lives alpha "
                                "scaling (0.5, 0.6, 0.7) is applied in Phase 2, not here",
        "estimator": "Poisson Lee-Carter, maximum likelihood (Brouhns, Denuit & Vermunt 2002); "
                     "SVD + least squares kept as cross-check (provenance 12.1)",
        "ages_fitted": "21 abridged groups 0, 1-4, ..., 95-99 (100+ excluded from fit)",
        "basis_window": "2001-2018; a_x, b_x on 16 years excluding 2004 and 2009",
        "window_start_note": "2001 start is an inherited design choice; starting in 2000 changes "
                             "b_x by corr 0.9994 (Male, Female) and does not affect the adopted "
                             "drift/sigma (2010-2018) -- immaterial (provenance 12.11)",
        "shock_treatment": "2004, 2009: +1/-1 intervention dummies in the k_t random walk "
                           "(visible under the C2 robust rule); 2008 kept, no dummy (12.2-12.4)",
        "time_series_model": "random walk with drift, retained after Box-Jenkins comparison (12.6)",
        "drift_sigma_adopted": "peacetime 2010-2018 (8 changes) (12.5)",
        "drift_sigma_sensitivity": "full window 2001-2018 with 2004/2009 dummies (12.3)",
        "forecast": "k(2018+h) = k(2018) + h*drift; SD = sqrt(h sigma^2 + h^2 SE^2); h = 1..102 (12.9)",
        "jump_off": "actual 2018 single-age rates deaths/population (Lee & Miller 2001) (12.10)",
        "single_ages": "b_x linear between abridged-group midpoints (12.10)",
        "closure": "Kannisto logistic fitted to ages 80-99 each year, ages 100-109; q(110) = 1 (12.10)",
        "q_from_m": "q = 1 - exp(-m)",
        "q_surface": "rows ages 0-110, columns years 2018-2120 (2018 = jump-off year); "
                     "Q_adopted uses the central adopted k path, Q_sensitivity the sensitivity path",
        "known_limitation": "steep young-adult improvement (male q at age 20 falls 85% by 2043); "
                            "Phase 2 sensitivity planned (12.10)",
        "input_data_sha256": {str(p): _sha256(p) for p in INPUT_FILES},
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = MODEL_DIR / f"lee_carter_basis_{tag}.npz"
    meta_path = MODEL_DIR / f"lee_carter_basis_{tag}_meta.json"
    np.savez_compressed(npz_path, **arrays)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npz_path, meta_path, Q_a


# ----------------------------------------------------------------- load (used by Phase 2)
def load_basis(sex, basis="adopted"):
    """Load a saved basis. basis = "adopted" or "sensitivity".
    Returns a dict: arrays plus 'Q' (DataFrame, ages x years) for the chosen basis and 'meta'."""
    assert basis in ("adopted", "sensitivity"), "basis must be 'adopted' or 'sensitivity'"
    tag = sex.lower()
    with np.load(MODEL_DIR / f"lee_carter_basis_{tag}.npz", allow_pickle=False) as z:
        B = {k: z[k] for k in z.files}
    B["Q"] = pd.DataFrame(B[f"Q_{basis}"], index=B["q_ages"], columns=B["q_years"])
    B["basis"] = basis
    B["meta"] = json.loads((MODEL_DIR / f"lee_carter_basis_{tag}_meta.json").read_text(encoding="utf-8"))
    return B


def cohort_q(B, age, year, n=None):
    """q along the cohort diagonal for a life aged `age` at the start of `year`:
    q(age, year), q(age+1, year+1), ... to age 110 / 2120, or n values."""
    return G.cohort_q(B["Q"], age, year, n)


# ----------------------------------------------------------------- H1 checks
def verify(sex, Q_saved_from_csv):
    """Reload what was saved and check it reproduces the Stage G outputs exactly."""
    tag = sex.lower()
    for basis in ("adopted", "sensitivity"):
        B = load_basis(sex, basis)
        csv = pd.read_csv(TAB_DIR / f"qx_forecast_{tag}_{basis}.csv", index_col="age")
        assert np.array_equal(B["Q"].to_numpy(), csv.to_numpy()), f"saved Q_{basis} differs from CSV"
    B = load_basis(sex)
    ex = pd.read_csv(TAB_DIR / f"qx_cohort_examples_{tag}.csv")
    for _, r in ex.iterrows():
        q = cohort_q(B, int(r.entry_age), G.JUMP_OFF + 1, int(r.term))
        assert abs((1 - np.prod(1 - q)) - r.prob_death_in_term_cohort) < 1e-12, "cohort_q mismatch"
    assert len(B["forecast_years"]) == 102 and B["q_years"][-1] == 2120 and B["q_ages"][-1] == 110
    return B


if __name__ == "__main__":
    for s in PRICING_SEXES:
        npz, meta, Q = save_basis(s)
        B = verify(s, Q)
        kb = npz.stat().st_size / 1024
        print(f"{s}: saved {npz} ({kb:.0f} KB) and {meta}")
        print(f"  reload check: Q (adopted, sensitivity) identical to Stage G CSVs; cohort_q reproduces "
              f"the G6 examples: PASS")
        print(f"  adopted drift {float(B['drift_adopted']):.4f}, sigma {float(B['sigma_adopted']):.4f}, "
              f"SE {float(B['se_drift_adopted']):.4f}; shocks 2004 {float(B['gamma_2004']):.3f}, "
              f"2009 {float(B['gamma_2009']):.3f}; q surface {B['Q'].shape[0]} ages x {B['Q'].shape[1]} years; "
              f"code commit {B['meta']['git_commit_of_code']}")