"""
B1 -- environment inputs loader: everything InsurancePricingEnv needs from Phases 1 and 2.

    python src/environment/inputs.py        (runs the B1 checks)

`load_env_inputs(config)` is the ONLY way the environment reads Phase 1-2 results. It:
  1. checks the SHA-256 (LF-normalised) of models/static_baseline.json against the Phase 2 tag
     fingerprint, and against results/phase2_manifest.sha256, and refuses to run otherwise;
  2. reads the frozen static premium P through freeze_baseline.static_premium (never recomputed);
  3. builds the insured basis mortality along the cohort diagonal (insured_cohort_q), the basis
     APVs, and the frozen-basis reserves tV (prospective_reserve), exactly as Phase 2 did;
  4. reads the starting capital (99.5% no-shock level):
       alpha = 0.6 -> Phase 2 F3, results/tables/capital_no_shock.csv (frozen; N = 10,000 or 100,000)
       alpha = 0.5, 0.7 -> Phase 3 B1a, results/tables/capital_by_alpha.csv (N = 10,000 only)
  5. loads the Lee-Carter k model (load_k_model) for the mortality module (B2).

Supported configurations (protocol A1-a, A4-c, T-1): Male 40/20 and Male 60/10; alpha 0.5, 0.6, 0.7;
adopted basis; i = 9%; N = 10,000 (and N = 100,000 at alpha = 0.6 only). Anything else raises.

Units: sum assured S = 1 in code = LKR 1m, so money amounts are in LKR m.
Protocol: docs/environment_protocol.md sections 0, 1 and 6.
"""

import csv
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "baseline"))
import assumptions as A
import life_functions as L
from freeze_baseline import OUT_PATH as BASELINE_PATH
from freeze_baseline import load_static_baseline, sha256, static_premium
from mortality_input import load_k_model
from reserves import prospective_reserve

BASELINE_SHA256 = "b51e0959e8de9d8cf6cca7d05998c6aa6039fba741c495d5eaf0a92114db72c8"   # protocol §12 G4
MANIFEST_PATH = REPO_ROOT / "results" / "phase2_manifest.sha256"
F3_CAPITAL_PATH = REPO_ROOT / "results" / "tables" / "capital_no_shock.csv"
B1A_CAPITAL_PATH = REPO_ROOT / "results" / "tables" / "capital_by_alpha.csv"
RESERVES_PATH = REPO_ROOT / "results" / "tables" / "reserves.csv"

SUPPORTED_POLICIES = [("Male", 40, 20), ("Male", 60, 10)]
SUPPORTED_ALPHAS = [0.5, 0.6, 0.7]
SUPPORTED_N = {10_000: [0.5, 0.6, 0.7], 100_000: [0.6]}     # N = 100,000 is the alpha 0.6 sensitivity
CAPITAL_RUIN_LEVEL = 0.005                                  # 99.5% no-shock capital (§10.1)


@dataclass(frozen=True)
class EnvConfig:
    """One book: which policy, which alpha, how many lives. Defaults = the headline training run."""
    sex: str = "Male"
    x: int = 40
    n: int = 20
    alpha: float = 0.6
    basis: str = "adopted"
    N: int = 10_000
    i: float = A.INTEREST_CENTRAL


def validate_config(config):
    """Raise ValueError for any configuration the protocol does not support."""
    if (config.sex, config.x, config.n) not in SUPPORTED_POLICIES:
        raise ValueError(f"policy {config.sex} {config.x}/{config.n} not supported (A1-a: {SUPPORTED_POLICIES})")
    if config.alpha not in SUPPORTED_ALPHAS:
        raise ValueError(f"alpha {config.alpha} not supported (training alphas: {SUPPORTED_ALPHAS})")
    if config.basis != A.BASIS_HEADLINE:
        raise ValueError(f"basis {config.basis!r} not supported (A4-c: adopted only)")
    if config.i != A.INTEREST_CENTRAL:
        raise ValueError(f"interest {config.i} not supported (flat {A.INTEREST_CENTRAL}, §10.8)")
    if config.alpha not in SUPPORTED_N.get(config.N, []):
        raise ValueError(f"N = {config.N:,} with alpha {config.alpha} not supported (no capital computed)")


def check_baseline_fingerprint(path=BASELINE_PATH):
    """Refuse to run unless the frozen baseline file is exactly the Phase 2 tagged version."""
    found = sha256(path)
    if found != BASELINE_SHA256:
        raise RuntimeError(f"static baseline fingerprint {found[:12]}... does not match the Phase 2 tag "
                           f"({BASELINE_SHA256[:12]}...); the baseline must not be changed")
    manifest = {}
    for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, p = line.split(None, 1)
            manifest[p.strip()] = h
    if manifest.get("models/static_baseline.json") != BASELINE_SHA256:
        raise RuntimeError("results/phase2_manifest.sha256 does not list the tagged baseline fingerprint")
    return found


def read_capital(config):
    """Starting capital u (LKR m) at the 99.5% no-shock level: F3 for alpha 0.6, B1a otherwise."""
    path = F3_CAPITAL_PATH if config.alpha == 0.6 else B1A_CAPITAL_PATH
    hits = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if ((r["sex"], r["basis"], int(r["x"]), int(r["n"]), int(r["N"])) ==
                    (config.sex, config.basis, config.x, config.n, config.N)
                    and float(r["alpha"]) == config.alpha and float(r["i"]) == config.i
                    and float(r["ruin_level"]) == CAPITAL_RUIN_LEVEL):
                hits.append(float(r["u_LKR_m"]))
    if len(hits) != 1:
        raise KeyError(f"no unique 99.5% capital for {config} in {path.name}")
    return hits[0], path.name


def load_env_inputs(config=EnvConfig()):
    """Everything the environment needs for one book, as a dict. Raises if the config is not
    supported or the frozen baseline has changed."""
    validate_config(config)
    check_baseline_fingerprint()
    record = load_static_baseline()                     # also refuses if a mortality basis changed
    P = static_premium(config.sex, config.basis, config.alpha, config.x, config.n, config.i, record)
    q = L.insured_cohort_q(config.sex, config.basis, config.x, config.n, config.alpha)
    p = L.survival(q)
    A1 = L.term_assurance_apv(q, config.i)
    a_due = L.annuity_due_apv(q, config.i)
    V = prospective_reserve(q, config.i, P)              # tV for t = 0..n, per unit sum assured
    u, capital_source = read_capital(config)
    return {
        "config": config,
        "P": P,                                          # frozen static premium per 1 sum assured
        "q_basis": q,                                    # insured basis q, policy years 0..n-1
        "p_basis": p,                                    # tpx on the basis, t = 0..n
        "A1": A1, "a_due": a_due,                        # basis APVs at issue
        "V": V,                                          # basis reserve tV, t = 0..n
        "capital": u,                                    # starting capital, LKR m
        "capital_source": capital_source,
        "E0": config.N * P * a_due,                      # EPV of premiums of the book at issue, LKR m
        "k_model": load_k_model(config.sex, config.basis),
        "baseline_sha256": BASELINE_SHA256,
    }


# ---------------------------------------------------------------------------------------------
# B1 checks
# ---------------------------------------------------------------------------------------------

def reserves_from_csv(config):
    """Frozen-premium reserves V_t for one policy as written by Phase 2 D1 (reserves.csv)."""
    rows = []
    with open(RESERVES_PATH, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if ((r["grid"], r["sex"], r["basis"], int(r["x"]), int(r["n"])) ==
                    ("central", config.sex, config.basis, config.x, config.n)
                    and float(r["alpha"]) == config.alpha and float(r["i"]) == config.i):
                rows.append((int(r["t"]), float(r["V"])))
    rows.sort()
    return np.array([v for _, v in rows])


def supported_configs():
    return [EnvConfig(sex, x, n, alpha, A.BASIS_HEADLINE, N)
            for sex, x, n in SUPPORTED_POLICIES
            for N, alphas in SUPPORTED_N.items() for alpha in alphas]


def check_b1():
    # (1) fingerprint matches the tag constant and the Phase 2 manifest
    check_baseline_fingerprint()

    # (2) a changed baseline file is refused (one extra space appended to a temporary copy)
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "static_baseline.json"
        shutil.copyfile(BASELINE_PATH, bad)
        with open(bad, "a", encoding="utf-8") as f:
            f.write(" ")
        try:
            check_baseline_fingerprint(bad)
            raise AssertionError("a changed baseline file was NOT refused")
        except RuntimeError:
            pass

    # (3) every supported configuration loads and is consistent with Phase 2
    record = load_static_baseline()
    configs = supported_configs()
    for c in configs:
        d = load_env_inputs(c)
        assert d["P"] == static_premium(c.sex, c.basis, c.alpha, c.x, c.n, c.i, record), f"{c}: P differs"
        assert np.array_equal(d["q_basis"], L.insured_cohort_q(c.sex, c.basis, c.x, c.n, c.alpha))
        assert len(d["q_basis"]) == c.n and len(d["V"]) == c.n + 1 and len(d["p_basis"]) == c.n + 1
        assert abs(d["A1"] - d["P"] * d["a_due"]) < A.EQUIVALENCE_TOL, f"{c}: equivalence principle fails"
        assert abs(d["V"][0]) < 1e-12 and abs(d["V"][-1]) < 1e-12, f"{c}: 0V or nV is not zero"
        V_csv = reserves_from_csv(c)
        assert len(V_csv) == c.n + 1, f"{c}: reserves.csv has {len(V_csv)} rows"
        assert np.max(np.abs(d["V"] - V_csv)) < 1e-15, f"{c}: reserves differ from reserves.csv"
        assert d["capital"] > 0
        expected_source = "capital_no_shock.csv" if c.alpha == 0.6 else "capital_by_alpha.csv"
        assert d["capital_source"] == expected_source, f"{c}: capital read from the wrong table"
        assert d["k_model"]["sex"] == c.sex and d["k_model"]["basis"] == c.basis

    # (4) headline values
    h = load_env_inputs(EnvConfig())
    assert abs(h["P"] * 1000 - 2.2883) < 5e-5, f"headline P = {h['P'] * 1000:.4f} per 1,000"
    assert abs(h["capital"] - 28.2499) < 1e-3, f"headline capital = {h['capital']:.4f}"
    assert abs(h["E0"] - 224.5) < 0.1, f"headline E0 = {h['E0']:.2f}"

    # (5) unsupported configurations are refused
    refused = [EnvConfig(sex="Female"), EnvConfig(x=20, n=30), EnvConfig(alpha=1.0),
               EnvConfig(basis="sensitivity"), EnvConfig(i=0.06), EnvConfig(alpha=0.5, N=100_000),
               EnvConfig(N=1_000)]
    for c in refused:
        try:
            load_env_inputs(c)
            raise AssertionError(f"unsupported config was NOT refused: {c}")
        except ValueError:
            pass
    return configs, h


def main():
    configs, h = check_b1()
    print("B1 environment inputs:")
    print(f"  baseline fingerprint {BASELINE_SHA256[:12]}... matches the Phase 2 tag and manifest; "
          "a changed copy is refused")
    print(f"  {len(configs)} supported configurations load; P equals the frozen premium; q equals "
          "insured_cohort_q; reserves equal reserves.csv (< 1e-15); 0V = nV = 0")
    for c in configs:
        d = load_env_inputs(c)
        print(f"    {c.sex} {c.x}/{c.n}  alpha {c.alpha}  N {c.N:>7,}:  P = {1000 * d['P']:7.3f} per 1,000  "
              f"capital LKR {d['capital']:7.2f}m ({d['capital_source']})  E0 LKR {d['E0']:8.1f}m")
    print(f"  headline Male 40/20, alpha 0.6, N 10,000: P = {1000 * h['P']:.3f} per 1,000, "
          f"capital LKR {h['capital']:.2f}m, E0 LKR {h['E0']:.1f}m")
    print("  7 unsupported configurations refused")
    print("B1 environment inputs: PASS")


if __name__ == "__main__":
    main()