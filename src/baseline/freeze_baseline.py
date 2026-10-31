"""
C7 -- freeze the canonical static baseline.

    python src/baseline/freeze_baseline.py

Writes models/static_baseline.json: all 100 premiums of the C1 grid (P only -- the random-k
diagnostic P_mc stays in the CSV), every Phase 2 assumption, and SHA-256 fingerprints of the
mortality basis files, the C1 CSV and the code that produced them (text files fingerprinted
with line endings normalised). Decision (31 Oct 2026).
Later phases read the static premium ONLY through load_static_baseline / static_premium below,
which refuse to run if the mortality basis has changed since the freeze.

    from freeze_baseline import static_premium
    P = static_premium("Male", "adopted", 0.6, 40, 20)          # i = 9% by default

The file contains no timestamp or git commit, so rerunning on unchanged inputs reproduces it
byte for byte (step G1). Protocol: docs/static_baseline_protocol.md sections 7, 9.
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumptions as A
import life_functions as L
from mortality_input import REPO_ROOT, basis_sha256

OUT_PATH = REPO_ROOT / "models" / "static_baseline.json"
GRID_CSV = REPO_ROOT / "results" / "tables" / "static_premium_grid.csv"
CODE_FILES = ["src/baseline/assumptions.py", "src/baseline/mortality_input.py",
              "src/baseline/life_functions.py", "src/baseline/static_premium.py",
              "src/baseline/freeze_baseline.py"]
FROZEN_ON = "2026-10-31"
KEY_FIELDS = ("grid", "sex", "basis", "alpha", "i", "x", "n")


def sha256(path):
    """SHA-256 of a text file with line endings normalised (Git on Windows may turn LF into
    CRLF on checkout, which must not change the fingerprint)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def assumptions_record():
    """Every Phase 2 pricing assumption, copied from assumptions.py (protocol sections 1-6)."""
    return {
        "product": A.PRODUCT, "sum_assured": A.SUM_ASSURED, "report_per": A.REPORT_PER,
        "premium_timing": A.PREMIUM_TIMING, "benefit_timing": A.BENEFIT_TIMING,
        "lapses": A.LAPSES, "select_period": A.SELECT_PERIOD, "issue_date": f"{A.ISSUE_YEAR}-01-01",
        "sexes": A.SEXES, "policy_grid": [list(p) for p in A.POLICY_GRID], "headline": list(A.HEADLINE),
        "interest_central": A.INTEREST_CENTRAL, "interest_sensitivity": A.INTEREST_SENSITIVITY,
        "tbill_evidence_years": list(A.TBILL_EVIDENCE_YEARS),
        "premium_basis": A.PREMIUM_BASIS,
        "loadings": {"expense": A.EXPENSE_LOADING, "commission": A.COMMISSION,
                     "profit": A.PROFIT_LOADING, "contingency": A.CONTINGENCY_MARGIN},
        "alpha_scales": A.ALPHA_SCALES, "alphas": A.ALPHAS, "alpha_headline": A.ALPHA_HEADLINE,
        "alpha_reference": A.ALPHA_REFERENCE, "bases": A.BASES, "basis_headline": A.BASIS_HEADLINE,
        "mortality_path": "central k path of each basis (cohort diagonal from 1 Jan 2019)",
    }


def build_record():
    """Read the C1 grid (after checking it is current) and assemble the frozen record."""
    import check_premium_grid as G
    rows = G.load_grid()
    G.c2_1_file_is_current(rows)
    premiums = [{"grid": r["grid"], "sex": r["sex"], "basis": r["basis"], "alpha": r["alpha"],
                 "i": r["i"], "x": r["x"], "n": r["n"], "A1": r["A1"], "a_due": r["a_due"],
                 "P": r["P"], "P_per_1000": r["P_per_1000"]} for r in rows]
    return {
        "description": "Phase 2 static baseline: level net premiums for n-year term assurance, "
                       "equivalence principle on the central mortality path. P is per 1 sum "
                       "assured; P_per_1000 per 1,000. Frozen before the RL environment is built.",
        "frozen_on": FROZEN_ON,
        "protocol": "docs/static_baseline_protocol.md",
        "assumptions": assumptions_record(),
        "fingerprints_sha256": {
            "basis_files": {sex: basis_sha256(sex) for sex in A.SEXES},
            "grid_csv": sha256(GRID_CSV),
            "code_files": {f: sha256(REPO_ROOT / f) for f in CODE_FILES},
        },
        "premiums": premiums,
    }


def write_record(record):
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, indent=1, ensure_ascii=False) + "\n"
    with open(OUT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return OUT_PATH


# ---------------------------------------------------------------- used by later phases
def load_static_baseline(path=OUT_PATH):
    """Load the frozen baseline. Raises an error if the mortality basis files have changed since
    the freeze (the premiums would then no longer match the basis)."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    for sex, frozen in record["fingerprints_sha256"]["basis_files"].items():
        if basis_sha256(sex) != frozen:
            raise RuntimeError(f"{sex} mortality basis has changed since the static baseline was frozen")
    return record


def static_premium(sex, basis, alpha, x, n, i=A.INTEREST_CENTRAL, record=None):
    """The frozen static premium P (per 1 sum assured) for one policy. Raises an error if that
    combination was not frozen (no silent recalculation)."""
    record = record or load_static_baseline()
    hits = [p for p in record["premiums"] if (p["sex"], p["basis"], p["alpha"], p["i"], p["x"], p["n"])
            == (sex, basis, alpha, i, x, n)]
    if len(hits) != 1:
        raise KeyError(f"no frozen premium for {sex} {basis} alpha={alpha} i={i} {x}/{n}")
    return hits[0]["P"]


def check_frozen():
    """C7 checks after writing: reloads the file; 100 unique premiums, no P_mc; every P equals
    the C1 CSV and a fresh engine calculation; fingerprints match the current files; the lookup
    returns the headline premium and rejects a combination that was not frozen."""
    import check_premium_grid as G
    record = load_static_baseline()
    prem = record["premiums"]
    assert len(prem) == 100, f"expected 100 frozen premiums, found {len(prem)}"
    assert len({tuple(p[k] for k in KEY_FIELDS) for p in prem}) == 100, "duplicate frozen premiums"
    assert all("P_mc_per_1000" not in p and "mc_ratio" not in p for p in prem), "diagnostic P_mc must not be frozen"
    grid = G.load_grid()
    for p in prem:
        g = G.get(grid, **{k: p[k] for k in KEY_FIELDS})
        fresh = L.price_policy(p["sex"], p["basis"], p["x"], p["n"], p["alpha"], p["i"])["P"]
        assert p["P"] == g["P"], f"{p['sex']} {p['basis']} {p['x']}/{p['n']}: frozen P differs from the CSV"
        assert abs(p["P"] / fresh - 1) < 1e-14, f"{p['sex']} {p['basis']} {p['x']}/{p['n']}: frozen P != engine"
    fp = record["fingerprints_sha256"]
    assert fp["grid_csv"] == sha256(GRID_CSV), "grid CSV changed after freezing"
    assert all(fp["code_files"][f] == sha256(REPO_ROOT / f) for f in CODE_FILES), "code changed after freezing"
    sex, x, n = A.HEADLINE
    P = static_premium(sex, A.BASIS_HEADLINE, A.ALPHA_HEADLINE, x, n, record=record)
    try:
        static_premium("Male", "adopted", 0.65, 40, 20, record=record)
        raise AssertionError("a combination that was not frozen should raise an error")
    except KeyError:
        pass
    print("  reloaded: 100 unique premiums (P only, no P_mc); each equals the C1 CSV exactly and a "
          "fresh engine calculation (< 1e-14)")
    print(f"  fingerprints: basis files Male {fp['basis_files']['Male'][:12]}..., Female "
          f"{fp['basis_files']['Female'][:12]}...; grid CSV {fp['grid_csv'][:12]}...; {len(CODE_FILES)} code files")
    print(f"  lookup: static_premium{(sex, A.BASIS_HEADLINE, A.ALPHA_HEADLINE, x, n)} = {P:.7f} "
          f"(= {P * A.REPORT_PER / A.SUM_ASSURED:.3f} per {A.REPORT_PER}); unfrozen combinations are rejected")
    return True


if __name__ == "__main__":
    print("C7 freeze static baseline:")
    path = write_record(build_record())
    check_frozen()
    print(f"  written: {path.relative_to(REPO_ROOT).as_posix()} ({path.stat().st_size // 1024} KB)")
    print("C7 freeze static baseline: PASS")
