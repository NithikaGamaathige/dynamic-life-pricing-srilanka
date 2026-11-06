"""
F4 -- freeze the environment: models/environment_spec.json, checked before training and evaluation.

    python src/environment/freeze_environment.py        (first run: writes the spec; later: verifies it)

The spec records SHA-256 fingerprints (line endings normalised) of everything a trained agent or a
Phase 4 result depends on, the reward weights for every supported configuration and variant, and
the package versions. `check_environment_spec()` recomputes all of it and refuses to run if anything
differs, just as static_premium refuses a changed baseline. Training (run_training) and evaluation
call it first. The spec is never overwritten by this script: a deliberate change means deleting the
file, re-freezing and recording a dated amendment (§17).

Fingerprinted:
  environment code    src/environment: inputs, mortality, shocks, macro, claims, accounts, reward,
                      observation, insurance_env, reward_config, scenarios, evaluate, paired_stats,
                      pathology
  Phase 2 code read   src/baseline: assumptions, life_functions, freeze_baseline, mortality_input, reserves
  data and inputs     models/static_baseline.json, models/lee_carter_basis_male.npz and _meta.json,
                      results/tables/capital_no_shock.csv, capital_by_alpha.csv, reserves.csv,
                      results/phase2_manifest.sha256, the CBSL macro CSV, the WPP population CSV,
                      every data/scenarios/*.json
Check: the spec matches the repository; a copy of the repository with one changed character in
reward.py, a changed scenario file, a missing file or a changed reward weight is refused.
Protocol: docs/environment_protocol.md (plan F4) and the Stage F notes.
"""

import datetime
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
SPEC_PATH = REPO_ROOT / "models" / "environment_spec.json"
ENV_CODE = ["inputs", "mortality", "shocks", "macro", "claims", "accounts", "reward", "observation", "insurance_env",
            "reward_config", "scenarios", "evaluate", "paired_stats", "pathology"]
BASELINE_CODE = ["assumptions", "life_functions", "freeze_baseline", "mortality_input", "reserves"]
DATA = ["models/static_baseline.json", "models/lee_carter_basis_male.npz", "models/lee_carter_basis_male_meta.json",
        "results/tables/capital_no_shock.csv", "results/tables/capital_by_alpha.csv", "results/tables/reserves.csv",
        "results/phase2_manifest.sha256", "data/raw/cbsl/cbsl_macro_annual_2000_2023.csv",
        "data/raw/un_wpp/population_single_age_sri_lanka_2000_2023.csv"]
PACKAGES = ["numpy", "scipy", "gymnasium", "stable_baselines3", "torch"]


def file_fp(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def tracked_files(root):
    files = [f"src/environment/{m}.py" for m in ENV_CODE] + [f"src/baseline/{m}.py" for m in BASELINE_CODE] + DATA
    files += sorted(p.relative_to(root).as_posix() for p in (root / "data" / "scenarios").glob("*.json"))
    return files


def reward_table():
    from inputs import load_env_inputs, supported_configs
    from reward_config import VARIANTS, reward_params
    out = {}
    for c in supported_configs():
        d = load_env_inputs(c)
        key = f"{c.sex} {c.x}/{c.n} alpha {c.alpha} N {c.N}"
        out[key] = {}
        for v in VARIANTS:
            rp = reward_params(d, v)
            out[key][v] = {"lam_fair": repr(rp.lam_fair), "lam_smooth": repr(rp.lam_smooth), "c_ruin": repr(rp.c_ruin),
                           "phi": repr(rp.phi), "gamma": repr(rp.gamma)}
    return out


def package_versions():
    import importlib
    return {p: importlib.import_module(p).__version__ for p in PACKAGES}


def compute_spec(root=REPO_ROOT, rewards=None):
    files = {}
    for rel in tracked_files(root):
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f"environment spec: {rel} is missing")
        files[rel] = file_fp(p)
    return {"files": files, "reward": rewards if rewards is not None else reward_table(), "packages": package_versions()}


def differences(spec, current):
    diff = []
    for rel in sorted(set(spec["files"]) | set(current["files"])):
        if spec["files"].get(rel) != current["files"].get(rel):
            diff.append(f"file {rel}")
    if spec["reward"] != current["reward"]:
        diff.append("reward weights")
    for p in PACKAGES:
        if spec["packages"].get(p) != current["packages"].get(p):
            diff.append(f"package {p} {spec['packages'].get(p)} -> {current['packages'].get(p)}")
    return diff


def check_environment_spec(root=REPO_ROOT, spec_path=SPEC_PATH, rewards=None):
    """Refuse to continue if anything the environment depends on differs from the frozen spec."""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    diff = differences(spec, compute_spec(root, rewards))
    if diff:
        raise RuntimeError("the environment differs from models/environment_spec.json: " + "; ".join(diff))
    return spec


def self_check(spec):
    """A changed reward.py, a changed scenario, a missing file and a changed weight are all refused."""
    tmp = Path(tempfile.mkdtemp())
    caught = []
    try:
        copy = tmp / "repo"
        for rel in tracked_files(REPO_ROOT):
            (copy / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO_ROOT / rel, copy / rel)
        sp = tmp / "spec.json"
        sp.write_text(json.dumps(spec), encoding="utf-8")
        rewards = spec["reward"]
        check_environment_spec(copy, sp, rewards)                       # an exact copy passes
        tests = {
            "changed reward.py": lambda: (copy / "src/environment/reward.py").write_text(
                (REPO_ROOT / "src/environment/reward.py").read_text(encoding="utf-8").replace("TAIL = 1e-15", "TAIL = 1e-14"),
                encoding="utf-8"),
            "changed scenario": lambda: (copy / "data/scenarios/toy_sustained_shock.json").write_bytes(
                (REPO_ROOT / "data/scenarios/toy_sustained_shock.json").read_bytes().replace(b"1.08", b"1.09")),
            "missing file": lambda: (copy / "results/tables/capital_by_alpha.csv").unlink(),
        }
        for name, change in tests.items():
            change()
            try:
                check_environment_spec(copy, sp, rewards)
                raise AssertionError(f"{name} NOT refused")
            except (RuntimeError, FileNotFoundError):
                caught.append(name)
            for rel in tracked_files(REPO_ROOT):                        # restore
                shutil.copyfile(REPO_ROOT / rel, copy / rel)
        bad = json.loads(json.dumps(rewards))
        first = next(iter(bad))
        bad[first]["main"]["lam_fair"] = repr(float(bad[first]["main"]["lam_fair"]) * 1.01)
        try:
            check_environment_spec(copy, sp, bad)
            raise AssertionError("changed reward weight NOT refused")
        except RuntimeError:
            caught.append("changed reward weight")
    finally:
        shutil.rmtree(tmp)
    return caught


def main():
    if SPEC_PATH.exists():
        spec = check_environment_spec()
        action = "verified"
    else:
        spec = {"frozen_on": datetime.date.today().isoformat(),
                "note": "Phase 3 F4: the environment every trained agent and Phase 4 result must come from. "
                        "Do not edit; a change needs a dated amendment (docs/environment_protocol.md §17).",
                **compute_spec()}
        SPEC_PATH.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        check_environment_spec()
        action = "written and verified"
    caught = self_check(spec)
    print("F4 environment spec:")
    print(f"  models/environment_spec.json {action} (frozen on {spec['frozen_on']}; fingerprint {file_fp(SPEC_PATH)[:12]}...)")
    print(f"  {len(spec['files'])} files fingerprinted; reward weights for {len(spec['reward'])} configurations x 3 variants; "
          "packages " + ", ".join(f"{k} {v}" for k, v in spec["packages"].items()))
    print("  refused as it should: " + "; ".join(caught))
    print("F4 environment spec: PASS")


if __name__ == "__main__":
    main()
