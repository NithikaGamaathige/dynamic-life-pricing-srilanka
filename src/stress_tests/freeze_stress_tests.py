"""
C6 -- freeze Phase 4: models/stress_test_spec.json, checked before every run (protocol §6 A6-a, §7).

    python src/stress_tests/freeze_stress_tests.py --test     self-check, writes nothing (about 1 minute)
    python src/stress_tests/freeze_stress_tests.py --write    THE FREEZE: writes the spec once
    python src/stress_tests/freeze_stress_tests.py --check    verifies the spec (also done by every run)

The spec records SHA-256 fingerprints (line endings normalised) of everything a Phase 4 result depends on
that is not already frozen elsewhere, and the fingerprints of the earlier freezes:
  scenarios        the 13 files in data/stress_scenarios/ (no other file may be there)
  Phase 4 code     every src/stress_tests/*.py, this file included
  Phase 4 tables   run table, theta table, scenario summary, C1 bridge (both tables), predictions table
  predictions      docs/phase4_prediction_note.md
  earlier freezes  models/static_baseline.json, environment_spec.json, agents_spec.json; the environment
                   check itself (freeze_environment.check_environment_spec) is run too
  packages         numpy, scipy, gymnasium, stable_baselines3, torch
The protocol is not fingerprinted: step notes are added to it after the freeze. Its frozen version is the
one at the git tag phase4-frozen.

--write refuses unless: no spec exists; the earlier freezes and all 12 agents check; exactly the 13
expected scenario files exist, each with seed_id 4 and the fingerprint the C1 bridge used; the run table
equals settings_map; the protocol holds amendment 2 and the C4, C5 and C6 step notes; no Phase 4 result
exists (results/stress_tests/ is empty); and git shows nothing uncommitted apart from the C6 files.
It records the commit it was written on. It never overwrites the spec: a change needs a dated amendment.
"""

import argparse
import csv
import datetime
import hashlib
import importlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("baseline", "environment", "agents", "stress_tests"):
    sys.path.insert(0, str(REPO_ROOT / "src" / sub))

SPEC = REPO_ROOT / "models" / "stress_test_spec.json"
SCENARIOS = ["p4_combined", "p4_combined_rt", "p4_control", "p4_control_rt", "p4_covid2021", "p4_covid2021_beta050",
             "p4_covid2021_beta150", "p4_covid2021_rt", "p4_crisis2022", "p4_crisis2022_rt", "p4_easter2019",
             "p4_easter2019_rt", "p4_fast_improvement"]
CODE = ["__init__", "theta_engine", "write_scenarios", "bridge", "settings_map", "oracle", "run_matrix", "power",
        "predictions", "freeze_stress_tests"]
TABLES = ["p4_run_table", "p4_theta_pop", "p4_scenario_summary", "p4_bridge_static", "p4_bridge_reference",
          "p4_predictions"]
OTHER = ["docs/phase4_prediction_note.md", "models/static_baseline.json", "models/environment_spec.json",
         "models/agents_spec.json"]
PACKAGES = ["numpy", "scipy", "gymnasium", "stable_baselines3", "torch"]
C6_FILES = {"docs/stress_test_protocol.md", "src/stress_tests/freeze_stress_tests.py", "models/stress_test_spec.json"}
_CHECKED = []                                       # once per process


def fp(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def frozen_files(root=REPO_ROOT):
    return ([f"data/stress_scenarios/{s}.json" for s in SCENARIOS] + [f"src/stress_tests/{c}.py" for c in CODE]
            + [f"results/tables/{t}.csv" for t in TABLES] + OTHER)


def compute(root=REPO_ROOT):
    root = Path(root)
    missing = [f for f in frozen_files(root) if not (root / f).exists()]
    if missing:
        raise RuntimeError(f"missing: {', '.join(missing)}")
    return {"files": {f: fp(root / f) for f in frozen_files(root)},
            "packages": {p: importlib.import_module(p).__version__ for p in PACKAGES},
            "scenario_dir": sorted(p.name for p in (root / "data" / "stress_scenarios").iterdir())}


def differences(spec, now):
    diff = [f"changed: {f}" for f, h in spec["files"].items() if now["files"].get(f) != h]
    diff += [f"not in the spec: {f}" for f in now["files"] if f not in spec["files"]]
    diff += [f"package {p} {v} -> {now['packages'].get(p)}" for p, v in spec["packages"].items()
             if now["packages"].get(p) != v]
    extra = sorted(set(now["scenario_dir"]) - {f"{s}.json" for s in SCENARIOS})
    if extra:
        diff.append(f"other files in data/stress_scenarios/: {', '.join(extra)}")
    return diff


def check_stress_spec(root=REPO_ROOT, spec_path=SPEC, environment=True):
    """Refuses (RuntimeError) unless everything matches the spec. Called before every Phase 4 run."""
    if not Path(spec_path).exists():
        raise RuntimeError("models/stress_test_spec.json is missing: the C6 freeze has not been done")
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    diff = differences(spec, compute(root))
    if diff:
        raise RuntimeError("Phase 4 differs from its freeze (models/stress_test_spec.json): " + "; ".join(diff))
    if environment and not _CHECKED:
        from freeze_environment import check_environment_spec
        check_environment_spec()
        _CHECKED.append(True)
    return spec


# ------------------------------------------------------------------------------------------ before writing
def git(*args):
    try:
        r = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError(f"git {' '.join(args)} failed ({e}); run this from Git Bash in the repository") from None
    return r.stdout


def preconditions():
    """[(check, detail)]; raises on the first failure."""
    out = []
    from agents import check_agents_spec
    from freeze_environment import check_environment_spec
    from scenarios import read_scenario
    import run_matrix as R
    check_environment_spec()
    for run in range(1, 13):
        check_agents_spec(run)
    out.append(("earlier freezes", "environment spec and all 12 agents check"))
    names = sorted(p.stem for p in (REPO_ROOT / "data" / "stress_scenarios").iterdir())
    if names != SCENARIOS:
        raise RuntimeError(f"data/stress_scenarios/ holds {names}, not the 13 expected files")
    with open(REPO_ROOT / "results" / "tables" / "p4_bridge_static.csv", newline="", encoding="utf-8") as f:
        bridge = {r["scenario"]: r["scenario_fingerprint"] for r in csv.DictReader(f)}
    for s in SCENARIOS:
        spec, h = read_scenario(REPO_ROOT / "data" / "stress_scenarios" / f"{s}.json")
        if spec["seed_id"] != 4:
            raise RuntimeError(f"{s}: seed_id {spec['seed_id']}, not 4")
        if s in bridge and not h.startswith(bridge[s]):
            raise RuntimeError(f"{s}: not the file the C1 bridge used")
    out.append(("scenarios", f"13 files, seed_id 4; the {len(bridge)} used by the C1 bridge are unchanged"))
    jobs = R.table_rows()
    out.append(("run table", f"{len(jobs)} rows, {sum(j['books'] for j in jobs):,} books, equal to settings_map"))
    doc = (REPO_ROOT / "docs" / "stress_test_protocol.md").read_text(encoding="utf-8")
    for mark in ("**Amendment 2 ", "**C4 — runner", "**C5 — prediction note", "**C6 — freeze"):
        if mark not in doc:
            raise RuntimeError(f"the protocol lacks {mark.strip('*')}")
    out.append(("protocol", "amendment 2 and the C4, C5, C6 step notes present"))
    done = [p for p in (REPO_ROOT / "results" / "stress_tests").rglob("*") if p.is_file()] \
        if (REPO_ROOT / "results" / "stress_tests").exists() else []
    if done:
        raise RuntimeError(f"Phase 4 results already exist ({done[0].relative_to(REPO_ROOT).as_posix()})")
    out.append(("no results", "results/stress_tests/ is empty: no policy has been run on a Phase 4 scenario"))
    dirty = [line[3:].strip().strip('"') for line in git("status", "--porcelain", "--untracked-files=all").splitlines()]
    dirty = [d for d in dirty if d not in C6_FILES and not d.endswith((".pyc", "/")) and "__pycache__" not in d]
    if dirty:
        raise RuntimeError(f"commit everything before the freeze; uncommitted: {', '.join(dirty[:5])}")
    head = git("rev-parse", "HEAD").strip()
    out.append(("git", f"nothing uncommitted apart from the C6 files; commit {head[:10]}"))
    return out, head


def write():
    if SPEC.exists():
        raise RuntimeError("models/stress_test_spec.json already exists; it is never overwritten")
    checks, head = preconditions()
    for name, detail in checks:
        print(f"  PASS  {name}: {detail}")
    now = compute()
    spec = {"frozen_on": datetime.date.today().isoformat(), "commit_before_freeze": head,
            "note": "Phase 4 C6: what every Phase 4 run must come from. Do not edit; a change needs a dated "
                    "amendment (docs/stress_test_protocol.md §12) and a new freeze.",
            "files": now["files"], "packages": now["packages"]}
    SPEC.write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8")
    check_stress_spec()
    print(f"  wrote models/stress_test_spec.json: {len(now['files'])} files; "
          + ", ".join(f"{k} {v}" for k, v in now["packages"].items()))


def self_test():
    """The check notices every kind of change (on a temporary copy of the frozen files)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for f in frozen_files():
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO_ROOT / f, root / f)
        spec = {"files": compute(root)["files"], "packages": compute(root)["packages"]}
        path = root / "spec.json"
        path.write_text(json.dumps(spec), encoding="utf-8")
        check_stress_spec(root, path, environment=False)
        lf = root / "data/stress_scenarios/p4_covid2021.json"
        lf.write_bytes(lf.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        check_stress_spec(root, path, environment=False)                     # line endings do not matter
        cases = {
            "a scenario value": lambda: lf.write_bytes(lf.read_bytes().replace(b"1.1163", b"1.1164", 1)),
            "a line of code": lambda: (root / "src/stress_tests/oracle.py").write_text(
                (root / "src/stress_tests/oracle.py").read_text(encoding="utf-8") + "\n#", encoding="utf-8"),
            "the prediction note": lambda: (root / "docs/phase4_prediction_note.md").write_text("x", encoding="utf-8"),
            "an extra scenario file": lambda: (root / "data/stress_scenarios/p4_new.json").write_text("{}", encoding="utf-8"),
            "a missing table": lambda: (root / "results/tables/p4_run_table.csv").unlink(),
            "the agents spec": lambda: (root / "models/agents_spec.json").write_text("{}", encoding="utf-8"),
            "a package version": lambda: path.write_text(json.dumps(
                {**spec, "packages": {**spec["packages"], "numpy": "0.0"}}), encoding="utf-8")}
        for label, change in cases.items():
            keep = {f: (root / f).read_bytes() for f in frozen_files()}
            keep_spec = path.read_bytes()
            change()
            try:
                check_stress_spec(root, path, environment=False)
                raise AssertionError(f"a change of {label} was not noticed")
            except RuntimeError:
                pass
            for f, b in keep.items():
                (root / f).write_bytes(b)
            (root / "data/stress_scenarios/p4_new.json").unlink(missing_ok=True)
            path.write_bytes(keep_spec)
            check_stress_spec(root, path, environment=False)
        print(f"  test 1: the check notices a change of {', '.join(cases)}; it ignores line endings")
    if SPEC.exists():
        print("  test 2: skipped, the freeze exists (preconditions are checked only before it)")
    else:
        checks, _ = preconditions()
        print("  test 2: the freeze would be accepted now:")
        for name, detail in checks:
            print(f"          {name}: {detail}")


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    for name in ("test", "write", "check"):
        mode.add_argument(f"--{name}", action="store_true")
    args = ap.parse_args()
    if args.test:
        print("C6 freeze checks (writes nothing):", flush=True)
        self_test()
        print("C6 self-check: PASS")
    elif args.write:
        print("C6 freeze of Phase 4:", flush=True)
        write()
        print("C6 FREEZE: DONE")
    else:
        spec = check_stress_spec()
        print(f"Phase 4 matches its freeze of {spec['frozen_on']} ({len(spec['files'])} files, "
              f"commit {spec['commit_before_freeze'][:10]}); the environment spec checks")
        print("C6 check: PASS")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as err:
        sys.exit(f"STOPPED: {err}")
