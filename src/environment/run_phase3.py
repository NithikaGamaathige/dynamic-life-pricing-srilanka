"""
G2 -- Phase 3 reproducibility check: rerun every Phase 3 check and confirm identical outputs.

    python src/environment/run_phase3.py        (about 1-1.5 hours on a laptop; progress is printed)

NOTHING IS DELETED. The script (modelled on src/baseline/run_phase2.py)
  1. checks that the frozen environment matches models/environment_spec.json (F4) and stops if not;
  2. checks that all 6 Phase 3 result tables exist and fingerprints them (SHA-256), together with
     the frozen files (environment spec and scenario files);
  3. copies them to a backup folder OUTSIDE the repository (../phase3_g2_backup_<date-time>/);
  4. runs the 24 Phase 3 check scripts in order from the repository root, with the same Python,
     and stops at the first script that fails;
  5. confirms every result table was rewritten by this run, and fingerprints everything again;
  6. compares before and after: every result table must be byte-identical, and the frozen files
     unchanged;
  7. writes results/phase3_manifest.sha256 (one line per file) for training and Phase 4;
  8. shows `git status` for those files.
Not run: timing.py (F1), whose output describes the machine, not the environment. plumbing.py (F3)
runs, but its model and log are not tracked and not fingerprinted. If anything differs, the backup
and git hold the committed versions; restore one file with `git checkout -- <path>`.

Fingerprints: text files (.csv, .json) with line endings normalised to LF, as in Phase 2.
"""

import hashlib
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

SCRIPTS = [                                              # run order (dependencies flow downwards)
    "inputs.py",                 # B1
    "capital_by_alpha.py",       # B1a -> capital_by_alpha.csv
    "mortality.py",              # B2
    "shocks.py",                 # B3
    "macro.py",                  # B4
    "claims.py",                 # B5
    "accounts.py",               # B6
    "reward.py",                 # B7
    "observation.py",            # B8
    "insurance_env.py",          # C1-C5
    "check_wiring.py",           # C6
    "bridge_deterministic.py",   # D1-D2
    "check_environment.py",      # D7-D8
    "bridge_monte_carlo.py",     # D3-D4 -> env_bridge_monte_carlo.csv
    "random_trend_check.py",     # D5    -> env_random_trend.csv
    "constant_policies.py",      # D6    -> env_constant_policies.csv
    "scenarios.py",              # E1
    "paired_stats.py",           # E3
    "evaluate.py",               # E2
    "reward_audit.py",           # F2    -> reward_audit_components.csv, reward_audit_generator_cost.csv
    "reward_config.py",          # F2 weights (reads the audit)
    "pathology.py",              # F2 pathology detector
    "plumbing.py",               # F3 (model and log not tracked)
    "freeze_environment.py",     # F4 (verifies the spec; never rewrites it)
]
TABLES = ["capital_by_alpha", "env_bridge_monte_carlo", "env_random_trend", "env_constant_policies",
          "reward_audit_components", "reward_audit_generator_cost"]
OUTPUTS = [f"results/tables/{t}.csv" for t in TABLES]
MANIFEST = "results/phase3_manifest.sha256"


def frozen_files():
    return ["models/environment_spec.json"] + sorted(
        p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "data" / "scenarios").glob("*.json"))


def fingerprint(path):
    data = path.read_bytes()
    if path.suffix in (".csv", ".json"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def fingerprints(files):
    return {rel: fingerprint(REPO_ROOT / rel) for rel in files}


def backup(files):
    dest = REPO_ROOT.parent / f"phase3_g2_backup_{datetime.now():%Y%m%d_%H%M%S}"
    for rel in files:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, target)
    return dest


def run_scripts():
    total = time.time()
    for k, name in enumerate(SCRIPTS, 1):
        t0 = time.time()
        print(f"  [{k:2}/{len(SCRIPTS)}] {name:<26} running ...", end="\r", flush=True)
        res = subprocess.run([sys.executable, str(Path("src") / "environment" / name)], cwd=REPO_ROOT,
                             capture_output=True, text=True, encoding="utf-8", errors="replace",
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        last = (res.stdout.strip().splitlines() or [""])[-1]
        if res.returncode != 0:
            print(f"  [{k:2}/{len(SCRIPTS)}] {name}: FAILED (exit {res.returncode})          ")
            print("\n".join("      " + s for s in (res.stdout + res.stderr).strip().splitlines()[-15:]))
            return False
        print(f"  [{k:2}/{len(SCRIPTS)}] {name:<26} {time.time() - t0:7.1f}s  {last}")
    print(f"  all {len(SCRIPTS)} scripts passed in {(time.time() - total) / 60:.0f} min")
    return True


def git_status(files):
    try:
        res = subprocess.run(["git", "status", "--porcelain", "--", *files, MANIFEST], cwd=REPO_ROOT,
                             capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return res.stdout.strip() if res.returncode == 0 else None


def main():
    print("G2 Phase 3 reproducibility check (nothing is deleted):")
    sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
    from freeze_environment import check_environment_spec
    check_environment_spec()
    print("  the environment matches models/environment_spec.json (F4)")
    frozen = frozen_files()
    files = OUTPUTS + frozen
    missing = [rel for rel in files if not (REPO_ROOT / rel).is_file()]
    if missing:
        sys.exit("  missing files (run the step that makes them first): " + ", ".join(missing))
    before = fingerprints(files)
    dest = backup(files)
    print(f"  {len(OUTPUTS)} result tables and {len(frozen)} frozen files fingerprinted and backed up to {dest}")
    start = time.time() - 1
    if not run_scripts():
        sys.exit("G2: STOPPED -- a script failed; the files before it are unchanged in the backup and in git")
    stale = [rel for rel in OUTPUTS if (REPO_ROOT / rel).stat().st_mtime < start]
    if stale:
        sys.exit("G2: FAIL -- not rewritten by this run: " + ", ".join(stale))
    after = fingerprints(files)
    changed = [rel for rel in files if before[rel] != after[rel]]
    print(f"  all {len(OUTPUTS)} result tables rewritten by this run")
    with open(REPO_ROOT / MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{after[rel]}  {rel}\n" for rel in files)
    print(f"  written: {MANIFEST} ({len(files)} lines)")
    status = git_status(files)
    if status is None:
        print("  git status: not available here")
    else:
        print("  git status of these files: " + ("clean" if not status else "\n" + status))
    if changed:
        print("  DIFFERENT from before the rerun:")
        print("\n".join("    " + rel for rel in changed))
        sys.exit("G2: FAIL -- investigate before tagging (committed versions are in git and the backup)")
    print(f"  identical: all {len(OUTPUTS)} result tables byte-identical after the rerun; "
          f"the environment spec and {len(frozen) - 1} scenario files unchanged")
    print("G2 Phase 3 reproducibility check: PASS")


if __name__ == "__main__":
    main()
