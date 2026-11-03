"""
G1 -- Phase 2 reproducibility check: rerun every Phase 2 script and confirm identical outputs.

    python src/baseline/run_phase2.py

NOTHING IS DELETED. The script
  1. checks that all 25 Phase 2 outputs exist and fingerprints them (SHA-256);
  2. copies them to a backup folder OUTSIDE the repository (../phase2_g1_backup_<date-time>/),
     so the committed versions are kept twice over (git and the backup);
  3. runs the 20 Phase 2 scripts in order from the repository root, with the same Python, and
     stops at the first script that fails;
  4. confirms every output was rewritten by this run (a script that silently skipped writing
     would otherwise pass), and fingerprints the outputs again;
  5. compares before and after: every output must be byte-identical;
  6. writes results/phase2_manifest.sha256 (one line per output) for later phases;
  7. shows `git status` for the outputs.
If anything differs, the backup and git hold the committed versions; restore one file with
`git checkout -- <path>`.

Fingerprints: text files (.csv, .json) with line endings normalised to LF (as in C7), so a
Windows checkout cannot change them; figures (.png) byte for byte.
Decisions (3 Nov 2026): one runner script; nothing deleted (rerun overwrites in place, with a
backup first); pass = all 25 outputs identical, figures included; manifest saved for Phase 3+.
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
    "assumptions.py",              # A1-A6 checks
    "mortality_input.py",          # B1
    "life_functions.py",           # B2-B6
    "check_life_functions.py",     # B7-B8
    "static_premium.py",           # C1  -> static_premium_grid.csv
    "check_premium_grid.py",       # C2
    "cohort_vs_period.py",         # C3
    "improvement_sensitivity.py",  # C4
    "premium_figures.py",          # C6  (reads C3, C4)
    "freeze_baseline.py",          # C7  -> models/static_baseline.json (reads C1)
    "reserves.py",                 # D1-D3
    "portfolio_cashflows.py",      # D4
    "reserve_figures.py",          # D5  (reads D1)
    "static_failure_check.py",     # E1  (reads C7)
    "check_static_failure.py",     # E2  (reads E1)
    "first_order_bound.py",        # E3
    "shortfall_path.py",           # E4
    "loss_distribution.py",        # F1
    "monte_carlo_check.py",        # F2
    "ruin_table.py",               # F3
]

TABLES = ["static_premium_grid", "cohort_vs_period_premium", "improvement_sensitivity", "reserves",
          "negative_reserve_scan", "expected_cashflows", "static_failure_L_theta", "static_failure_channels",
          "first_order_bound", "shortfall_path", "loss_variance", "portfolio_noise", "shock_vs_noise",
          "monte_carlo_check", "ruin_no_shock", "capital_no_shock"]
FIGURES = ["premium_by_age_alpha", "premium_cohort_vs_period", "premium_improvement_sensitivity",
           "reserve_paths_grid", "reserve_by_alpha", "reserve_negative_example", "first_order_bound",
           "shortfall_path"]
OUTPUTS = ([f"results/tables/{t}.csv" for t in TABLES] + [f"results/figures/{f}.png" for f in FIGURES]
           + ["models/static_baseline.json"])
MANIFEST = "results/phase2_manifest.sha256"


def fingerprint(path):
    data = path.read_bytes()
    if path.suffix in (".csv", ".json"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def fingerprints():
    return {rel: fingerprint(REPO_ROOT / rel) for rel in OUTPUTS}


def backup():
    dest = REPO_ROOT.parent / f"phase2_g1_backup_{datetime.now():%Y%m%d_%H%M%S}"
    for rel in OUTPUTS:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, target)
    return dest


def run_scripts():
    for k, name in enumerate(SCRIPTS, 1):
        t0 = time.time()
        res = subprocess.run([sys.executable, str(Path("src") / "baseline" / name)], cwd=REPO_ROOT,
                             capture_output=True, text=True, encoding="utf-8", errors="replace",
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"})   # safe output on Windows
        last = (res.stdout.strip().splitlines() or [""])[-1]
        if res.returncode != 0:
            print(f"  [{k:2}/{len(SCRIPTS)}] {name}: FAILED (exit {res.returncode})")
            print("\n".join("      " + s for s in (res.stdout + res.stderr).strip().splitlines()[-15:]))
            return False
        print(f"  [{k:2}/{len(SCRIPTS)}] {name:<28} {time.time() - t0:5.1f}s  {last}")
    return True


def git_status():
    try:
        res = subprocess.run(["git", "status", "--porcelain", "--", *OUTPUTS, MANIFEST], cwd=REPO_ROOT,
                             capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return res.stdout.strip() if res.returncode == 0 else None


if __name__ == "__main__":
    print("G1 Phase 2 reproducibility check (nothing is deleted):")
    missing = [rel for rel in OUTPUTS if not (REPO_ROOT / rel).is_file()]
    if missing:
        sys.exit("  missing outputs (run the step that makes them first): " + ", ".join(missing))
    before = fingerprints()
    dest = backup()
    print(f"  {len(OUTPUTS)} outputs fingerprinted and backed up to {dest}")
    start = time.time() - 1
    if not run_scripts():
        sys.exit("G1: STOPPED -- a script failed; outputs before it are unchanged in the backup and in git")
    stale = [rel for rel in OUTPUTS if (REPO_ROOT / rel).stat().st_mtime < start]
    if stale:
        sys.exit("G1: FAIL -- not rewritten by this run: " + ", ".join(stale))
    after = fingerprints()
    changed = [rel for rel in OUTPUTS if before[rel] != after[rel]]
    print(f"  all {len(OUTPUTS)} outputs rewritten by this run")
    with open(REPO_ROOT / MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{after[rel]}  {rel}\n" for rel in OUTPUTS)
    print(f"  written: {MANIFEST} ({len(OUTPUTS)} lines)")
    status = git_status()
    if status is None:
        print("  git status: not available here")
    else:
        print("  git status of the outputs: " + ("clean" if not status else "\n" + status))
    if changed:
        print("  DIFFERENT from before the rerun:")
        print("\n".join("    " + rel for rel in changed))
        sys.exit("G1: FAIL -- investigate before tagging (committed versions are in git and the backup)")
    print(f"  identical: all {len(OUTPUTS)} outputs (16 tables, 8 figures, static_baseline.json) byte-identical "
          f"after the rerun")
    print("G1 Phase 2 reproducibility check: PASS")
