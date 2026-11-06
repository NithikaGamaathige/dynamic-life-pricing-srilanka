"""
Phase 3b F2 -- reproducibility check: re-run every Phase 3b check on the frozen agents and confirm
identical outputs. Nothing is retrained and NOTHING IS DELETED.

    python src/agents/run_phase3b.py        (about 45-60 minutes on the laptop; progress is printed)

  1. checks the frozen environment (models/environment_spec.json) and the frozen agents
     (models/agents_spec.json) and stops if either differs;
  2. fingerprints the 7 Phase 3b result tables and copies them to a backup folder OUTSIDE the
     repository (../phase3b_f2_backup_<date-time>/);
  3. re-runs, in order: the run table (B1), the budget rule on made-up curves (B3), the training
     script and determinism with tiny runs in a temporary folder (B2, B4), the scoring of run 1's 20
     checkpoints and the budget rule (C2), the pathology check and diagnostics (E1, E3), the P3
     diagnosis (E2), and the agents-spec check (F1);
  4. requires the recorded outcome where one is expected: B = 716,800 at C2, and exactly the
     recorded P3 trigger (runs 5 and 12) at E1, whose script stops with exit code 1 by design;
  5. requires every result table to be rewritten by this run and byte-identical to before;
  6. writes results/phase3b_manifest.sha256 and shows `git status` for those files.
Not re-run: the training itself (hours; B4 shows training is deterministic on this machine, and
the agents are kept and frozen). Not compared: the TensorBoard-based training curves (the logs are
not in git) and the figures.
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
STEPS = [  # (label, script args, required text in the output, allowed exit codes)
    ("B1 run table", ["runs.py"], "B1 run table: PASS", (0,)),
    ("B3 budget rule", ["validate.py"], "B3 budget rule and validation scorer: PASS", (0,)),
    ("B2/B4 training and determinism", ["check_training.py"], "B2-B4 training checks: PASS", (0,)),
    ("C2 learning curve and budget", ["validate.py", "--run", "1"], "budget rule: B = 716,800 steps", (0,)),
    ("E1/E3 pathology and diagnostics", ["after_training.py"], "PATHOLOGY TRIGGERED for: run 5 (P3), run 12 (P3)", (1,)),
    ("E2 P3 diagnosis", ["diagnose_p3.py"], "P3 diagnosis: DONE", (0,)),
    ("F1 agents spec", ["freeze_agents.py"], "Phase 3b F1 agents spec: PASS", (0,)),
]
TABLES = ["learning_curve_run01", "pathology_report", "training_diagnostics", "p3_diagnosis_sweeps",
          "p3_diagnosis_fit", "p3_diagnosis_event_study", "p3_diagnosis_inputs"]
OUTPUTS = [f"results/tables/{t}.csv" for t in TABLES]
FROZEN = ["models/environment_spec.json", "models/agents_spec.json"]
MANIFEST = "results/phase3b_manifest.sha256"


def fingerprint(path):
    data = path.read_bytes()
    if path.suffix in (".csv", ".json"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def main():
    print("Phase 3b F2 reproducibility check (nothing retrained, nothing deleted):")
    sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
    sys.path.insert(0, str(REPO_ROOT / "src" / "agents"))
    from freeze_environment import check_environment_spec
    from agents import check_agents_spec
    from runs import RUNS
    check_environment_spec()
    for run in RUNS.values():
        check_agents_spec(run.run)
    print("  frozen environment and all 12 frozen agents match their specs")
    files = OUTPUTS + FROZEN
    missing = [f for f in files if not (REPO_ROOT / f).is_file()]
    if missing:
        sys.exit("  missing: " + ", ".join(missing))
    before = {f: fingerprint(REPO_ROOT / f) for f in files}
    dest = REPO_ROOT.parent / f"phase3b_f2_backup_{datetime.now():%Y%m%d_%H%M%S}"
    for f in files:
        (dest / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / f, dest / f)
    print(f"  {len(OUTPUTS)} result tables and {len(FROZEN)} specs fingerprinted and backed up to {dest}")
    start, total = time.time() - 1, time.time()
    for k, (label, args, need, codes) in enumerate(STEPS, 1):
        t0 = time.time()
        print(f"  [{k}/{len(STEPS)}] {label:<34} running ...", end="\r", flush=True)
        res = subprocess.run([sys.executable, str(Path("src") / "agents" / args[0]), *args[1:]], cwd=REPO_ROOT,
                             capture_output=True, text=True, encoding="utf-8", errors="replace",
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        ok = res.returncode in codes and need in res.stdout
        print(f"  [{k}/{len(STEPS)}] {label:<34} {time.time() - t0:7.1f}s  {'as recorded' if ok else 'FAILED'}          ")
        if not ok:
            print("\n".join("      " + s for s in (res.stdout + res.stderr).strip().splitlines()[-15:]))
            sys.exit(f"Phase 3b F2: STOPPED at {label} (expected exit {codes} and the text: {need!r})")
    print(f"  all {len(STEPS)} steps reproduced their recorded outcome in {(time.time() - total) / 60:.0f} min")
    stale = [f for f in OUTPUTS if (REPO_ROOT / f).stat().st_mtime < start]
    if stale:
        sys.exit("Phase 3b F2: FAIL -- not rewritten by this run: " + ", ".join(stale))
    after = {f: fingerprint(REPO_ROOT / f) for f in files}
    with open(REPO_ROOT / MANIFEST, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(f"{after[f]}  {f}\n" for f in files)
    print(f"  written: {MANIFEST} ({len(files)} lines)")
    try:
        g = subprocess.run(["git", "status", "--porcelain", "--", *files, MANIFEST], cwd=REPO_ROOT,
                           capture_output=True, text=True)
        st = g.stdout.strip()
        print("  git status of these files: " + ("not available here" if g.returncode else ("clean" if not st else "\n" + st)))
    except FileNotFoundError:
        print("  git status of these files: not available here")
    changed = [f for f in files if before[f] != after[f]]
    if changed:
        print("  DIFFERENT from before the rerun:\n" + "\n".join("    " + f for f in changed))
        sys.exit("Phase 3b F2: FAIL -- investigate before tagging (the committed versions are in git and the backup)")
    print(f"  identical: all {len(OUTPUTS)} result tables byte-identical after the rerun; both specs unchanged")
    print("Phase 3b F2 reproducibility check: PASS")


if __name__ == "__main__":
    main()
