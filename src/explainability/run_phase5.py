"""
Phase 5 G1 -- reproducibility check (docs/explainability_protocol.md §8, last step).

    python src/explainability/run_phase5.py --test                       checks of this script (seconds)
    python src/explainability/run_phase5.py --quick                      everything except the macro-blind rerun and
                                                                         the SHAP values (about 15 minutes)
    python src/explainability/run_phase5.py --full --workers 8           THE CHECK: everything (overnight)
    python src/explainability/run_phase5.py --full --workers 8 --resume FOLDER     continues a stopped check

Nothing in the repository is changed or deleted. The repository is copied to ../phase5_G_<date_time>/repo WITHOUT any
Phase 5 result; every step is run again in the copy; every rebuilt file is compared with the committed one:
text and .csv.gz files byte for byte (line endings of text files ignored), .npz files by content, figures byte for
byte. Only a full check that passes writes results/phase5_manifest.sha256 (never overwritten with other content).

--quick copies the committed macro-blind and SHAP files into the copy instead of recomputing them, so it does
NOT show that those two can be reproduced. It writes no manifest.
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "results/phase5_manifest.sha256"
MARKER = "PHASE5_REPRODUCIBILITY_COPY.txt"
HERE = "src/explainability"
BUILT = [f"results/explainability/p5_{n}.npz" for n in (
    "states_main", "states_run12", "training_states", "reference_main", "reference_training", "reference_run12")] + [
    f"results/tables/p5_{n}.csv" for n in (
        "state_counts", "replay_check", "training_range", "coverage", "reference_groups")]
TABLES = [f"results/tables/p5_{n}.csv" for n in (
    "sweep_shares_main", "sweep_shares_run12", "sweep_curves_main", "sweep_curves_run12", "sweep_by_year_main",
    "sweep_by_year_run12", "h3_verdict", "macro_m1", "macro_m2", "macro_m3", "macro_blind", "shap_importance",
    "shap_agreement", "shap_direction", "examples", "j16")]
SWEEP_STATES = [f"results/explainability/p5_sweeps_by_state_{n}.npz" for n in ("main", "run12")]
FIGURES = [f"results/figures/p5_{n}.png" for n in (
    "F1_h3_sweeps", "F2_macro", "F3_shap_importance", "F4_examples_seed5", "F5_examples_all")]
SCENARIOS = ("p4_control", "p4_covid2021", "p4_crisis2022", "p4_easter2019", "p4_combined", "p4_fast_improvement")
BLIND = [f"results/explainability/macro_blind/run_{r:02d}_{s}.csv.gz" for r in range(1, 6) for s in SCENARIOS]
SHAP = [f"results/explainability/shap/{g}_run_{r:02d}_{s}.npz" for g, runs in (
    ("main", range(1, 6)), ("training", range(1, 6)), ("run12", (12,))) for r in runs for s in SCENARIOS]
LONG = BLIND + SHAP
ALL = BUILT + SWEEP_STATES + TABLES + FIGURES + LONG
FROZEN = ["models/explainability_spec.json", "models/stress_test_spec.json", "models/agents_spec.json",
          "models/environment_spec.json"]

# (label, script, arguments, text that must appear in the output, stream the output)
BUILD = [("B2 set of decisions", "state_set.py", ["--build"], "B2 build: PASS", False),
         ("B1 replay of the Phase 4 premiums", "policy_fn.py", ["--replay"], "B1 replay: PASS", False),
         ("B3 training range", "training_range.py", ["--build"], "B3 build: PASS", False),
         ("B4 reference groups", "reference_groups.py", ["--build"], "B4 build: PASS", False)]
SELF_TESTS = [("B6 freeze check in the copy", "freeze_phase5.py", ["--check"], "B6 check: PASS", False)] + [
    (f"self-test {n}", f"{n}.py", ["--test"], "test: PASS", False) for n in (
        "policy_fn", "sweeps", "macro_test", "macro_blind", "shap_values", "shap_analysis", "examples", "j16_test")]


def results_steps(workers, full):
    w = ["--workers", str(workers)]
    return [("C  H3 sweeps", "sweeps.py", ["--go"], "Stage C: DONE", False),
            ("D1-D3 macro test", "macro_test.py", ["--go"], "Stage D1-D3: DONE", False),
            ("D4 macro-blind rerun", "macro_blind.py", ["--go", *w], "Stage D4: DONE", full),
            ("E1/E3 SHAP values", "shap_values.py", ["--go", *w], "Stage E1/E3: DONE", full),
            ("E1-E2 checks of the SHAP values", "shap_values.py", ["--check"], "Stage E1-E2: PASS", False),
            ("E4-E6 importance and direction", "shap_analysis.py", ["--run"], "Stage E4-E6: DONE", False),
            ("E7 worked examples", "examples.py", ["--run"], "Stage E7: DONE", False),
            ("E8 J16 test", "j16_test.py", ["--run"], "Stage E8: DONE", False),
            ("figures", "figures.py", ["--run"], "Phase 5 figures: DONE", False)]


class Fail(Exception):
    pass


# ------------------------------------------------------------------------------------------ helpers
def lf(path):
    return Path(path).read_bytes().replace(b"\r\n", b"\n")


def is_text(path):
    return Path(path).suffix in (".csv", ".json", ".md")


def fingerprint(path):
    return hashlib.sha256(lf(path) if is_text(path) else Path(path).read_bytes()).hexdigest()


def same(a, b):
    """True if two result files hold the same content."""
    a, b = Path(a), Path(b)
    if not a.is_file() or not b.is_file():
        return False
    if a.suffix != ".npz":
        return lf(a) == lf(b) if is_text(a) else a.read_bytes() == b.read_bytes()
    with np.load(a) as x, np.load(b) as y:
        return sorted(x.files) == sorted(y.files) and all(
            x[k].dtype == y[k].dtype and np.array_equal(x[k], y[k]) for k in x.files)


def largest_gap(a, b):
    """For the report when an .npz differs: largest absolute difference, or None if not comparable."""
    try:
        with np.load(a) as x, np.load(b) as y:
            return max(float(np.abs(x[k].astype(float) - y[k].astype(float)).max()) for k in x.files
                       if x[k].dtype.kind in "fiu" and x[k].size)
    except (ValueError, KeyError, OSError):
        return None


def compare(root, copy, files, label):
    bad = [f for f in files if not same(Path(root) / f, Path(copy) / f)]
    if bad:
        for f in bad[:10]:
            g = largest_gap(Path(root) / f, Path(copy) / f) if f.endswith(".npz") else None
            print(f"      differs: {f}" + ("" if g is None else f" (largest difference {g:.1e})"))
        raise Fail(f"{label}: {len(bad)} of {len(files)} files differ from the committed ones")
    print(f"  identical: {label} ({len(files)} files)", flush=True)


def run_script(copy, step, k, n):
    label, script, args, need, stream = step
    t0 = time.time()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    cmd = [sys.executable, str(Path(HERE) / script), *args]
    if stream:
        print(f"  [{k}/{n}] {label}:", flush=True)
        lines = []
        with subprocess.Popen(cmd, cwd=copy, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace") as p:
            try:
                for line in p.stdout:
                    lines.append(line)
                    if line.lstrip().startswith("[") or "already finished" in line:
                        print("      " + line.strip(), flush=True)
            except KeyboardInterrupt:
                p.wait()
                raise
        code, text = p.returncode, "".join(lines)
    else:
        print(f"  [{k}/{n}] {label:<40} running ...", end="\r", flush=True)
        r = subprocess.run(cmd, cwd=copy, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        code, text = r.returncode, r.stdout + r.stderr
    ok = code == 0 and need in text
    print(f"  [{k}/{n}] {label:<40} {time.time() - t0:8.0f} s  {'PASS' if ok else 'FAILED'}        ", flush=True)
    if not ok:
        print("\n".join("      " + s for s in text.strip().splitlines()[-15:]))
        raise Fail(f"{label}: expected exit 0 and the text {need!r}")


def is_result(rel):
    return rel.startswith("results/explainability/") or rel == MANIFEST or (
        rel.startswith(("results/tables/p5_", "results/figures/p5_")))


def ignore_for_copy(root):
    root = Path(root).resolve()

    def ignore(folder, names):
        rel = Path(folder).resolve().relative_to(root).as_posix()
        out = {n for n in names if n in ("__pycache__", ".pytest_cache", ".ipynb_checkpoints")}
        if rel == ".":
            return out | {n for n in names if n in (".git", ".venv", "venv", "logs", "runs", "tensorboard")}
        return out | {n for n in names if is_result(f"{rel}/{n}") or f"{rel}/{n}" == "results/explainability"}
    return ignore


def make_copy(src, dest):
    shutil.copytree(src, dest, ignore=ignore_for_copy(src))
    left = [f for f in ALL if (Path(dest) / f).exists()]
    if left:
        raise Fail(f"the copy still holds {left[0]}")
    (Path(dest) / MARKER).write_text(f"copy of {Path(src).resolve()} made {datetime.now().isoformat()}\n",
                                     encoding="utf-8")


def unexpected(root):
    """Phase 5 result files that this script does not know (they would not be checked)."""
    found = [p.relative_to(root).as_posix() for d in ("explainability", "tables", "figures")
             for p in (Path(root) / "results" / d).rglob("*") if p.is_file()]
    return sorted(f for f in found if is_result(f) and f not in ALL and not f.endswith(".gitkeep"))


def write_manifest(root):
    text = "".join(f"{fingerprint(Path(root) / f)}  {f}\n" for f in FROZEN + ALL)
    target = Path(root) / MANIFEST
    if target.exists():
        if lf(target).decode("utf-8") == text:
            return "already there, identical"
        raise Fail(f"{MANIFEST} exists with other content; it was not overwritten")
    target.write_bytes(text.encode("utf-8"))
    return "written"


# ------------------------------------------------------------------------------------------ the check
def check(full, workers, resume):
    t_all = time.time()
    print(f"Phase 5 G1 reproducibility check ({'full' if full else 'quick'}; nothing in the repository is changed):")
    print("Step 1 - the repository, read-only:")
    missing, extra = [f for f in ALL + FROZEN if not (REPO_ROOT / f).is_file()], unexpected(REPO_ROOT)
    if missing:
        raise Fail(f"{len(missing)} result files are missing, first: {missing[0]}")
    if extra:
        raise Fail(f"{len(extra)} Phase 5 files are not known to this script, first: {extra[0]}")
    print(f"  all {len(ALL)} Phase 5 result files are present, and no unknown ones")
    run_script(REPO_ROOT, ("B6 freeze check", "freeze_phase5.py", ["--check"], "B6 check: PASS", False), 1, 1)

    if resume:
        copy = Path(resume).expanduser().resolve()
        copy = copy if (copy / MARKER).exists() else copy / "repo"
        if not (copy / MARKER).exists():
            raise Fail(f"{resume} is not a copy made by this script")
        print(f"Step 2 - continuing in {copy.parent}")
    else:
        copy = REPO_ROOT.parent / f"phase5_G_{datetime.now():%Y%m%d_%H%M%S}" / "repo"
        print(f"Step 2 - copying the repository to {copy.parent} ...", flush=True)
        make_copy(REPO_ROOT, copy)
        print("  copied, without any Phase 5 result")
    print(f"  if this check is stopped, continue it with:  --resume \"{copy.parent.as_posix()}\"")

    print("Step 3 - decisions, training range and reference groups, built again:")
    for k, step in enumerate(BUILD, 1):
        run_script(copy, step, k, len(BUILD))
    compare(REPO_ROOT, copy, BUILT, "stage B files")
    for f in BUILT:                                                       # the freeze also wants the same bytes
        if f.endswith(".npz") and fingerprint(REPO_ROOT / f) != fingerprint(copy / f):
            shutil.copyfile(REPO_ROOT / f, copy / f)
            print(f"  note: {f} has the same content but another compression; the committed file is used from here")
    for k, step in enumerate(SELF_TESTS, 1):
        run_script(copy, step, k, len(SELF_TESTS))

    if not full:
        for f in LONG:
            (copy / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO_ROOT / f, copy / f)
        print(f"  quick mode: the {len(LONG)} macro-blind and SHAP files are copied, NOT recomputed")
    print("Step 4 - every result again:", flush=True)
    steps = results_steps(workers, full)
    for k, step in enumerate(steps, 1):
        run_script(copy, step, k, len(steps))

    print("Step 5 - comparing with the committed results:")
    compare(REPO_ROOT, copy, SWEEP_STATES + TABLES, "sweep, macro, SHAP, example and J16 results")
    if full:
        compare(REPO_ROOT, copy, BLIND, "macro-blind rerun, 300,000 books")
        compare(REPO_ROOT, copy, SHAP, "SHAP values, 250,332 explanations")
    compare(REPO_ROOT, copy, FIGURES, "figures")
    if unexpected(copy):
        raise Fail(f"the copy made a file that the repository does not have: {unexpected(copy)[0]}")
    minutes = (time.time() - t_all) / 60
    if not full:
        print(f"Phase 5 G1 quick check: PASS ({minutes:.0f} min). No manifest is written; the full check is --full")
        return
    print(f"Step 6 - {MANIFEST}: {write_manifest(REPO_ROOT)}")
    print(f"Phase 5 G1 full check: PASS ({minutes:.0f} min in this session). The copy is kept in {copy.parent}")


# ------------------------------------------------------------------------------------------ self-test
def test():
    assert len(ALL) == len(set(ALL)) == 11 + 2 + 16 + 5 + 30 + 66
    others = ["src/x.py", "results/tables/p4_run_table.csv", "results/figures/p4_X.png",
              "results/stress_tests/run_log.csv"]
    xy = np.array(["x", "y"])
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "a", Path(tmp) / "b"
        for f in ALL + FROZEN + others + [".git/config"]:
            p = a / f
            p.parent.mkdir(parents=True, exist_ok=True)
            if f.endswith(".npz"):
                np.savez_compressed(p, phi=np.arange(6.0), names=xy)
            else:
                p.write_bytes(f"{f}\n1,2\n".encode())
        make_copy(a, b)
        kept = sorted(p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file())
        assert kept == sorted([*FROZEN, *others, MARKER])
        for f in ALL:
            (b / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(a / f, b / f)
        quiet = open(os.devnull, "w")
        out, sys.stdout = sys.stdout, quiet

        def differs(f, change):
            old = (b / f).read_bytes()
            change(b / f)
            try:
                compare(a, b, ALL, "all")
                return False
            except Fail:
                return True
            finally:
                (b / f).write_bytes(old)
        try:
            compare(a, b, ALL, "all")
            found = [differs(TABLES[0], lambda p: p.write_bytes(p.read_bytes() + b"3\n")),
                     differs(SHAP[5], lambda p: np.savez_compressed(p, phi=np.arange(6.0) + 1e-15, names=xy)),
                     differs(SHAP[5], lambda p: np.savez_compressed(p, phi=np.arange(6.0))),
                     differs(BLIND[3], lambda p: p.write_bytes(b"x")),
                     differs(FIGURES[1], lambda p: p.write_bytes(b"x")),
                     differs(BUILT[0], lambda p: p.unlink())]
            fine = [differs(TABLES[0], lambda p: p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))),
                    differs(SHAP[5], lambda p: np.savez(p, phi=np.arange(6.0), names=xy))]
        finally:
            sys.stdout = out
            quiet.close()
        assert all(found) and not any(fine)
        assert unexpected(a) == []
        (a / "results/tables/p5_new.csv").write_text("x")
        assert unexpected(a) == ["results/tables/p5_new.csv"]
        assert write_manifest(a) == "written" and write_manifest(a) == "already there, identical"
        assert len(lf(a / MANIFEST).splitlines()) == len(ALL) + len(FROZEN)
        (a / TABLES[0]).write_bytes(b"changed\n")
        try:
            write_manifest(a)
            raise AssertionError("a different manifest was NOT refused")
        except Fail:
            pass
    print("G1 checks (made-up files in a temporary folder):")
    print("  the copy holds no Phase 5 result and keeps everything else that is needed")
    print("  a changed table, SHAP value (by 1e-15), book file or figure, and a missing file or array, are found")
    print("  line endings of tables and the compression of .npz files do not matter")
    print("  a result file that this script does not know is reported; the manifest is never overwritten")
    print("G1 test: PASS")


def main():
    p = argparse.ArgumentParser(description="Phase 5 G1: reproducibility check")
    g = p.add_mutually_exclusive_group(required=True)
    for k in ("test", "quick", "full"):
        g.add_argument(f"--{k}", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", default=None, help="folder of a stopped full check")
    a = p.parse_args()
    if a.test:
        return test()
    try:
        check(a.full, a.workers, a.resume)
    except Fail as e:
        sys.exit(f"STOPPED: {e}\nNothing in the repository was changed.")


if __name__ == "__main__":
    main()
