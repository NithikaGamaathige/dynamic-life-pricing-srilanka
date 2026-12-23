"""
Phase 4 F -- reproducibility check. Every Phase 4 result is produced again in a COPY of the repository
and compared with the committed one. Nothing in the repository is changed or deleted; the only file this
script may add to it is results/phase4_manifest.sha256 (full check, and only if everything matches).

    python src/stress_tests/run_phase4.py --test                  self-checks on made-up files (1-2 minutes)
    python src/stress_tests/run_phase4.py --quick --workers 8     a sample of 27 rows, one per setting and
                                                                  policy kind (about 15-25 minutes); no manifest
    python src/stress_tests/run_phase4.py --full --workers 8      THE CHECK: every row again (about 1.5 h)

  1. In the repository, read-only: the environment, agents and Phase 4 freezes check; run_matrix --verify
     (all 190 rows, fingerprints, pairing); predictions --check (its output is kept for step 6).
  2. The repository is copied to ../phase4_F_<date-time>/repo, without .git, .venv, logs, caches, the
     Phase 4 results (results/stress_tests/) and the E tables (results/tables/p4_E_*.csv).
  3. In the copy, the Phase 4 build scripts run again in order (B1 theta engine, B7/B8 scenario files,
     C1 bridge, C2 run table, C3 oracle, C4 power, C5 predictions table). Every table they write and all
     13 scenario files must equal the committed ones (line endings ignored); if not, the largest relative
     difference is shown. Then the C6 freeze check must pass in the copy, and the C4, C5 and E self-tests
     run.
  4. The rows are run again in the copy, from scratch, with the frozen runner.
  5. Each rerun row must equal the committed row: the per-book file byte for byte (its SHA-256 is also the
     one in run_log.csv), and every array of the path file, compared by content (dtype, shape, values).
  6. Full check only: in the copy, run_matrix --verify; analysis.py --run on the rerun books, whose nine
     p4_E tables must equal the committed ones; predictions --check, whose output must equal step 1's.
  7. Full check only, if everything matched: writes results/phase4_manifest.sha256 (fingerprints of the
     three freezes, the Phase 4 tables, the E tables and run_log.csv) and shows git status. An existing
     manifest with other content is never overwritten.
The copy is kept (it is outside the repository): it holds the evidence. It can be deleted by hand later.
Results agree byte for byte on the machine that made them; on another operating system the last digits
of some numbers may differ (Phases 2-3 agreed to about 12 significant figures across machines).
"""

import argparse
import csv
import gzip
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("baseline", "environment", "agents", "stress_tests"):      # at import: spawned workers need it
    if str(REPO_ROOT / "src" / _sub) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / _sub))

MARKER = ".phase4_F_copy"                     # written in the copy; the inner rerun refuses without it
OUT = "results/stress_tests"
E_TABLES = ["h1", "h2a", "h2b", "h2b_verdict", "shock_vs_control", "ppo_vs_credibility", "cost_beside_margin",
            "rows", "ruin_by_year"]
BUILD_TABLES = ["p4_theta_pop", "p4_scenario_summary", "p4_bridge_static", "p4_bridge_reference",
                "p4_run_table", "p4_power", "p4_predictions"]
FROZEN = ["models/environment_spec.json", "models/agents_spec.json", "models/stress_test_spec.json"]
MANIFEST = "results/phase4_manifest.sha256"
# (label, script and arguments, text the output must hold)
IN_REPO = [("environment, agents and Phase 4 freezes", ["freeze_stress_tests.py", "--check"], "C6 check: PASS"),
           ("all rows finished and consistent", ["run_matrix.py", "--verify"], "D verify: PASS"),
           ("deductive predictions", ["predictions.py", "--check"], "C5/E8 deductive predictions: PASS")]
BUILD = [("B1 theta engine", ["theta_engine.py"], "B1 theta engine: PASS"),
         ("B7/B8 scenario files", ["write_scenarios.py"], "B7/B8: PASS"),
         ("C1 bridge", ["bridge.py"], "C1 bridge: PASS"),
         ("C2 run table", ["settings_map.py"], "C2 settings map: PASS"),
         ("C3 oracle", ["oracle.py"], "C3 oracle: PASS"),
         ("C4 power", ["power.py"], "C4 power: PASS"),
         ("C5 predictions table", ["predictions.py", "--table"], "C5 table: DONE")]
SELF_TESTS = [("C6 freeze check in the copy", ["freeze_stress_tests.py", "--check"], "C6 check: PASS"),
              ("C4 runner self-test", ["run_matrix.py", "--test"], "C4 runner: PASS"),
              ("C5 predictions self-test", ["predictions.py", "--test"], "C5 predictions: PASS"),
              ("E analysis self-test", ["analysis.py", "--test"], "Stage E checks: PASS")]
AFTER = [("all rerun rows consistent", ["run_matrix.py", "--verify"], "D verify: PASS"),
         ("E analysis of the rerun books", ["analysis.py", "--run"], "Stage E analysis: DONE"),
         ("deductive predictions on the rerun books", ["predictions.py", "--check"], "C5/E8 deductive predictions: PASS")]


class Fail(Exception):
    pass


# ------------------------------------------------------------------------------------------ helpers
def lf(path):
    return Path(path).read_bytes().replace(b"\r\n", b"\n")


def fingerprint(path):
    p = Path(path)
    return hashlib.sha256(lf(p) if p.suffix in (".csv", ".json", ".md") else p.read_bytes()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_script(root, args, need, label, k, n):
    t0 = time.time()
    print(f"  [{k}/{n}] {label:<44} running ...", end="\r", flush=True)
    res = subprocess.run([sys.executable, str(Path("src") / "stress_tests" / args[0]), *args[1:]], cwd=root,
                         capture_output=True, text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    ok = res.returncode == 0 and need in res.stdout
    print(f"  [{k}/{n}] {label:<44} {time.time() - t0:7.1f}s  {'PASS' if ok else 'FAILED'}          ")
    if not ok:
        print("\n".join("      " + s for s in (res.stdout + res.stderr).strip().splitlines()[-15:]))
        raise Fail(f"{label}: expected exit 0 and the text {need!r}")
    return res.stdout.replace("\r\n", "\n")


def ignore_for_copy(root):
    root = Path(root).resolve()

    def ignore(folder, names):
        rel = Path(folder).resolve().relative_to(root).as_posix()
        out = {n for n in names if n in ("__pycache__", ".pytest_cache", ".ipynb_checkpoints")}
        if rel == ".":
            out |= {n for n in names if n in (".git", ".venv", "venv", "logs", "runs", "tensorboard")}
        if rel == "results":
            out |= {n for n in names if n in ("stress_tests", Path(MANIFEST).name)}
        if rel == "results/tables":
            out |= {n for n in names if n.startswith("p4_E_") and n.endswith(".csv")}
        return out
    return ignore


def make_copy(src, dest):
    shutil.copytree(src, dest, ignore=ignore_for_copy(src))
    (Path(dest) / MARKER).write_text(f"copy of {Path(src).resolve()} made {datetime.now().isoformat()}\n",
                                     encoding="utf-8")
    return dest


def same_text_files(a_root, b_root, rels):
    """Relative paths whose contents differ (line endings ignored), or are missing on one side."""
    bad = []
    for r in rels:
        a, b = Path(a_root) / r, Path(b_root) / r
        if not a.exists() or not b.exists() or lf(a) != lf(b):
            bad.append(r)
    return bad


def largest_gap(a, b):
    """Largest relative difference between numeric cells of two CSV files of the same shape, or None
    when the files differ in anything but numbers (rows, columns, text)."""
    ra = list(csv.reader(lf(a).decode("utf-8").splitlines()))
    rb = list(csv.reader(lf(b).decode("utf-8").splitlines()))
    if len(ra) != len(rb) or any(len(x) != len(y) for x, y in zip(ra, rb)):
        return None
    gap = 0.0
    for x, y in zip(ra, rb):
        for u, v in zip(x, y):
            if u == v:
                continue
            try:
                fu, fv = float(u), float(v)
            except ValueError:
                return None
            gap = max(gap, abs(fu - fv) / max(abs(fu), abs(fv), 1e-300))
    return gap


def explain(a_root, b_root, bad):
    for r in bad:
        a, b = Path(a_root) / r, Path(b_root) / r
        g = largest_gap(a, b) if r.endswith(".csv") and a.exists() and b.exists() else None
        print(f"      {r}: " + ("missing or not comparable as numbers" if g is None else
                                f"numbers differ, largest relative difference {g:.1e}"))


def npz_equal(a, b):
    import numpy as np
    with np.load(a) as x, np.load(b) as y:
        if sorted(x.files) != sorted(y.files):
            return False
        for k in x.files:
            u, v = x[k], y[k]
            if u.dtype != v.dtype or u.shape != v.shape:
                return False
            if not np.array_equal(u, v, equal_nan=u.dtype.kind == "f"):
                return False
    return True


def compare_rows(names, orig_out, new_out, orig_log):
    """Names of rerun rows that differ from the committed ones (books byte for byte, paths by content)."""
    bad = []
    for name in names:
        ob, nb = Path(orig_out) / "books" / f"{name}.csv.gz", Path(new_out) / "books" / f"{name}.csv.gz"
        op, np_ = Path(orig_out) / "paths" / f"{name}.npz", Path(new_out) / "paths" / f"{name}.npz"
        ok = all(f.exists() for f in (ob, nb, op, np_))
        ok = ok and sha(nb) == sha(ob) == orig_log[name]["books_sha256"]
        ok = ok and sha(op) == orig_log[name]["paths_sha256"] and npz_equal(op, np_)
        if not ok:
            bad.append(name)
    return bad


def read_log(out_dir):
    with open(Path(out_dir) / "run_log.csv", newline="", encoding="utf-8") as f:
        return {r["name"]: r for r in csv.DictReader(f) if r.get("finished")}


def kind(job):
    return "ppo" if job["run"] is not None else job["policy"]


def quick_rows(jobs):
    """One row per (setting, policy kind: static, credibility, oracle, PPO), spread over the setting's
    scenarios: each kind on a different scenario, shock scenarios before the control where possible."""
    out, seen, used = [], set(), set()
    for strict in (True, False):
        for j in jobs:
            key, sc = (j["setting"], kind(j)), Path(j["scenario"]).stem
            if key in seen or (strict and ((j["setting"], sc) in used or sc.startswith("p4_control"))):
                continue
            seen.add(key)
            used.add((j["setting"], sc))
            out.append(j)
    return sorted(out, key=lambda j: j["row"])


def manifest_lines(root):
    files = FROZEN + [f"results/tables/{t}.csv" for t in BUILD_TABLES] \
        + [f"results/tables/p4_E_{t}.csv" for t in E_TABLES] + [f"{OUT}/run_log.csv"]
    missing = [f for f in files if not (Path(root) / f).is_file()]
    if missing:
        raise Fail("missing: " + ", ".join(missing))
    return "".join(f"{fingerprint(Path(root) / f)}  {f}\n" for f in files)


def write_manifest(root):
    text, target = manifest_lines(root), Path(root) / MANIFEST
    if target.exists():
        if lf(target).decode("utf-8") == text:
            return "unchanged"
        raise Fail(f"{MANIFEST} exists with other content; it was not overwritten. Compare it with "
                   "the new fingerprints before deciding anything")
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return "written"


# ------------------------------------------------------------------------------------------ inner rerun
def inner(rows, workers):
    """Runs in the COPY: re-runs the chosen rows with the frozen runner. Refuses anywhere else."""
    if not (REPO_ROOT / MARKER).exists():
        sys.exit("STOPPED: --inner runs only in the copy made by this script (no marker file found)")
    import run_matrix as R
    R.check_frozen_layers()
    R.require_freeze()
    jobs = R.table_rows()
    if rows != "all":
        want = set(rows.split(","))
        jobs = [j for j in jobs if j["name"] in want]
        if len(jobs) != len(want):
            sys.exit("STOPPED: unknown row names")
    R.run_all(jobs, R.OUT_DIR, workers)


# ------------------------------------------------------------------------------------------ the check
def check(full, workers):
    mode = "full" if full else "quick"
    print(f"Phase 4 F reproducibility check ({mode}; nothing in the repository is changed or deleted):")
    t_all = time.time()
    n = len(IN_REPO)
    print("Step 1 - the repository, read-only:")
    repo_pred = None
    for k, (label, args, need) in enumerate(IN_REPO, 1):
        out = run_script(REPO_ROOT, args, need, label, k, n)
        if args[0] == "predictions.py":
            repo_pred = out
    import run_matrix as R
    jobs = R.table_rows()
    orig_log = read_log(REPO_ROOT / OUT)
    chosen = jobs if full else quick_rows(jobs)

    dest = REPO_ROOT.parent / f"phase4_F_{datetime.now():%Y%m%d_%H%M%S}"
    copy = dest / "repo"
    print(f"Step 2 - copying the repository to {dest} ...", flush=True)
    make_copy(REPO_ROOT, copy)
    for gone in [OUT] + [f"results/tables/p4_E_{t}.csv" for t in E_TABLES]:
        if (copy / gone).exists():
            raise Fail(f"the copy still holds {gone}")
    print("  copied (without .git, .venv, logs, results/stress_tests and the E tables)")

    print("Step 3 - the build scripts again, in the copy:")
    for k, (label, args, need) in enumerate(BUILD, 1):
        run_script(copy, args, need, label, k, len(BUILD))
    tables = [f"results/tables/{t}.csv" for t in BUILD_TABLES]
    if not (REPO_ROOT / "results/tables/p4_power.csv").exists():
        tables.remove("results/tables/p4_power.csv")
        print("  note: results/tables/p4_power.csv is not in the repository, so it is not compared")
    scen = sorted(p.name for p in (REPO_ROOT / "data" / "stress_scenarios").iterdir())
    if sorted(p.name for p in (copy / "data" / "stress_scenarios").iterdir()) != scen:
        raise Fail("the copy has other scenario files than the repository")
    bad = same_text_files(REPO_ROOT, copy, tables + [f"data/stress_scenarios/{s}" for s in scen])
    if bad:
        explain(REPO_ROOT, copy, bad)
        raise Fail("rebuilt files differ from the committed ones: " + ", ".join(bad))
    print(f"  identical: {len(tables)} tables and {len(scen)} scenario files")
    for k, (label, args, need) in enumerate(SELF_TESTS, 1):
        run_script(copy, args, need, label, k, len(SELF_TESTS))

    books = sum(j["books"] for j in chosen)
    print(f"Step 4 - {len(chosen)} rows ({books:,} books) run again in the copy, {workers} workers:", flush=True)
    rows_arg = "all" if full else ",".join(j["name"] for j in chosen)
    res = subprocess.run([sys.executable, str(Path("src") / "stress_tests" / "run_phase4.py"), "--inner", rows_arg,
                          "--workers", str(workers)], cwd=copy, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if res.returncode != 0:
        raise Fail("the rerun stopped (see above). Nothing in the repository was touched; the partial copy "
                   f"is in {dest}")

    print("Step 5 - comparing every rerun row with the committed one:")
    bad = compare_rows([j["name"] for j in chosen], REPO_ROOT / OUT, copy / OUT, orig_log)
    if bad:
        raise Fail(f"{len(bad)} rows differ, first: {bad[0]}")
    print(f"  identical: {len(chosen)} rows (books byte for byte and equal to run_log.csv; all path arrays)")

    if not full:
        print(f"Phase 4 F quick check: PASS ({(time.time() - t_all) / 60:.0f} min). No manifest is written "
              "in quick mode; the full check is --full")
        return
    print("Step 6 - the analysis again, on the rerun books (in the copy):")
    for k, (label, args, need) in enumerate(AFTER, 1):
        out = run_script(copy, args, need, label, k, len(AFTER))
        if args[0] == "predictions.py" and out != repo_pred:
            raise Fail("predictions --check gives different output on the rerun books")
    bad = same_text_files(REPO_ROOT, copy, [f"results/tables/p4_E_{t}.csv" for t in E_TABLES])
    if bad:
        explain(REPO_ROOT, copy, bad)
        raise Fail("E tables differ: " + ", ".join(bad))
    print(f"  identical: all {len(E_TABLES)} E tables and the predictions output")

    print("Step 7 - manifest:")
    status = write_manifest(REPO_ROOT)
    print(f"  {MANIFEST}: {status}")
    try:
        g = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True)
        st = g.stdout.strip()
        print("  git status: " + ("not available here" if g.returncode else ("clean" if not st else "\n" + st)))
    except FileNotFoundError:
        print("  git status: not available here")
    print(f"  the copy with the rerun is kept in {dest}")
    print(f"Phase 4 F reproducibility check: PASS ({(time.time() - t_all) / 60:.0f} min)")


# ------------------------------------------------------------------------------------------ self-test
def self_test():
    import numpy as np
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # 1: the copy leaves out exactly what it should
        src = tmp / "src_repo"
        for rel in [".git/HEAD", ".venv/x", "logs/a", "src/a/__pycache__/x.pyc", "src/a/m.py",
                    "results/stress_tests/run_log.csv", "results/tables/p4_E_h1.csv", "results/tables/p4_run_table.csv",
                    "results/phase4_manifest.sha256", "results/phase3_manifest.sha256", "data/stress_scenarios/a.json",
                    "models/agents/run_01.zip", "docs/logs/keep.md"]:
            (src / rel).parent.mkdir(parents=True, exist_ok=True)
            (src / rel).write_text("x", encoding="utf-8")
        make_copy(src, tmp / "copy")
        have = sorted(p.relative_to(tmp / "copy").as_posix() for p in (tmp / "copy").rglob("*") if p.is_file())
        assert have == sorted([MARKER, "src/a/m.py", "results/tables/p4_run_table.csv", "results/phase3_manifest.sha256",
                               "data/stress_scenarios/a.json", "models/agents/run_01.zip", "docs/logs/keep.md"]), have
        print("  test 1: the copy leaves out .git, .venv, logs, caches, results/stress_tests, the E tables and the "
              "Phase 4 manifest, and keeps everything else")
        # 2: text comparison ignores line endings only
        (tmp / "a").mkdir()
        (tmp / "b").mkdir()
        (tmp / "a/t.csv").write_bytes(b"x,y\r\n1,2\r\n")
        (tmp / "b/t.csv").write_bytes(b"x,y\n1,2\n")
        (tmp / "a/u.csv").write_bytes(b"x,y\n1,2\n")
        (tmp / "b/u.csv").write_bytes(b"x,y\n1,3\n")
        assert same_text_files(tmp / "a", tmp / "b", ["t.csv", "u.csv", "v.csv"]) == ["u.csv", "v.csv"]
        (tmp / "a/w.csv").write_bytes(b"x,y\n1.0,a\n")
        (tmp / "b/w.csv").write_bytes(b"x,y\n1.0000000000001,a\n")
        assert abs(largest_gap(tmp / "a/u.csv", tmp / "b/u.csv") - 1 / 3) < 1e-12
        assert abs(largest_gap(tmp / "a/w.csv", tmp / "b/w.csv") - 1e-13) < 1e-15
        assert largest_gap(tmp / "a/t.csv", tmp / "b/w.csv") is None                  # text differs
        print("  test 2: tables compared with line endings ignored; a changed digit or a missing file is caught, "
              "and the size of a numeric difference is reported")
        # 3: rows: books byte for byte and as logged; paths by content
        o, nw = tmp / "o", tmp / "n"
        arrays = {"m": np.array([[1.0, np.nan], [0.9, 1.1]]), "deaths": np.array([[1, 2], [0, 3]], dtype=np.int32)}
        for d in (o, nw):
            (d / "books").mkdir(parents=True)
            (d / "paths").mkdir()
        for name in ("r1", "r2", "r3"):
            for d in (o, nw):
                with gzip.GzipFile(d / "books" / f"{name}.csv.gz", "wb", mtime=0) as g:
                    g.write(b"book,x\n0,1.5\n")
        for d in (o, nw):
            for name in ("r1", "r2", "r3"):
                with open(d / "paths" / f"{name}.npz", "wb") as f:
                    np.savez_compressed(f, **arrays)
        with gzip.GzipFile(nw / "books" / "r2.csv.gz", "wb", mtime=0) as g:
            g.write(b"book,x\n0,1.5000000000000002\n")          # one digit in the last place
        with open(nw / "paths" / "r3.npz", "wb") as f:
            np.savez_compressed(f, m=arrays["m"] * np.array([[1, 1], [1, 1.0000001]]), deaths=arrays["deaths"])
        log = {n: {"books_sha256": sha(o / "books" / f"{n}.csv.gz"), "paths_sha256": sha(o / "paths" / f"{n}.npz")}
               for n in ("r1", "r2", "r3")}
        assert compare_rows(["r1", "r2", "r3"], o, nw, log) == ["r2", "r3"]
        log["r1"] = {**log["r1"], "books_sha256": "0" * 64}
        assert compare_rows(["r1"], o, nw, log) == ["r1"]
        assert npz_equal(o / "paths/r1.npz", nw / "paths/r1.npz")
        print("  test 3: rows compared book file byte for byte (and against run_log.csv), path arrays by content "
              "(nan = nan); a last-digit change in either is caught")
        # 4: manifest written once, never overwritten with other content
        root = tmp / "m"
        for f in FROZEN + [f"results/tables/{t}.csv" for t in BUILD_TABLES] + \
                [f"results/tables/p4_E_{t}.csv" for t in E_TABLES] + [f"{OUT}/run_log.csv"]:
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_bytes(b"a\r\nb\r\n")
        assert write_manifest(root) == "written" and write_manifest(root) == "unchanged"
        assert len(lf(root / MANIFEST).splitlines()) == len(FROZEN) + len(BUILD_TABLES) + len(E_TABLES) + 1
        (root / f"{OUT}/run_log.csv").write_bytes(b"a\nc\n")
        before = (root / MANIFEST).read_bytes()
        try:
            write_manifest(root)
            raise AssertionError("manifest overwritten")
        except Fail:
            pass
        assert (root / MANIFEST).read_bytes() == before
        print("  test 4: the manifest is written once (CRLF and LF give the same fingerprint) and never "
              "overwritten with other content")
    # 5: quick sample on the real run table; inner refuses outside a copy
    import run_matrix as R
    jobs = R.table_rows()
    q = quick_rows(jobs)
    kinds = {(j["setting"], kind(j)) for j in jobs}
    assert len(q) == len(kinds) and {(j["setting"], kind(j)) for j in q} == kinds
    assert len({Path(j["scenario"]).stem for j in q if j["setting"] == "main"}) == 4      # spread over scenarios
    res = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--inner", "all"], capture_output=True,
                         text=True, cwd=REPO_ROOT)
    assert res.returncode != 0 and "only in the copy" in (res.stdout + res.stderr) and not (REPO_ROOT / MARKER).exists()
    print(f"  test 5: the quick sample covers every setting and policy kind ({len(q)} of {len(jobs)} rows, "
          f"{sum(j['books'] for j in q):,} books); the rerun refuses to run outside a copy")


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--inner", metavar="ROWS")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be at least 1")
    if args.inner:
        inner(args.inner, args.workers)
        return
    if args.test:
        print("Phase 4 F self-checks (made-up files; nothing in the repository is touched):", flush=True)
        self_test()
        print("Phase 4 F self-checks: PASS")
        return
    try:
        check(args.full, args.workers)
    except Fail as err:
        sys.exit(f"Phase 4 F: FAIL -- {err}")
    except KeyboardInterrupt:
        sys.exit("\nStopped. Nothing in the repository was changed; run the same command to start again.")


if __name__ == "__main__":
    main()
