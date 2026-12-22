"""
C4 -- the Phase 4 runner: evaluates every row of the run table and saves the results (plan steps C4, D).

    python src/stress_tests/run_matrix.py --test                  checks, toy files only (about 2-4 minutes)
    python src/stress_tests/run_matrix.py --time                  timing and file size, no Phase 4 file
    python src/stress_tests/run_matrix.py --go --workers 4        THE RUNS (refused before the C6 freeze)
    python src/stress_tests/run_matrix.py --status                what is done, what is left
    python src/stress_tests/run_matrix.py --verify                full check of the finished runs

One job = one row of results/tables/p4_run_table.csv: one policy on one scenario in one setting, books
j = 0 .. books - 1. The pricing loop is the frozen evaluate.run_one; nothing is re-coded. A job runs in
one process, so the number of workers cannot change any result (test 2).

Output, decision C4-a (iii), 22 Dec 2026: results for every book, year-by-year paths for the first 200.
  results/stress_tests/books/<row>.csv.gz   one line per book: the 11 frozen metrics and two counts for
                                            amendment 2 item 4: decisions_before_ruin (decisions taken
                                            while solvent, the ruin year's included) and
                                            decisions_ref_above_cap (those with m_ref > 1.2)
  results/stress_tests/paths/<row>.npz      books 0-199: in_force, deaths, m, surplus, m_ref (20 years)
                                            and, for PPO rows, obs (the 19 observations acted on, for
                                            Phase 5). m_ref is blank (nan) in 2019: no decision that year
  results/stress_tests/run_log.csv          one line per finished row, with file fingerprints
Everything else can be regenerated from the seeds.

Safeguards:
  - integrity rule 2: a file in data/stress_scenarios/ is refused unless models/stress_test_spec.json
    exists and matches (written at C6), in the main process and again in every worker
  - the environment and agents specs are checked first; the run table on disk must equal settings_map
  - a finished row is never overwritten or rerun. Stopping (Ctrl+C, shutdown) loses only the rows in
    progress; the same command continues. A result file without a log line (stopped between the two) is
    moved to results/stress_tests/unlogged/ and the row is run again
  - no result is printed during the runs
Protocol: docs/stress_test_protocol.md §1, §4, §7, §9, amendment 2 and the C4 step note.
"""

import argparse
import csv
import ctypes
import gzip
import hashlib
import io
import os
import signal
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                 # one thread per worker; set before torch is imported

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("baseline", "environment", "agents", "stress_tests"):
    sys.path.insert(0, str(REPO_ROOT / "src" / sub))
from evaluate import METRICS, CredibilityPolicy, PPOPolicy, StaticPolicy, evaluate, run_one   # frozen
from oracle import M_HI, OraclePolicy
from scenarios import fingerprint, load_scenario                                              # frozen
from settings_map import OUT as RUN_TABLE
from settings_map import SC_DIR, SETTINGS, eval_env, run_table

TOY_DIR = REPO_ROOT / "data" / "scenarios"
SPEC = REPO_ROOT / "models" / "stress_test_spec.json"
OUT_DIR = REPO_ROOT / "results" / "stress_tests"
TIMING = REPO_ROOT / "results" / "tables" / "p4_timing.csv"
PATH_BOOKS = 200
COLUMNS = ["book"] + METRICS + ["decisions_before_ruin", "decisions_ref_above_cap"]
PATH_KEYS = ["in_force", "deaths", "m", "surplus", "m_ref"]
LOG_COLUMNS = ["row", "name", "setting", "scenario", "policy", "books", "path_books", "scenario_fingerprint",
               "books_sha256", "paths_sha256", "seconds", "finished"]


# ------------------------------------------------------------------------------------------ guards
def require_freeze():
    """Integrity rule 2: no policy on a Phase 4 scenario before the C6 freeze."""
    if not SPEC.exists():
        raise RuntimeError("models/stress_test_spec.json is missing: the C6 freeze has not been done, so no "
                           "policy may be run on a Phase 4 scenario (integrity rule 2)")
    from freeze_stress_tests import check_stress_spec          # written at C6
    check_stress_spec()


def check_frozen_layers():
    from freeze_environment import check_environment_spec
    check_environment_spec()


def table_rows():
    """The run table, refused if the file on disk differs from settings_map."""
    want = [{k: str(v) for k, v in r.items()} for r in run_table()]
    with open(RUN_TABLE, newline="", encoding="utf-8") as f:
        have = list(csv.DictReader(f))
    if have != want:
        raise RuntimeError("results/tables/p4_run_table.csv differs from settings_map.py")
    return [make_job(r["row"], r["setting"], SC_DIR / f"{r['scenario']}.json", r["policy"], r["run"], r["books"])
            for r in run_table()]


def make_job(row, setting, scenario, policy, run, books):
    return {"row": int(row), "setting": setting, "scenario": str(scenario), "policy": policy,
            "run": None if run in ("", None) else int(run), "books": int(books),
            "name": f"{int(row):03d}_{setting}_{Path(scenario).stem}_{policy}"}


# ------------------------------------------------------------------------------------------ one job
_CACHE = {}                                        # per process: environments, agents, freeze check


class Recorder:
    """Passes a policy through unchanged and keeps the observations of the current book."""
    def __init__(self, policy):
        self.policy, self.name, self.obs = policy, policy.name, []

    def begin_book(self, seed_id, j):
        self.obs = []
        self.policy.begin_book(seed_id, j)

    def act(self, obs, known):
        self.obs.append(np.array(obs, dtype=np.float32))
        return self.policy.act(obs, known)


def get_env(setting):
    if ("env", setting) not in _CACHE:
        _CACHE["env", setting] = eval_env(setting)
    return _CACHE["env", setting]


def get_policy(job, env):
    if job["run"] is not None:
        assert job["policy"] == f"run_{job['run']:02d}"
        key = ("agent", job["run"])
        if key not in _CACHE:
            import torch
            from agents import load_agent
            torch.set_num_threads(1)
            _CACHE[key], run = load_agent(job["run"], require_spec=True)
            alpha, _, lag, trend, signals, _, _ = SETTINGS[job["setting"]]
            assert (run.alpha, run.lag, run.trend, run.signals) == (alpha, lag, trend, signals), \
                "agent and setting do not match (failure mode 2)"
        return PPOPolicy(_CACHE[key], job["policy"])
    return {"static": StaticPolicy, "credibility": CredibilityPolicy,
            "oracle": lambda: OraclePolicy(env)}[job["policy"]]()


def ref_counts(metrics, rec):
    """(decisions taken while solvent, those with m_ref above the 1.2 cap)."""
    last = len(rec["m"]) - 1 if metrics["ruin_year"] == "" else metrics["ruin_year"] - 2019
    ref = rec["m_ref"][1:last + 1]
    return len(ref), int(np.sum(ref > M_HI))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cell(v):
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    return repr(float(v)) if isinstance(v, (float, np.floating)) else v


def books_bytes(rows):
    s = io.StringIO(newline="")
    w = csv.writer(s, lineterminator="\n")
    w.writerow(COLUMNS)
    w.writerows([[cell(r[k]) for k in COLUMNS] for r in rows])
    out = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as g:      # no time stamp in the file
        g.write(s.getvalue().encode("utf-8"))
    return out.getvalue()


def read_books(path):
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_job(job, out_dir):
    """Runs one row and writes its two files. Returns the log line."""
    t0 = time.perf_counter()
    scenario, out_dir = Path(job["scenario"]), Path(out_dir)
    if scenario.resolve().parent != TOY_DIR.resolve() and "frozen" not in _CACHE:
        require_freeze()
        _CACHE["frozen"] = True
    env = get_env(job["setting"])
    if env.settings.mode != "evaluate" or env.params.stop_at_ruin:
        raise ValueError("evaluation needs an environment in evaluation mode")
    sc, spec, fp = load_scenario(scenario, env)
    policy = Recorder(get_policy(job, env))
    rows, paths, obs = [], {k: [] for k in PATH_KEYS}, []
    for j in range(job["books"]):
        metrics, rec = run_one(policy, env, sc, spec["seed_id"], j)
        n_dec, n_above = ref_counts(metrics, rec)
        rows.append({"book": j, **metrics, "total_deaths": int(metrics["total_deaths"]),
                     "decisions_before_ruin": n_dec, "decisions_ref_above_cap": n_above})
        if j < PATH_BOOKS:
            for k in PATH_KEYS:
                paths[k].append(rec[k])
            obs.append(policy.obs)
    arrays = {k: np.array(v) for k, v in paths.items()}
    for k in ("in_force", "deaths"):
        whole = arrays[k].astype(np.int32)
        assert np.array_equal(whole, arrays[k]), f"{k} is not a whole number"
        arrays[k] = whole
    if job["run"] is not None:
        arrays["obs"] = np.array(obs, dtype=np.float32)
    f_books, f_paths = out_dir / "books" / f"{job['name']}.csv.gz", out_dir / "paths" / f"{job['name']}.npz"
    for f in (f_books, f_paths):
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists():
            raise FileExistsError(f"{f.name} already exists: results are never overwritten")
    t_books, t_paths = f_books.with_suffix(".tmp"), f_paths.with_suffix(".tmp")
    t_books.write_bytes(books_bytes(rows))
    with open(t_paths, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(t_books, f_books)                    # a file appears under its final name only when complete
    os.replace(t_paths, f_paths)
    return {"row": job["row"], "name": job["name"], "setting": job["setting"], "scenario": scenario.stem,
            "policy": job["policy"], "books": job["books"], "path_books": min(PATH_BOOKS, job["books"]),
            "scenario_fingerprint": fp, "books_sha256": sha(f_books), "paths_sha256": sha(f_paths),
            "seconds": round(time.perf_counter() - t0, 1), "finished": datetime.now().isoformat(timespec="seconds")}


# ------------------------------------------------------------------------------------------ many jobs
def read_log(out_dir):
    f = Path(out_dir) / "run_log.csv"
    if not f.exists():
        return {}
    with open(f, newline="", encoding="utf-8") as h:
        rows = [r for r in csv.DictReader(h) if r.get("finished")]
    log = {r["name"]: r for r in rows}
    if len(log) != len(rows):
        raise RuntimeError("run_log.csv has a row twice")
    return log


def append_log(out_dir, line):
    f = Path(out_dir) / "run_log.csv"
    new = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=LOG_COLUMNS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(line)
        h.flush()
        os.fsync(h.fileno())


def pending(jobs, out_dir):
    """Jobs not in the log. Finished rows must have their files; unlogged files are set aside."""
    out_dir, log, todo = Path(out_dir), read_log(out_dir), []
    for job in jobs:
        files = [out_dir / "books" / f"{job['name']}.csv.gz", out_dir / "paths" / f"{job['name']}.npz"]
        if job["name"] in log:
            if [sha(f) if f.exists() else None for f in files] != \
                    [log[job["name"]]["books_sha256"], log[job["name"]]["paths_sha256"]]:
                raise RuntimeError(f"{job['name']}: a finished file is missing or changed. Nothing was run")
            continue
        for f in files:
            if f.exists():
                aside = out_dir / "unlogged" / f"{datetime.now():%Y%m%d_%H%M%S}_{f.name}"
                aside.parent.mkdir(parents=True, exist_ok=True)
                f.rename(aside)
        todo.append(job)
    return todo


def keep_awake(on):
    """Windows only: no automatic sleep while the runs go on (closing the lid can still sleep)."""
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)
        except Exception:
            pass


def _worker_start():
    signal.signal(signal.SIGINT, signal.SIG_IGN)     # Ctrl+C is handled by the main process alone


def run_all(jobs, out_dir, workers, say=print):
    """Runs the pending jobs; the main process alone writes the log."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    todo = pending(jobs, out_dir)
    total, done, start = sum(j["books"] for j in todo), 0, time.perf_counter()
    say(f"  {len(jobs) - len(todo)} rows already finished, {len(todo)} to run ({total:,} books), {workers} workers")
    if not todo:
        return
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=_worker_start)
    queue, running = list(todo), {}
    keep_awake(True)
    try:
        while queue or running:
            while queue and len(running) < workers:
                job = queue.pop(0)
                running[pool.submit(run_job, job, str(out_dir))] = job
            finished, _ = wait(running, timeout=2, return_when=FIRST_COMPLETED)   # timeout: Ctrl+C on Windows
            failed = None
            for fut in finished:
                job = running.pop(fut)
                if fut.exception() is not None:
                    failed = (job, fut.exception())
                    continue
                append_log(out_dir, fut.result())
                done += job["books"]
                left = (time.perf_counter() - start) * (total - done) / done / 3600
                say(f"  [{len(todo) - len(queue) - len(running):3d}/{len(todo)}] {job['name']:45s} "
                    f"{fut.result()['seconds']:7.0f} s   about {left:.1f} h left", flush=True)
            if failed:
                raise RuntimeError(f"row {failed[0]['name']} failed: {failed[1]!r}")
        pool.shutdown()
    except BaseException:
        for p in list(getattr(pool, "_processes", {}).values()):
            p.terminate()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        keep_awake(False)


def verify(jobs, out_dir):
    """Full check of finished runs. Raises on the first problem."""
    out_dir, log = Path(out_dir), read_log(out_dir)
    missing = [j["name"] for j in jobs if j["name"] not in log]
    if missing:
        raise RuntimeError(f"{len(missing)} rows are not finished, first: {missing[0]}")
    if set(log) != {j["name"] for j in jobs}:
        raise RuntimeError("the log holds rows that are not in the run table")
    if pending(jobs, out_dir):
        raise RuntimeError("unfinished rows")
    if list(out_dir.rglob("*.tmp")):
        raise RuntimeError("a half-written .tmp file is left in results/stress_tests")
    deaths = {}
    for job in jobs:
        line, rows = log[job["name"]], read_books(out_dir / "books" / f"{job['name']}.csv.gz")
        assert list(rows[0]) == COLUMNS and [int(r["book"]) for r in rows] == list(range(job["books"])), \
            f"{job['name']}: books missing"
        assert line["scenario_fingerprint"] == fingerprint(job["scenario"]), f"{job['name']}: scenario changed"
        for r in rows:
            assert (r["insolvent"] == "1") == (r["ruin_year"] != "") and all(
                np.isfinite(float(r[k])) for k in COLUMNS if k != "ruin_year"), f"{job['name']}: bad value"
        d = [r["total_deaths"] for r in rows]                       # failure mode 10: same deaths, every policy
        ref = deaths.setdefault((job["setting"], line["scenario"]), d)
        k = min(len(d), len(ref))
        assert d[:k] == ref[:k], f"{job['name']}: deaths differ between policies (pairing broken)"
        with np.load(out_dir / "paths" / f"{job['name']}.npz") as z:
            n = min(PATH_BOOKS, job["books"])
            assert z["m"].shape == (n, 20) and np.array_equal(z["deaths"].sum(1), [int(x) for x in d[:n]])
            assert ("obs" in z.files) == (job["run"] is not None)
    return len(jobs), sum(j["books"] for j in jobs)


# ------------------------------------------------------------------------------------------ tests
def check_c4():
    toy = TOY_DIR / "toy_sustained_shock.json"
    jobs = [make_job(i + 1, s, TOY_DIR / f"{t}.json", p, r, 60) for i, (s, t, p, r) in enumerate([
        ("main", "toy_sustained_shock", "static", None), ("main", "toy_sustained_shock", "credibility", None),
        ("main", "toy_sustained_shock", "oracle", None), ("main", "toy_sustained_shock", "run_01", 1),
        ("lag2", "toy_catastrophe_improvement", "run_10", 10), ("own", "toy_no_shock", "run_12", 12),
        ("alpha05", "toy_sustained_shock", "run_06", 6), ("n100k", "toy_sustained_shock", "run_02", 2),
        ("n100k", "toy_sustained_shock", "static", None)])]
    quiet = lambda *a, **k: None
    with tempfile.TemporaryDirectory() as tmp:
        a, b, c = Path(tmp) / "a", Path(tmp) / "b", Path(tmp) / "c"
        # 1: the saved file equals the frozen evaluate(), value for value
        for job in jobs:
            append_log_line = run_job(job, a)
            a.mkdir(exist_ok=True)
            append_log(a, append_log_line)
            env = get_env(job["setting"])
            want, _ = evaluate(get_policy(job, env), env, job["scenario"], job["books"])
            have = read_books(a / "books" / f"{job['name']}.csv.gz")
            for w, h in zip(want, have, strict=True):
                for k in METRICS:
                    same = (h[k] == str(w[k])) if k == "ruin_year" else (float(h[k]) == float(w[k]))
                    assert same, f"{job['name']} book {w['book']} {k}: {h[k]} is not {w[k]}"
        print("  test 1: saved results equal the frozen evaluate() exactly, 9 policy-setting pairs", flush=True)
        # 2: two parallel workers write byte-identical files
        run_all(jobs, b, 2, quiet)
        for job in jobs:
            for sub, ext in (("books", "csv.gz"), ("paths", "npz")):
                assert (a / sub / f"{job['name']}.{ext}").read_bytes() == (b / sub / f"{job['name']}.{ext}").read_bytes()
        print("  test 2: two parallel workers write byte-identical files", flush=True)
        # 3: metrics rebuilt from the saved paths
        above = 0
        for job in jobs:
            env = get_env(job["setting"])
            P, i, u, n = env.inputs["P"], env.config.i, env.inputs["capital"], env.n
            v = 1 / (1 + i)
            with np.load(b / "paths" / f"{job['name']}.npz") as z:
                z = {k: z[k] for k in z.files}
            for r in read_books(b / "books" / f"{job['name']}.csv.gz"):
                j = int(r["book"])
                m, s, IN, ref = z["m"][j], z["surplus"][j], z["in_force"][j], z["m_ref"][j]
                ruin = next((t for t in range(n) if s[t] < 0), None)
                assert (r["insolvent"] == "1") == (ruin is not None) and r["ruin_year"] == ("" if ruin is None else str(2019 + ruin))
                cost = sum(v ** t * (m[t] - 1) * IN[t] * P for t in range(n))
                over = sum(v ** t * max(0.0, m[t] - ref[t]) * IN[t] * P for t in range(1, n))
                low = min(s[t] / (u * (1 + i) ** (t + 1)) for t in range(n))
                for k, x in (("pv_policyholder_cost", cost), ("pv_above_reference", over), ("min_surplus_ratio", low)):
                    assert abs(float(r[k]) - x) < 1e-10 * max(1, abs(x)), f"{job['name']} {k}"
                last = n - 1 if ruin is None else ruin
                assert int(r["decisions_before_ruin"]) == last
                assert int(r["decisions_ref_above_cap"]) == sum(ref[t] > 1.2 for t in range(1, last + 1))
                above += int(r["decisions_ref_above_cap"])
        assert above > 0, "the m_ref count was never exercised"
        fake = {"m": np.ones(20), "m_ref": np.r_[np.nan, np.full(19, 1.3)]}
        assert ref_counts({"ruin_year": 2022}, fake) == (3, 3) and ref_counts({"ruin_year": 2019}, fake) == (0, 0)
        print("  test 3: metrics and m_ref counts rebuilt from the saved paths agree", flush=True)
        # 4: the saved observations give the multipliers charged
        with np.load(b / "paths" / f"{jobs[3]['name']}.npz") as z:
            act, _ = _CACHE["agent", 1].predict(z["obs"].reshape(-1, z["obs"].shape[-1]), deterministic=True)
            assert z["obs"].shape == (60, 19, 11)
            alive = np.cumsum(z["surplus"] < 0, 1)[:, :-1] == 0
            gap = np.abs(1 + 0.2 * act.reshape(60, 19) - z["m"][:, 1:])[alive].max()
            assert gap < 1e-5
        print(f"  test 4: saved observations reproduce the agent's multipliers (gap {gap:.0e})", flush=True)
        # 5: verify, resume, no overwriting, changed files noticed
        assert verify(jobs, b) == (9, 540)
        try:
            run_job(jobs[0], b)
            raise AssertionError("an existing result was overwritten")
        except FileExistsError:
            pass
        run_all(jobs[:2], c, 1, quiet)
        run_job(jobs[2], c)                                   # stopped before its log line
        run_all(jobs, c, 2, quiet)
        assert verify(jobs, c) == (9, 540) and len(list((c / "unlogged").iterdir())) == 2
        for job in jobs:
            assert (a / "books" / f"{job['name']}.csv.gz").read_bytes() == (c / "books" / f"{job['name']}.csv.gz").read_bytes()
        (c / "books" / f"{jobs[1]['name']}.csv.gz").write_bytes(b"changed")
        try:
            verify(jobs, c)
            raise AssertionError("a changed result file was not noticed")
        except RuntimeError:
            pass
        print("  test 5: a stopped run continues to the same files; nothing overwritten; changes noticed", flush=True)
        # 6: Phase 4 files refused before the freeze (skipped once the freeze exists)
        if SPEC.exists():
            print("  test 6: skipped, the C6 freeze exists")
        else:
            _CACHE.pop("frozen", None)
            try:
                run_job(make_job(1, "main", SC_DIR / "p4_control.json", "static", None, 1), a / "p4")
                raise AssertionError("a Phase 4 scenario was run before the freeze")
            except RuntimeError as e:
                assert "C6 freeze" in str(e)
            assert not (a / "p4").exists()
            print("  test 6: Phase 4 scenario files are refused before the C6 freeze")
    assert len(table_rows()) == 190
    print("  test 7: the run table on disk equals settings_map.py (190 rows)")


# ------------------------------------------------------------------------------------------ timing
KIND = lambda job: "agent" if job["run"] is not None else job["policy"]


def time_job(setting, policy, run, books):
    """Seconds per book. Toy file; random-trend setting: training-type books (no toy file fits it)."""
    env = get_env(setting)
    job = make_job(1, setting, TOY_DIR / "toy_sustained_shock.json", policy, run, books)
    p = Recorder(get_policy(job, env))
    sc = {} if env.settings.trend == "random" else load_scenario(job["scenario"], env)[0]
    run_one(p, env, sc, 960, 0)                                 # warm-up
    t0 = time.perf_counter()
    for j in range(1, books + 1):
        ref_counts(*run_one(p, env, sc, 960, j))
    return setting, KIND(job), (time.perf_counter() - t0) / books


def timing(books=60):
    jobs = table_rows()
    kinds = {}
    for j in jobs:
        kinds.setdefault((j["setting"], KIND(j)), (j["setting"], j["policy"], j["run"]))
    cores = os.cpu_count() or 1
    tries = sorted({1, 2, max(1, cores // 2), max(1, min(cores - 1, 8))} & set(range(1, max(2, cores) + 1)))
    print(f"C4 timing: {cores} logical cores; toy and training-type books only")
    out = []
    for w in tries:
        tasks = [(*k, books) for k in kinds.values()]
        tasks *= max(1, -(-w * 3 // len(tasks)))                # enough tasks to keep every worker busy
        with ProcessPoolExecutor(max_workers=w, mp_context=get_context("spawn")) as pool:
            res = [f.result() for f in [pool.submit(time_job, *t) for t in tasks]]
        per = {k: np.mean([s for a, b, s in res if (a, b) == k]) for k in kinds}
        hours = sum(per[j["setting"], KIND(j)] * j["books"] for j in jobs) / w / 3600
        out.append({"workers": w, "hours_all_rows": round(hours, 2),
                    **{f"ms_{k}": round(1000 * np.mean([v for (s, kk), v in per.items() if kk == k]), 1)
                       for k in ("static", "credibility", "oracle", "agent")}})
        print(f"  {w} workers: about {hours:.1f} hours for all {len(jobs)} rows "
              f"({out[-1]['ms_static']} ms a static book, {out[-1]['ms_agent']} ms an agent book)", flush=True)
    with tempfile.TemporaryDirectory() as tmp:                    # size: real files from the toy scenario
        size = {}
        for policy, run in (("static", None), ("credibility", None), ("run_01", 1)):
            j = make_job(1, "main", TOY_DIR / "toy_sustained_shock.json", policy, run, 400)
            run_job(j, tmp)
            size[KIND(j)] = ((Path(tmp) / "books" / f"{j['name']}.csv.gz").stat().st_size / 400,
                             (Path(tmp) / "paths" / f"{j['name']}.npz").stat().st_size)
    size["oracle"] = size["credibility"]
    mb = lambda i, m: sum(size[KIND(j)][i] * (j["books"] if m else 1) for j in jobs) / 1e6
    big = max(size[KIND(j)][0] * j["books"] for j in jobs) / 1e6
    print(f"  size: per-book results about {mb(0, True):.0f} MB, paths about {mb(1, False):.0f} MB; "
          f"largest single file about {big:.1f} MB")
    with open(TIMING, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) + ["books_mb", "paths_mb"], lineterminator="\n")
        w.writeheader()
        w.writerows([{**r, "books_mb": round(mb(0, True), 1), "paths_mb": round(mb(1, False), 1)} for r in out])
    best = min(out, key=lambda r: r["hours_all_rows"])
    print(f"  fastest: {best['workers']} workers, about {best['hours_all_rows']} hours")
    print(f"  wrote {TIMING.relative_to(REPO_ROOT).as_posix()}")
    print("C4 timing: DONE")


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    for name in ("test", "time", "go", "status", "verify"):
        mode.add_argument(f"--{name}", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be at least 1")
    if args.status:
        jobs, log = table_rows(), read_log(OUT_DIR)
        left = [j for j in jobs if j["name"] not in log]
        print(f"Phase 4 runs: {len(jobs) - len(left)} of {len(jobs)} rows finished, "
              f"{sum(j['books'] for j in left):,} books left")
        return
    check_frozen_layers()
    if args.test:
        print("C4 runner checks (toy files only; no Phase 4 scenario is run):", flush=True)
        check_c4()
        print("C4 runner: PASS")
    elif args.time:
        timing()
    elif args.verify:
        require_freeze()
        n, books = verify(table_rows(), OUT_DIR)
        print(f"Phase 4 runs: {n} rows, {books:,} books complete; fingerprints, pairing and values checked")
        print("D verify: PASS")
    else:
        require_freeze()
        jobs = table_rows()
        print("Phase 4 runs (stop with Ctrl+C at any time; the same command continues):", flush=True)
        try:
            run_all(jobs, OUT_DIR, args.workers)
        except KeyboardInterrupt:
            sys.exit("\nStopped. Finished rows are safe; run the same command to continue.")
        print("Phase 4 runs: ALL ROWS FINISHED. Next: --verify")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as err:
        sys.exit(f"STOPPED: {err}")
