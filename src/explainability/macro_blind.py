"""
Phase 5 stage D4 -- Phase 4 again with the macro inputs switched off (docs/explainability_protocol.md §5, M4).

    python src/explainability/macro_blind.py --test               checks on made-up policies, toy scenario (1 minute)
    python src/explainability/macro_blind.py --go --workers 8     THE RERUN (refused before the B6 freeze); resumes

Runs 1-5 on the six main scenarios, books 0-9,999, the same book seeds as Phase 4. The only change: inputs 8-11
are set to 0 (the 2001-2018 average) before the agent acts. The pricing loop is the frozen evaluate.run_one.
Deaths do not depend on the premium, so each book has the same deaths as in Phase 4; this is checked.
Descriptive only: paired differences (macro-blind minus Phase 4), unadjusted. H2b is NOT re-judged.

Output (never overwritten)
  results/explainability/macro_blind/<run>_<scenario>.csv.gz    one line per book, the Phase 4 columns
  results/tables/p5_macro_blind.csv                             ruin (Newcombe), cost and charge above reference
                                                                (paired t, share of E0), with 95% intervals
"""

import argparse
import os
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import policy_fn                                                          # sets threads and import paths first
from state_set import MAIN_RUNS, OUT_DIR, REPO_ROOT, SCENARIOS, P4, read_log, save_text_once, sha

if str(REPO_ROOT / "src" / "stress_tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "stress_tests"))
from evaluate import run_one                                              # frozen
from guard import require_code_freeze
from macro_test import MACRO
from paired_stats import paired_mean_ci, paired_proportion_ci             # frozen
from run_matrix import _worker_start, books_bytes, keep_awake, read_books, ref_counts     # frozen
from scenarios import load_scenario                                       # frozen
from settings_map import eval_env                                         # frozen
from sweeps import rule
from training_range import table

BLIND_DIR = OUT_DIR / "macro_blind"
OUT = REPO_ROOT / "results" / "tables" / "p5_macro_blind.csv"
BOOKS = 10_000
MADE_UP = {"gdp": dict(surplus_ratio=-0.1, macro_gdp_growth=0.03), "no_macro": dict(surplus_ratio=-0.1)}
_CACHE = {}                                                               # per process


class BlindPolicy:
    """The agent with its macro inputs set to 0. Everything else is passed on unchanged."""

    def __init__(self, act, name):
        self._act, self.name = act, name

    def begin_book(self, seed_id, j):
        pass

    def act(self, obs, known):
        x = np.array(obs, dtype=np.float32)                               # a copy: the environment's own is not touched
        x[MACRO] = 0.0
        return self._act(x)


def agent_action(run):
    if run not in _CACHE:
        import torch
        from agents import load_agent
        torch.set_num_threads(1)
        model, _ = load_agent(run, require_spec=True)
        _CACHE[run] = lambda x: float(np.asarray(model.predict(x, deterministic=True)[0]).reshape(-1)[0])
    return _CACHE[run]


def made_up_action(name):
    f = rule(**MADE_UP[name])
    return lambda x: float((f(x[None])[0] - 1.0) / 0.2)


def run_job(job, out_dir):
    """One policy on one scenario; writes its file when complete. Returns (name, seconds)."""
    t0 = time.perf_counter()
    made_up = isinstance(job["run"], str)
    if not made_up:
        require_code_freeze()
        if "phase4" not in _CACHE:
            from freeze_stress_tests import check_stress_spec
            check_stress_spec()
            _CACHE["phase4"] = True
    if "env" not in _CACHE:
        _CACHE["env"] = eval_env("main")
    env, path = _CACHE["env"], Path(out_dir) / f"{job['name']}.csv.gz"
    if path.exists():
        raise FileExistsError(f"{path.name} already exists: results are never overwritten")
    sc, spec, _ = load_scenario(Path(job["scenario"]), env)
    policy = BlindPolicy(made_up_action(job["run"]) if made_up else agent_action(job["run"]), job["name"])
    rows = []
    for j in range(job["books"]):
        metrics, rec = run_one(policy, env, sc, spec["seed_id"], j)
        n_dec, n_above = ref_counts(metrics, rec)
        rows.append({"book": j, **metrics, "total_deaths": int(metrics["total_deaths"]),
                     "decisions_before_ruin": n_dec, "decisions_ref_above_cap": n_above})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(books_bytes(rows))
    os.replace(tmp, path)                                                 # appears only when complete
    return job["name"], time.perf_counter() - t0


def run_all(jobs, out_dir, workers, say=print):
    todo = [j for j in jobs if not (Path(out_dir) / f"{j['name']}.csv.gz").exists()]
    say(f"  {len(jobs) - len(todo)} of {len(jobs)} already finished, {len(todo)} to run, {workers} workers")
    if not todo:
        return
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=_worker_start)
    keep_awake(True)
    try:
        running, done, start = {pool.submit(run_job, j, str(out_dir)) for j in todo}, 0, time.perf_counter()
        while running:
            finished, running = wait(running, timeout=2, return_when=FIRST_COMPLETED)      # Ctrl+C on Windows
            for fut in finished:
                name, sec = fut.result()
                done += 1
                left = (time.perf_counter() - start) * (len(todo) - done) / done / 60
                say(f"  [{done:2d}/{len(todo)}] {name:32s} {sec:6.0f} s   about {left:.0f} min left", flush=True)
        pool.shutdown()
    except BaseException:
        for p in list(getattr(pool, "_processes", {}).values()):
            p.terminate()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        keep_awake(False)


def compare(blind, phase4, E0):
    """Paired differences, macro-blind minus Phase 4, over the same books."""
    if [r["book"] for r in blind] != [r["book"] for r in phase4]:
        raise RuntimeError("the two results do not hold the same books")
    if [r["total_deaths"] for r in blind] != [r["total_deaths"] for r in phase4]:
        raise RuntimeError("a book has other deaths than in Phase 4: the books are not paired")
    get = lambda rows, k: np.array([float(r[k]) for r in rows])
    ruin = paired_proportion_ci(get(blind, "insolvent").astype(int), get(phase4, "insolvent").astype(int))
    out = [ruin["p_x"], ruin["p_y"], ruin["diff"], ruin["low"], ruin["high"]]
    for k in ("pv_policyholder_cost", "pv_above_reference"):
        c = paired_mean_ci(get(blind, k) / E0, get(phase4, k) / E0)
        out += [float(get(blind, k).mean() / E0), float(get(phase4, k).mean() / E0), c["diff"], c["low"], c["high"]]
    return [float(v) for v in out]


def go(workers):
    require_code_freeze()
    print("Stage D4: macro-blind rerun (runs 1-5, six scenarios, 10,000 books each)")
    folder = REPO_ROOT / "data" / "stress_scenarios"
    jobs = [{"name": f"run_{r:02d}_{s}", "run": r, "scenario": str(folder / f"{s}.json"), "books": BOOKS}
            for s in SCENARIOS for r in MAIN_RUNS]
    run_all(jobs, BLIND_DIR, workers)
    log, E0, rows = read_log(), float(eval_env("main").inputs["E0"]), []
    for r in MAIN_RUNS:
        for s in SCENARIOS:
            line = log["main", s, f"run_{r:02d}"]
            f = P4 / "books" / f"{line['name']}.csv.gz"
            if sha(f) != line["books_sha256"]:
                raise RuntimeError(f"{f.name}: differs from its fingerprint in run_log.csv")
            rows.append((r, s, BOOKS, *compare(read_books(BLIND_DIR / f"run_{r:02d}_{s}.csv.gz"), read_books(f), E0)))
    names = ["ruin", "cost_share_E0", "above_reference_share_E0"]
    parts = ("blind", "phase4", "diff", "low", "high")
    head = "run,scenario,books," + ",".join(f"{n}_{k}" for n in names for k in parts)
    print(f"  every book has the same deaths as in Phase 4\n  {OUT.name}: {save_text_once(OUT, table(head, rows))}")
    print("\n    macro-blind minus Phase 4: ruin in points [95% interval] / policyholder cost in % of E0")
    for r in rows:
        print(f"    run {r[0]}  {r[1][3:]:<17} {100 * r[5]:+7.2f} [{100 * r[6]:+6.2f}, {100 * r[7]:+6.2f}]  /  "
              f"{100 * r[10]:+6.2f}")
    print("Stage D4: DONE (descriptive; H2b is not re-judged)")


def test():
    toy = REPO_ROOT / "data" / "scenarios" / "toy_no_shock.json"
    # (1) only inputs 8-11 are blanked, on a copy
    seen, obs = [], np.arange(1, 12, dtype=np.float32)
    BlindPolicy(lambda x: seen.append(x) or 0.0, "p").act(obs, None)
    assert np.array_equal(seen[0], [1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0]) and np.array_equal(obs, np.arange(1, 12))
    # (2) two made-up policies that differ only in their GDP reaction become the same policy when blind
    env = eval_env("main")
    sc, spec, _ = load_scenario(toy, env)

    class Open(BlindPolicy):
        def act(self, obs, known):
            return self._act(np.array(obs, dtype=np.float32))

    def paths(cls, name):
        return [run_one(cls(made_up_action(name), name), env, sc, spec["seed_id"], j) for j in range(25)]
    a, b, c, d = paths(Open, "gdp"), paths(BlindPolicy, "gdp"), paths(Open, "no_macro"), paths(BlindPolicy, "no_macro")
    same = lambda p, q: all(np.array_equal(u[1]["m"], v[1]["m"]) for u, v in zip(p, q))
    assert same(b, c) and same(c, d) and not same(a, b)
    assert all(np.array_equal(u[1]["deaths"], v[1]["deaths"]) for u, v in zip(a, b))
    # (3) the runner: same files with 1 and 2 workers, resumes, never overwrites
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [{"name": f"{n}_toy", "run": n, "scenario": str(toy), "books": 20} for n in MADE_UP]
        quiet = lambda *a, **k: None
        run_all(jobs, Path(tmp) / "a", 1, quiet)
        run_all(jobs[:1], Path(tmp) / "b", 1, quiet)
        run_all(jobs, Path(tmp) / "b", 2, quiet)
        for j in jobs:
            one, two = (Path(tmp) / k / f"{j['name']}.csv.gz" for k in "ab")
            assert one.read_bytes() == two.read_bytes()
        try:
            run_job(jobs[0], Path(tmp) / "a")
            raise AssertionError("an existing result was NOT refused")
        except FileExistsError:
            pass
        rows = read_books(Path(tmp) / "a" / "gdp_toy.csv.gz")
        # (4) the comparison: identical results give 0; a planted change is recovered; unpaired books are refused
        r = compare(rows, rows, 200.0)
        assert r[2] == r[7] == r[12] == 0
        more = [{**q, "pv_policyholder_cost": str(float(q["pv_policyholder_cost"]) + 2.0),
                 "insolvent": "1" if k < 5 else q["insolvent"]} for k, q in enumerate(rows)]
        r = compare(more, rows, 200.0)
        assert np.isclose(r[7], 0.01) and np.isclose(r[2], sum(q["insolvent"] == "0" for q in rows[:5]) / 20)
        for bad in (rows[::-1], [{**rows[0], "total_deaths": "1"}] + rows[1:]):
            try:
                compare(bad, rows, 200.0)
                raise AssertionError("unpaired books were NOT refused")
            except RuntimeError:
                pass
    print("Stage D4 checks (made-up policies, toy scenario; no trained agent is loaded):")
    print("  only the four macro inputs are set to 0, on a copy; the deaths of a book do not change")
    print("  a policy with a GDP reaction, made blind, prices exactly like the same policy without it")
    print("  same files with 1 and 2 workers; a stopped rerun continues; nothing is overwritten")
    print("  identical results differ by 0; a planted change is recovered; unpaired books are refused")
    print("Stage D4 test: PASS")


def main():
    p = argparse.ArgumentParser(description="Phase 5 stage D4: macro-blind rerun")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--test", action="store_true")
    g.add_argument("--go", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    test() if a.test else go(a.workers)


if __name__ == "__main__":
    main()
