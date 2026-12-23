"""
Phase 5 stage E1-E3 -- exact SHAP values of the agents' premiums (docs/explainability_protocol.md §6).

    python src/explainability/shap_values.py --test                checks on made-up policies (under a minute)
    python src/explainability/shap_values.py --time                timing on an untrained network
    python src/explainability/shap_values.py --go --workers 8      THE VALUES (refused before the B6 freeze); a long
                                                                   run that can be stopped and continued
    python src/explainability/shap_values.py --check               E1/E2 checks of the finished values

For a decision x and a set S of inputs, v(S) = average premium over the reference group when the inputs in S come
from x and the others from a reference decision. With 11 inputs there are 2^11 = 2,048 sets, so v is computed for
every set and the Shapley values follow exactly; nothing is sampled. The grouped values treat own experience,
national, surplus, macro, and time with last multiplier as single players (32 of the same 2,048 sets).

Every decision of runs 1-5 is explained twice, against the main and the training-type reference group (§6.2);
run 12 once, against its own.

Output (never overwritten): results/explainability/shap/<reference>_run_<rr>_<scenario>.npz
  phi (decisions x 11), phi_group (decisions x 5), base (average premium of the reference group), book, t, m
"""

import argparse
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from math import factorial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import policy_fn                                                          # sets threads and import paths first

from guard import frozen_policy, require_code_freeze
from observation import FEATURES
from policy_fn import PremiumFunction, premium, untrained
from reference_groups import SIZE, load_reference
from state_set import MAIN_RUNS, OUT_DIR, REPO_ROOT, SCENARIOS, load_states
from sweeps import rule

if str(REPO_ROOT / "src" / "stress_tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "stress_tests"))
from run_matrix import _worker_start, keep_awake                          # frozen

SHAP_DIR = OUT_DIR / "shap"
N = len(FEATURES)
GROUPS = {"own_experience": (2, 3, 4), "national": (5,), "surplus": (1,), "macro": (7, 8, 9, 10),
          "time_and_last_multiplier": (0, 6)}
assert sorted(k for g in GROUPS.values() for k in g) == list(range(N))
SETS = ((np.arange(2 ** N)[:, None] >> np.arange(N)) & 1).astype(bool)    # row s: the inputs in set number s
JOBS = [(g, r, s) for g in ("main", "training") for r in MAIN_RUNS for s in range(len(SCENARIOS))] + [
    ("run12", 12, s) for s in range(len(SCENARIOS))]
TOL = 1e-6
BLOCK = 16


def shapley_matrix(n):
    """C with phi = v @ C, where v holds the value of every set, in the order of the binary numbers."""
    member = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(bool)
    size = member.sum(axis=1)
    w = np.array([factorial(k) * factorial(n - k - 1) / factorial(n) for k in range(n)] + [0.0])
    return np.where(member, w[size - 1][:, None], -w[size][:, None])


C_INPUTS, C_GROUPS = shapley_matrix(N), shapley_matrix(len(GROUPS))
GROUP_SETS = np.array([sum(1 << k for g, name in enumerate(GROUPS) if (s >> g) & 1 for k in GROUPS[name])
                       for s in range(2 ** len(GROUPS))])                 # group set number -> input set number


def set_values(f, x, ref):
    """v(S) for all 2,048 sets, for any policy f. The plain version, used to check the fast one."""
    out = np.empty(2 ** N)
    for a in range(0, 2 ** N, 128):
        z = np.where(SETS[a:a + 128, None, :], x, ref[None])
        out[a:a + 128] = f(z.reshape(-1, N)).reshape(-1, len(ref)).mean(axis=1)
    return out


class FastSetValues:
    """The same values for an agent's network: the reference part of the first layer is computed only once."""

    def __init__(self, f, ref):
        (w1, b1), self.l2, self.l3 = f.w
        self.w1, self.n_ref = w1, len(ref)
        self.b = np.stack([(np.where(s, 0, ref).astype(np.float32) @ w1) + b1 for s in SETS])

    def __call__(self, x):
        a = (SETS * x).astype(np.float32) @ self.w1
        out = np.empty(2 ** N)
        for k in range(0, 2 ** N, BLOCK):
            h = np.tanh(a[k:k + BLOCK, None] + self.b[k:k + BLOCK]).reshape(-1, a.shape[1])
            h = np.tanh(h @ self.l2[0] + self.l2[1])
            out[k:k + BLOCK] = premium(h @ self.l3[0] + self.l3[1]).reshape(-1, self.n_ref).mean(axis=1)
        return out


def explain(values, x):
    """(phi, phi_group, base) of one decision; values(x) gives v for all sets."""
    v = values(x)
    return v @ C_INPUTS, v[GROUP_SETS] @ C_GROUPS, v[0]


# ------------------------------------------------------------------------------------------ jobs
def part_path(job, folder=SHAP_DIR):
    g, r, s = job
    return Path(folder) / f"{g}_run_{r:02d}_{SCENARIOS[s]}.npz"


def explain_all(f, x, m, ref):
    fast = FastSetValues(f, ref)
    phi, grp, base = np.empty((len(x), N)), np.empty((len(x), len(GROUPS))), 0.0
    for i in range(len(x)):
        phi[i], grp[i], base = explain(fast, x[i])
    if len(x) and np.abs(set_values(f, x[0], ref) - fast(x[0])).max() > TOL:
        raise RuntimeError("the fast and the plain set values differ")
    if max(np.abs(base + phi.sum(axis=1) - m).max(), np.abs(base + grp.sum(axis=1) - m).max()) > TOL:
        raise RuntimeError("the parts do not add up to the premium charged (prediction Q3)")
    return phi, grp, float(base)


def run_job(job):
    t0 = time.perf_counter()
    require_code_freeze()
    path = part_path(job)
    if path.exists():
        raise FileExistsError(f"{path.name} already exists: results are never overwritten")
    group, run, scenario = job
    s = load_states("run12" if run == 12 else "main")
    k = (s["run"] == run) & (s["scenario"] == scenario)
    phi, grp, base = explain_all(frozen_policy(run), s["x"][k], s["m"][k], load_reference(group))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as h:
        np.savez_compressed(h, phi=phi, phi_group=grp, base=np.array(base), book=s["book"][k], t=s["t"][k], m=s["m"][k])
    os.replace(tmp, path)                                                 # appears only when complete
    return path.stem, time.perf_counter() - t0


def go(workers):
    require_code_freeze()
    todo = [j for j in JOBS if not part_path(j).exists()]
    print(f"Stage E1/E3: exact SHAP values. {len(JOBS) - len(todo)} of {len(JOBS)} parts already finished, "
          f"{len(todo)} to run, {workers} workers", flush=True)
    if todo:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=_worker_start)
        keep_awake(True)
        try:
            running, done, start = {pool.submit(run_job, j) for j in todo}, 0, time.perf_counter()
            while running:
                finished, running = wait(running, timeout=2, return_when=FIRST_COMPLETED)  # Ctrl+C on Windows
                for fut in finished:
                    name, sec = fut.result()
                    done += 1
                    left = (time.perf_counter() - start) * (len(todo) - done) / done / 60
                    print(f"  [{done:2d}/{len(todo)}] {name:40s} {sec:6.0f} s   about {left:.0f} min left", flush=True)
            pool.shutdown()
        except BaseException:
            for p in list(getattr(pool, "_processes", {}).values()):
                p.terminate()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            keep_awake(False)
    print("Stage E1/E3: DONE (now run --check)")


def load_shap(group, run):
    """All explained decisions of one agent and reference group, with their inputs. Order: scenario, book, year."""
    s = load_states("run12" if run == 12 else "main")
    out = []
    for c in range(len(SCENARIOS)):
        path = part_path((group, run, c))
        if not path.exists():
            raise RuntimeError(f"{path.name} is missing: run shap_values.py --go first")
        k = (s["run"] == run) & (s["scenario"] == c)
        with np.load(path) as z:
            if not (np.array_equal(z["book"], s["book"][k]) and np.array_equal(z["t"], s["t"][k])
                    and np.array_equal(z["m"], s["m"][k])):
                raise RuntimeError(f"{path.name}: does not hold the decisions of the state set")
            out.append({"scenario": s["scenario"][k], "book": s["book"][k], "t": s["t"][k], "x": s["x"][k],
                        "m": s["m"][k], "phi": z["phi"], "phi_group": z["phi_group"],
                        "base": np.full(k.sum(), float(z["base"]))})
    return {k: np.concatenate([p[k] for p in out]) for k in out[0]}


# ------------------------------------------------------------------------------------------ checks of results
def library_phi(f, x, ref):
    import shap
    e = shap.explainers.Exact(f, shap.maskers.Independent(ref, max_samples=len(ref)))
    return np.asarray(e(x, silent=True).values)


def check():
    require_code_freeze()
    print("Stage E1-E2 checks of the finished values")
    gap, national, n = 0.0, 0.0, 0
    for group, runs in (("main", MAIN_RUNS), ("training", MAIN_RUNS), ("run12", (12,))):
        for run in runs:
            d = load_shap(group, run)
            n += len(d["m"])
            for k in ("phi", "phi_group"):
                gap = max(gap, float(np.abs(d["base"] + d[k].sum(axis=1) - d["m"]).max()))
            if run == 12:
                national = float(np.abs(d["phi"][:, FEATURES.index("national_ae")]).max())
    print(f"  {n:,} explanations; the parts add up to the premium charged (largest gap {gap:.1e})")
    if gap > TOL:
        raise RuntimeError("prediction Q3 fails")
    print(f"  run 12: largest national part {national:.1e}")
    if national > TOL:                                                    # 0 up to float32 rounding (about 1e-9)
        raise RuntimeError("prediction Q5 fails")
    s = load_states("main")
    rng = np.random.default_rng(np.random.SeedSequence((20261105, 5, 5)))
    pick = np.sort(rng.choice(len(s["m"]), 200, replace=False))
    worst, ref = 0.0, load_reference("main")
    for run in MAIN_RUNS:
        k = pick[s["run"][pick] == run]
        d, first = load_shap("main", run), np.nonzero(s["run"] == run)[0][0]
        if not np.array_equal(d["x"][k - first], s["x"][k]):
            raise RuntimeError("the explained decisions are not in the order of the state set")
        worst = max(worst, float(np.abs(library_phi(frozen_policy(run), s["x"][k], ref) - d["phi"][k - first]).max()))
    print(f"  200 decisions against the shap library's exact explainer: largest gap {worst:.1e}")
    if worst > TOL:
        raise RuntimeError("the shap library gives other values")
    print("Stage E1-E2: PASS (predictions Q3 and Q5 hold)")


def timing(n=8):
    f = PremiumFunction(untrained(7, 20.0), "untrained")
    rng = np.random.default_rng(1)
    fast = FastSetValues(f, rng.normal(0, 0.5, (SIZE, N)).astype(np.float32))
    x = rng.normal(0, 0.5, (n, N)).astype(np.float32)
    t0 = time.perf_counter()
    for v in x:
        explain(fast, v)
    sec = (time.perf_counter() - t0) / n
    total = 2 * len(load_states("main")["m"]) + len(load_states("run12")["m"])
    print(f"  one decision: {sec:.3f} s on one core; {total:,} explanations: {sec * total / 3600:.1f} core-hours "
          f"(at best {sec * total / 3600 / 8:.1f} h with 8 workers; expect more, since cores slow each other down)")


# ------------------------------------------------------------------------------------------ self-test
def test():
    from itertools import permutations
    rng = np.random.default_rng(np.random.SeedSequence((20261105, 5, 91)))
    # (1) the weights: against the definition (average over all orders) for 4 players
    v = rng.normal(size=16)
    want = np.zeros(4)
    for order in permutations(range(4)):
        have = 0
        for i in order:
            want[i] += (v[have | 1 << i] - v[have]) / 24
            have |= 1 << i
    assert np.allclose(v @ shapley_matrix(4), want)
    ref = rng.normal(0, 0.4, (SIZE, N)).astype(np.float32)
    x = rng.normal(0, 0.4, (6, N)).astype(np.float32)
    plain = lambda f: lambda y: set_values(f, y, ref)
    # (2) static policy: every part is 0
    phi, grp, base = explain(plain(lambda z: np.ones(len(z))), x[0])
    assert np.abs(phi).max() < 1e-12 and np.abs(grp).max() < 1e-12 and np.isclose(base, 1)
    # (3) linear policy: part = weight x (value - reference average); a group is the sum of its inputs
    c = rng.normal(0, 0.01, N)
    lin = lambda z: 1 + np.asarray(z, dtype=np.float64) @ c
    for y in x:
        phi, grp, base = explain(plain(lin), y)
        assert np.allclose(phi, c * (y - ref.astype(np.float64).mean(axis=0)), atol=1e-9)
        assert np.allclose(grp, [phi[list(k)].sum() for k in GROUPS.values()], atol=1e-9)
    # (4) an input the policy does not use gets 0, also when the bounds bind; inputs used alike share equally
    f = rule(surplus_ratio=-0.4, own_ae_last=0.5, own_ae_moving3=0.5)
    y = x[0].copy()
    y[2], y[4] = 0.3, 0.3
    ref2 = ref.copy()
    ref2[:, 4] = ref2[:, 2]
    phi, grp, base = explain(lambda q: set_values(f, q, ref2), y)
    assert np.abs(phi[[0, 3, 5, 6, 7, 8, 9, 10]]).max() < 1e-12 and np.isclose(phi[2], phi[4], atol=1e-9)
    assert np.isclose(base + phi.sum(), f(y[None])[0]) and np.isclose(base + grp.sum(), f(y[None])[0])
    # (5) a group is one player: with an interaction inside and across groups it is not the sum of its inputs
    inter = lambda z: 1 + 0.1 * np.asarray(z, dtype=np.float64)[:, 2] * np.asarray(z, dtype=np.float64)[:, 3] * \
        np.asarray(z, dtype=np.float64)[:, 1]
    phi, grp, base = explain(plain(inter), np.full(N, 1.0, np.float32))
    assert abs(grp[0] - phi[[2, 3, 4]].sum()) > 1e-3 and np.isclose(base + grp.sum(), 1.1)
    # (6) a network: fast = plain = the shap library; the parts add up to its premium
    net = PremiumFunction(untrained(21, 60.0), "untrained")
    fast = FastSetValues(net, ref)
    phi = np.array([explain(fast, y)[0] for y in x])
    assert max(np.abs(fast(y) - set_values(net, y, ref)).max() for y in x) < 1e-7
    assert np.abs(library_phi(net, x, ref) - phi).max() < 1e-7
    explain_all(net, x, net(x), ref)
    # (7) planted faults: another premium, or another reference group, is noticed
    try:
        explain_all(net, x, net(x) + 1e-5, ref)
        raise AssertionError("a wrong premium was NOT refused")
    except RuntimeError:
        pass
    assert np.abs(library_phi(net, x, ref[::-1] * 0.5) - phi).max() > 1e-4
    print("Stage E1-E3 checks (made-up policies only; no trained agent is loaded):")
    print("  the weights equal the definition: the average over all orders in which players can join")
    print("  static policy: all parts 0; linear policy: weight x (value - reference average); unused inputs: 0")
    print("  parts add up to the premium, for single inputs and for groups; a group is one player, not a sum")
    print("  a network: the fast version, the plain version and the shap library agree")
    print("  a wrong premium or another reference group is noticed")
    print("Stage E1-E3 test: PASS")


def main():
    p = argparse.ArgumentParser(description="Phase 5 stage E1-E3: exact SHAP values")
    g = p.add_mutually_exclusive_group(required=True)
    for k in ("test", "time", "go", "check"):
        g.add_argument(f"--{k}", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    test() if a.test else timing() if a.time else go(a.workers) if a.go else check()


if __name__ == "__main__":
    main()
