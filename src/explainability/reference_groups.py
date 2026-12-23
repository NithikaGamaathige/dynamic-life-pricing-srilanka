"""
Phase 5 B4 -- the SHAP reference groups (docs/explainability_protocol.md §6.2, seeds in §8).

    python src/explainability/reference_groups.py --test      checks on made-up decisions (seconds)
    python src/explainability/reference_groups.py --build     draws and saves the three groups (seconds)

A SHAP value compares a decision with a reference group, so the group is drawn once, by rule, and saved.
  main        200 no-shock control decisions of runs 1-5: 2 for each of the 95 agent-by-year pairs, and 1 more
              for 10 pairs drawn at random. The same 200 are used for all five agents.   seed (20261105, 5, 1)
  training    200 decisions drawn the same way from the training-type books (B3).        seed (20261105, 5, 3)
  run12       200 of run 12's own control decisions: 10 for each of the 19 years, and 1 more for 10 years
              drawn at random. Its national input is always 0.                           seed (20261105, 5, 4)
No agent is evaluated.

Output (never overwritten with other content)
  results/explainability/p5_reference_<group>.npz    x (200 x 11), run, book, t
  results/tables/p5_reference_groups.csv             lowest, average and highest input value per group
"""

import argparse

import numpy as np

import policy_fn                                                          # sets threads and import paths first
from observation import FEATURES
from state_set import (DECISIONS, MAIN_RUNS, NATIONAL, OUT_DIR, REPO_ROOT, SCENARIOS, load_states, save_once,
                       save_text_once)
from training_range import load_training, table

SIZE = 200
SEEDS = {"main": (20261105, 5, 1), "training": (20261105, 5, 3), "run12": (20261105, 5, 4)}
CONTROL = SCENARIOS.index("p4_control")
SUMMARY = REPO_ROOT / "results" / "tables" / "p5_reference_groups.csv"


def draw(s, runs, seed):
    """SIZE decisions spread evenly over the (agent, year) pairs, without repeats. Returns row numbers."""
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    pairs = [(r, t) for r in runs for t in range(1, DECISIONS + 1)]
    take = np.full(len(pairs), SIZE // len(pairs))
    take[rng.choice(len(pairs), SIZE - take.sum(), replace=False)] += 1
    out = []
    for (r, t), n in zip(pairs, take):
        pool = np.nonzero((s["run"] == r) & (s["t"] == t))[0]
        if len(pool) < n:
            raise RuntimeError(f"run {r}, decision {t}: only {len(pool)} decisions to draw from")
        out.extend(rng.choice(pool, n, replace=False))
    return np.array(out)


def pick(s, idx):
    return {k: s[k][idx] for k in ("run", "book", "t", "x")}


def control_only(s):
    k = s["scenario"] == CONTROL
    return {n: s[n][k] for n in ("run", "book", "t", "x")}


def load_reference(group="main"):
    """(200 x 11) reference decisions. The only way later Phase 5 code should read them."""
    path = OUT_DIR / f"p5_reference_{group}.npz"
    if not path.exists():
        raise RuntimeError(f"{path.name} is missing: run reference_groups.py --build first")
    with np.load(path) as z:
        if [str(v) for v in z["features"]] != FEATURES or z["x"].shape != (SIZE, len(FEATURES)):
            raise RuntimeError(f"{path.name}: not {SIZE} decisions with the expected inputs")
        return z["x"]


def build():
    print("B4 SHAP reference groups (no agent is evaluated):")
    pools = {"main": (control_only(load_states("main")), MAIN_RUNS), "training": (load_training(), MAIN_RUNS),
             "run12": (control_only(load_states("run12")), (12,))}
    rows = []
    for g, (pool, runs) in pools.items():
        r = pick(pool, draw(pool, runs, SEEDS[g]))
        if g == "run12" and np.any(r["x"][:, NATIONAL] != 0):
            raise RuntimeError("run 12's reference group has a national signal")
        path = OUT_DIR / f"p5_reference_{g}.npz"
        state = save_once(path, {**r, "features": np.array(FEATURES)})
        per_run, per_year = np.unique(r["run"], return_counts=True)[1], np.unique(r["t"], return_counts=True)[1]
        print(f"  {path.name}: {len(r['t'])} decisions from {len(pool['t']):,}, {per_run.min()}-{per_run.max()} per agent, "
              f"{per_year.min()}-{per_year.max()} per year, {state}")
        rows += [(g, n, float(r["x"][:, k].min()), float(r["x"][:, k].astype(float).mean()), float(r["x"][:, k].max()))
                 for k, n in enumerate(FEATURES)]
    print(f"  {SUMMARY.name}: {save_text_once(SUMMARY, table('group,input,lowest,average,highest', rows))}")
    print("\n    average input value          main   training      run12")
    for k, n in enumerate(FEATURES):
        print(f"    {n:<24} " + " ".join(f"{r[3]:+10.3f}" for r in rows if r[1] == n))
    print("B4 build: PASS")


def test():
    rng = np.random.default_rng(np.random.SeedSequence((20261105, 5, 96)))
    n = 30_000
    s = {"run": rng.integers(1, 6, n), "t": rng.integers(1, DECISIONS + 1, n), "book": np.arange(n),
         "scenario": rng.integers(0, len(SCENARIOS), n), "x": rng.normal(size=(n, len(FEATURES))).astype(np.float32)}
    c = control_only(s)
    assert len(c["t"]) == (s["scenario"] == CONTROL).sum() and np.all(s["scenario"][c["book"]] == CONTROL)
    idx = draw(c, MAIN_RUNS, (20261105, 5, 95))
    r = pick(c, idx)
    pairs = np.unique(np.column_stack([r["run"], r["t"]]), axis=0, return_counts=True)
    assert len(idx) == SIZE == len(set(idx)) and len(pairs[0]) == 95
    assert sorted(set(pairs[1])) == [2, 3] and (pairs[1] == 3).sum() == 10
    assert all(np.array_equal(r["x"][a], s["x"][r["book"][a]]) for a in range(SIZE))      # rows stay whole
    assert np.array_equal(idx, draw(c, MAIN_RUNS, (20261105, 5, 95)))                     # same seed, same group
    assert not np.array_equal(idx, draw(c, MAIN_RUNS, (20261105, 5, 94)))
    one = {**c, "run": np.full(len(c["t"]), 12)}
    per_year = np.unique(one["t"][draw(one, (12,), (20261105, 5, 93))], return_counts=True)[1]
    assert len(per_year) == 19 and sorted(set(per_year)) == [10, 11] and (per_year == 11).sum() == 10
    few = {k: v[(c["t"] != 7) | (c["run"] != 3)] for k, v in c.items()}                   # an empty pair is refused
    try:
        draw(few, MAIN_RUNS, (20261105, 5, 95))
        raise AssertionError("an empty agent-by-year pair was NOT refused")
    except RuntimeError:
        pass
    print("B4 checks (made-up decisions only):")
    print("  200 different decisions: 2 or 3 for each of the 95 agent-by-year pairs (10 pairs have 3)")
    print("  run 12: 10 or 11 for each of the 19 years (10 years have 11)")
    print("  only control decisions are drawn; inputs stay with their own decision; same seed, same group")
    print("  a missing agent-by-year pair is refused")
    print("B4 test: PASS")


def main():
    p = argparse.ArgumentParser(description="Phase 5 B4: SHAP reference groups")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--test", action="store_true")
    g.add_argument("--build", action="store_true")
    test() if p.parse_args().test else build()


if __name__ == "__main__":
    main()
