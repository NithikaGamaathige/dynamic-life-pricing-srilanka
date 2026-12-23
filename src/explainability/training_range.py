"""
Phase 5 B3 -- what the agents saw in training, and how often Phase 4 went outside it
(docs/explainability_protocol.md §8, "Coverage").

    python src/explainability/training_range.py --test      checks on made-up numbers (seconds)
    python src/explainability/training_range.py --build     about 5-10 minutes; progress is printed

Training-type books: 1,000 books per agent from the training generator (half without a shock, half with one),
in evaluation mode, central trend, book seeds (20261105, 3, 105, j). Runs 1-5 and 12 price them with their own
deterministic actions, exactly as in Phase 4. No input is changed: this is not a sweep.

The range of an input is the lowest and highest value one agent saw over all its training-type decisions
before ruin. A Phase 4 decision is "outside" for an input if its value is below or above that agent's range.
Outside the range the network extrapolates, so results there are read with care.

Output (never overwritten with other content)
  results/explainability/p5_training_states.npz     run, book, t, x, m (the pool for the sensitivity reference)
  results/tables/p5_training_range.csv              lowest and highest value per agent and input
  results/tables/p5_coverage.csv                    share of Phase 4 decisions outside, per agent, scenario,
                                                    decision year and input ("any" = at least one input)
"""

import argparse
import time

import numpy as np

import policy_fn                                                          # sets threads and import paths first
from observation import FEATURES
from state_set import (DECISIONS, MAIN_RUNS, OUT_DIR, REPO_ROOT, SCENARIOS, load_states, save_once,
                       save_text_once)

TABLES = REPO_ROOT / "results" / "tables"
STATES = OUT_DIR / "p5_training_states.npz"
BOOKS, CHECK = 1_000, 105
RUNS = (*MAIN_RUNS, 12)
OWN = [FEATURES.index(k) for k in ("own_ae_last", "own_ae_cumulative", "own_ae_moving3")]
MACRO = list(range(7, 11))


# ------------------------------------------------------------------------------------------ pure parts
def ranges(x):
    return x.min(axis=0), x.max(axis=0)


def outside(x, low, high):
    """(decisions x inputs) -1 below the range, +1 above it, 0 inside (the ends count as inside)."""
    return (x > high).astype(int) - (x < low).astype(int)


def coverage_rows(s, limits):
    """One row per agent, scenario, decision year and input."""
    rows = []
    for run in np.unique(s["run"]):
        for c, scenario in enumerate(SCENARIOS):
            for t in range(1, DECISIONS + 1):
                x = s["x"][(s["run"] == run) & (s["scenario"] == c) & (s["t"] == t)]
                if not len(x):
                    continue
                o = outside(x, *limits[int(run)])
                for k, name in enumerate(FEATURES):
                    rows.append((int(run), scenario, 2019 + t, name, len(x), float((o[:, k] < 0).mean()),
                                 float((o[:, k] > 0).mean())))
                rows.append((int(run), scenario, 2019 + t, "any", len(x), "", float((o != 0).any(axis=1).mean())))
    return rows


def table(header, rows):
    return "\n".join([header] + [",".join(repr(v) if isinstance(v, float) else str(v) for v in r) for r in rows]) + "\n"


# ------------------------------------------------------------------------------------------ training-type books
def price_books(run):
    """The agent's decisions before ruin on the training-type books."""
    from agents import load_agent
    from evaluate import PPOPolicy
    from inputs import load_env_inputs
    from insurance_env import SEED_ROOT, TAG_CHECK, EnvSettings, InsurancePricingEnv
    from reward_config import reward_params
    model, r = load_agent(run, require_spec=True)
    cfg = r.config()
    env = InsurancePricingEnv(reward_params(load_env_inputs(cfg), r.variant, stop_at_ruin=False), cfg,
                              EnvSettings(mode="evaluate", lag=r.lag, trend=r.trend, signals=r.signals))
    policy, out, shocked = PPOPolicy(model, r.name()), [], 0
    for j in range(BOOKS):
        obs, info = env.reset(options={"book_seed": (SEED_ROOT, TAG_CHECK, CHECK, j)})
        shocked += bool(env._book["shock"]["info"]["shock"])
        for t in range(1, env.n):
            if info["ruined"]:
                break
            x = obs
            obs, _, _, _, info = env.step(np.array([policy.act(obs, None)], dtype=np.float32))
            out.append((j, t, x, info["m"]))
    n = len(out)
    return {"run": np.full(n, run, np.int16), "book": np.array([o[0] for o in out], np.int16),
            "t": np.array([o[1] for o in out], np.int16), "x": np.array([o[2] for o in out], np.float32),
            "m": np.array([o[3] for o in out], np.float64)}, shocked


def check_training(s):
    """The books are the same for every agent, and their macro inputs are real 2001-2018 years."""
    from macro import standardise, training_matrix
    first = {}
    for run in RUNS:
        k = s["run"] == run
        first[run] = {(b, t): x for b, t, x in zip(s["book"][k], s["t"][k], s["x"][k][:, OWN + MACRO])}
    a = first[RUNS[0]]
    for run in RUNS[1:]:
        for key in a.keys() & first[run].keys():
            if not np.array_equal(a[key], first[run][key]):
                raise RuntimeError(f"run {run}: book {key} is not the same book as run {RUNS[0]}'s")
    years = np.array([standardise(v) for v in training_matrix()[1]])
    used = np.unique(s["x"][:, MACRO], axis=0)
    if not all(np.abs(years - u).max(axis=1).min() < 1e-6 for u in used):
        raise RuntimeError("a macro input is not a real 2001-2018 year")
    return len(used)


def load_training():
    if not STATES.exists():
        raise RuntimeError(f"{STATES.name} is missing: run training_range.py --build first")
    with np.load(STATES) as z:
        s = {k: z[k] for k in z.files}
    if [str(v) for v in s["features"]] != FEATURES:
        raise RuntimeError(f"{STATES.name}: inputs are not in the expected order")
    return s


def weighted(rows, name, runs, years=None):
    """Share outside, averaged within a scenario, then over scenarios (§4.1), then over the agents."""
    v = []
    for run in runs:
        for c in SCENARIOS:
            r = [q for q in rows if q[0] == run and q[1] == c and q[3] == name and (years is None or q[2] in years)]
            v.append(sum(q[4] * ((q[5] or 0.0) + q[6]) for q in r) / sum(q[4] for q in r))
    return float(np.mean(v))


def build():
    print("B3 training range (training-type books; the agents' own prices, no input is changed):")
    if STATES.exists():
        print(f"  {STATES.name} is already there: books are not priced again")
        s = load_training()
    else:
        parts = []
        for run in RUNS:
            t0 = time.time()
            p, shocked = price_books(run)
            parts.append(p)
            print(f"  run {run:>2}: {BOOKS:,} books ({shocked} with a shock), {len(p['t']):,} decisions before ruin  "
                  f"[{time.time() - t0:.0f} s]", flush=True)
        s = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        s["features"] = np.array(FEATURES)
        check_training(s)
        save_once(STATES, s)
    n_years = check_training(s)
    print(f"  the same books for every agent; macro inputs are real years only ({n_years} different years)")
    limits = {run: ranges(s["x"][s["run"] == run]) for run in RUNS}
    rng_rows = [(run, name, float(limits[run][0][k]), float(limits[run][1][k]))
                for run in RUNS for k, name in enumerate(FEATURES)]
    f = TABLES / "p5_training_range.csv"
    print(f"  {f.name}: {save_text_once(f, table('run,input,lowest,highest', rng_rows))}")
    rows = coverage_rows(load_states("main"), limits) + coverage_rows(load_states("run12"), limits)
    f = TABLES / "p5_coverage.csv"
    head = "run,scenario,year,input,decisions,share_below,share_above_or_any"
    print(f"  {f.name}: {save_text_once(f, table(head, rows))}")
    print("\n  runs 1-5: training range (widest of the five) and share of Phase 4 decisions outside it")
    print("    input                      lowest  highest   all years   2020-2024   2025-2038")
    for k, name in enumerate(FEATURES + ["any"]):
        lim = "                 " if name == "any" else \
            f"{min(limits[r][0][k] for r in MAIN_RUNS):+8.2f} {max(limits[r][1][k] for r in MAIN_RUNS):+8.2f}"
        print(f"    {name:<24} {lim}   {weighted(rows, name, MAIN_RUNS):8.1%}    "
              f"{weighted(rows, name, MAIN_RUNS, range(2020, 2025)):8.1%}    "
              f"{weighted(rows, name, MAIN_RUNS, range(2025, 2039)):8.1%}")
    print("\n  runs 1-5: decisions with at least one input outside, by scenario")
    for c in SCENARIOS:
        r = [q for q in rows if q[1] == c and q[3] == "any" and q[0] in MAIN_RUNS]
        by_year = {y: sum(q[4] * q[6] for q in r if q[2] == y) / sum(q[4] for q in r if q[2] == y)
                   for y in range(2020, 2039)}
        print(f"    {c[3:]:<17} " + "  ".join(f"{y}: {by_year[y]:4.0%}" for y in range(2020, 2026)) +
              f"   2026-38 average: {np.mean([by_year[y] for y in range(2026, 2039)]):5.1%}")
    print("B3 build: PASS")


# ------------------------------------------------------------------------------------------ checks
def test():
    rng = np.random.default_rng(np.random.SeedSequence((20261105, 5, 97)))
    train = rng.normal(size=(500, len(FEATURES))).astype(np.float32)
    low, high = ranges(train)
    assert not outside(train, low, high).any(), "training decisions must all be inside their own range"
    x = np.repeat(train[:1], 4, axis=0)
    x[1, 3], x[2, 8], x[3, 0] = high[3] * 1.001, low[8] * 1.001, high[0]       # above, below, exactly at the end
    o = outside(x, low, high)
    assert o[1, 3] == 1 and o[2, 8] == -1 and np.count_nonzero(o) == 2
    # coverage rows against a plain count, with unequal numbers per cell
    n = 4_000
    s = {"run": rng.integers(1, 3, n), "scenario": rng.integers(0, len(SCENARIOS), n),
         "t": rng.integers(1, DECISIONS + 1, n), "x": (1.4 * rng.normal(size=(n, len(FEATURES)))).astype(np.float32)}
    limits = {1: (low, high), 2: (low * 0.5, high * 0.5)}                 # each agent has its own range
    rows = coverage_rows(s, limits)
    assert sum(r[4] for r in rows if r[3] == "any") == n
    for r in (rows[5], rows[700], rows[-1]):
        run, c, t = r[0], SCENARIOS.index(r[1]), r[2] - 2019
        cell = [v for v, a, b, d in zip(s["x"], s["run"], s["scenario"], s["t"]) if (a, b, d) == (run, c, t)]
        lo, hi = limits[run]
        if r[3] == "any":
            want = np.mean([any(v[k] < lo[k] or v[k] > hi[k] for k in range(len(FEATURES))) for v in cell])
        else:
            k = FEATURES.index(r[3])
            want = np.mean([v[k] > hi[k] for v in cell])
        assert len(cell) == r[4] and np.isclose(r[6], want)
    print("B3 checks (made-up numbers only):")
    print("  values inside, above, below and exactly at the end of a range are told apart")
    print("  each agent is compared with its own range; shares equal a plain count, cell by cell")
    print("B3 test: PASS")


def main():
    p = argparse.ArgumentParser(description="Phase 5 B3: training range and coverage")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--test", action="store_true")
    g.add_argument("--build", action="store_true")
    test() if p.parse_args().test else build()


if __name__ == "__main__":
    main()
