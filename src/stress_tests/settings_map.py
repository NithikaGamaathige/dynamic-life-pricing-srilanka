"""
C2 -- evaluation settings map and the Phase 4 run table (protocol §1, §4; plan steps C2 and D1).

    python src/stress_tests/settings_map.py        (from the repository root; about 30 seconds)

Every PPO agent is evaluated in the setting it was trained in (failure mode 2), and every setting has
its own static and credibility rows on the same books (failure mode 3). One row of the run table =
one (setting, scenario file, policy) evaluated on books j = 0 .. books - 1 with book seeds
(20261105, 2, 4, j); a policy with fewer books uses the first books of the same set, so it stays paired.

  setting   alpha  N        lag trend   signals  scenario files            policies (books)
  main      0.6    10,000   1   central both     6 main                    static, credibility, oracle,
                                                                           runs 1-5 (10,000); runs 8, 9 (5,000)
  beta      0.6    10,000   1   central both     2 beta (COVID)            static, credibility, oracle, runs 1-5 (5,000)
  n100k     0.6    100,000  1   central both     control, COVID, combined  static, credibility, oracle, runs 1-5 (5,000)
  alpha05   0.5    10,000   1   central both     6 main                    static, credibility, run 6 (5,000)
  alpha07   0.7    10,000   1   central both     6 main                    static, credibility, run 7 (5,000)
  lag2      0.6    10,000   2   central both     6 main                    static, credibility, run 10 (5,000)
  rtrend    0.6    10,000   1   random  both     5 *_rt + fast improvement static, credibility, run 11 (5,000)
  own       0.6    10,000   1   central own      6 main                    static, credibility, run 12 (5,000)

Runs 8 and 9 differ from the main agents only in their reward weights, which do not enter any
evaluation metric (m_ref does not depend on the weights), so they share the main setting's rows.

Checks (all must pass):
  1. each agent's setting equals its row in the frozen run table (alpha, lag, trend, signals)
  2. all 12 agents load through agents.load_agent(run, require_spec=True); the evaluation
     environment's observation space equals the agent's
  3. smoke test on the frozen toy scenario data/scenarios/toy_no_shock.json (never a Phase 4 file,
     integrity rule 2), one book per agent: 19 finite actions in [-1, 1] (run 11 is skipped: the toy
     file's central trend does not match its random-trend setting; its load and spaces are checked)
  4. every scenario file of a setting is accepted by load_scenario in that setting (trend match)
  5. every agent row has static and credibility rows with the same setting, scenario and at least
     as many books; every row's books are 5,000 or 10,000 (A4-a); seed_id 4 everywhere
Output: results/tables/p4_run_table.csv (one row per evaluation, with the book-steps it will take)
Protocol: docs/stress_test_protocol.md §1, §4 and the C2 step note.
"""

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("baseline", "environment", "agents"):
    sys.path.insert(0, str(REPO_ROOT / "src" / sub))
from evaluate import PPOPolicy, run_one                                   # frozen (read only)
from inputs import EnvConfig                                              # frozen
from insurance_env import EnvSettings, InsurancePricingEnv               # frozen
from runs import get_run                                                  # frozen
from scenarios import load_scenario                                       # frozen

SC_DIR = REPO_ROOT / "data" / "stress_scenarios"
TOY = REPO_ROOT / "data" / "scenarios" / "toy_no_shock.json"
OUT = REPO_ROOT / "results" / "tables" / "p4_run_table.csv"
SEED_ID = 4
MAIN6 = ["p4_control", "p4_easter2019", "p4_covid2021", "p4_crisis2022", "p4_combined", "p4_fast_improvement"]
RT6 = ["p4_control_rt", "p4_easter2019_rt", "p4_covid2021_rt", "p4_crisis2022_rt", "p4_combined_rt",
       "p4_fast_improvement"]
BETA = ["p4_covid2021_beta050", "p4_covid2021_beta150"]
N100K = ["p4_control", "p4_covid2021", "p4_combined"]
BENCH = ["static", "credibility"]

SETTINGS = {   # name: (alpha, N, lag, trend, signals, scenarios, [(policy, run or None, books)])
    "main": (0.6, 10_000, 1, "central", "both", MAIN6,
             [("static", None, 10_000), ("credibility", None, 10_000), ("oracle", None, 10_000)]
             + [(f"run_{r:02d}", r, 10_000) for r in range(1, 6)] + [("run_08", 8, 5_000), ("run_09", 9, 5_000)]),
    "beta": (0.6, 10_000, 1, "central", "both", BETA,
             [("static", None, 5_000), ("credibility", None, 5_000), ("oracle", None, 5_000)]
             + [(f"run_{r:02d}", r, 5_000) for r in range(1, 6)]),
    "n100k": (0.6, 100_000, 1, "central", "both", N100K,
              [("static", None, 5_000), ("credibility", None, 5_000), ("oracle", None, 5_000)]
              + [(f"run_{r:02d}", r, 5_000) for r in range(1, 6)]),
    "alpha05": (0.5, 10_000, 1, "central", "both", MAIN6,
                [("static", None, 5_000), ("credibility", None, 5_000), ("run_06", 6, 5_000)]),
    "alpha07": (0.7, 10_000, 1, "central", "both", MAIN6,
                [("static", None, 5_000), ("credibility", None, 5_000), ("run_07", 7, 5_000)]),
    "lag2": (0.6, 10_000, 2, "central", "both", MAIN6,
             [("static", None, 5_000), ("credibility", None, 5_000), ("run_10", 10, 5_000)]),
    "rtrend": (0.6, 10_000, 1, "random", "both", RT6,
               [("static", None, 5_000), ("credibility", None, 5_000), ("run_11", 11, 5_000)]),
    "own": (0.6, 10_000, 1, "central", "own", MAIN6,
            [("static", None, 5_000), ("credibility", None, 5_000), ("run_12", 12, 5_000)]),
}


def eval_env(setting):
    """The evaluation environment of one setting (runs to the end of the term)."""
    alpha, N, lag, trend, signals, _, _ = SETTINGS[setting]
    run = get_run({0.5: 6, 0.6: 1, 0.7: 7}[alpha])           # reward params of this alpha (weights unused)
    cfg = replace(run.config(), N=N)
    return InsurancePricingEnv(run.reward(stop_at_ruin=False), cfg,
                               EnvSettings(mode="evaluate", lag=lag, trend=trend, signals=signals))


def run_table():
    rows = []
    for setting, (alpha, N, lag, trend, signals, scenarios, policies) in SETTINGS.items():
        for sc in scenarios:
            for policy, run, books in policies:
                rows.append({"row": len(rows) + 1, "setting": setting, "alpha": alpha, "N": N, "lag": lag,
                             "trend": trend, "signals": signals, "scenario": sc, "policy": policy,
                             "run": "" if run is None else run, "books": books, "seed_id": SEED_ID,
                             "book_steps": books * 19})
    return rows


def checks(rows):
    from agents import load_agent
    agents_seen, worst = {}, {}
    for setting, (alpha, N, lag, trend, signals, scenarios, policies) in SETTINGS.items():
        env = eval_env(setting)
        for sc in scenarios:                                                        # check 4
            load_scenario(SC_DIR / f"{sc}.json", env)
        for policy, run, books in policies:
            if run is None:
                continue
            r = get_run(run)
            assert (r.alpha, r.lag, r.trend, r.signals) == (alpha, lag, trend, signals), \
                f"{policy} trained in a different setting from '{setting}'"            # check 1
            if run not in agents_seen:
                model, _ = load_agent(run, require_spec=True)                          # check 2
                assert model.observation_space == env.observation_space, f"{policy}: observation space"
                assert model.action_space == env.action_space, f"{policy}: action space"
                if trend == "central":                                                 # check 3
                    tsc, tspec, _ = load_scenario(TOY, env)
                    _, rec = run_one(PPOPolicy(model, policy), env, tsc, tspec["seed_id"], 0)
                    a = (rec["m"][1:] - 1.0) / 0.2
                    assert len(a) == 19 and np.all(np.isfinite(a)) and np.all(np.abs(a) <= 1 + 1e-6)
                    worst[policy] = (float(rec["m"][1:].min()), float(rec["m"][1:].max()))
                else:
                    worst[policy] = None
                agents_seen[run] = setting
    assert sorted(agents_seen) == list(range(1, 13)), f"agents covered: {sorted(agents_seen)}"
    keyed = {(r["setting"], r["scenario"], r["policy"]): r for r in rows}               # check 5
    for r in rows:
        assert r["books"] in (5_000, 10_000) and r["seed_id"] == SEED_ID
        if r["run"] != "":
            for bench in BENCH:
                b = keyed.get((r["setting"], r["scenario"], bench))
                assert b is not None and b["books"] >= r["books"], f"row {r['row']}: no {bench} counterpart"
    assert len(keyed) == len(rows), "duplicate rows"
    return agents_seen, worst


def write(rows):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    rows = run_table()
    agents_seen, worst = checks(rows)
    write(rows)
    print("C2 evaluation settings map and run table:")
    for setting, (alpha, N, lag, trend, signals, scenarios, policies) in SETTINGS.items():
        n_rows = sum(1 for r in rows if r["setting"] == setting)
        books = sum(r["books"] for r in rows if r["setting"] == setting)
        print(f"  {setting:8s} alpha {alpha} N {N:>7,} lag {lag} {trend:7s} {signals:4s} "
              f"{len(scenarios)} files x {len(policies)} policies = {n_rows:3d} rows, {books:>9,} books")
    print(f"  total {len(rows)} rows, {sum(r['books'] for r in rows):,} books, "
          f"{sum(r['book_steps'] for r in rows):,} book-years")
    print("  check 1: every agent evaluated in its training setting")
    print("  check 2: all 12 agents load against models/agents_spec.json; spaces match")
    print("  check 3: toy smoke test, actions finite and in range: " +
          ", ".join(f"{k} m {v[0]:.3f}-{v[1]:.3f}" if v else f"{k} skipped (random trend)" for k, v in worst.items()))
    print("  check 4: every scenario file accepted in its setting")
    print("  check 5: every agent row has paired static and credibility rows; books 5,000 / 10,000; seed_id 4")
    print("  no Phase 4 scenario was run (integrity rule 2)")
    print(f"  wrote {OUT.relative_to(REPO_ROOT)}")
    print("C2 settings map: PASS")


if __name__ == "__main__":
    main()
