"""
Phase 5 stage D1-D3 -- do the agents ignore the macro inputs? (docs/explainability_protocol.md §5, M1-M3)

    python src/explainability/macro_test.py --test       checks on made-up policies (seconds)
    python src/explainability/macro_test.py --go         THE TEST (refused before the B6 freeze; after stage C)

The four macro inputs affect nothing in the simulated world, so an agent that learned only real patterns would
not react to them.
  M1  every decision with its macro inputs replaced by each real year 2001-2018 (all four together). R is the
      range of m over the 18 versions. The agent IGNORES macro if R < 0.01 in at least 95% of its decisions
      (shares averaged within a scenario, then over the six); otherwise it REACTS. No overall verdict.
  M2  every decision with each actual 2019-2023 vector, minus the same decision with all four at 0 (the
      2001-2018 average). Also, for the decisions that really saw those values (1 January 2020-2024), the
      premium charged minus the premium with macro at 0 (amendment 1).
  M3  the M1 range beside the ranges for surplus, own A/E together and all mortality inputs together.
Run 12 is reported the same way, descriptive only.

Output (never overwritten with other content)
  results/tables/p5_macro_m1.csv, p5_macro_m2.csv, p5_macro_m3.csv
"""

import argparse
import csv

import numpy as np

import policy_fn                                                          # sets threads and import paths first
from guard import frozen_policy, require_code_freeze
from macro import load_macro_table, standardise, training_matrix
from observation import FEATURES, OBS_HIGH, OBS_LOW
from state_set import MAIN_RUNS, REPO_ROOT, load_states, save_text_once
from sweeps import EPS, PASS_SHARE, curves, measures, made_up_states, rule, select, weights
from training_range import table

TABLES = REPO_ROOT / "results" / "tables"
MACRO = [k for k, n in enumerate(FEATURES) if n.startswith("macro_")]
LIMIT = 0.01
RECENT = range(2019, 2024)
assert MACRO == [7, 8, 9, 10]


def real_years():
    """(18 x 4) macro inputs of 2001-2018 and (5 x 4) of 2019-2023, exactly as an agent sees them."""
    see = lambda v: np.clip(standardise(v), OBS_LOW, OBS_HIGH).astype(np.float32)
    recent = load_macro_table()
    return see(training_matrix()[1]), np.array([see(recent[y]) for y in RECENT])


def ignores(r):
    return r < LIMIT - EPS


def m1(f, s, years):
    r = measures(curves(f, s["x"], MACRO, years), 1)[1]
    w = weights(s["scenario"])
    share = float(w @ ignores(r))
    order = np.argsort(r)
    p95 = float(r[order][min(np.searchsorted(np.cumsum(w[order]), 0.95), len(r) - 1)])
    return {"share_ignoring": share, "result": "ignores" if share >= PASS_SHARE - EPS else "reacts",
            "average_range": float(w @ r), "range_95pct": p95, "largest_range": float(r.max())}


def m2(f, s, recent):
    w = weights(s["scenario"])
    base = curves(f, s["x"], MACRO, np.zeros((1, 4)))[:, 0]
    late = s["t"] >= 6                                                    # macro inputs are 0 from 1 January 2025
    if np.any(s["x"][late][:, MACRO] != 0) or np.abs(base[late] - s["m"][late]).max() > 1e-6:
        raise RuntimeError("setting macro to 0 changes a decision that already had macro at 0 (prediction Q4)")
    out, m = [], curves(f, s["x"], MACRO, recent)
    for k, y in enumerate(RECENT):
        k_own = s["t"] == y - 2018                                        # year y is seen on 1 January y + 1
        if np.abs(s["x"][k_own][:, MACRO] - recent[k]).max() > 1e-5:
            raise RuntimeError(f"the decisions of 1 January {y + 1} did not see the macro values of {y}")
        d, own, w_own = m[:, k] - base, (s["m"] - base)[k_own], weights(s["scenario"][k_own])
        out.append({"macro_year": y, "average_change": float(w @ d), "average_abs_change": float(w @ np.abs(d)),
                    "seen_on_1_jan": y + 1, "own_decisions": int(k_own.sum()), "own_average_change": float(w_own @ own),
                    "own_average_abs_change": float(w_own @ np.abs(own)), "own_lowest": float(own.min()),
                    "own_highest": float(own.max())})
    return out


def go():
    require_code_freeze()
    need = {w: TABLES / f"p5_sweep_shares_{w}.csv" for w in ("main", "run12")}
    if not all(p.exists() for p in need.values()):
        raise RuntimeError("the sweep tables are missing: run sweeps.py --go first (M3 compares with them)")
    size = {}
    for p in need.values():
        with open(p, newline="", encoding="utf-8") as f:
            size.update({(int(r["run"]), r["sweep"]): float(r["average_range"]) for r in csv.DictReader(f)
                         if r["kind"] == "one_year"})
    print("Stage D1-D3: macro test (frozen agents, saved Phase 4 decisions)")
    years, recent = real_years()
    r1, r2, r3 = [], [], []
    for which, runs in (("main", MAIN_RUNS), ("run12", (12,))):
        s_all = load_states(which)
        for run in runs:
            f, s = frozen_policy(run), select(s_all, run)
            a, b = m1(f, s, years), m2(f, s, recent)
            r1.append((run, *a.values()))
            r2 += [(run, *q.values()) for q in b]
            r3.append((run, a["average_range"], size[run, "surplus"], size[run, "own_together"],
                       size.get((run, "mortality_together"), "")))
            crisis = next(q for q in b if q["macro_year"] == 2022)
            print(f"  run {run:>2}: {a['result'].upper():<8} m moves < 0.01 in {a['share_ignoring']:6.1%} of decisions; "
                  f"average range {a['average_range']:.4f}; 2022 values on 1 Jan 2023: "
                  f"{crisis['own_average_change']:+.4f}", flush=True)
    n = sum(r[2] == "ignores" for r in r1 if r[0] in MAIN_RUNS)
    print(f"  main agents that ignore macro: {n} of 5 (no overall verdict; run 12 is descriptive)")
    for stem, head, body in (
            ("p5_macro_m1", "run,share_ignoring,result,average_range,range_95pct,largest_range", r1),
            ("p5_macro_m2", "run," + ",".join(b[0]), r2),
            ("p5_macro_m3", "run,macro_range,surplus_range,own_together_range,mortality_together_range", r3)):
        p = TABLES / f"{stem}.csv"
        print(f"  {p.name}: {save_text_once(p, table(head, body))}")
    print("Stage D1-D3: DONE")


def test():
    rng = np.random.default_rng(np.random.SeedSequence((20261105, 5, 92)))
    years, recent = real_years()
    # (1) the macro values are the ones the frozen environment feeds the agents
    assert years.shape == (18, 4) and np.allclose(years.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(years.std(axis=0, ddof=1), 1, atol=1e-6) and recent[3, 3] == 10 and recent[3, 0] < -5
    s = made_up_states(rng, 6 * 19 * 12)
    s["x"][:, MACRO] = 0
    for k, y in enumerate(RECENT):
        s["x"][np.ix_(s["t"] == y - 2018, MACRO)] = recent[k]

    def run(f):
        q = {**s, "m": f(s["x"])}
        return m1(f, q, years), m2(f, q, recent)
    # (2) a policy that never looks at macro ignores it, whatever else it does
    a, b = run(rule(surplus_ratio=-0.1, own_ae_last=0.1))
    assert a["result"] == "ignores" and a["share_ignoring"] > 1 - 1e-9 and a["largest_range"] < 1e-9
    assert all(abs(q["own_average_change"]) < 1e-9 for q in b)
    # (3) a planted reaction to GDP is found, with the size worked out by hand
    g = 0.01
    a, b = run(rule(macro_gdp_growth=g))
    assert a["result"] == "reacts" and np.isclose(a["average_range"], g * np.ptp(years[:, 0]), atol=1e-6)
    for k, q in enumerate(b):
        assert np.isclose(q["average_change"], g * recent[k, 0], atol=1e-6)
        assert np.isclose(q["own_average_change"], g * recent[k, 0], atol=1e-6)
    a, _ = run(rule(macro_gdp_growth=0.0099 / np.ptp(years[:, 0])))
    assert a["result"] == "ignores"
    # (4) four small reactions that each stay below 0.01 can add up; swapping whole years finds it
    c = 0.0024 * np.array([1, -1, -1, -1])
    f = lambda x: 1 + np.asarray(x, dtype=np.float64)[:, MACRO] @ c
    single = [np.ptp(c[k] * years[:, k]) for k in range(4)]
    a, _ = run(f)
    assert max(single) < LIMIT and a["result"] == "reacts" and np.isclose(a["average_range"], np.ptp(years @ c))
    # (5) reacting in 3% of decisions is allowed, in 8% it is not
    s["x"][:, 0] = rng.permutation(len(s["t"])) / len(s["t"])
    for share, want in ((0.03, "ignores"), (0.08, "reacts")):
        a, _ = run(lambda x: np.where(x[:, 0] < share, rule(macro_gdp_growth=0.02)(x), 1.0))
        assert a["result"] == want
    # (6) wrong data are refused: macro values in the wrong year, or not 0 from 2025 on
    f = rule(macro_gdp_growth=g)
    for t, v in ((3, recent[0]), (9, recent[1])):
        x = s["x"].copy()
        x[np.ix_(s["t"] == t, MACRO)] = v
        try:
            m2(f, {**s, "x": x, "m": f(x)}, recent)
            raise AssertionError("macro values in the wrong year were NOT refused")
        except RuntimeError:
            pass
    print("Stage D1-D3 checks (made-up policies only; no trained agent is loaded):")
    print("  the 18 training years and 2019-2023 are standardised and clipped as the agents see them")
    print("  a policy that never looks at macro 'ignores' it; a planted GDP reaction is found, with the right size")
    print("  four reactions too small to see one at a time are found when whole years are swapped")
    print("  reacting in 3% of decisions is allowed, in 8% it is not")
    print("  macro values in the wrong year are refused")
    print("Stage D1-D3 test: PASS")


def main():
    p = argparse.ArgumentParser(description="Phase 5 stage D1-D3: macro test")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--test", action="store_true")
    g.add_argument("--go", action="store_true")
    test() if p.parse_args().test else go()


if __name__ == "__main__":
    main()
