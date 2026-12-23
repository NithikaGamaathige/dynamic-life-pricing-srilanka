"""
Phase 5 stage E8 -- test of the J16 explanation (docs/explainability_protocol.md §7).

    python src/explainability/j16_test.py --test      checks on made-up values (seconds)
    python src/explainability/j16_test.py --run       after shap_values.py --go and --check

Explanation tested: after a catastrophe the agents react more to the surplus than to deaths, which makes them
slower than the credibility rule. Easter and combined; the decisions of 1 January 2020 and 2021; books 0-199
solvent at both under the credibility rule and all five agents. SUPPORTED only if, for each of seeds 1, 2 and 3
and in both scenarios,
  1  the average premium is below the credibility rule's
  2  the average premium is below seed 4's
  3  the average |phi| of the surplus group is above that of the own-experience group (main reference)
Explanatory only: no Phase 4 result changes.

Output (never overwritten with other content): results/tables/p5_j16.csv
"""

import argparse

import numpy as np

import policy_fn                                                          # sets threads and import paths first
from shap_values import GROUPS, load_shap
from state_set import BOOKS, MAIN_RUNS, REPO_ROOT, SCENARIOS, before_ruin, load_row, read_log, save_text_once
from training_range import table

OUT = REPO_ROOT / "results" / "tables" / "p5_j16.csv"
WHERE = ("p4_easter2019", "p4_combined")
DECISIONS_T = (1, 2)                                                      # 1 January 2020 and 2021
TESTED, BETTER = (1, 2, 3), 4
OWN, SURPLUS = list(GROUPS).index("own_experience"), list(GROUPS).index("surplus")


def judge(m, credibility, surplus, own):
    """{(seed, condition): held} for one scenario, from averages by seed."""
    return {(r, c): bool(v) for r in TESTED for c, v in (
        (1, m[r] < credibility), (2, m[r] < m[BETTER]), (3, surplus[r] > own[r]))}


def averages(d, c, books):
    """(average premium, average |phi| surplus group, average |phi| own group) over the books and both decisions."""
    k = (d["scenario"] == c) & np.isin(d["t"], DECISIONS_T) & np.isin(d["book"], books)
    if k.sum() != len(books) * len(DECISIONS_T):
        raise RuntimeError("a decision is missing")
    g = np.abs(d["phi_group"][k])
    return float(d["m"][k].mean()), float(g[:, SURPLUS].mean()), float(g[:, OWN].mean())


def run():
    print("Stage E8: test of the J16 explanation")
    log, data, rows, held = read_log(), {r: load_shap("main", r) for r in MAIN_RUNS}, [], {}
    for scenario in WHERE:
        c = SCENARIOS.index(scenario)
        cred, _ = load_row(log, "main", scenario, "credibility")
        ok = before_ruin(cred["surplus"])[:, 1]                           # solvent at t = 2 means solvent at t = 1
        for r in MAIN_RUNS:
            d = data[r]
            ok &= np.isin(np.arange(BOOKS), d["book"][(d["scenario"] == c) & (d["t"] == 2)])
        books = np.nonzero(ok)[0]
        rule = float(cred["m"][np.ix_(books, DECISIONS_T)].mean())
        v = {r: averages(data[r], c, books) for r in MAIN_RUNS}
        res = judge({r: q[0] for r, q in v.items()}, rule, {r: q[1] for r, q in v.items()},
                    {r: q[2] for r, q in v.items()})
        held.update({(scenario, *k): h for k, h in res.items()})
        print(f"\n  {scenario[3:]}: {len(books)} books; average premium over 1 January 2020 and 2021; credibility rule "
              f"{rule:.4f}")
        rows.append((scenario, "credibility", len(books), rule, "", "", "", "", ""))
        for r in MAIN_RUNS:
            cond = [("yes" if res[r, k] else "no") if r in TESTED else "" for k in (1, 2, 3)]
            rows.append((scenario, f"run_{r:02d}", len(books), *v[r], *cond))
            note = f"   conditions 1-3: {', '.join(cond)}" if r in TESTED else ""
            print(f"    seed {r}: premium {v[r][0]:.4f}   average |phi|: surplus {v[r][1]:.4f}, own experience "
                  f"{v[r][2]:.4f}{note}")
    failed = [k for k, h in held.items() if not h]
    result = "not supported" if failed else "supported"
    rows.append(("both", "J16 explanation", "", "", "", "", "", "", result))
    print(f"\n  {len(held) - len(failed)} of {len(held)} comparisons hold. J16 explanation: {result.upper()}")
    for s, r, k in failed:
        print(f"    fails: {s[3:]}, seed {r}, condition {k}")
    head = ("scenario,policy,books,average_m,average_abs_phi_surplus,average_abs_phi_own,below_credibility,below_seed4,"
            "surplus_above_own_or_result")
    print(f"  {OUT.name}: {save_text_once(OUT, table(head, rows))}")
    print("Stage E8: DONE")


def test():
    m = {1: 1.02, 2: 1.03, 3: 1.01, 4: 1.06, 5: 1.0}
    s, o = dict.fromkeys(MAIN_RUNS, 0.02), dict.fromkeys(MAIN_RUNS, 0.01)
    assert all(judge(m, 1.1, s, o).values()) and len(judge(m, 1.1, s, o)) == 9
    assert [k for k, h in judge(m, 1.025, s, o).items() if not h] == [(2, 1)]                # above the rule
    assert [k for k, h in judge({**m, 4: 1.015}, 1.1, s, o).items() if not h] == [(1, 2), (2, 2)]
    assert [k for k, h in judge(m, 1.1, {**s, 3: 0.01}, o).items() if not h] == [(3, 3)]     # equal is not above
    n = 6 * 19 * 4
    d = {"scenario": np.repeat(np.arange(6), 76), "book": np.tile(np.repeat(np.arange(4), 19), 6),
         "t": np.tile(np.arange(1, 20), 24), "m": np.ones(n), "phi_group": np.zeros((n, len(GROUPS)))}
    k = (d["scenario"] == 3) & (d["t"] <= 2) & np.isin(d["book"], [0, 2])
    d["m"][k], d["phi_group"][k, SURPLUS], d["phi_group"][k, OWN] = 1.1, -0.03, 0.02
    assert np.allclose(averages(d, 3, [0, 2]), (1.1, 0.03, 0.02)) and np.allclose(averages(d, 3, [1, 3]), (1, 0, 0))
    try:
        averages(d, 3, [0, 9])
        raise AssertionError("a missing book was NOT refused")
    except RuntimeError:
        pass
    print("Stage E8 checks (made-up values only):")
    print("  each condition can fail on its own, and only it is then reported; equal does not count as above or below")
    print("  averages use the two decisions and the chosen books of one scenario; a missing book is refused")
    print("Stage E8 test: PASS")


def main():
    p = argparse.ArgumentParser(description="Phase 5 stage E8: J16 explanation")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--test", action="store_true")
    g.add_argument("--run", action="store_true")
    test() if p.parse_args().test else run()


if __name__ == "__main__":
    main()
