"""
Phase 5 stage E7 -- worked examples, chosen by rule (docs/explainability_protocol.md §6.4).

    python src/explainability/examples.py --test      checks on made-up books (seconds)
    python src/explainability/examples.py --run       after shap_values.py --go and --check

For Easter, COVID, crisis and combined, with seed 5:
  book        among books 0-199, the one ranked 100th by min_surplus_ratio (lowest first; ties: lower book number)
  decision a  the first after shock deaths enter the book's own data: 1 January 2020 (Easter, combined),
              2022 (COVID), 2023 (crisis)
  decision b  the solvent decision with the highest premium; if that is decision a, the next highest; ties: earlier
The other four agents are explained at the same book and years. An agent already ruined there is marked.

Output (never overwritten with other content): results/tables/p5_examples.csv, one line per agent, decision and
input: its value, its part of the premium (phi) and its group's part. Reference group: main.
"""

import argparse

import numpy as np

import policy_fn                                                          # sets threads and import paths first
from observation import FEATURES
from shap_values import GROUPS, load_shap
from state_set import BOOKS, MAIN_RUNS, REPO_ROOT, SCENARIOS, load_row, read_log, save_text_once
from training_range import table

OUT = REPO_ROOT / "results" / "tables" / "p5_examples.csv"
LEAD, RANK = 5, 100
FIRST_T = {"p4_easter2019": 1, "p4_covid2021": 3, "p4_crisis2022": 4, "p4_combined": 1}      # 1 January 2019 + t
GROUP_OF = {k: g for g, cols in GROUPS.items() for k in cols}


def pick_book(min_ratio):
    """Book number ranked RANK-th from the lowest."""
    return int(np.lexsort((np.arange(len(min_ratio)), min_ratio))[RANK - 1])


def pick_years(t, m, first):
    """(a, b) decision numbers from the solvent decisions of one book."""
    order = np.lexsort((t, -np.asarray(m)))                               # highest premium first, then earlier year
    b = next(int(t[i]) for i in order if t[i] != first)
    return first, b


def run():
    print("Stage E7: worked examples (chosen by the rule in §6.4)")
    log, data, rows = read_log(), {r: load_shap("main", r) for r in MAIN_RUNS}, []
    for scenario, first in FIRST_T.items():
        c = SCENARIOS.index(scenario)
        _, books = load_row(log, "main", scenario, f"run_{LEAD:02d}")
        j = pick_book(np.array([float(b["min_surplus_ratio"]) for b in books]))
        d = data[LEAD]
        k = (d["scenario"] == c) & (d["book"] == j)
        a, b = pick_years(d["t"][k], d["m"][k], first)
        print(f"\n  {scenario[3:]}: book {j}, decisions of 1 January {2019 + a} (a) and {2019 + b} (b)")
        for label, t in (("a", a), ("b", b)):
            for r in (LEAD, *[q for q in MAIN_RUNS if q != LEAD]):
                e = data[r]
                i = np.nonzero((e["scenario"] == c) & (e["book"] == j) & (e["t"] == t))[0]
                if len(i) == 0:
                    rows.append((scenario, j, label, 2019 + t, r, "already ruined", "", "", "", "", "", ""))
                    print(f"    ({label}) run {r}: already ruined")
                    continue
                i = i[0]
                for q, name in enumerate(FEATURES):
                    g = GROUP_OF[q]
                    rows.append((scenario, j, label, 2019 + t, r, "solvent", float(e["m"][i]), float(e["base"][i]),
                                 name, float(e["x"][i, q]), float(e["phi"][i, q]),
                                 float(e["phi_group"][i, list(GROUPS).index(g)])))
                parts = "  ".join(f"{g.split('_')[0]} {100 * e['phi_group'][i, n]:+.1f}" for n, g in enumerate(GROUPS))
                print(f"    ({label}) run {r}: premium {100 * (e['m'][i] - 1):+.1f}% = reference "
                      f"{100 * (e['base'][i] - 1):+.1f}  {parts}")
    head = "scenario,book,decision,year,run,state,premium_m,reference_m,input,value,phi,group_phi"
    print(f"\n  {OUT.name}: {save_text_once(OUT, table(head, rows))}")
    print("Stage E7: DONE")


def test():
    rng = np.random.default_rng(np.random.SeedSequence((20261105, 5, 89)))
    v = rng.permutation(BOOKS) / BOOKS
    j = pick_book(v)
    assert (v < v[j]).sum() == RANK - 1
    tied = np.zeros(BOOKS)
    assert pick_book(tied) == RANK - 1                                    # ties: lower book number first
    t = np.arange(1, 20)
    m = np.ones(19)
    m[[4, 9]] = 1.1
    assert pick_years(t, m, 1) == (1, 5)                                  # tie: the earlier year
    assert pick_years(t, m, 5) == (5, 10)                                 # highest is decision a: the next highest
    assert pick_years(t[:3], [1.0, 1.05, 1.02], 1) == (1, 2)              # ruined later: only solvent decisions
    assert {s: 2019 + k for s, k in FIRST_T.items()} == {"p4_easter2019": 2020, "p4_covid2021": 2022,
                                                         "p4_crisis2022": 2023, "p4_combined": 2020}
    print("Stage E7 checks (made-up books only):")
    print("  the book has exactly 99 books below it; ties go to the lower number")
    print("  the highest premium, or the next highest if that is the first decision; ties go to the earlier year")
    print("Stage E7 test: PASS")


def main():
    p = argparse.ArgumentParser(description="Phase 5 stage E7: worked examples")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--test", action="store_true")
    g.add_argument("--run", action="store_true")
    test() if p.parse_args().test else run()


if __name__ == "__main__":
    main()
