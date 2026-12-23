"""
Phase 5 stage E4-E6 -- what the agents respond to (docs/explainability_protocol.md §6.3).

    python src/explainability/shap_analysis.py --test      checks on made-up values (seconds)
    python src/explainability/shap_analysis.py --run       after shap_values.py --go and --check, and sweeps.py --go

  Importance   average |phi| per agent, equal weight to the six scenarios (§4.1), for the 11 inputs and the 5
               groups; 95% percentile bootstrap over whole books (1,000 resamples, seed (20261105, 5, 2)), the
               same books in every scenario and for every agent
  Agreement    Kendall's W of the five agents' rankings (1 = same order, 0 = no agreement)
  Direction    Spearman correlation of each H3 signal with its phi, on the decisions of that signal's sweep,
               beside the sweep's pass share. The sweep decides H3, not this.
  Both reference groups are reported (E6). Run 12 is descriptive, against its own reference group.

Output (never overwritten with other content)
  results/tables/p5_shap_importance.csv, p5_shap_agreement.csv, p5_shap_direction.csv
"""

import argparse
import csv

import numpy as np

import policy_fn                                                          # sets threads and import paths first
from observation import FEATURES
from scipy.stats import spearmanr
from shap_values import GROUPS, load_shap
from state_set import BOOKS, MAIN_RUNS, REPO_ROOT, SCENARIOS, save_text_once
from sweeps import VERDICT_SWEEPS, weights
from training_range import table

TABLES = REPO_ROOT / "results" / "tables"
RESAMPLES = 1_000
SEED = (20261105, 5, 2)
SETS = (("main", MAIN_RUNS), ("training", MAIN_RUNS), ("run12", (12,)))
KINDS = {"input": ("phi", FEATURES), "group": ("phi_group", list(GROUPS))}


def book_draws():
    """(resamples x 200) how often each book is drawn. One draw serves every scenario and agent."""
    rng = np.random.default_rng(np.random.SeedSequence(SEED))
    picks = rng.integers(0, BOOKS, size=(RESAMPLES, BOOKS))
    return np.stack([np.bincount(p, minlength=BOOKS) for p in picks]).astype(float)


def importance(phi, scenario, book, draws):
    """(average |phi|, lowest, highest of the 95% interval) per column."""
    a = np.abs(phi)
    point, boot = weights(scenario) @ a, np.zeros((len(draws), a.shape[1]))
    for c in range(len(SCENARIOS)):
        k = scenario == c
        count = np.bincount(book[k], minlength=BOOKS).astype(float)
        total = np.stack([np.bincount(book[k], a[k, i], minlength=BOOKS) for i in range(a.shape[1])], axis=1)
        boot += (draws @ total) / (draws @ count)[:, None] / len(SCENARIOS)
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    return point, low, high


def ranks(v):
    """1 = largest."""
    r = np.empty(len(v), int)
    r[np.argsort(-np.asarray(v), kind="stable")] = np.arange(1, len(v) + 1)
    return r


def kendall_w(rank_rows):
    r = np.asarray(rank_rows, dtype=float)
    m, n = r.shape
    s = ((r.sum(axis=0) - r.sum() / n) ** 2).sum()
    return float(12 * s / (m ** 2 * (n ** 3 - n)))


def direction(d, name):
    """Spearman correlation of a signal with its phi, on the decisions of its sweep. None if phi never moves."""
    cols, _, first, sign = VERDICT_SWEEPS[name]
    i = next(iter(cols))
    k = d["t"] >= first
    x, p = d["x"][k, i], d["phi"][k, i]
    if np.ptp(p) < 1e-7 or np.ptp(x) == 0:
        return None, sign
    return float(spearmanr(x, p).statistic), sign


def run():
    print("Stage E4-E6: importance, agreement and direction")
    share = {}
    for which in ("main", "run12"):
        with open(TABLES / f"p5_sweep_shares_{which}.csv", newline="", encoding="utf-8") as f:
            share.update({(int(r["run"]), r["sweep"]): float(r["pass_share"]) for r in csv.DictReader(f)
                          if r["kind"] == "one_year"})
    draws, imp, agree, direc = book_draws(), [], [], []
    for ref, runs in SETS:
        data = {r: load_shap(ref, r) for r in runs}
        for kind, (key, names) in KINDS.items():
            order = []
            for r, d in data.items():
                v, low, high = importance(d[key], d["scenario"], d["book"], draws)
                order.append(ranks(v))
                imp += [(ref, r, kind, n, float(v[i]), float(low[i]), float(high[i]), int(order[-1][i]))
                        for i, n in enumerate(names)]
            w = kendall_w(order) if len(runs) > 1 else ""
            if len(runs) > 1:
                agree.append((ref, kind, len(runs), w))
            note = f"   Kendall's W {w:.2f}" if w != "" else ""
            print(f"\n  reference group '{ref}': average |phi| x 1000 (rank){note}")
            print(f"    {kind:<25}" + "".join(f"   run {r:>2}   " for r in runs))
            for i, n in enumerate(names):
                print(f"    {n:<25}" + "".join(
                    f" {1000 * q[4]:6.2f} ({q[7]:>2})" for q in imp if q[0] == ref and q[2] == kind and q[3] == n))
        for r, d in data.items():
            for n in VERDICT_SWEEPS:
                if r == 12 and n == "national":
                    continue
                rho, sign = direction(d, n)
                ok = "" if rho is None else "yes" if rho * sign > 0 else "no"
                direc.append((ref, r, n, "" if rho is None else rho, "+" if sign > 0 else "-", ok, share[r, n]))
    print("\n  direction (main reference): Spearman of signal and phi / sweep pass share")
    for n in VERDICT_SWEEPS:
        v = [q for q in direc if q[0] == "main" and q[2] == n]
        print(f"    {n:<16} expected {v[0][4]}  " + "  ".join(
            f"{'  none' if q[3] == '' else format(q[3], '+6.2f')} / {q[6]:6.1%}" for q in v))
    main_in, main_gr = ({r: {q[3]: q[7] for q in imp if q[:3] == ("main", r, kind)} for r in MAIN_RUNS}
                        for kind in ("input", "group"))
    first = sum(v["last_multiplier"] == 1 for v in main_in.values())
    print(f"\n  K9:  last year's multiplier ranks first in {first} of 5")
    print(f"  K10: surplus ranks above own experience in "
          f"{sum(v['surplus'] < v['own_experience'] for v in main_gr.values())} of 5")
    for stem, head, rows in (
            ("p5_shap_importance", "reference,run,kind,name,average_abs_phi,low,high,rank", imp),
            ("p5_shap_agreement", "reference,kind,agents,kendall_w", agree),
            ("p5_shap_direction", "reference,run,signal,spearman,expected_sign,agrees,sweep_pass_share", direc)):
        f = TABLES / f"{stem}.csv"
        print(f"  {f.name}: {save_text_once(f, table(head, rows))}")
    print("Stage E4-E6: DONE")


def test():
    rng = np.random.default_rng(np.random.SeedSequence((20261105, 5, 90)))
    draws = book_draws()
    assert draws.shape == (RESAMPLES, BOOKS) and np.all(draws.sum(axis=1) == BOOKS)
    assert np.array_equal(draws, book_draws())
    # (1) equal weight to scenarios of unequal size; sign ignored
    sizes = [400, 40, 400, 400, 400, 400]
    sc = np.repeat(np.arange(6), sizes)
    book = np.concatenate([np.arange(n) % BOOKS for n in sizes])
    phi = np.where(sc == 1, -6.0, 0.0)[:, None] * [[1, 0.5]]
    v, _, _ = importance(phi, sc, book, draws)
    assert np.allclose(v, [1.0, 0.5])
    # (2) the bootstrap resamples whole books: against a direct loop; wide when a book's decisions agree
    book = np.tile(np.repeat(np.arange(BOOKS), 10), 6)
    sc = np.repeat(np.arange(6), 10 * BOOKS)
    level = np.exp(rng.normal(0, 0.5, BOOKS))
    phi = np.column_stack([level[book], np.exp(rng.normal(0, 0.5, len(book)))])
    v, low, high = importance(phi, sc, book, draws)
    direct = [np.average(level, weights=q) for q in draws]
    assert np.allclose([low[0], high[0]], np.percentile(direct, [2.5, 97.5])) and low[0] < v[0] < high[0]
    assert (high - low)[0] > 5 * (high - low)[1]
    # (3) ranks and agreement
    assert ranks([0.1, 0.5, 0.3]).tolist() == [3, 1, 2]
    same = [np.arange(1, 12)] * 5
    assert np.isclose(kendall_w(same), 1) and kendall_w([same[0], same[0][::-1]]) < 1e-12
    r = np.array([rng.permutation(11) + 1 for _ in range(5)])
    rho = np.mean([spearmanr(r[a], r[b]).statistic for a in range(5) for b in range(a)])
    assert np.isclose(kendall_w(r), (1 + 4 * rho) / 5)                    # the known link with Spearman's rho
    # (4) direction: the right sign, only on t >= 4 for the own A/E inputs, nothing for an unused input
    n = 600
    d = {"t": 1 + np.arange(n) % 19, "x": rng.normal(size=(n, len(FEATURES))), "phi": np.zeros((n, len(FEATURES)))}
    d["phi"][:, 1] = -np.tanh(d["x"][:, 1])
    d["phi"][:, 3] = np.where(d["t"] >= 4, 1, -50) * d["x"][:, 3]         # wrong only in t = 1..3
    assert np.isclose(direction(d, "surplus")[0], -1) and direction(d, "surplus")[1] == -1
    assert np.isclose(direction(d, "own_cumulative")[0], 1) and direction(d, "national")[0] is None
    print("Stage E4-E6 checks (made-up values only):")
    print("  scenarios count equally whatever their size; whole books are resampled, as in a direct calculation")
    print("  Kendall's W is 1 for equal rankings, 0 for opposite ones, and matches its link with Spearman's rho")
    print("  direction uses the decisions of the sweep; an unused input gives no direction")
    print("Stage E4-E6 test: PASS")


def main():
    p = argparse.ArgumentParser(description="Phase 5 stage E4-E6: SHAP importance, agreement, direction")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--test", action="store_true")
    g.add_argument("--run", action="store_true")
    test() if p.parse_args().test else run()


if __name__ == "__main__":
    main()
