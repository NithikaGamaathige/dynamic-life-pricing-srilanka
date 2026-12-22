"""
C5 -- the predictions committed before the runs, and their check (protocol §7 rule 3; plan steps C5, E8).

    python src/stress_tests/predictions.py --test       checks of this script (made-up scenarios, about 5 minutes)
    python src/stress_tests/predictions.py --table      writes results/tables/p4_predictions.csv
    python src/stress_tests/predictions.py --check      AFTER the runs: every deductive prediction, then the
                                                        judgement ranges (refused before the C6 freeze)

DEDUCTIVE (pass criteria: a failure is investigated as a possible bug before any interpretation)
  P1  deaths are identical for every policy on the same book, setting and scenario
  P2  static mean terminal surplus = the C1 bridge value within 4 standard errors (23 rows)
  P3  every row and book: terminal surplus minus static's = (1+i)^20 x pv_policyholder_cost
  P4  static: m = 1, no cost, no volatility; pv_above_reference = 0 wherever the reference cannot fall
      below 1 (central trend, not fast improvement)
  P5  oracle: pv_above_reference = 0, except fast improvement (there m_ref falls below the 0.8 floor)
  P6  the oracle ruins no book that static does not ruin, and never earlier (not fast improvement)
  P7  no policy reacts early: control and COVID agree through the 2021 premium and the 2020 year-end,
      control and crisis through the 2022 premium and the 2021 year-end, Easter and combined through
      the 2021 premium and the 2020 year-end (saved paths; ruins to that year-end on every book)
  P8  books ruined in 2019 are the same for every policy (nobody can act before 2020)
  P9  static and credibility give identical results in the lag-2 and own-signals settings and in the main
      setting; the same for fast improvement in the random-trend setting
  P10 static ruin in the control matches the designed 0.5%: 0.2-0.9% (10,000 books), 0.1-1.0% (5,000)
  P11 saved multipliers lie in [0.8, 1.2] and equal 1 after ruin
  P12 combined at N = 100,000: at least 99.9% of books are ruined in 2019, under every policy (the
      catastrophe claims exceed the capital before the first decision)
JUDGEMENT (recorded, not criteria): the RANGES table below and docs/phase4_prediction_note.md.
"""

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import binom

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "stress_tests"))
import run_matrix as R
from settings_map import SETTINGS

BRIDGE = REPO_ROOT / "results" / "tables" / "p4_bridge_static.csv"
OUT = REPO_ROOT / "results" / "tables" / "p4_predictions.csv"
FAST = "p4_fast_improvement"
TOL = 1e-6
RANGES = [   # setting, scenario, static ruin % low, high
    ("main", "p4_covid2021", 0.5, 1.1), ("main", "p4_crisis2022", 0.9, 2.0),
    ("main", "p4_easter2019", 9.0, 17.0), ("main", "p4_combined", 25.0, 48.0),
    ("main", FAST, 0.0, 0.2), ("n100k", "p4_covid2021", 1.2, 2.6), ("rtrend", "p4_control_rt", 1.7, 3.6)]


def load(jobs, out_dir):
    """{(setting, scenario, policy): columns}, paths loaded on demand."""
    data = {}
    for j in jobs:
        rows = R.read_books(Path(out_dir) / "books" / f"{j['name']}.csv.gz")
        d = {k: np.array([float(r[k]) if r[k] != "" else np.inf for r in rows]) for k in R.COLUMNS}
        d["raw"] = rows
        d["paths"] = Path(out_dir) / "paths" / f"{j['name']}.npz"
        data[j["setting"], Path(j["scenario"]).stem, j["policy"]] = d
    return data


def expected_terminal(setting, scenario_file):
    """Exact mean of the static terminal surplus: expected deaths through the accounts, by hand."""
    env = R.get_env(setting)
    sc, _, _ = R.load_scenario(scenario_file, env)
    d, i, n = env.inputs, env.config.i, env.n
    env.reset(options={"book_seed": (20261105, 2, 950, 0), "scenario": sc})
    q, extra = env._book["q_true"], env._book["extra"]
    IN, A = float(env.config.N), d["capital"]
    for t in range(n):
        D = IN * q[t] + extra[t]
        A = (A + IN * d["P"]) * (1 + i) - D
        IN -= D
    return A


def ruin_2019(setting, scenario_file):
    """Probability of ruin at the end of 2019 (m_0 = 1 for every policy)."""
    env = R.get_env(setting)
    sc, _, _ = R.load_scenario(scenario_file, env)
    env.reset(options={"book_seed": (20261105, 2, 950, 0), "scenario": sc})
    d, N, q, x = env.inputs, env.config.N, env._book["q_true"][0], env._book["extra"][0]
    D = np.arange(0, int(N * q * 3) + 50)
    s = (d["capital"] + N * d["P"]) * (1 + env.config.i) - (D + x) - (N - D - x) * d["V"][1]
    return float(binom.pmf(D[s < 0], N, q).sum() + binom.sf(D[-1], N, q))


def deductive(data, exact):
    """[(id, passed, detail)]. exact(setting, scenario) = exact static mean, or None if not covered."""
    out, groups = [], {}
    for (s, sc, p) in data:
        groups.setdefault((s, sc), []).append(p)
    add = lambda i, ok, detail: out.append((i, bool(ok), detail))
    same = lambda a, b: np.array_equal(a, b)

    def prefix(a, b):
        k = min(len(a), len(b))
        return a[:k], b[:k]

    bad = [f"{s}/{sc}/{p}" for (s, sc), ps in groups.items() for p in ps
           if not same(*prefix(data[s, sc, p]["total_deaths"], data[s, sc, "static"]["total_deaths"]))]
    add("P1", not bad, bad or f"{len(data)} rows")

    z = {}
    for (s, sc) in groups:
        e = exact(s, sc)
        if e is not None:
            x = data[s, sc, "static"]["terminal_surplus"]
            z[f"{s}/{sc}"] = (x.mean() - e) / (x.std(ddof=1) / np.sqrt(len(x)))
    worst = max(z, key=lambda k: abs(z[k]))
    add("P2", abs(z[worst]) <= 4, f"{len(z)} rows, largest gap {z[worst]:+.2f} SE ({worst})")

    gap = 0.0
    for (s, sc, p), d in data.items():
        env = R.get_env(s)
        a, b = prefix(d["terminal_surplus"], data[s, sc, "static"]["terminal_surplus"])
        want = (1 + env.config.i) ** env.n * d["pv_policyholder_cost"][:len(a)]
        gap = max(gap, float(np.max(np.abs(a - b - want))) / env.inputs["capital"])
    add("P3", gap < TOL, f"largest gap {gap:.1e} x capital")

    central = lambda s, sc: SETTINGS[s][3] == "central" and sc != FAST
    ok, over = True, 0.0
    for (s, sc) in groups:
        d = data[s, sc, "static"]
        ok &= np.all(d["mean_m"] == 1) and np.all(d["pv_policyholder_cost"] == 0) and np.all(d["premium_volatility"] == 0)
        if central(s, sc):
            over = max(over, d["pv_above_reference"].max() / R.get_env(s).inputs["E0"])
    add("P4", ok and over <= TOL, f"static margin at most {over:.1e} x E0")

    over = max(data[s, sc, "oracle"]["pv_above_reference"].max() / R.get_env(s).inputs["E0"]
               for (s, sc), ps in groups.items() if "oracle" in ps and sc != FAST)
    add("P5", over <= TOL, f"oracle margin at most {over:.1e} x E0")

    late = sum(int(np.sum(np.less(*prefix(data[s, sc, "oracle"]["ruin_year"], data[s, sc, "static"]["ruin_year"]))))
               for (s, sc), ps in groups.items() if "oracle" in ps and sc != FAST)
    add("P6", late == 0, f"{late} books ruined earlier or only by the oracle")

    bad, pairs = [], 0
    for (s, sc, p), d in data.items():
        rt = "_rt" if sc.endswith("_rt") else ""
        base = sc[:-3] if rt else sc
        if base.startswith("p4_covid2021"):
            other, last = "p4_control", 2
        elif base == "p4_crisis2022":
            other, last = "p4_control", 3
        elif base == "p4_combined":
            other, last = "p4_easter2019", 2
        else:
            continue
        ref = data.get((s, other + rt, p)) or data.get(("main" if s == "beta" else s, other + rt, p))
        if ref is None:
            continue
        pairs += 1
        with np.load(d["paths"]) as a, np.load(ref["paths"]) as b:
            ok = same(*prefix(a["m"][:, :last + 1], b["m"][:, :last + 1])) and \
                same(*prefix(a["surplus"][:, :last], b["surplus"][:, :last]))
        x, y = (np.where(v <= 2018 + last, v, 0) for v in prefix(d["ruin_year"], ref["ruin_year"]))
        if not (ok and same(x, y)):
            bad.append(f"{s}/{sc}/{p}")
    add("P7", pairs and not bad, bad or f"{pairs} policy-scenario pairs")

    bad = [f"{s}/{sc}/{p}" for (s, sc), ps in groups.items() for p in ps
           if not same(*prefix(data[s, sc, p]["ruin_year"] == 2019, data[s, sc, "static"]["ruin_year"] == 2019))]
    add("P8", not bad, bad or "same books")

    bad, pairs = [], 0
    for (s, sc, p) in data:
        if p in ("static", "credibility") and (s in ("lag2", "own") or (s == "rtrend" and sc == FAST)) \
                and ("main", sc, p) in data:
            pairs += 1
            if not (lambda a, b: a == b)(*prefix(data[s, sc, p]["raw"], data["main", sc, p]["raw"])):
                bad.append(f"{s}/{sc}/{p}")
    add("P9", pairs and not bad, bad or f"{pairs} rows")

    bad, rates = [], []
    for (s, sc) in groups:
        if sc == "p4_control":
            d = data[s, sc, "static"]
            r, (lo, hi) = 100 * d["insolvent"].mean(), (0.2, 0.9) if len(d["insolvent"]) >= 10_000 else (0.1, 1.0)
            rates.append(f"{s} {r:.2f}%")
            if not lo <= r <= hi:
                bad.append(s)
    add("P10", rates and not bad, ", ".join(rates))

    bad = []
    for key, d in data.items():
        with np.load(d["paths"]) as a:
            m, s = a["m"], a["surplus"]
        after = np.cumsum(s < 0, axis=1)[:, :-1] > 0
        if m.min() < 0.8 - 1e-7 or m.max() > 1.2 + 1e-7 or np.any(m[:, 1:][after] != 1):
            bad.append("/".join(key))
    add("P11", not bad, bad or f"{len(data)} rows")

    share = [np.mean(d["ruin_year"] == 2019) for (s, sc, p), d in data.items() if (s, sc) == ("n100k", "p4_combined")]
    if share:
        add("P12", min(share) >= 0.999, f"{100 * min(share):.2f}% of books")
    return out


def show(results):
    for i, ok, detail in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {i:4s} {detail}")
    return all(ok for _, ok, _ in results)


def test():
    """Every check on six made-up scenarios (own values, seed_id 950, temporary folder), then with faults."""
    years = range(2019, 2039)
    macro = {str(y): {"gdp_growth_pct": 5.0, "ccpi_inflation_pct": 8.0, "tbill_364d_pct": 10.0,
                      "lkr_depreciation_pct": 4.0} for y in years}
    toy = json.loads((R.TOY_DIR / "toy_no_shock.json").read_text(encoding="utf-8"))
    theta = {"p4_control": {}, "p4_covid2021": {2021: 1.3}, "p4_crisis2022": {2022: 1.4, 2023: 1.4},
             "p4_easter2019": {}, "p4_combined": {2021: 1.3, 2022: 1.3, 2023: 1.3}, FAST: {}}
    real, books = R.TOY_DIR, 150
    from scenarios import MACRO_NAMES
    macro = {y: dict(zip(MACRO_NAMES, v.values(), strict=True)) for y, v in macro.items()}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            R.TOY_DIR = Path(tmp) / "scenarios"                 # made-up files only; never data/stress_scenarios
            R.TOY_DIR.mkdir()
            env = R.get_env("main")
            dk = {str(y): float(env.dk_central[t] * 1.5) for t, y in enumerate(years)}
            for name, th in theta.items():
                spec = {**{k: v for k, v in toy.items() if k != "theta_ins"}, "name": name, "seed_id": 950,
                        "theta_pop": {str(k): v for k, v in th.items()}, "macro": macro,
                        "extra_deaths_per_10000": {"2019": 12} if name in ("p4_easter2019", "p4_combined") else {},
                        "trend": {"dk": dk} if name == FAST else "central"}
                (R.TOY_DIR / f"{name}.json").write_text(json.dumps(spec), encoding="utf-8")
            jobs = []
            for s, pol in (("main", [("static", None), ("credibility", None), ("oracle", None), ("run_01", 1)]),
                           ("own", [("static", None), ("credibility", None), ("run_12", 12)])):
                for sc in theta:
                    jobs += [R.make_job(len(jobs) + k + 1, s, R.TOY_DIR / f"{sc}.json", p, r, books)
                             for k, (p, r) in enumerate(pol)]
            for j in jobs:
                R.append_log(tmp, R.run_job(j, tmp))
            exact = {(s, sc): expected_terminal(s, R.TOY_DIR / f"{sc}.json") for s in ("main", "own") for sc in theta}
            data = load(jobs, tmp)
            res = {i: (ok, d) for i, ok, d in deductive(data, lambda s, sc: exact[s, sc])}
            res.pop("P10")                                      # 150 books are too few for a 0.5% rate
            assert all(ok for ok, _ in res.values()), {k: v for k, v in res.items() if not v[0]}
            assert sum(data["main", "p4_combined", "static"]["insolvent"]) > 0, "no ruin exercised"
            print(f"  test 1: {len(res)} checks pass on made-up scenarios ({len(jobs)} rows, {books} books each)")

            def broken(change):
                d2 = {k: {c: (v.copy() if isinstance(v, np.ndarray) else v) for c, v in d.items()} for k, d in data.items()}
                change(d2)
                return {i for i, ok, _ in deductive(d2, lambda s, sc: exact[s, sc]) if not ok} - {"P10"}
            o, c = data["main", "p4_combined", "oracle"], data["main", "p4_combined", "static"]
            cases = [
                ("P1", lambda d: d["main", "p4_control", "run_01"]["total_deaths"].__setitem__(3, 1)),
                ("P2", lambda d: d["main", "p4_covid2021", "static"]["terminal_surplus"].__iadd__(40)),
                ("P3", lambda d: d["main", "p4_covid2021", "run_01"]["pv_policyholder_cost"].__iadd__(0.01)),
                ("P4", lambda d: d["main", "p4_control", "static"]["mean_m"].__iadd__(0.01)),
                ("P5", lambda d: d["main", "p4_combined", "oracle"]["pv_above_reference"].__iadd__(0.01)),
                ("P6", lambda d: d["main", "p4_combined", "oracle"]["ruin_year"].__isub__(1)),
                ("P7", lambda d: d["main", "p4_covid2021", "run_01"].__setitem__("paths", data["main", "p4_combined", "run_01"]["paths"])),
                ("P8", lambda d: d["main", "p4_combined", "run_01"]["ruin_year"].__setitem__(0, 2019)),
                ("P9", lambda d: d["own", "p4_control", "static"].__setitem__("raw", data["own", "p4_covid2021", "static"]["raw"]))]
            for want, change in cases:
                assert want in broken(change), f"a fault in {want} was not noticed"
            print(f"  test 2: a planted fault is noticed for each of {', '.join(w for w, _ in cases)}")
    finally:
        R.TOY_DIR = real
    with open(BRIDGE, newline="", encoding="utf-8") as f:
        worst = 0.0
        for r in csv.DictReader(f):
            s = bridge_setting(r)
            e = expected_terminal(s, R.SC_DIR / f"{r['scenario']}.json")
            worst = max(worst, abs(e - float(r["terminal_surplus_lkr_m"])) / float(r["capital_lkr_m"]))
    assert worst < 1e-9
    print(f"  test 3: hand recursion = the committed C1 bridge on its 23 rows (gap {worst:.0e} x capital)")
    p = ruin_2019("n100k", R.SC_DIR / "p4_combined.json")
    assert p > 0.9999
    print(f"  test 4: P12 arithmetic, chance of ruin in 2019 before any decision: {100 * p:.3f}%")


def bridge_setting(r):
    a, N = float(r["alpha"]), int(r["N"])
    return "n100k" if N == 100_000 else "beta" if "beta" in r["scenario"] else {0.5: "alpha05", 0.6: "main", 0.7: "alpha07"}[a]


def table():
    rows = [{"id": f"P{i}", "kind": "deductive", "statement": s} for i, s in enumerate((
        "deaths identical across policies", "static mean terminal surplus = C1 bridge within 4 SE",
        "terminal surplus gap to static = accumulated premium difference", "static charges m = 1 and no margin",
        "oracle charges no margin (not fast improvement)", "oracle never ruins a book static does not, nor earlier",
        "no policy reacts before the shock year is over", "2019 ruins identical across policies",
        "static and credibility identical in lag2, own and main", "static control ruin matches the 0.5% design",
        "multipliers in [0.8, 1.2]; 1 after ruin", "combined at N = 100,000: at least 99.9% ruined in 2019"), 1)]
    rows += [{"id": f"J{i}", "kind": "judgement",
              "statement": f"static ruin, {s}, {sc}: {lo:g}% to {hi:g}%"} for i, (s, sc, lo, hi) in enumerate(RANGES, 1)]
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "kind", "statement"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {OUT.relative_to(REPO_ROOT).as_posix()} ({len(rows)} predictions)")


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    for name in ("test", "table", "check"):
        mode.add_argument(f"--{name}", action="store_true")
    args = ap.parse_args()
    R.check_frozen_layers()
    if args.test:
        print("C5 prediction checks (made-up scenarios; no policy is run on a Phase 4 scenario):", flush=True)
        test()
        print("C5 predictions: PASS")
    elif args.table:
        table()
        print("C5 table: DONE")
    else:
        R.require_freeze()
        jobs = R.table_rows()
        R.verify(jobs, R.OUT_DIR)
        with open(BRIDGE, newline="", encoding="utf-8") as f:
            exact = {(bridge_setting(r), r["scenario"]): float(r["terminal_surplus_lkr_m"]) for r in csv.DictReader(f)}
        data = load(jobs, R.OUT_DIR)
        print("Deductive predictions:")
        ok = show(deductive(data, lambda s, sc: exact.get((s, sc))))
        print("Judgement ranges for static ruin (recorded, not criteria):")
        for i, (s, sc, lo, hi) in enumerate(RANGES, 1):
            r = 100 * data[s, sc, "static"]["insolvent"].mean()
            print(f"  {'inside ' if lo <= r <= hi else 'OUTSIDE'} J{i} {s}/{sc}: {r:.2f}% (expected {lo:g}-{hi:g}%)")
        print("C5/E8 deductive predictions:", "PASS" if ok else "FAIL - investigate as a possible bug first")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as err:
        sys.exit(f"STOPPED: {err}")
