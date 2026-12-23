"""
Stage E -- the Phase 4 hypothesis tests and descriptive comparisons, exactly as locked (protocol §2, §3,
amendment 2; plan steps E1-E7).

    python src/stress_tests/analysis.py --test     checks on made-up results (about 1 minute; writes nothing)
    python src/stress_tests/analysis.py --run      THE ANALYSIS of the finished runs (refused unless frozen
                                                   and verified); writes results/tables/p4_E_*.csv

Statistics: the frozen paired_stats functions only. Ruin: Newcombe method 10 paired interval; money:
paired t interval; ruin rates: Wilson. Money is a share of the setting's own E0. Books are paired by index
j (same seed), on the first min(B1, B2) books when two rows have different book counts.

H1   static ruin in a scenario minus static ruin in its control, same books. Supported if the 95% interval
     lies above 0 and the point excess is at least 1 percentage point. Decided by COVID 2021 (main setting);
     every other scenario and setting is reported as secondary.
H2a  oracle ruin minus static ruin: holds if the 95% interval lies below 0. Settings with an oracle row:
     main, n100k, beta. Sensitivity settings without one use the main-setting result of the same scenario.
H2b  only where H2a holds. Per agent: (1) Holm across the H2a scenarios of that agent (amendment 2 item 1),
     significant and negative; (2) mean pv_above_reference in the scenario <= 1.86% of E0; (3) mean
     pv_policyholder_cost in the control <= 1.86% of E0. Worse: unadjusted interval above 0. A scenario is
     supported if at least 4 of the 5 main seeds pass and none is worse. Runs 6-12 and the n100k and beta
     rows: same rule per agent, sensitivity only.
Amendment 2: item 2 shock-versus-control difference; item 3 PPO against the credibility rule; item 4 cost
in the scenario and the share of decisions with m_ref > 1.2. All descriptive, unadjusted.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("baseline", "environment", "agents", "stress_tests"):
    sys.path.insert(0, str(REPO_ROOT / "src" / sub))
from paired_stats import paired_mean_ci, paired_proportion_ci, wilson                     # frozen

TABLES = REPO_ROOT / "results" / "tables"
MARGIN, ALPHA, Z95 = 0.0186, 0.05, float(norm.isf(0.025))
CONTROL = "p4_control"
FAST = "p4_fast_improvement"
MAIN_SEEDS = ["run_01", "run_02", "run_03", "run_04", "run_05"]
ORDER = ["p4_covid2021", "p4_crisis2022", "p4_easter2019", "p4_combined", FAST,
         "p4_covid2021_beta050", "p4_covid2021_beta150"]
LABEL = {"p4_covid2021": "COVID 2021 (measured)", "p4_crisis2022": "Crisis 2022-23 (measured)",
         "p4_easter2019": "Catastrophe stress 2019", "p4_combined": "Combined (stress)",
         FAST: "Fast improvement (stress)", "p4_covid2021_beta050": "COVID 2021, beta 0.5",
         "p4_covid2021_beta150": "COVID 2021, beta 1.5"}
# family, setting, agents, verdict family?
FAMILIES = [("main", "main", MAIN_SEEDS, True), ("reward variants", "main", ["run_08", "run_09"], False),
            ("N = 100,000", "n100k", MAIN_SEEDS, False), ("beta", "beta", MAIN_SEEDS, False),
            ("alpha 0.5", "alpha05", ["run_06"], False), ("alpha 0.7", "alpha07", ["run_07"], False),
            ("lag 2", "lag2", ["run_10"], False), ("own signals", "own", ["run_12"], False),
            ("random trend", "rtrend", ["run_11"], False)]


# ------------------------------------------------------------------------------------------ helpers
def base(scenario):
    return scenario[:-3] if scenario.endswith("_rt") else scenario


def control_of(setting, scenario):
    if setting == "beta":
        return "main", CONTROL                      # beta files: same environment and books as the main control
    return setting, CONTROL + ("_rt" if setting == "rtrend" else "")     # fast improvement has no _rt copy


def pair(a, b):
    k = min(len(a), len(b))
    return np.asarray(a[:k]), np.asarray(b[:k])


def ruin(d):
    return d["insolvent"].astype(int)


def newcombe(x, y, z=Z95):
    x, y = pair(x, y)
    return paired_proportion_ci(x.astype(int), y.astype(int), z=z)


def p_value(x, y):
    """Smallest two-sided level at which the Newcombe interval excludes 0 (amendment 2, item 1)."""
    r = newcombe(x, y)
    if r["diff"] == 0:
        return 1.0
    side = (lambda z: newcombe(x, y, z)["high"]) if r["diff"] < 0 else (lambda z: -newcombe(x, y, z)["low"])
    if side(1e-9) >= 0:
        return 1.0
    lo, hi = 1e-9, 40.0
    if side(hi) < 0:
        return float(2 * norm.sf(hi))
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if side(mid) < 0 else (lo, mid)
    return float(2 * norm.sf(lo))


def holm(pvals, alpha=ALPHA):
    """Step-down Holm: {key: significant}."""
    order, out, still = sorted(pvals, key=pvals.get), {}, True
    for k, key in enumerate(order):
        still = still and pvals[key] <= alpha / (len(order) - k)
        out[key] = still
    return out


def scenarios_in(data, setting):
    return sorted({sc for (s, sc, _) in data if s == setting and base(sc) != CONTROL}, key=lambda s: ORDER.index(base(s)))


# ------------------------------------------------------------------------------------------ tests
def h1(data):
    rows = []
    for setting in dict.fromkeys(s for s, _, _ in data):
        for sc in scenarios_in(data, setting):
            r = newcombe(ruin(data[setting, sc, "static"]), ruin(data[control_of(setting, sc) + ("static",)]))
            rule = bool(r["low"] > 0 and 100 * (r["x_only"] - r["y_only"]) >= r["books"])   # >= 1 point, in whole books
            rows.append({"setting": setting, "scenario": sc, "role": "H1" if (setting, sc) == ("main", "p4_covid2021")
                         else "secondary", "static_ruin": r["p_x"], "control_ruin": r["p_y"], "excess": r["diff"],
                         "low": r["low"], "high": r["high"], "books": r["books"], "rule_met": rule})
    return rows


def h2a(data):
    out = {}
    for setting in ("main", "n100k", "beta"):
        for sc in scenarios_in(data, setting):
            if (setting, sc, "oracle") in data:
                r = newcombe(ruin(data[setting, sc, "oracle"]), ruin(data[setting, sc, "static"]))
                out[setting, sc] = {"setting": setting, "scenario": sc, "oracle_ruin": r["p_x"], "static_ruin": r["p_y"],
                                    "diff": r["diff"], "low": r["low"], "high": r["high"], "books": r["books"],
                                    "holds": r["high"] < 0}
    return out


def gate(a, setting, sc):
    """H2a result that gates H2b: own setting if it has an oracle row, else the main setting's."""
    own = a.get((setting, sc))
    return own if own is not None else a[("main", base(sc))]


def h2b(data, a, e0):
    rows, verdict = [], []
    for family, setting, agents, main in FAMILIES:
        if not any(s == setting for s, _, _ in data):
            continue
        tested = [sc for sc in scenarios_in(data, setting) if gate(a, setting, sc)["holds"]]
        for agent in agents:
            pv = {sc: p_value(ruin(data[setting, sc, agent]), ruin(data[setting, sc, "static"])) for sc in tested}
            sig = holm(pv)
            for sc in scenarios_in(data, setting):
                d, st = data[setting, sc, agent], data[setting, sc, "static"]
                r = newcombe(ruin(d), ruin(st))
                c2 = d["pv_above_reference"].mean() / e0[setting]
                c3 = data[control_of(setting, sc) + (agent,)]["pv_policyholder_cost"].mean() / e0[setting]
                g = gate(a, setting, sc)["holds"]
                c1 = g and sig[sc] and r["diff"] < 0
                rows.append({"family": family, "setting": setting, "scenario": sc, "agent": agent, "tested": g,
                             "ruin_diff": r["diff"], "low": r["low"], "high": r["high"], "p_value": pv.get(sc, ""),
                             "holm_K": len(tested) if g else "", "c1_ruin": c1, "c2_margin_share_E0": c2,
                             "c2_ok": c2 <= MARGIN, "c3_control_cost_share_E0": c3, "c3_ok": c3 <= MARGIN,
                             "worse": r["low"] > 0, "passes": bool(g and c1 and c2 <= MARGIN and c3 <= MARGIN)})
        if len(agents) == 5:
            for sc in tested:
                rr = [r for r in rows if (r["family"], r["scenario"]) == (family, sc)]
                n, worse = sum(r["passes"] for r in rr), sum(r["worse"] for r in rr)
                verdict.append({"family": family, "setting": setting, "scenario": sc, "role": "verdict" if main else
                                "sensitivity", "seeds_passing": n, "seeds_worse": worse,
                                "supported": n >= 4 and worse == 0})
    return rows, verdict


def shock_vs_control(data):
    """Amendment 2 item 2: (policy - static) in the scenario minus the same in the control, book by book."""
    rows = []
    for sc in [s for s in scenarios_in(data, "main") if s != FAST]:
        for p in ["oracle"] + MAIN_SEEDS:
            xs, ss = pair(ruin(data["main", sc, p]), ruin(data["main", sc, "static"]))
            xc, sc_ = pair(ruin(data["main", CONTROL, p]), ruin(data["main", CONTROL, "static"]))
            k = min(len(xs), len(xc))
            x, y = (xs - ss)[:k], (xc - sc_)[:k]
            nz = int(np.sum(x - y != 0))
            r = paired_mean_ci(x, y) if nz >= 10 else {"diff": float(np.mean(x - y)), "low": "", "high": ""}
            rows.append({"scenario": sc, "policy": p, "reduction_in_scenario": x.mean(), "reduction_in_control": y.mean(),
                         "difference": r["diff"], "low": r["low"], "high": r["high"], "nonzero_books": nz,
                         "books": k, "attributed_to_shock": nz >= 10 and r["high"] < 0})
    return rows


def ppo_vs_credibility(data, e0):
    """Amendment 2 item 3."""
    rows = []
    for sc in [CONTROL] + scenarios_in(data, "main"):
        c = data["main", sc, "credibility"]
        for p in MAIN_SEEDS:
            d = data["main", sc, p]
            r = newcombe(ruin(d), ruin(c))
            row = {"scenario": sc, "agent": p, "ruin_ppo": r["p_x"], "ruin_credibility": r["p_y"],
                   "ruin_diff": r["diff"], "ruin_low": r["low"], "ruin_high": r["high"]}
            for m in ("pv_above_reference", "pv_policyholder_cost", "premium_volatility"):
                scale = e0["main"] if m.startswith("pv") else 1.0
                t = paired_mean_ci(*pair(d[m] / scale, c[m] / scale))
                row.update({f"{m}_diff": t["diff"], f"{m}_low": t["low"], f"{m}_high": t["high"]})
            rows.append(row)
    return rows


def cost_beside_margin(data, e0):
    """Amendment 2 item 4."""
    rows = []
    for sc in scenarios_in(data, "main"):
        for p in ["oracle"] + MAIN_SEEDS:
            d = data["main", sc, p]
            dec = d["decisions_before_ruin"].sum()
            rows.append({"scenario": sc, "policy": p, "pv_above_reference_share_E0": d["pv_above_reference"].mean() / e0["main"],
                         "pv_policyholder_cost_share_E0": d["pv_policyholder_cost"].mean() / e0["main"],
                         "share_decisions_ref_above_cap": d["decisions_ref_above_cap"].sum() / dec if dec else 0.0})
    return rows


def describe(data, e0):
    rows, years = [], []
    for (s, sc, p), d in data.items():
        r, n = ruin(d), len(d["insolvent"])
        lo, hi = wilson(int(r.sum()), n)
        row = {"setting": s, "scenario": sc, "policy": p, "books": n, "ruin": r.mean(), "ruin_low": lo, "ruin_high": hi}
        for m in ("pv_policyholder_cost", "pv_above_reference", "pv_shortfall", "terminal_surplus"):
            row[f"{m}_lkr_m"] = d[m].mean()
            row[f"{m}_share_E0"] = d[m].mean() / e0[s]
        for m in ("min_surplus_ratio", "mean_m", "premium_volatility"):
            row[m] = d[m].mean()
        rows.append(row)
        years.append({"setting": s, "scenario": sc, "policy": p, "books": n,
                      **{str(y): float(np.mean(d["ruin_year"] <= y)) for y in range(2019, 2039)}})
    return rows, years


def analyse(data, e0):
    a = h2a(data)
    b, v = h2b(data, a, e0)
    t, y = describe(data, e0)
    return {"h1": h1(data), "h2a": list(a.values()), "h2b": b, "h2b_verdict": v, "shock_vs_control": shock_vs_control(data),
            "ppo_vs_credibility": ppo_vs_credibility(data, e0), "cost_beside_margin": cost_beside_margin(data, e0),
            "rows": t, "ruin_by_year": y}


# ------------------------------------------------------------------------------------------ output
def write(res, folder=TABLES):
    for name, rows in res.items():
        path = Path(folder) / f"p4_E_{name}.csv"
        if path.exists():
            raise RuntimeError(f"{path.name} already exists: results are never overwritten")
    for name, rows in res.items():
        with open(Path(folder) / f"p4_E_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows([{k: (repr(float(v)) if isinstance(v, (float, np.floating)) else
                              int(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in r.items()} for r in rows])
        print(f"  wrote results/tables/p4_E_{name}.csv ({len(rows)} rows)")


def pt(x):
    return f"{100 * x:+.2f}"


def report(res):
    h = next(r for r in res["h1"] if r["role"] == "H1")
    print("\nH1 (COVID 2021, main setting): static ruin {:.2f}% against {:.2f}% in the control; excess {} points, "
          "95% interval {} to {}".format(100 * h["static_ruin"], 100 * h["control_ruin"], pt(h["excess"]), pt(h["low"]), pt(h["high"])))
    print("   H1 " + ("SUPPORTED" if h["rule_met"] else "NOT SUPPORTED") + " (rule: interval above 0 and excess >= 1 point)")
    print("   secondary, main setting:")
    for r in res["h1"]:
        if r["setting"] == "main" and r["role"] != "H1":
            print(f"     {LABEL[r['scenario']]:28s} excess {pt(r['excess'])} ({pt(r['low'])} to {pt(r['high'])})  "
                  f"rule {'met' if r['rule_met'] else 'not met'}")
    print("\nH2a (oracle against static, main setting):")
    for r in res["h2a"]:
        if r["setting"] == "main":
            print(f"   {LABEL[r['scenario']]:28s} {pt(r['diff'])} points ({pt(r['low'])} to {pt(r['high'])})  "
                  f"{'holds' if r['holds'] else 'does not hold'}")
    print("\nH2b (main seeds; verdict):")
    for v in res["h2b_verdict"]:
        if v["role"] == "verdict":
            seeds = [r for r in res["h2b"] if (r["family"], r["scenario"]) == ("main", v["scenario"])]
            marks = " ".join(f"{s['agent'][-1]}:{'pass' if s['passes'] else 'fail(' + ','.join(c for c, ok in (('1', s['c1_ruin']), ('2', s['c2_ok']), ('3', s['c3_ok'])) if not ok) + ')'}" for s in seeds)
            print(f"   {LABEL[v['scenario']]:28s} {v['seeds_passing']} of 5 pass, {v['seeds_worse']} worse -> "
                  f"{'SUPPORTED' if v['supported'] else 'NOT SUPPORTED'}   [{marks}]")
    print("\nH2b sensitivity (same rule per agent; not part of the verdict):")
    for family in dict.fromkeys(r["family"] for r in res["h2b"] if r["family"] != "main"):
        rr = [r for r in res["h2b"] if r["family"] == family and r["tested"]]
        print(f"   {family:16s} " + (", ".join(f"{LABEL[base(r['scenario'])].split(' (')[0]} {r['agent'][-2:]} "
                                           f"{'pass' if r['passes'] else 'fail'}" for r in rr) or "nothing tested"))
    if not any(v["role"] == "verdict" for v in res["h2b_verdict"]):
        print("   not tested: H2a holds in no scenario")


# ------------------------------------------------------------------------------------------ checks
def check():
    rng = np.random.default_rng(np.random.SeedSequence((20261105, 3, 60)))
    from statsmodels.stats.multitest import multipletests
    for _ in range(300):                                            # 1: Holm = statsmodels
        p = {i: float(x) for i, x in enumerate(rng.uniform(0, 0.1, rng.integers(1, 7)))}
        want = multipletests(list(p.values()), alpha=ALPHA, method="holm")[0]
        assert [holm(p)[i] for i in p] == list(want)
    for _ in range(300):                                            # 2: p-value agrees with the 95% interval
        B = 2000
        x, y = (rng.random(B) < rng.uniform(0, .05)).astype(int), (rng.random(B) < rng.uniform(0, .05)).astype(int)
        r, p = newcombe(x, y), p_value(x, y)
        assert (p < 0.05) == (r["high"] < 0 or r["low"] > 0) or abs(p - 0.05) < 1e-6
        if 1e-8 < p < 1:
            lim = newcombe(x, y, float(norm.isf(p / 2)))
            assert abs(lim["high"] if r["diff"] < 0 else lim["low"]) < 1e-9
    print("  test 1: Holm agrees with statsmodels; p-values agree with the frozen 95% intervals")

    def book(B, pr, **m):
        d = {"insolvent": (np.arange(B) < pr).astype(float), "ruin_year": np.where(np.arange(B) < pr, 2025.0, np.inf),
             "decisions_before_ruin": np.full(B, 19.0), "decisions_ref_above_cap": np.zeros(B)}
        for k in ("pv_policyholder_cost", "pv_above_reference", "pv_shortfall", "terminal_surplus", "min_surplus_ratio",
                  "mean_m", "premium_volatility"):
            d[k] = np.full(B, m.get(k, 0.0))
        return d
    e0 = {s: 100.0 for s in ("main", "n100k", "beta", "alpha05", "alpha07", "lag2", "own", "rtrend")}
    B = 10_000
    data = {("main", CONTROL, p): book(B, 50) for p in ["static", "credibility", "oracle"] + MAIN_SEEDS + ["run_08", "run_09"]}
    ruins = {"p4_covid2021": 200, "p4_crisis2022": 149, "p4_easter2019": 1300, "p4_combined": 3400, FAST: 0}
    for sc, k in ruins.items():                                     # nested: control ruins are the first 50 books
        data["main", sc, "static"] = book(B, k)
        data["main", sc, "credibility"] = book(B, int(k * .8))
        data["main", sc, "oracle"] = book(B, int(k * .5))
        for i, p in enumerate(MAIN_SEEDS + ["run_08", "run_09"]):
            data["main", sc, p] = book(B if i < 5 else 5000, int(k * .6), pv_above_reference=1.0)
    data["main", "p4_easter2019", "run_03"] = book(B, 780, pv_above_reference=2.0)       # fails condition 2
    data["main", "p4_combined", "run_02"] = book(B, 3500)                                 # worse than static
    data["main", CONTROL, "run_04"] = book(B, 50, pv_policyholder_cost=2.0)               # fails condition 3 everywhere
    res = analyse(data, e0)
    h = {r["scenario"]: r for r in res["h1"]}
    assert h["p4_covid2021"]["rule_met"] and abs(h["p4_covid2021"]["excess"] - 0.015) < 1e-12
    assert not h["p4_crisis2022"]["rule_met"] and h["p4_crisis2022"]["low"] > 0                     # 0.99 points
    edge = {**data, ("main", "p4_crisis2022", "static"): book(B, 150)}
    assert next(r for r in h1(edge) if r["scenario"] == "p4_crisis2022")["rule_met"]                  # exactly 1 point
    assert {r["scenario"]: r["holds"] for r in res["h2a"]} == {**{s: True for s in ruins}, FAST: False}
    v = {r["scenario"]: (r["seeds_passing"], r["seeds_worse"], r["supported"]) for r in res["h2b_verdict"] if r["family"] == "main"}
    assert v == {"p4_covid2021": (4, 0, True), "p4_crisis2022": (4, 0, True), "p4_easter2019": (3, 0, False),
                 "p4_combined": (3, 1, False)}, v
    assert FAST not in v and all(not r["tested"] for r in res["h2b"] if r["scenario"] == FAST)
    s = {(r["scenario"], r["policy"]): r for r in res["shock_vs_control"]}
    assert abs(s["p4_covid2021", "oracle"]["difference"] - (-0.01)) < 1e-12 and s["p4_covid2021", "oracle"]["attributed_to_shock"]
    assert {r["agent"] for r in res["h2b"] if r["family"] == "reward variants"} == {"run_08", "run_09"}
    pv = [r for r in res["ppo_vs_credibility"] if r["scenario"] == "p4_combined" and r["agent"] == "run_01"][0]
    assert abs(pv["ruin_diff"] - (2040 - 2720) / B) < 1e-12 and abs(pv["pv_above_reference_diff"] - 0.01) < 1e-12
    print("  test 2: planted results give the right verdicts: H1 at the 1-point edge; H2a gating; H2b with a seed")
    print("          failing each condition and a seed worse than static; 5,000-book rows paired on their books")
    import contextlib, io, tempfile
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        write(res, tmp)
        back = list(csv.DictReader(open(Path(tmp) / "p4_E_h1.csv", encoding="utf-8")))
        assert float(back[0]["excess"]) == res["h1"][0]["excess"] and back[0]["rule_met"] == "1"
        try:
            write(res, tmp)
            raise AssertionError("a result table was overwritten")
        except RuntimeError:
            pass
        report(res)
        import run_matrix as R                       # 4: every row of the real run table, made-up values
        full = {}
        for j in R.table_rows():
            k = (j["setting"], Path(j["scenario"]).stem, j["policy"])
            full[k] = book(j["books"], int(rng.integers(0, j["books"] // 20)), pv_above_reference=float(rng.random()))
        out = analyse(full, e0)
        assert len(out["rows"]) == 190 and {r["family"] for r in out["h2b"]} == {f for f, *_ in FAMILIES}
        assert len(out["h1"]) == len({(s, sc) for s, sc, _ in full if base(sc) != CONTROL})
        report(out)
    print("  test 3: the analysis runs on all 190 rows of the run table and covers every family (made-up values)")
    print("  test 4: tables are written exactly and never overwritten; the report runs (temporary folder)")


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = ap.parse_args()
    if args.test:
        print("Stage E checks (made-up results; nothing is read from results/stress_tests):", flush=True)
        check()
        print("Stage E checks: PASS")
        return
    import run_matrix as R
    from predictions import load
    R.check_frozen_layers()
    R.require_freeze()
    jobs = R.table_rows()
    R.verify(jobs, R.OUT_DIR)
    data = load(jobs, R.OUT_DIR)
    e0 = {s: R.get_env(s).inputs["E0"] for s in {s for s, _, _ in data}}
    res = analyse(data, e0)
    write(res)
    report(res)
    print("\nStage E analysis: DONE")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as err:
        sys.exit(f"STOPPED: {err}")
