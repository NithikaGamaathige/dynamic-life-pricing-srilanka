"""
Phase 4 -- EXPLORATORY descriptive analyses (decided 23 Dec 2026, after the results were seen; see
docs/phase4_exploratory.md). Not part of the pre-registered tests: no new runs, no tests, no p-values.
Reads only results/tables/p4_E_rows.csv and writes two NEW files, never overwriting:

    results/tables/p4_X_oracle_gap.csv     each policy against the oracle, main setting (alpha 0.6, 10,000 books)
    results/figures/p4_X_ruin_cost.png     ruin against policyholder cost, one panel per scenario

    python src/stress_tests/exploratory.py --test     self-check on made-up rows
    python src/stress_tests/exploratory.py --run      writes the two files
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
ROWS = "results/tables/p4_E_rows.csv"
TABLE = "results/tables/p4_X_oracle_gap.csv"
FIGURE = "results/figures/p4_X_ruin_cost.png"
SCENARIOS = [("p4_control", "No-shock control"), ("p4_covid2021", "COVID 2021"),
             ("p4_crisis2022", "Crisis 2022"), ("p4_easter2019", "Easter 2019 (catastrophe stress)"),
             ("p4_combined", "Combined (stress)"), ("p4_fast_improvement", "Fast improvement")]
PPO = [f"run_0{i}" for i in range(1, 6)]
POLICIES = ["static", "credibility", "oracle"] + PPO


def main_rows(rows):
    m = rows[(rows.setting == "main") & rows.policy.isin(POLICIES) & rows.scenario.isin([s for s, _ in SCENARIOS])]
    if len(m) != len(POLICIES) * len(SCENARIOS) or m.duplicated(["scenario", "policy"]).any():
        raise SystemExit(f"STOPPED: expected {len(POLICIES) * len(SCENARIOS)} main-setting rows, found {len(m)}")
    return m.copy()


def oracle_gap(rows):
    """Each policy against the oracle, in percent: ruin, policyholder cost and charge above the fair
    reference (both as a share of E0), and the gaps to the oracle in ruin and in charge above reference."""
    m = main_rows(rows)
    orc = m[m.policy == "oracle"].set_index("scenario")
    out = pd.DataFrame({
        "scenario": m.scenario, "policy": m.policy, "books": m.books,
        "ruin_pct": 100 * m.ruin,
        "ruin_low_pct": 100 * m.ruin_low, "ruin_high_pct": 100 * m.ruin_high,
        "ruin_minus_oracle_pts": 100 * (m.ruin - m.scenario.map(orc.ruin)),
        "cost_pct_E0": 100 * m.pv_policyholder_cost_share_E0,
        "above_reference_pct_E0": 100 * m.pv_above_reference_share_E0,
        "above_reference_minus_oracle_pct_E0":
            100 * (m.pv_above_reference_share_E0 - m.scenario.map(orc.pv_above_reference_share_E0)),
    })
    order = {s: i for i, (s, _) in enumerate(SCENARIOS)}
    out["_s"], out["_p"] = out.scenario.map(order), out.policy.map({p: i for i, p in enumerate(POLICIES)})
    return out.sort_values(["_s", "_p"]).drop(columns=["_s", "_p"]).reset_index(drop=True)


def draw(gap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                         "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "pdf.fonttype": 42})
    style = {"static": dict(marker="s", color="#6B6B6B", label="Static premium", ms=6),
             "credibility": dict(marker="^", color="#C55A11", label="Credibility rule", ms=7),
             "oracle": dict(marker="D", color="black", mfc="white", label="Oracle (reference)", ms=6),
             "ppo": dict(marker="o", color="#1F5FA8", label="PPO agent (seeds 1–5)", ms=5)}
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), layout="constrained")
    for ax, (sc, title) in zip(axes.flat, SCENARIOS):
        g = gap[gap.scenario == sc]
        for pol, z in (("ppo", 3), ("static", 4), ("credibility", 5), ("oracle", 6)):   # reference marks on top
            d = g[g.policy.isin(PPO)] if pol == "ppo" else g[g.policy == pol]
            st = dict(style[pol])
            lab, ms = st.pop("label"), st.pop("ms")
            ax.errorbar(d.cost_pct_E0, d.ruin_pct, yerr=[d.ruin_pct - d.ruin_low_pct, d.ruin_high_pct - d.ruin_pct],
                        ls="none", ms=ms, mew=1, elinewidth=0.8, capsize=0, label=lab, zorder=z, **st)
        ax.set_title(title)
        ax.axvline(0, color="#BDBDBD", lw=0.6, zorder=1)
        # ruin spans 0 to 35%, so a symmetric-log scale (linear below 0.1%) shows small and large values
        ax.set_yscale("symlog", linthresh=0.1, linscale=0.5)
        top = max(1.0, 1.3 * g.ruin_high_pct.max())
        ax.set_ylim(-0.01, top)
        ticks = [t for t in (0, 0.1, 0.3, 1, 3, 10, 30) if t <= top]
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.margins(x=0.08)
        ax.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)
    for ax in axes[1]:
        ax.set_xlabel("Policyholder cost vs static (% of E₀)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Ruin (% of books)")
    h, lab = axes.flat[0].get_legend_handles_labels()
    order = [lab.index(style[k]["label"]) for k in ("static", "credibility", "oracle", "ppo")]
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="outside lower center", ncols=4)
    return fig


def write_new(path, writer):
    path = REPO_ROOT / path
    if path.exists():
        raise SystemExit(f"STOPPED: {path.relative_to(REPO_ROOT).as_posix()} exists; it is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer(path)
    print("  written: " + path.relative_to(REPO_ROOT).as_posix())


def self_test():
    rng = np.random.default_rng(0)
    recs = []
    for s, _ in SCENARIOS:
        for p in POLICIES:
            r = rng.uniform(0, 0.3)
            recs.append(dict(setting="main", scenario=s, policy=p, books=10000, ruin=r, ruin_low=r * 0.9,
                             ruin_high=r * 1.1, pv_policyholder_cost_share_E0=rng.normal(0, 0.02),
                             pv_above_reference_share_E0=rng.uniform(0, 0.05)))
    recs.append(dict(recs[0], setting="alpha05"))                       # other settings are ignored
    rows = pd.DataFrame(recs)
    g = oracle_gap(rows)
    assert len(g) == 48 and (g[g.policy == "oracle"].ruin_minus_oracle_pts.abs() < 1e-12).all()
    r = rows[(rows.setting == "main") & (rows.scenario == "p4_combined")].set_index("policy")
    got = g[(g.scenario == "p4_combined") & (g.policy == "run_03")].iloc[0]
    assert abs(got.ruin_minus_oracle_pts - 100 * (r.ruin["run_03"] - r.ruin["oracle"])) < 1e-12
    assert list(g.scenario.unique()) == [s for s, _ in SCENARIOS] and list(g.policy[:8]) == POLICIES
    try:
        oracle_gap(rows[~((rows.policy == "run_02") & (rows.scenario == "p4_covid2021"))])
        raise AssertionError("a missing row was not caught")
    except SystemExit:
        pass
    fig = draw(g)
    assert len(fig.axes) == 6
    import matplotlib.pyplot as plt
    plt.close(fig)
    print("  oracle gap: 48 rows in scenario and policy order, gaps exact, other settings ignored, "
          "a missing row stops it; figure: 6 panels")


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = ap.parse_args()
    if args.test:
        print("Phase 4 exploratory self-check (made-up rows):")
        self_test()
        print("Phase 4 exploratory self-check: PASS")
        return
    for f in (TABLE, FIGURE):
        if (REPO_ROOT / f).exists():
            sys.exit(f"STOPPED: {f} exists; it is never overwritten")
    gap = oracle_gap(pd.read_csv(REPO_ROOT / ROWS))
    write_new(TABLE, lambda p: gap.to_csv(p, index=False, lineterminator="\n"))
    fig = draw(gap)
    write_new(FIGURE, lambda p: fig.savefig(p))
    print("Phase 4 exploratory analyses: DONE (descriptive only, labelled exploratory)")


if __name__ == "__main__":
    main()
