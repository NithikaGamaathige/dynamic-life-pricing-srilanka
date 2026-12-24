"""
Phase 5 figures, drawn only from saved tables (no agent is loaded, nothing is recalculated).

    python src/explainability/figures.py --run           writes the five figures (never overwritten if different)
    python src/explainability/figures.py --run --replace draws them again after a change of layout

  p5_F1_h3_sweeps.png         premium against each signal, average curve per agent (stage C)
  p5_F2_macro.png             size of the reactions; ruin with and without the macro inputs (stage D)
  p5_F3_shap_importance.png   average |phi| of each input, five agents (stage E4)
  p5_F4_examples_seed5.png    the eight worked examples for seed 5 (stage E7)
  p5_F5_examples_all.png      the same eight decisions for all five agents (appendix)
Not part of the B6 freeze: this script only draws. Width 7.2 in (full page width), smallest text 7 pt.
"""

import argparse
import csv
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLES, FIGURES = REPO_ROOT / "results" / "tables", REPO_ROOT / "results" / "figures"
RUNS = (1, 2, 3, 4, 5)
STYLE = {1: ("#0072B2", "-", "o"), 2: ("#D55E00", "--", "s"), 3: ("#1A1A1A", "-.", "^"), 4: ("#8A5A9E", ":", "D"),
         5: ("#4D8F3A", (0, (6, 1.5, 1, 1.5, 1, 1.5)), "v")}
GROUPS = ["own_experience", "national", "surplus", "macro", "time_and_last_multiplier"]
GROUP_NAME = {"own_experience": "Own deaths", "national": "National deaths", "surplus": "Surplus", "macro": "Macro",
              "time_and_last_multiplier": "Last premium, time"}
SCENARIO = {"p4_easter2019": "Easter", "p4_covid2021": "COVID", "p4_crisis2022": "Crisis", "p4_combined": "Combined"}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "legend.frameon": False, "savefig.dpi": 300, "figure.constrained_layout.use": True})


def read(name):
    with open(TABLES / f"{name}.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def agent_legend(line=True):
    return [plt.Line2D([], [], color=c, ls=ls if line else "", marker=None if line else m, ms=4.5, lw=1.4,
                       label=f"Agent {r}") for r, (c, ls, m) in STYLE.items()]


def signed(v):
    """+1.2, −0.4, and 0.0 without a sign."""
    t = f"{v:+.1f}"
    return "0.0" if t in ("+0.0", "-0.0") else t.replace("-", "−")


def h3_sweeps():
    rows = [r for r in read("p5_sweep_curves_main") if r["kind"] == "one_year"]
    verdict = {r["signal"]: r for r in read("p5_h3_verdict")}
    share = read("p5_sweep_shares_main")
    panels = [("surplus", "Surplus", "Surplus ratio"), ("national", "National deaths", "National A/E − 1"),
              ("own_last", "Own deaths, last year", "Own A/E − 1, last year"),
              ("own_cumulative", "Own deaths, cumulative", "Own A/E − 1, cumulative"),
              ("own_3year", "Own deaths, 3-year", "Own A/E − 1, 3-year"),
              ("own_together", "All three own", "Own A/E − 1, all three")]
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.4))
    for ax, (name, title, xlabel) in zip(axes.flat, panels):
        q = {run: [r for r in rows if r["sweep"] == name and int(r["run"]) == run] for run in RUNS}
        x = np.array([float(r["input_value"]) for r in q[1]])
        pct = lambda run, k: 100 * (np.array([float(r[k]) for r in q[run]]) - 1)
        for run in RUNS:
            c, ls, _ = STYLE[run]
            ax.plot(x, pct(run, "average_m"), color=c, ls=ls, lw=1.5, zorder=3)
        if name in verdict:
            n = verdict[name]["agents_passing"]
        else:
            n = sum(float(r["pass_share"]) >= 0.95 - 1e-9 for r in share
                    if r["sweep"] == name and r["kind"] == "one_year")
        ax.set_title(f"{title}: {n} of 5 pass")
        ax.set_xlabel(xlabel)
        ax.axhline(0, color="0.55", lw=0.6, zorder=1)
        ax.set_ylim(*((-6, 20) if name == "surplus" else (-1.3, 5.2)))    # the surplus panel has its own scale
        ax.set_yticks([-5, 0, 5, 10, 15, 20] if name == "surplus" else range(-1, 6))
        ax.margins(x=0.03)
    for ax in axes[:, 0]:
        ax.set_ylabel("Premium change from\nstatic premium (%)")
    fig.legend(handles=agent_legend(), loc="outside lower center", ncols=5, handlelength=3)
    return fig


def wilson(k, n, z=1.959963984540054):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def macro():
    m3, blind = read("p5_macro_m3"), read("p5_macro_blind")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.9), width_ratios=[1.35, 1, 1])
    ax = axes[0]
    kinds = [("surplus_range", "Surplus", "D", "#1A1A1A", "#1A1A1A"),
             ("mortality_together_range", "All four death signals", "s", "#0072B2", "#0072B2"),
             ("own_together_range", "Three own death signals", "o", "white", "#0072B2"),
             ("macro_range", "Macro inputs", "^", "#D55E00", "#D55E00")]
    for k, (key, label, marker, face, edge) in enumerate(kinds):
        v = [100 * float(next(r for r in m3 if int(r["run"]) == run)[key]) for run in RUNS]
        ax.plot(v, np.arange(5) + 0.24 - 0.16 * k, ls="", marker=marker, ms=5, mfc=face, mec=edge, label=label)
    ax.set_xlabel("Average range of the premium (points)")
    ax.set_xlim(0, 23)
    ax.set_yticks(range(5), [f"Agent {r}" for r in RUNS])
    ax.invert_yaxis()
    ax.set_title("a  Size of the reactions", fontweight="regular")
    ax.grid(axis="x", color="0.92", lw=0.6)
    ax.set_axisbelow(True)
    for ax, letter, s in ((axes[1], "b", "p4_easter2019"), (axes[2], "c", "p4_combined")):
        for i, run in enumerate(RUNS):
            r = next(q for q in blind if int(q["run"]) == run and q["scenario"] == s)
            n = int(r["books"])
            for key, dy, face in (("ruin_phase4", -0.14, "white"), ("ruin_blind", 0.14, "#D55E00")):
                p = float(r[key])
                low, high = wilson(round(p * n), n)
                ax.plot([100 * low, 100 * high], [i + dy] * 2, color="#D55E00", lw=1)
                ax.plot(100 * p, i + dy, "o", ms=5, mfc=face, mec="#D55E00", zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(0.015, 12)
        ax.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
        ax.set_yticks(range(5), [])
        ax.set_ylim(4.5, -0.5)
        ax.set_xlabel("Books ruined (%, log scale)")
        ax.set_title(f"{letter}  {SCENARIO[s]}")
        ax.grid(axis="x", color="0.92", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylim(4.5, -0.5)
    h = axes[0].get_legend_handles_labels()[0] + [
        plt.Line2D([], [], ls="", marker="o", ms=5, mfc=f, mec="#D55E00", label=t)
        for f, t in (("white", "Phase 4 (macro on)"), ("#D55E00", "Macro switched off"))]
    fig.legend(handles=h, loc="outside lower center", ncols=3, columnspacing=1.6)
    return fig


def shap_importance():
    rows = [r for r in read("p5_shap_importance") if r["reference"] == "main" and r["kind"] == "input"]
    name = {"last_multiplier": "Last year's premium", "surplus_ratio": "Surplus ratio",
            "time_remaining": "Time remaining", "own_ae_last": "Own deaths, last year",
            "own_ae_cumulative": "Own deaths, cumulative", "own_ae_moving3": "Own deaths, 3-year",
            "national_ae": "National deaths", "macro_gdp_growth": "Macro: GDP growth",
            "macro_ccpi_inflation": "Macro: inflation", "macro_tbill_364d": "Macro: T-bill yield",
            "macro_lkr_depreciation": "Macro: rupee depreciation"}
    value = {(int(r["run"]), r["name"]): [100 * float(r[k]) for k in ("average_abs_phi", "low", "high")] for r in rows}
    order = sorted(name, key=lambda n: -np.mean([value[r, n][0] for r in RUNS]))
    fig, ax = plt.subplots(figsize=(7.1, 3.9))
    for i, n in enumerate(order):
        if i % 2:
            ax.axhspan(i - 0.5, i + 0.5, color="0.96", lw=0)
        for k, run in enumerate(RUNS):
            v, low, high = value[run, n]
            c, _, marker = STYLE[run]
            y = i - 0.3 + 0.15 * k
            ax.plot([low, high], [y, y], color=c, lw=1)
            ax.plot(v, y, marker, color=c, ms=3.8, ls="")
    ax.set_yticks(range(len(order)), [name[n] for n in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, 3.05)
    ax.set_xlabel("Average size of the contribution to the premium, |φ| (points of the static premium)")
    ax.grid(axis="x", color="0.90", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(handles=agent_legend(line=False), loc="lower right")
    return fig


def example_values():
    """{(scenario, decision, run): (book, year, premium %, reference %, {group: points})}; None if already ruined."""
    first = {"own_ae_last": "own_experience", "national_ae": "national", "surplus_ratio": "surplus",
             "macro_gdp_growth": "macro", "last_multiplier": "time_and_last_multiplier"}
    out = {}
    for r in read("p5_examples"):
        key = (r["scenario"], r["decision"], int(r["run"]))
        if r["state"] != "solvent":
            out[key] = None
            continue
        v = out.setdefault(key, (int(r["book"]), int(r["year"]), 100 * (float(r["premium_m"]) - 1),
                                 100 * (float(r["reference_m"]) - 1), {}))
        if r["input"] in first:
            v[4][first[r["input"]]] = 100 * float(r["group_phi"])
    return out


def examples_seed5():
    ex = example_values()
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 4.1), sharex=True, sharey=True)
    for col, s in enumerate(SCENARIO):
        for row, d in enumerate("ab"):
            ax = axes[row, col]
            book, year, m, ref, parts = ex[s, d, 5]
            at = ref
            for i, g in enumerate(GROUPS, 1):
                v = parts[g]
                ax.barh(i, v, left=at, height=0.62, color="#D55E00" if v > 0 else "#0072B2",
                        hatch=None if v > 0 else "////", edgecolor="white", lw=0)
                ax.plot([at + v] * 2, [i - 0.31, i + 1.31], color="0.5", lw=0.5)
                ax.text(max(at, at + v) + 0.5, i, signed(v), va="center", fontsize=7)
                at += v
            ax.plot(ref, 0, "o", ms=4, mfc="white", mec="black")
            ax.plot(m, 6, "D", ms=4, color="black")
            ax.text(ref + 0.9, 0, signed(ref), va="center", fontsize=7)
            ax.text(m + 0.9, 6, signed(m), va="center", fontsize=7, fontweight="bold")
            ax.axvline(0, color="0.75", lw=0.6, zorder=0)
            ax.set_title(f"{SCENARIO[s]}, 1 Jan {year}")
            ax.set_ylim(6.6, -0.6)
            ax.set_xlim(-4, 24)
            ax.set_xticks([0, 10, 20])
            ax.set_yticks(range(7), ["Reference"] + [GROUP_NAME[g] for g in GROUPS] + ["Premium charged"])
            ax.tick_params(axis="y", length=0)
    fig.supxlabel("Premium change from static premium (%)", fontsize=8)
    return fig


def examples_all():
    ex = example_values()
    fig, axes = plt.subplots(4, 2, figsize=(7.1, 7.4), sharex=True, sharey=True)
    for row, s in enumerate(SCENARIO):
        for col, d in enumerate("ab"):
            ax = axes[row, col]
            grid, year = np.full((5, 7), np.nan), None
            for i, run in enumerate(RUNS):
                v = ex[s, d, run]
                if v is None:
                    ax.text(3, i, "already ruined", ha="center", va="center", fontsize=7)
                    continue
                year = v[1]
                grid[i] = [v[3], *[v[4][g] for g in GROUPS], v[2]]
            shown = grid.copy()
            shown[:, [0, 6]] = np.nan                                     # only the contributions are coloured
            im = ax.imshow(shown, cmap="PuOr_r", vmin=-12, vmax=12, aspect="auto")
            for i, j in np.argwhere(~np.isnan(grid)):
                red, green, blue, _ = im.cmap(im.norm(grid[i, j]))
                dark = 1 <= j <= 5 and 0.21 * red ** 2.2 + 0.72 * green ** 2.2 + 0.07 * blue ** 2.2 < 0.18
                ax.text(j, i, signed(grid[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if dark else "black", fontweight="bold" if j == 6 else "normal")
            for j in (0.5, 5.5):
                ax.axvline(j, color="black", lw=0.7)
            ax.set_title(f"{SCENARIO[s]}, 1 Jan {year}")
            ax.set_yticks(range(5), [f"Agent {r}" for r in RUNS])
            ax.set_xticks(range(7), ["Refer-\nence", "Own\ndeaths", "National\ndeaths", "Surplus", "Macro",
                                     "Last\nprem.,\ntime", "Premium\ncharged"])
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.colorbar(im, ax=axes, location="bottom", shrink=0.45, aspect=35, ticks=[-12, -6, 0, 6, 12],
                 label="Contribution to the premium (points of the static premium)")
    return fig


ALL = {"p5_F1_h3_sweeps": h3_sweeps, "p5_F2_macro": macro, "p5_F3_shap_importance": shap_importance,
       "p5_F4_examples_seed5": examples_seed5, "p5_F5_examples_all": examples_all}


def run(replace):
    style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    print("Phase 5 figures (from saved tables only):")
    for name, draw in ALL.items():
        fig, buf = draw(), io.BytesIO()
        fig.savefig(buf, format="png", metadata={"Software": None})
        plt.close(fig)
        path, new = FIGURES / f"{name}.png", buf.getvalue()
        if path.exists() and path.read_bytes() == new:
            state = "already there, identical"
        elif path.exists() and not replace:
            raise RuntimeError(f"{path.name} exists and looks different: use --replace if the new layout is wanted")
        else:
            state = "replaced" if path.exists() else "written"
            path.write_bytes(new)
        print(f"  {path.relative_to(REPO_ROOT).as_posix()}: {state}")
    print("Phase 5 figures: DONE")


def main():
    p = argparse.ArgumentParser(description="Phase 5 figures")
    p.add_argument("--run", action="store_true", required=True)
    p.add_argument("--replace", action="store_true")
    run(p.parse_args().replace)


if __name__ == "__main__":
    main()
