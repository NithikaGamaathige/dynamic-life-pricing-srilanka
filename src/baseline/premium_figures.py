"""
C6 -- static premium figures (PNG, for the dissertation).

    python src/baseline/premium_figures.py

Decisions (31 Oct 2026): three figures; premium-by-age uses a FIXED 10-year term at every
entry age 20-60; premium axes on a log scale.
  1. results/figures/premium_by_age_alpha.png   -- P vs entry age, alpha 0.5/0.6/0.7 + 1.0 reference
  2. results/figures/premium_cohort_vs_period.png -- C3: cohort vs period (2018) premium
  3. results/figures/premium_improvement_sensitivity.png -- C4: % change in P, methods A and D
Every number plotted is recomputed from the engine or read from the C3/C4 tables, and the
script checks they agree before drawing. Colours: alpha is ordered, so one blue ramp
(validated ordinal: light to dark); the alpha = 1 reference is a dashed grey line; paired
comparisons use categorical slots 1-2 (blue, orange; validated for colour-blind separation).
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumptions as A
import life_functions as L
from mortality_input import REPO_ROOT

FIG_DIR = REPO_ROOT / "results" / "figures"
TAB_DIR = REPO_ROOT / "results" / "tables"
AGES = np.arange(20, 61)
TERM = 10
DPI = 200

INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ALPHA_COLOURS = {0.5: "#86b6ef", 0.6: "#2a78d6", 0.7: "#184f95"}     # ordinal blue ramp
REF_COLOUR = INK_2                                                   # alpha = 1.0 reference
SLOT_1, SLOT_2 = "#2a78d6", "#eb6834"                                # categorical blue, orange

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})


def log_ticks(axis):
    """Log axis labelled at 1-2-5 steps (0.1, 0.2, 0.5, 1, 2, 5, 10, 20) in plain numbers."""
    axis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axis.set_minor_locator(matplotlib.ticker.NullLocator())
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))


def read_csv(name):
    with open(TAB_DIR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def figure_premium_by_age():
    """P per 1,000 for a 10-year term at every entry age 20-60, by sex, for each alpha."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, sex in zip(axes, A.SEXES):
        for a in A.ALPHAS + [A.ALPHA_REFERENCE]:
            P = np.array([L.price_policy(sex, A.BASIS_HEADLINE, int(x), TERM, a)["P_per_1000"] for x in AGES])
            assert np.all(np.diff(P) > 0), f"{sex} alpha {a}: P must rise with age"
            ref = a == A.ALPHA_REFERENCE
            colour = REF_COLOUR if ref else ALPHA_COLOURS[a]
            label = "α = 1.0 (population)" if ref else f"α = {a}"
            ax.plot(AGES, P, color=colour, lw=2, ls="--" if ref else "-", label=label)
        ax.set_yscale("log")
        log_ticks(ax.yaxis)
        ax.set_title(sex, loc="left", fontweight="bold")
        ax.set_xlabel("Entry age (10-year term, issued 1 Jan 2019)")
        ax.set_xlim(AGES[0], AGES[-1])
    axes[0].set_ylabel(f"Net premium per {A.REPORT_PER:,} sum assured (log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles[::-1], labels[::-1], loc="upper left")      # same top-to-bottom order as the lines
    fig.suptitle(f"Static net premium by entry age and α — adopted basis, i = {A.INTEREST_CENTRAL:.0%}",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save(fig, "premium_by_age_alpha.png")


def figure_cohort_vs_period():
    """C3: cohort (baseline) vs period-2018 premium for the 10 grid policies, log scale."""
    rows = read_csv("cohort_vs_period_premium.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharex=True)
    for ax, sex in zip(axes, A.SEXES):
        sub = [r for r in rows if r["sex"] == sex]
        assert len(sub) == len(A.POLICY_GRID), f"{sex}: expected {len(A.POLICY_GRID)} rows in the C3 table"
        for j, r in enumerate(sub):
            c, p = float(r["P_cohort_per_1000"]), float(r["P_period2018_per_1000"])
            fresh = L.price_policy(sex, A.BASIS_HEADLINE, int(r["x"]), int(r["n"]), A.ALPHA_HEADLINE)["P_per_1000"]
            assert abs(c / fresh - 1) < 1e-12, f"{sex} {r['x']}/{r['n']}: C3 table is stale"
            y = len(sub) - 1 - j
            ax.plot([c, p], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
            ax.scatter([c], [y], s=64, color=SLOT_1, edgecolor=SURFACE, linewidth=2, zorder=3,
                       label="Cohort (static baseline)" if j == 0 else None)
            ax.scatter([p], [y], s=64, color=SLOT_2, edgecolor=SURFACE, linewidth=2, zorder=3,
                       label="Period, 2018 rates (no improvement)" if j == 0 else None)
            ax.annotate(f"+{float(r['period_over_cohort']) - 1:.0%}", (p, y), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=8.5, color=INK_2)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels([f"{r['x']}/{r['n']}" for r in reversed(sub)])
        ax.set_xscale("log")
        log_ticks(ax.xaxis)
        ax.grid(axis="y", visible=False)
        ax.set_title(sex, loc="left", fontweight="bold")
        ax.set_xlabel(f"Net premium per {A.REPORT_PER:,} sum assured (log scale)")
    axes[0].set_ylabel("Policy (entry age / term)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=2, fontsize=9)
    lo = min(float(r["P_cohort_per_1000"]) for r in rows)
    hi = max(float(r["P_period2018_per_1000"]) for r in rows)
    axes[0].set_xlim(lo / 1.4, hi * 2.2)
    fig.suptitle(f"Cohort vs period premium — α = {A.ALPHA_HEADLINE}, adopted basis, i = {A.INTEREST_CENTRAL:.0%}",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save(fig, "premium_cohort_vs_period.png")


def figure_improvement_sensitivity():
    """C4: % change in P under method A (young-age cap) and D (fade to 1.5%), by policy."""
    rows = read_csv("improvement_sensitivity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    width = 0.36
    for ax, sex in zip(axes, A.SEXES):
        sub = [r for r in rows if r["sex"] == sex]
        assert len(sub) == len(A.POLICY_GRID), f"{sex}: expected {len(A.POLICY_GRID)} rows in the C4 table"
        x = np.arange(len(sub))
        for off, key, colour, label in [(-width / 2 - 0.01, "change_A", SLOT_1, "A: cap ages 15–29 at observed"),
                                        (width / 2 + 0.01, "change_D", SLOT_2, "D: all ages fade to 1.5%/yr")]:
            vals = np.array([100 * float(r[key]) for r in sub])
            ax.bar(x + off, vals, width=width, color=colour, edgecolor=SURFACE, linewidth=1, label=label)
            for xi, v in zip(x + off, vals):
                if abs(v) >= 1.0:
                    ax.annotate(f"{v:+.1f}%", (xi, v), xytext=(0, 3), textcoords="offset points",
                                ha="center", va="bottom", fontsize=8, color=INK_2)
        ax.axhline(0, color=INK_2, lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r['x']}/{r['n']}" for r in sub])
        ax.grid(axis="x", visible=False)
        ax.set_title(sex, loc="left", fontweight="bold")
        ax.set_xlabel("Policy (entry age / term)")
    axes[0].set_ylabel("Change in net premium vs baseline (%)")
    axes[0].set_ylim(-1, 16)
    axes[0].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    axes[0].legend(loc="upper right", fontsize=8.5)
    fig.suptitle(f"Improvement sensitivity — α = {A.ALPHA_HEADLINE}, adopted basis, i = {A.INTEREST_CENTRAL:.0%}",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.01, "Method A is exactly 0 for entry ages 30 and over. Changes smaller than ±1% are not labelled "
             "(see results/tables/improvement_sensitivity.csv).", fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return save(fig, "premium_improvement_sensitivity.png")


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=DPI, metadata={"Software": None})
    plt.close(fig)
    return path


if __name__ == "__main__":
    print("C6 premium figures:")
    for make in (figure_premium_by_age, figure_cohort_vs_period, figure_improvement_sensitivity):
        path = make()
        print(f"  written: {path.relative_to(REPO_ROOT).as_posix()}")
    print("C6 premium figures: PASS")
