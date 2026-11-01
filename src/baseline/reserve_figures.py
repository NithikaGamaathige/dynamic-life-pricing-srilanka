"""
D5 -- static reserve figures (PNG, for the dissertation).

    python src/baseline/reserve_figures.py

Decisions (1 Nov 2026): three figures; horizontal axis = calendar year with the 2019-2022
shock years (Easter 2019, COVID 2020-21, crisis 2022) shaded. Reserves per 1,000 sum assured,
alpha 0.6, adopted basis, i = 9% unless stated. The reserve at duration t is valued on
1 January of year 2019 + t.
  1. results/figures/reserve_paths_grid.png      -- the 5 grid policies, male and female
  2. results/figures/reserve_by_alpha.png        -- headline Male 40/20 for each alpha
  3. results/figures/reserve_negative_example.png -- D3: Male 21/10 (negative) vs Male 30/10
Every plotted reserve is recomputed with the engine and, for grid policies, checked against
results/tables/reserves.csv before drawing. Same visual style as the C6 premium figures.
Five grid policies use categorical slots 1-5 (validated for colour-blind separation); three of
them are below 3:1 contrast, so every line is also labelled directly.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumptions as A
import life_functions as L
import premium_figures as PF                     # shared style: colours, rcParams, save()
from mortality_input import REPO_ROOT
from reserves import liability_reserve, prospective_reserve

plt, matplotlib = PF.plt, PF.matplotlib
import matplotlib.patches  # noqa: E402  (legend entry for the shaded shock years)
SLOTS_5 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # categorical slots 1-5
SHOCK_YEARS = (2019, 2023)                       # shading covers calendar years 2019-2022
RES_CSV = REPO_ROOT / "results" / "tables" / "reserves.csv"
ZERO_LINE = "#b8b7b2"                            # light zero line, so dashed lines on 0 stay visible
LABEL_OFFSET = {(60, 10): (-6, 3, "right")}      # peak labels that would otherwise sit on another line


def year_axis(ax):
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))


def reserve_path(sex, x, n, alpha=A.ALPHA_HEADLINE, basis=A.BASIS_HEADLINE, i=A.INTEREST_CENTRAL):
    """(years, tV per 1,000) for t = 0..n with the net premium of that policy."""
    q = L.insured_cohort_q(sex, basis, x, n, alpha)
    V = prospective_reserve(q, i, L.net_premium(q, i))
    return A.ISSUE_YEAR + np.arange(n + 1), V * A.REPORT_PER / A.SUM_ASSURED


def check_against_table():
    """Grid reserve paths recomputed here must equal results/tables/reserves.csv (D1)."""
    with open(RES_CSV, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["grid"] == "central" and r["basis"] == A.BASIS_HEADLINE
                and float(r["alpha"]) == A.ALPHA_HEADLINE]
    for sex in A.SEXES:
        for x, n in A.POLICY_GRID:
            tab = [float(r["V_per_1000"]) for r in rows if r["sex"] == sex and int(r["x"]) == x and int(r["n"]) == n]
            _, V = reserve_path(sex, x, n)
            assert len(tab) == n + 1 and np.allclose(tab, V, rtol=0, atol=1e-12), \
                f"{sex} {x}/{n}: reserves.csv is stale -- rerun src/baseline/reserves.py"


def shade_shocks(ax):
    ax.axvspan(SHOCK_YEARS[0], SHOCK_YEARS[1], color=PF.GRID, alpha=0.6, lw=0, zorder=0)


def legend_with_shading(ax, reverse=False, **kw):
    """Legend for the lines plus one entry explaining the shaded 2019-2022 band."""
    handles, labels = ax.get_legend_handles_labels()
    if reverse:
        handles, labels = handles[::-1], labels[::-1]
    band = matplotlib.patches.Patch(facecolor=PF.GRID, alpha=0.6, label="2019–22 shock years")
    ax.legend(handles + [band], labels + [band.get_label()], **kw)


def figure_grid_paths():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    for ax, sex in zip(axes, A.SEXES):
        shade_shocks(ax)
        for colour, (x, n) in zip(SLOTS_5, A.POLICY_GRID):
            years, V = reserve_path(sex, x, n)
            ax.plot(years, V, color=colour, lw=2, label=f"{x}/{n}")
            t = int(np.argmax(V))
            dx, dy, ha = LABEL_OFFSET.get((x, n), (0, 5, "center"))
            ax.annotate(f"{x}/{n}", (years[t], V[t]), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va="bottom", fontsize=8.5, color=PF.INK_2)
        ax.axhline(0, color=ZERO_LINE, lw=1, zorder=1)
        year_axis(ax)
        ax.set_title(sex, loc="left", fontweight="bold")
        ax.set_xlabel("Calendar year (reserve valued on 1 January)")
        ax.set_xlim(A.ISSUE_YEAR, 2049)
        ax.set_ylim(bottom=-0.5)
        ax.margins(y=0.15)
    axes[0].set_ylabel(f"Net premium reserve per {A.REPORT_PER:,} sum assured")
    legend_with_shading(axes[1], title="Policy (entry age / term)", loc="upper right", fontsize=8.5,
                        title_fontsize=8.5)
    fig.suptitle(f"Static reserve paths — α = {A.ALPHA_HEADLINE}, adopted basis, i = {A.INTEREST_CENTRAL:.0%}",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return PF.save(fig, "reserve_paths_grid.png")


def figure_by_alpha():
    sex, x, n = A.HEADLINE
    fig, ax = plt.subplots(figsize=(7, 4.2))
    shade_shocks(ax)
    for a in A.ALPHAS + [A.ALPHA_REFERENCE]:
        years, V = reserve_path(sex, x, n, alpha=a)
        ref = a == A.ALPHA_REFERENCE
        ax.plot(years, V, color=PF.REF_COLOUR if ref else PF.ALPHA_COLOURS[a], lw=2, ls="--" if ref else "-",
                label="α = 1.0 (population)" if ref else f"α = {a}")
    ax.axhline(0, color=ZERO_LINE, lw=1, zorder=1)
    year_axis(ax)
    ax.set_xlim(A.ISSUE_YEAR, A.ISSUE_YEAR + n)
    ax.set_xlabel("Calendar year (reserve valued on 1 January)")
    ax.set_ylabel(f"Net premium reserve per {A.REPORT_PER:,} sum assured")
    legend_with_shading(ax, reverse=True, loc="upper left", bbox_to_anchor=(0.2, 1.0), fontsize=8.5)
    fig.suptitle(f"Reserve by α — {sex} {x}/{n}, adopted basis, i = {A.INTEREST_CENTRAL:.0%}",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return PF.save(fig, "reserve_by_alpha.png")


def figure_negative_example():
    fig, ax = plt.subplots(figsize=(7, 4.2))
    shade_shocks(ax)
    y_neg, V_neg = reserve_path("Male", 21, 10)
    y_pos, V_pos = reserve_path("Male", 30, 10)
    assert (V_neg[1:-1] < 0).all() and (V_pos[1:-1] > 0).all(), "example policies no longer show the D3 contrast"
    ax.plot(y_pos, V_pos, color=PF.SLOT_1, lw=2, label="Male 30/10 (normal)")
    ax.plot(y_neg, V_neg, color=PF.SLOT_2, lw=2, label="Male 21/10 (negative reserve)")
    ax.plot(y_neg, liability_reserve(V_neg), color=PF.INK_2, lw=2, ls="--", zorder=4,
            label="Male 21/10 liability, floored at 0 (D3 rule)")
    t = int(np.argmin(V_neg))
    ax.annotate(f"lowest {V_neg[t]:+.3f}", (y_neg[t], V_neg[t]), xytext=(0, -12), textcoords="offset points",
                ha="center", va="top", fontsize=8.5, color=PF.INK_2)
    ax.axhline(0, color=ZERO_LINE, lw=1, zorder=1)
    year_axis(ax)
    ax.set_xlim(A.ISSUE_YEAR, A.ISSUE_YEAR + 10)
    ax.set_ylim(min(V_neg) * 3.2, max(V_pos) * 1.45)
    ax.set_xlabel("Calendar year (reserve valued on 1 January)")
    ax.set_ylabel(f"Net premium reserve per {A.REPORT_PER:,} sum assured")
    legend_with_shading(ax, loc="upper left", bbox_to_anchor=(0.2, 1.0), fontsize=8.5)
    fig.suptitle(f"Negative reserve at young ages — α = {A.ALPHA_HEADLINE}, adopted basis, "
                 f"i = {A.INTEREST_CENTRAL:.0%}", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return PF.save(fig, "reserve_negative_example.png")


if __name__ == "__main__":
    print("D5 reserve figures:")
    check_against_table()
    print("  grid reserve paths recomputed here equal results/tables/reserves.csv")
    for make in (figure_grid_paths, figure_by_alpha, figure_negative_example):
        path = make()
        print(f"  written: {path.relative_to(REPO_ROOT).as_posix()}")
    print("D5 reserve figures: PASS")
