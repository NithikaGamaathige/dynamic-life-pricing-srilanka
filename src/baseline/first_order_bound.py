"""
E3 -- how good is the first-order (linear) version of L(theta)?

    python src/baseline/first_order_bound.py

Compares the exact expected loss L(theta) (E1) with the straight line L'(1) * (theta - 1).
The slope at theta = 1 is computed exactly. With the shock applied in window W,
        kpx(theta) = prod_{j<k} (1 - theta_j q_j),  theta_j = theta if j in W, else 1,
        d kpx / d theta at theta = 1  =  - kpx * sum_{j<k, j in W} q_j / (1 - q_j),
        dA1/dtheta = sum_k v^{k+1} [ d(kpx) q_k + kpx q_k 1{k in W} ],
        da/dtheta  = sum_k v^k d(kpx),
        L'(1)      = S dA1/dtheta - P da/dtheta.
The script asserts this equals a central finite difference of L.

Decisions (1 Nov 2026):
  - exact slope formula, checked numerically;
  - framing: L'(1)(theta - 1) is a FIRST-ORDER APPROXIMATION, not a lower bound. For a one-year
    shock (2021 window) L is exactly linear, so the line is exact. For a sustained (full-term)
    shock the line lies slightly ABOVE the exact loss on the grid (observed concavity, not proven),
    i.e. it overstates L. Both facts are reported, neither is used as a bound;
  - table: all 80 curves (2 sexes x 4 alphas x 5 policies x 2 windows) at theta = 1.08 (evidence),
    1.48 (stress) and 2.00 (grid maximum) -> results/tables/first_order_bound.csv (240 rows);
  - figure: results/figures/first_order_bound.png, two panels -- left: exact vs linear L for
    Male 40/20, alpha 0.6, both windows; right: relative error vs theta for the 10 grid policies,
    full-term window, alpha 0.6.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumptions as A
import life_functions as L
import premium_figures as PF                     # shared style: colours, rcParams, save()
import static_failure_check as E
from check_static_failure import curves, e2_0_file_is_current, load_table
from freeze_baseline import load_static_baseline, static_premium
from mortality_input import REPO_ROOT
from reserve_figures import SLOTS_5

plt, matplotlib = PF.plt, PF.matplotlib
import matplotlib.lines  # noqa: E402  (legend handles in the figure)
TABLE_PATH = REPO_ROOT / "results" / "tables" / "first_order_bound.csv"
TABLE_THETAS = {E.THETA_EVIDENCE: "evidence_2021_annual", E.THETA_STRESS: "stress_peak_week_sustained",
                2.0: "grid_max"}
TABLE_COLUMNS = ["sex", "basis", "alpha", "i", "x", "n", "window", "theta", "theta_label", "slope_per_1000",
                 "L_exact_per_1000", "L_linear_per_1000", "rel_error"]
FD_STEP = 1e-6
FD_TOL = 1e-6          # relative agreement required between the exact slope and the finite difference
LINEAR_TOL = 1e-9      # one-year window: |linear / exact - 1| must be below this (rounding only)


def slope_at_one(q, P, mask, i=A.INTEREST_CENTRAL, S=A.SUM_ASSURED):
    """Exact L'(1) for a shock theta * q applied in the policy years where mask is True."""
    q = np.asarray(q, dtype=float)
    k = np.arange(len(q))
    v = L._v(i)
    p = L.survival(q)                                            # kpx, k = 0..n
    c = np.where(mask, q / (1.0 - q), 0.0)
    dp = -p * np.concatenate([[0.0], np.cumsum(c)])              # d kpx / d theta, k = 0..n
    dA = np.sum(v ** (k + 1) * (dp[:-1] * q + p[:-1] * np.where(mask, q, 0.0)))
    da = np.sum(v ** k * dp[:-1])
    return S * dA - P * da


def finite_difference_slope(sex, x, n, alpha, window, P, q):
    up = E.loss_row(sex, x, n, alpha, window, 1 + FD_STEP, P, q)["L"]
    down = E.loss_row(sex, x, n, alpha, window, 1 - FD_STEP, P, q)["L"]
    return (up - down) / (2 * FD_STEP)


def compute_slopes():
    """L'(1) for every curve: dict keyed like check_static_failure.curves (sex, alpha, x, n, window)."""
    record = load_static_baseline()
    slopes = {}
    for sex in A.SEXES:
        for alpha in E.E1_ALPHAS:
            for x, n in A.POLICY_GRID:
                P = static_premium(sex, E.E1_BASIS, alpha, x, n, record=record)
                q = L.insured_cohort_q(sex, E.E1_BASIS, x, n, alpha)
                for window in E.WINDOWS:
                    s = slope_at_one(q, P, E.window_mask(n, window))
                    fd = finite_difference_slope(sex, x, n, alpha, window, P, q)
                    assert s > 0, f"{sex} a={alpha} {x}/{n} {window}: slope at theta = 1 must be > 0"
                    assert abs(fd / s - 1) < FD_TOL, \
                        f"{sex} a={alpha} {x}/{n} {window}: exact slope {s:.6e} vs finite difference {fd:.6e}"
                    slopes[(sex, alpha, x, n, window)] = s
    return slopes


def check_e3(cv, slopes):
    """E3 checks: one slope per E1 curve; the one-year window is exactly linear (|error| < 1e-9 at
    every theta). Observation (counted, not asserted): on the full-term window, is the line above
    the exact loss at every theta > 1?"""
    assert set(cv) == set(slopes), "every E1 curve needs exactly one slope"
    above = 0
    worst = {}
    for key, v in cv.items():
        rel = np.array([slopes[key] * (r["theta"] - 1) / r["L"] - 1 for r in v[1:]])
        if key[4] == "2021":
            assert np.abs(rel).max() < LINEAR_TOL, f"{key}: one-year window should be exactly linear"
        else:
            above += bool((rel > 0).all())
        worst[key[4]] = max(worst.get(key[4], 0.0), float(np.abs(rel).max()))
    n_full = sum(1 for k in cv if k[4] == "full_term")
    print(f"  slope L'(1): exact formula equals a central finite difference (rel. tol. {FD_TOL:g}) on all "
          f"{len(slopes)} curves; every slope > 0")
    print(f"  2021 window: linear = exact on all 40 curves (largest |error| {worst['2021']:.1e}, rounding only)")
    print(f"  observation (not asserted), full-term window: line above the exact loss at every theta > 1 on "
          f"{above} of {n_full} curves (largest overstatement on the grid {worst['full_term']:.2%})")


def table_rows(cv, slopes):
    out = []
    for key, v in cv.items():
        for r in v:
            if r["theta"] not in TABLE_THETAS:
                continue
            lin = slopes[key] * (r["theta"] - 1)
            out.append({"sex": r["sex"], "basis": r["basis"], "alpha": r["alpha"], "i": r["i"], "x": r["x"],
                        "n": r["n"], "window": r["window"], "theta": r["theta"],
                        "theta_label": TABLE_THETAS[r["theta"]],
                        "slope_per_1000": slopes[key] * A.REPORT_PER / A.SUM_ASSURED,
                        "L_exact_per_1000": r["L_per_1000"],
                        "L_linear_per_1000": lin * A.REPORT_PER / A.SUM_ASSURED,
                        "rel_error": lin / r["L"] - 1})
    expected = len(cv) * len(TABLE_THETAS)
    assert len(out) == expected, f"expected {expected} table rows, found {len(out)}"
    return out


def write_table(rows):
    with open(TABLE_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TABLE_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(float(r[c])) if isinstance(r[c], float) else r[c]) for c in TABLE_COLUMNS})
    return TABLE_PATH


def print_summary(rows):
    sex, x, n = A.HEADLINE
    print(f"  {sex} {x}/{n}, alpha {A.ALPHA_HEADLINE}, full term (per 1,000): exact / linear / overstatement")
    for theta in TABLE_THETAS:
        r = next(r for r in rows if (r["sex"], r["alpha"], r["x"], r["n"], r["window"], r["theta"])
                 == (sex, A.ALPHA_HEADLINE, x, n, "full_term", theta))
        print(f"    theta {theta:.2f}: {r['L_exact_per_1000']:8.4f} / {r['L_linear_per_1000']:8.4f} / "
              f"{r['rel_error']:+.2%}")
    print("  full-term overstatement range across 10 policies (alpha 0.5-0.7 | alpha 1.0):")
    for theta in TABLE_THETAS:
        sub = [r for r in rows if r["window"] == "full_term" and r["theta"] == theta]
        ins = [r["rel_error"] for r in sub if r["alpha"] in A.ALPHAS]
        pop = [r["rel_error"] for r in sub if r["alpha"] == A.ALPHA_REFERENCE]
        print(f"    theta {theta:.2f}: {min(ins):.2%} to {max(ins):.2%} | {min(pop):.2%} to {max(pop):.2%}")


def figure(cv, slopes):
    sex, x, n = A.HEADLINE
    a = A.ALPHA_HEADLINE
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3))
    for window, colour, name in (("full_term", PF.SLOT_1, "Full term"), ("2021", PF.SLOT_2, "2021 only")):
        v = cv[(sex, a, x, n, window)]
        th = np.array([r["theta"] for r in v])
        ax1.plot(th, [r["L_per_1000"] for r in v], color=colour, lw=2, label=f"{name}: exact")
        ax1.plot(th, slopes[(sex, a, x, n, window)] * (th - 1) * A.REPORT_PER, color=PF.INK, lw=1.2, ls=(0, (4, 3)),
                 label="Linear L′(1)(θ − 1)" if window == "full_term" else None)
    for ax in (ax1, ax2):
        for t in (E.THETA_EVIDENCE, E.THETA_STRESS):
            ax.axvline(t, color=PF.GRID, lw=1.2, zorder=0)
        ax.set_xlim(1.0, 2.0)
        ax.set_xlabel("Mortality multiplier θ")
    ax1.set_ylabel(f"Expected loss at issue per {A.REPORT_PER:,} sum assured")
    ax1.set_title(f"{sex} {x}/{n}, α = {a}", loc="left", fontweight="bold")
    ax1.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), fontsize=8.5)
    for xpos, lab in ((E.THETA_EVIDENCE, "1.08 evidence"), (E.THETA_STRESS, "1.48 stress")):
        ax1.annotate(lab, (xpos, 1), xytext=(3, -3), textcoords="offset points", fontsize=8, color=PF.INK_2,
                     rotation=90, va="top", xycoords=("data", "axes fraction"))

    for colour, (px, pn) in zip(SLOTS_5, A.POLICY_GRID):
        for s, ls in (("Male", "-"), ("Female", (0, (4, 2)))):
            v = cv[(s, a, px, pn, "full_term")]
            th = np.array([r["theta"] for r in v[1:]])
            err = [100 * (slopes[(s, a, px, pn, "full_term")] * (r["theta"] - 1) / r["L"] - 1) for r in v[1:]]
            ax2.plot(th, err, color=colour, lw=1.8, ls=ls)
    handles = [matplotlib.lines.Line2D([], [], color=c, lw=2, label=f"{px}/{pn}") for c, (px, pn) in
               zip(SLOTS_5, A.POLICY_GRID)]
    handles += [matplotlib.lines.Line2D([], [], color=PF.INK_2, lw=1.8, ls=ls, label=s)
                for s, ls in (("Male", "-"), ("Female", (0, (4, 2))))]
    ax2.legend(handles=handles, loc="upper left", fontsize=8.5, ncol=2, title="Policy (entry age / term)",
               title_fontsize=8.5)
    ax2.set_ylim(bottom=0)
    ax2.set_ylabel("Linear overstates exact loss by (%)")
    ax2.set_title(f"All grid policies, full term, α = {a}", loc="left", fontweight="bold")
    fig.suptitle(f"First-order approximation of the static loss — adopted basis, i = {A.INTEREST_CENTRAL:.0%}",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.01, "For a one-year shock (2021 only) the linear line is exact: the 2021 exact curve and its "
             "linear line coincide.", fontsize=8, color=PF.INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return PF.save(fig, "first_order_bound.png")


if __name__ == "__main__":
    print("E3 first-order approximation of L(theta):")
    rows = load_table()
    e2_0_file_is_current(rows)                   # the E1 table must equal a fresh calculation
    cv = curves(rows)
    slopes = compute_slopes()
    check_e3(cv, slopes)
    trows = table_rows(cv, slopes)
    path = write_table(trows)
    print_summary(trows)
    fig_path = figure(cv, slopes)
    print(f"  written: {path.relative_to(REPO_ROOT).as_posix()} ({len(trows)} rows)")
    print(f"  written: {fig_path.relative_to(REPO_ROOT).as_posix()}")
    print("E3 first-order approximation of L(theta): PASS")
