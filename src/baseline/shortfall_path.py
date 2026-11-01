"""
E4 -- from loss at issue to a reserve shortfall path (deterministic version of the H1 quantity).

    python src/baseline/shortfall_path.py

N policies are issued on 1 January 2019 and priced at the frozen static premium P. Mortality
follows the shocked basis q' (E1); the static insurer keeps the BASIS reserve tV per policy.
Per policy issued (N = 1, per unit sum assured), at each 1 January t = 0..n:
    expected fund under the shock   F'_t   (rolled forward exactly as in D4, with q' and P)
    required reserve                R_t  = t p'_x * tV          (shocked in-force x basis reserve)
    shortfall                       SF_t = R_t - F'_t           (positive = fund below reserve)
    present value at issue          PV_t = v^t * SF_t
At theta = 1, F_t = t p_x tV (D4), so SF_t = 0. At expiry tV = 0, so SF_n = -F'_n = L(theta)(1+i)^n
and PV_n = L(theta), the E1 expected loss at issue.

Decisions (1 Nov 2026):
  - required reserve = SHOCKED in-force x basis tV (what the static insurer actually books);
  - units: year-t money (balance-sheet view) plus a present-value-at-issue column;
  - table scope: headline Male 40/20, alpha 0.5/0.6/0.7/1.0, both E1 windows, theta = 1.00 (zero
    check), 1.08 (evidence) and 1.48 (stress) -> results/tables/shortfall_path.csv (504 rows),
    shown for 10,000 policies of LKR 1,000,000 (the D4 presentation) and per 1,000 sum assured;
  - figure results/figures/shortfall_path.png: alpha 0.6, two panels (full term | 2021 only), each
    with its own scale, theta 1.08 and 1.48, and the no-shock required reserve for scale.
Epistemic label: an expected-value path in the deterministic model. Phase 4 measures the stochastic
shortfall; its mean across seeds should be close to this path.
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
from portfolio_cashflows import PORTFOLIO_POLICIES, SUM_ASSURED_LKR, expected_fund
from reserve_figures import shade_shocks, year_axis
from reserves import prospective_reserve

plt, matplotlib = PF.plt, PF.matplotlib
import matplotlib.patches  # noqa: E402  (legend entry for the shaded shock years)
TABLE_PATH = REPO_ROOT / "results" / "tables" / "shortfall_path.csv"
E4_THETAS = [1.0, E.THETA_EVIDENCE, E.THETA_STRESS]
LKR = PORTFOLIO_POLICIES * SUM_ASSURED_LKR / A.SUM_ASSURED          # per-unit value -> LKR for the portfolio
COLUMNS = ["sex", "basis", "alpha", "i", "x", "n", "window", "theta", "theta_label", "t", "year",
           "in_force_shocked", "required_reserve_LKR", "expected_fund_LKR", "shortfall_LKR", "shortfall_pv_LKR",
           "shortfall_per_1000", "shortfall_pv_per_1000"]


def shortfall(q, theta, mask, P, i=A.INTEREST_CENTRAL):
    """Per policy issued, per unit sum assured: (shocked survival, required reserve, fund, shortfall)."""
    qs, _ = E.shocked_q(q, theta, mask)
    V = prospective_reserve(q, i, P)                  # basis reserve: the static insurer never re-values
    ps = L.survival(qs)
    F = expected_fund(qs, i, P)
    R = ps * V
    return ps, R, F, R - F


def compute_rows():
    record = load_static_baseline()
    sex, x, n = A.HEADLINE
    v = L._v(A.INTEREST_CENTRAL)
    rows = []
    for alpha in E.E1_ALPHAS:
        P = static_premium(sex, E.E1_BASIS, alpha, x, n, record=record)
        q = L.insured_cohort_q(sex, E.E1_BASIS, x, n, alpha)
        for window in E.WINDOWS:
            mask = E.window_mask(n, window)
            for theta in E4_THETAS:
                ps, R, F, SF = shortfall(q, theta, mask, P)
                for t in range(n + 1):
                    rows.append({"sex": sex, "basis": E.E1_BASIS, "alpha": alpha, "i": A.INTEREST_CENTRAL,
                                 "x": x, "n": n, "window": window, "theta": theta,
                                 "theta_label": E.THETA_LABELS.get(theta, "no_shock"), "t": t,
                                 "year": A.ISSUE_YEAR + t, "in_force_shocked": PORTFOLIO_POLICIES * ps[t],
                                 "required_reserve_LKR": R[t] * LKR, "expected_fund_LKR": F[t] * LKR,
                                 "shortfall_LKR": SF[t] * LKR, "shortfall_pv_LKR": v ** t * SF[t] * LKR,
                                 "shortfall_per_1000": SF[t] * A.REPORT_PER / A.SUM_ASSURED,
                                 "shortfall_pv_per_1000": v ** t * SF[t] * A.REPORT_PER / A.SUM_ASSURED})
    return rows


def path(rows, alpha, window, theta, col):
    sub = sorted((r for r in rows if (r["alpha"], r["window"], r["theta"]) == (alpha, window, theta)),
                 key=lambda r: r["t"])
    return np.array([r["year"] for r in sub]), np.array([r[col] for r in sub])


def check_e4(rows, cv):
    """E4 checks, per unit sum assured: (1) 4 alphas x 2 windows x 3 thetas x 21 dates; (2) no shock
    -> shortfall 0 at every t; (3) shortfall 0 at issue; (4) 2021 window: shortfall 0 up to and
    including 1 Jan 2021 (nothing has happened yet); (5) PV of the expiry shortfall equals E1's
    L(theta) and the required reserve is 0 at expiry; (6) the LKR columns are the per-1,000 columns
    rescaled."""
    sex, x, n = A.HEADLINE
    expected = len(E.E1_ALPHAS) * len(E.WINDOWS) * len(E4_THETAS) * (n + 1)
    assert len(rows) == expected, f"expected {expected} rows, found {len(rows)}"
    for alpha in E.E1_ALPHAS:
        for window in E.WINDOWS:
            for theta in E4_THETAS:
                tag = f"a={alpha} {window} theta={theta}"
                years, SF = path(rows, alpha, window, theta, "shortfall_per_1000")
                _, PV = path(rows, alpha, window, theta, "shortfall_pv_per_1000")
                _, R = path(rows, alpha, window, theta, "required_reserve_LKR")
                if theta == 1.0:
                    assert np.abs(SF).max() < 1e-12, f"{tag}: no shock must mean no shortfall"
                    continue
                assert SF[0] == 0.0, f"{tag}: shortfall must be 0 at issue"
                if window == "2021":
                    assert np.abs(SF[years <= 2021]).max() < 1e-12, f"{tag}: shortfall before the 2021 claims"
                e1 = next(r for r in cv[(sex, alpha, x, n, window)] if r["theta"] == theta)
                assert abs(PV[-1] / e1["L_per_1000"] - 1) < 1e-12, f"{tag}: PV at expiry {PV[-1]} != E1 L"
                assert abs(R[-1]) < 1e-3, f"{tag}: required reserve must be 0 at expiry"
    for r in rows:
        assert abs(r["shortfall_LKR"] - r["shortfall_per_1000"] * LKR * A.SUM_ASSURED / A.REPORT_PER) \
            <= 1e-9 * max(1.0, abs(r["shortfall_LKR"])), "LKR and per-1,000 columns disagree"
    shocked = [r for r in rows if r["theta"] > 1 and r["year"] > (A.ISSUE_YEAR if r["window"] == "full_term" else 2021)]
    low = min(r["shortfall_LKR"] for r in shocked)
    print(f"  {len(rows)} rows; theta = 1 gives zero shortfall at every date; shortfall 0 at issue (and up to "
          f"1 Jan 2021 for the 2021 window)")
    print(f"  PV at issue of the expiry shortfall = E1 L(theta) on every shocked path (rel. 1e-12)")
    print(f"  observation (not asserted): after the first shocked claims, the shortfall is positive at every "
          f"date (smallest LKR {low / 1e6:.2f}m)")


def print_summary(rows):
    a = A.ALPHA_HEADLINE
    sex, x, n = A.HEADLINE
    years_shown = (2020, 2022, 2025, 2032, 2036, 2039)
    print(f"  {sex} {x}/{n}, alpha {a}, {PORTFOLIO_POLICIES:,} policies x LKR {SUM_ASSURED_LKR:,}: shortfall, LKR m "
          f"(year-t money; % of required reserve)")
    print("    window     theta  " + "".join(f"{y:>16}" for y in years_shown))
    for window in E.WINDOWS:
        for theta in (E.THETA_EVIDENCE, E.THETA_STRESS):
            yrs, SF = path(rows, a, window, theta, "shortfall_LKR")
            _, R = path(rows, a, window, theta, "required_reserve_LKR")
            cells = []
            for y in years_shown:
                j = int(np.where(yrs == y)[0][0])
                pct = f"{round(SF[j] / R[j], 4) + 0.0:5.0%}" if R[j] > 1.0 else "  n/a"      # + 0.0: no "-0%"
                cells.append(f"{round(SF[j] / 1e6, 2) + 0.0:8.2f} ({pct})")
            print(f"    {window:<10} {theta:<5}  " + "".join(f"{c:>16}" for c in cells))
    print("    (2039 = expiry: the reserve has run off, so the shortfall there is the loss rolled up at 9%)")


def figure(rows):
    a = A.ALPHA_HEADLINE
    sex, x, n = A.HEADLINE
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    for ax, window, title in zip(axes, E.WINDOWS, ("Sustained shock (full term)", "One-year shock (2021 only)")):
        shade_shocks(ax)
        yrs, R0 = path(rows, a, window, 1.0, "required_reserve_LKR")
        ax.plot(yrs, R0 / 1e6, color=PF.INK_2, lw=1.5, ls=(0, (1, 2)), label="Required reserve, no shock (scale)")
        for theta, colour, lab in ((E.THETA_EVIDENCE, PF.SLOT_1, "evidence"), (E.THETA_STRESS, PF.SLOT_2, "stress")):
            yrs, SF = path(rows, a, window, theta, "shortfall_LKR")
            ax.plot(yrs, SF / 1e6, color=colour, lw=2, label=f"Shortfall, θ = {theta} ({lab})")
        ax.axhline(0, color="#b8b7b2", lw=1, zorder=1)
        year_axis(ax)
        ax.set_xlim(A.ISSUE_YEAR, A.ISSUE_YEAR + n)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Calendar year (valued on 1 January)")
    axes[0].set_ylabel(f"LKR million ({PORTFOLIO_POLICIES:,} policies × LKR {SUM_ASSURED_LKR / 1e6:g}m)")
    fig.suptitle(f"Static reserve shortfall under shocked mortality — {sex} {x}/{n}, α = {a}, adopted basis, "
                 f"i = {A.INTEREST_CENTRAL:.0%}", x=0.01, ha="left", fontsize=12, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()            # one shared legend for both panels
    band = matplotlib.patches.Patch(facecolor=PF.GRID, alpha=0.6, label="2019–22 shock years")
    fig.legend(handles + [band], labels + [band.get_label()], loc="lower center", ncol=4, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.045))
    fig.text(0.01, 0.01, "Shortfall = required reserve (policies still in force × basis reserve) − expected fund; "
             "year-t money. Note the different vertical scales.", fontsize=8, color=PF.INK_2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return PF.save(fig, "shortfall_path.png")


def write_rows(rows):
    with open(TABLE_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(float(r[c])) if isinstance(r[c], (float, np.floating)) else r[c]) for c in COLUMNS})
    return TABLE_PATH


if __name__ == "__main__":
    print("E4 reserve shortfall path:")
    e1 = load_table()
    e2_0_file_is_current(e1)                     # the E1 table must equal a fresh calculation
    rows = compute_rows()
    check_e4(rows, curves(e1))
    path_csv = write_rows(rows)
    print_summary(rows)
    fig_path = figure(rows)
    print(f"  written: {path_csv.relative_to(REPO_ROOT).as_posix()} ({len(rows)} rows)")
    print(f"  written: {fig_path.relative_to(REPO_ROOT).as_posix()}")
    print("E4 reserve shortfall path: PASS")
