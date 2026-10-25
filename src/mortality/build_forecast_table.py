"""
Stage G -- build the forecast single-age mortality table used for pricing.

Inputs (all produced by src/mortality/fit_poisson_lee_carter.py, run that first):
    results/tables/plc_params_<sex>.csv     b(x) by abridged age group (Poisson basis)
    results/tables/plc_kt_<sex>.csv         k(t), including k(2018)
    results/tables/plc_k_forecast_<sex>.csv forecast k(t), 2019-2120, adopted and sensitivity
plus the WPP 2024 single-age deaths and population (data/raw/un_wpp/).

Decisions (provenance 12.10):
    G1 jump-off  : ACTUAL 2018 single-age rates m(x,2018) = deaths / population
                   (Lee & Miller 2001) -- the fitted 2018 rates differ by up to 11%.
    G5 single age: m(x, 2018+h) = m(x,2018) * exp( b(x) * (k(2018+h) - k(2018)) ),
                   b(x) interpolated linearly between abridged-group midpoints.
                   (constant-within-group b is computed as a check)
    G4 closure   : Kannisto logistic fitted to ages 80-99 each year, used for 100-109;
                   q(110) = 1.
    q from m     : q = 1 - exp(-m) (constant force within each year of age).

Outputs:
    results/tables/qx_forecast_<sex>_<basis>.csv   ages 0-110 (rows) x years 2018-2120
    results/tables/qx_cohort_examples_<sex>.csv    cohort diagonals for example policies
    results/diagnostics/qx_forecast_<sex>.png      log q by age for selected years, and e0

Run from the repository root:
    python src/mortality/build_forecast_table.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEATHS_PATH = Path("data/raw/un_wpp/deaths_single_age_sri_lanka_2000_2023.csv")
POP_PATH = Path("data/raw/un_wpp/population_single_age_sri_lanka_2000_2023.csv")
QX_ABR_PATH = Path("data/raw/un_wpp/qx_abridged_sri_lanka_2000_2021.csv")
TAB_DIR = Path("results/tables")
FIG_DIR = Path("results/diagnostics")

PRICING_SEXES = ["Male", "Female"]        # Both sexes stays a smoke test, not priced
JUMP_OFF = 2018
TOP_AGE = 110                              # q(110) = 1
KANNISTO_FIT = (80, 99)                    # ages used to fit the old-age curve
AGES = np.arange(0, TOP_AGE + 1)           # 0 .. 110
DATA_AGES = np.arange(0, 100)              # single ages with data: 0 .. 99
GROUP_STARTS = [0, 1] + list(range(5, 100, 5))
GROUP_WIDTHS = [1, 4] + [5] * 19


# ----------------------------------------------------------------- G1: jump-off rates
def jump_off_rates(sex):
    """Actual single-age central death rates in 2018, ages 0-99 (deaths / mid-year population)."""
    d = pd.read_csv(DEATHS_PATH, encoding="utf-8-sig")
    p = pd.read_csv(POP_PATH, encoding="utf-8-sig")
    sel = lambda df: df[(df.Sex == sex) & (df.Time == JUMP_OFF) & (df.AgeStart < 100)].set_index("AgeStart").Value
    m = (sel(d) / sel(p)).reindex(DATA_AGES)
    assert m.notna().all() and (m > 0).all(), "missing or non-positive 2018 single-age rate"
    return m.to_numpy()


# ----------------------------------------------------------------- G5: b(x) at single ages
def single_age_b(b_group, method="linear"):
    """Spread the 21 abridged b(x) values over single ages 0-99.
    linear  : interpolate between group midpoints (adopted; flat beyond the end midpoints)
    constant: every single age takes its group's b (check)."""
    if method == "constant":
        return np.concatenate([[b] * w for b, w in zip(b_group, GROUP_WIDTHS)])
    mids = np.array(GROUP_STARTS) + np.array(GROUP_WIDTHS) / 2
    return np.interp(DATA_AGES + 0.5, mids, b_group)


# ----------------------------------------------------------------- G4: Kannisto closure
def kannisto_close(m_0_99):
    """Fit logit(m) = ln(a) + c * (x + 0.5 - 80) on ages 80-99 (Kannisto logistic,
    as in the Human Mortality Database), then use it for ages 100-109.
    Returns m for ages 0-109 and the fitted (a, c)."""
    lo, hi = KANNISTO_FIT
    x = np.arange(lo, hi + 1) + 0.5 - lo
    y = np.log(m_0_99[lo:hi + 1] / (1 - m_0_99[lo:hi + 1]))
    c, ln_a = np.polyfit(x, y, 1)
    x_new = np.arange(100, TOP_AGE) + 0.5 - lo
    m_new = 1 / (1 + np.exp(-(ln_a + c * x_new)))
    return np.concatenate([m_0_99, m_new]), (np.exp(ln_a), c)


def m_to_q(m_0_109):
    """q = 1 - exp(-m) for ages 0-109, then q(110) = 1."""
    return np.append(1 - np.exp(-m_0_109), 1.0)


# ----------------------------------------------------------------- G2/G3: the surface
def build_surface(m18, b_single, k18, k_path):
    """q(x, t) for ages 0-110 and years 2018 .. 2120 (column 0 = jump-off year)."""
    years = [JUMP_OFF] + list(k_path.index)
    cols, kann = [], []
    for y in years:
        dk = 0.0 if y == JUMP_OFF else k_path[y] - k18
        m = m18 * np.exp(b_single * dk)
        m_full, par = kannisto_close(m)
        cols.append(m_to_q(m_full))
        kann.append(par)
    Q = pd.DataFrame(np.column_stack(cols), index=AGES, columns=years)
    Q.index.name = "age"
    return Q, kann


# ----------------------------------------------------------------- G6: cohort diagonals
def cohort_q(Q, age, year, n=None):
    """q for a life aged `age` at the start of `year`: q(age, year), q(age+1, year+1), ...
    up to age 110 or the last forecast year, or n values if given. This is what pricing uses."""
    out = []
    a, t = age, year
    while a <= TOP_AGE and t in Q.columns and (n is None or len(out) < n):
        out.append(Q.at[a, t])
        a, t = a + 1, t + 1
    return np.array(out)


# ----------------------------------------------------------------- checks helpers
def period_e0(q):
    """Period life expectancy at birth from single-age q (0-110), deaths mid-year
    except age 0 (a0 = 0.15)."""
    l = np.concatenate([[1.0], np.cumprod(1 - q)])[:-1]
    d = l * q
    L = l - 0.5 * d
    L[0] = l[0] - 0.85 * d[0]
    return L.sum()


def wpp_abridged_e0(sex, year):
    """e0 from the WPP abridged qx file (n/2 within each group, a0 = 0.15,
    open 100+ group: L = l / m with m from q = 1). A cross-check, not exact."""
    df = pd.read_csv(QX_ABR_PATH, encoding="utf-8-sig")
    s = df[(df.Sex == sex) & (df.Time == year)].sort_values("AgeStart")
    q = s.Value.to_numpy()
    n = np.array(GROUP_WIDTHS + [np.nan])
    l = np.concatenate([[1.0], np.cumprod(1 - q[:-1])])
    d = l * q
    L = n[:-1] * (l[:-1] - 0.5 * d[:-1])
    L[0] = l[0] - 0.85 * d[0]
    return L.sum() + l[-1] * 1.5      # rough allowance for the open 100+ group


# ----------------------------------------------------------------- G7: sanity checks
def sanity_checks(Q, m18, sex, label):
    """G7. Hard checks are asserts; soft findings are returned for printing."""
    v = Q.to_numpy()
    assert np.isfinite(v).all() and (v > 0).all() and (v <= 1).all(), "q outside (0, 1]"
    assert (Q.loc[TOP_AGE] == 1).all(), "q(110) must be 1"
    falls = (np.diff(v[:TOP_AGE], axis=1) <= 1e-12).all()
    assert falls, "q should not rise over time at any age below 110 (all b(x) > 0, drift < 0)"
    rises_30 = (np.diff(v[30:], axis=0) > 0).all()
    first_step = np.abs(Q[JUMP_OFF + 1].to_numpy()[:100] / Q[JUMP_OFF].to_numpy()[:100] - 1).max()
    assert first_step < 0.10, f"first forecast year moves q by {first_step:.1%} -- jump-off problem"
    q99, q100 = Q.at[99, JUMP_OFF], Q.at[100, JUMP_OFF]
    e0 = pd.Series({y: period_e0(Q[y].to_numpy()) for y in Q.columns})
    e0_steps = np.diff(e0.to_numpy())
    assert (e0_steps > 0).all(), "period e0 should rise every forecast year"
    return dict(rises_30=rises_30, first_step=first_step, q99=q99, q100=q100, e0=e0)


def plot_surface(Q_a, e0_a, e0_f, sex):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    for y in (2018, 2030, 2050, 2080, 2120):
        ax1.plot(AGES, np.log10(Q_a[y]), label=str(y))
    ax1.set_xlabel("age"); ax1.set_ylabel("log10 q(x)"); ax1.legend(fontsize=8)
    ax1.set_title(f"Forecast q(x), adopted basis -- {sex}")
    ax2.plot(e0_a.index, e0_a.values, color="tab:blue", label="adopted")
    ax2.plot(e0_f.index, e0_f.values, color="grey", ls="--", label="sensitivity")
    ax2.set_xlabel("year"); ax2.set_ylabel("period e0 (years)"); ax2.legend(fontsize=8)
    ax2.set_title("Period life expectancy at birth (central forecast)")
    fig.tight_layout()
    path = FIG_DIR / f"qx_forecast_{sex.lower()}.png"
    fig.savefig(path, dpi=130); plt.close(fig)
    return path


# ----------------------------------------------------------------- main
def main(sex):
    tag = sex.lower()
    params = pd.read_csv(TAB_DIR / f"plc_params_{tag}.csv")
    k_hist = pd.read_csv(TAB_DIR / f"plc_kt_{tag}.csv").set_index("year").k_poisson
    fc = pd.read_csv(TAB_DIR / f"plc_k_forecast_{tag}.csv").set_index("year")
    assert fc.index.min() == JUMP_OFF + 1, "forecast should start the year after the jump-off"

    m18 = jump_off_rates(sex)
    b_lin = single_age_b(params.b_x_poisson.to_numpy(), "linear")
    b_con = single_age_b(params.b_x_poisson.to_numpy(), "constant")
    k18 = k_hist[JUMP_OFF]

    Q_a, kann = build_surface(m18, b_lin, k18, fc.k_adopted)
    Q_f, _ = build_surface(m18, b_lin, k18, fc.k_sensitivity)
    Q_c, _ = build_surface(m18, b_con, k18, fc.k_adopted)

    chk_a = sanity_checks(Q_a, m18, sex, "adopted")
    chk_f = sanity_checks(Q_f, m18, sex, "sensitivity")

    TAB_DIR.mkdir(parents=True, exist_ok=True)
    Q_a.to_csv(TAB_DIR / f"qx_forecast_{tag}_adopted.csv")
    Q_f.to_csv(TAB_DIR / f"qx_forecast_{tag}_sensitivity.csv")

    # G6: example cohort diagonals (policies issued in 2019)
    rows = []
    for age, term in [(20, 30), (40, 20), (60, 10)]:
        qc = cohort_q(Q_a, age, JUMP_OFF + 1, term)
        qp = Q_a.loc[age:age + term - 1, JUMP_OFF + 1].to_numpy()       # period column, for contrast
        rows.append(dict(entry_age=age, term=term,
                         prob_death_in_term_cohort=1 - np.prod(1 - qc),
                         prob_death_in_term_period2019=1 - np.prod(1 - qp)))
    cohort_tbl = pd.DataFrame(rows)
    cohort_tbl.to_csv(TAB_DIR / f"qx_cohort_examples_{tag}.csv", index=False)

    path = plot_surface(Q_a, chk_a["e0"], chk_f["e0"], sex)

    # ---- report
    e0_wpp = wpp_abridged_e0(sex, JUMP_OFF)
    print(f"\n=== {sex} ===")
    print(f"G1 jump-off: actual 2018 single-age rates; G5: b(x) linear between group midpoints; "
          f"G4: Kannisto on ages {KANNISTO_FIT[0]}-{KANNISTO_FIT[1]}, q({TOP_AGE}) = 1")
    print(f"G7 checks: q in (0,1], q(110)=1, q falls every year at every age, e0 rises every year: PASS")
    print(f"  first forecast year moves q by at most {chk_a['first_step']:.1%} (no jump-off gap)")
    print(f"  q rises with age from 30 to 110 in every year: {'yes' if chk_a['rises_30'] else 'NO -- check'}")
    print(f"  old-age join, 2018: q(99) = {chk_a['q99']:.3f}, q(100) = {chk_a['q100']:.3f} (Kannisto)")
    e0 = chk_a["e0"]
    print(f"  period e0: 2018 {e0[2018]:.2f} (WPP abridged cross-check {e0_wpp:.2f}), "
          f"2030 {e0[2030]:.2f}, 2050 {e0[2050]:.2f}, 2080 {e0[2080]:.2f}, 2120 {e0[2120]:.2f}")
    print(f"  sensitivity basis e0: 2050 {chk_f['e0'][2050]:.2f}, 2120 {chk_f['e0'][2120]:.2f}")
    red = {age: [1 - Q_a.at[age, y] / Q_a.at[age, JUMP_OFF] for y in (2043, 2068)] for age in (20, 40, 65, 85)}
    print("  fall in q since 2018 (2043, 2068): "
          + "; ".join(f"age {a}: {r[0]:.0%}, {r[1]:.0%}" for a, r in red.items()))
    diff_bc = np.abs(Q_c.loc[:99, 2043] / Q_a.loc[:99, 2043] - 1).max()
    print(f"  b(x) constant-in-group vs linear: max difference in q(2043) = {diff_bc:.1%}")
    print("G6 cohort examples, policies issued 2019 (probability of death within term):")
    for r in rows:
        print(f"  age {r['entry_age']}, {r['term']}-year term: cohort {r['prob_death_in_term_cohort']:.4f} "
              f"vs 2019 period column {r['prob_death_in_term_period2019']:.4f}")
    print(f"Saved: qx_forecast_{tag}_adopted.csv, qx_forecast_{tag}_sensitivity.csv, "
          f"qx_cohort_examples_{tag}.csv, {path}")


if __name__ == "__main__":
    for s in PRICING_SEXES:
        main(s)