"""
Stage I -- validation of the mortality basis.

I1 Walk-forward: refit the whole adopted method on 2001-2015 only, forecast
   2016-2023 from the 2015 jump-off, and compare with what actually happened
   (WPP deaths / population): errors in m by age, life expectancy, and whether
   the actual k(t) fell inside the forecast band. 2016-2018 = normal years,
   2019-2021 = shock years, 2022-2023 = after.
I2 Window sensitivity: rerun the method on other windows (end 2015 / 2017 /
   2019, start 2000, and 2001-2023 with COVID years handled by the C2 rule)
   and report how much drift, sigma, b(x) and the forecast move.

Same method in every run: Poisson Lee-Carter on 21 groups; a(x), b(x) fitted
without shock years (2004, 2009, and any 2019+ year the C2 rule flags);
random walk with drift; adopted drift/sigma from 2010 to the window end
(with dummies for flagged years inside it); sensitivity = whole window with
dummies; forecast SD includes drift uncertainty; jump-off = actual rates.

Run from the repository root (after fit_poisson_lee_carter.py):
    python src/mortality/validate_basis.py
Outputs: results/validation/walk_forward_<sex>.csv, window_sensitivity_<sex>.csv,
         results/validation/walk_forward_k_<sex>.png
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fit_poisson_lee_carter as P

VAL_DIR = Path("results/validation")
SEXES = ["Male", "Female"]
ALL_YEARS = list(range(2000, 2024))
KNOWN_SHOCKS = [2004, 2009]
PEACE_START = 2010
WIDTHS = np.array([1, 4] + [5] * 19)
WORKING = np.array([P.AGE_LABELS.index(a) for a in P.WORKING_AGES])   # 15-64
Z95 = 1.959964


# ----------------------------------------------------------------- building blocks
def visible(k, years, candidates, known=(), threshold=2.0):
    """C2 rule with a given candidate list: a candidate s is a shock if dk into s > +2 and
    dk out of s < -2 robust SDs. The SD comes from 'normal' changes only: changes touching a
    candidate OR an already-known shock year are left out. A candidate in the last year
    (no change out) needs only the jump in."""
    years = list(years)
    dk = np.diff(k)
    t = years[1:]
    marked = set(candidates) | set(known)
    affected = marked | {s + 1 for s in marked}
    normal = np.array([y not in affected for y in t])
    mu, sd = dk[normal].mean(), dk[normal].std(ddof=1)
    z = {y: (dk[i] - mu) / sd for i, y in enumerate(t)}
    flagged = []
    for s in candidates:
        if s not in z:
            continue
        up = z[s] > threshold
        down = (z[s + 1] < -threshold) if (s + 1) in z else True
        if up and down:
            flagged.append(s)
    return flagged


def rwd(k, years, shocks, start=None):
    """Random walk with drift on k from `start` (default: first year) to the end, with +1/-1
    pulse dummies for shock years inside the segment. Returns drift, sigma, SE(drift), n."""
    years = list(years)
    i0 = years.index(start) if start else 0
    seg, yrs = np.asarray(k)[i0:], years[i0:]
    dk = np.diff(seg)
    t = np.array(yrs[1:])
    cols = [np.ones(len(dk))]
    for s in shocks:
        p = (t == s).astype(float) - (t == s + 1).astype(float)
        if p.any():
            cols.append(p)
    res = sm.OLS(dk, np.column_stack(cols)).fit()
    return res.params[0], np.sqrt(res.scale), res.bse[0], len(dk)


def fit_window(D_all, E_all, start, end):
    """Run the adopted method on one window. Returns a dict of everything needed."""
    years = list(range(start, end + 1))
    idx = [ALL_YEARS.index(y) for y in years]
    covid_cands = [y for y in years if y >= 2019]

    def fit_excluding(excl):
        keep = [ALL_YEARS.index(y) for y in years if y not in excl]
        a, b, _, _, _ = P.fit_poisson_lc(D_all[:, keep], E_all[:, keep])
        k = np.array([P.k_given_basis(D_all[:, j], E_all[:, j], a, b) for j in range(len(ALL_YEARS))])
        return a, b, k

    # step 1: keep every candidate shock out of a(x), b(x); decide 2019+ years by the C2 rule
    excl = set(KNOWN_SHOCKS) | set(covid_cands)
    a, b, k_all = fit_excluding(excl)
    known = [s for s in KNOWN_SHOCKS if start <= s <= end]
    flagged = visible(k_all[idx], years, covid_cands, known) if covid_cands else []
    shocks = [s for s in KNOWN_SHOCKS if start <= s <= end] + flagged
    # step 2: refit with only the actual shocks excluded
    if set(shocks) != excl & set(years):
        a, b, k_all = fit_excluding(set(shocks))
    k_win = k_all[idx]
    d_p, s_p, se_p, n_p = rwd(k_win, years, shocks, start=PEACE_START)
    d_f, s_f, se_f, n_f = rwd(k_win, years, shocks)
    return dict(start=start, end=end, years=years, a=a, b=b, k_all=k_all, shocks=shocks,
                adopted=(d_p, s_p, se_p, n_p), sensitivity=(d_f, s_f, se_f, n_f))


def project_m(m_jump, b, k_jump, drift, h):
    """Group rates h years after the jump-off: m_jump * exp(b * h * drift)."""
    return m_jump * np.exp(b * h * drift)


def e0_abridged(m):
    """Period e0 from abridged central rates (constant force within each group;
    deaths mid-interval, a0 = 0.15; ages 100+ closed with 1/m of the last group)."""
    q = 1 - np.exp(-WIDTHS * m)
    l = np.concatenate([[1.0], np.cumprod(1 - q)])
    d = l[:-1] * q
    L = WIDTHS * (l[:-1] - 0.5 * d)
    L[0] = l[0] - 0.85 * d[0]
    return L.sum() + l[-1] / m[-1]


# ----------------------------------------------------------------- I1: walk-forward
def walk_forward(sex, D_all, E_all, fit_end=2015, test_end=2023):
    W = fit_window(D_all, E_all, 2001, fit_end)
    m_act = D_all / E_all
    j0 = ALL_YEARS.index(fit_end)
    rows = []
    for name in ("adopted", "sensitivity"):
        drift, sd, se, _ = W[name]
        for y in range(fit_end + 1, test_end + 1):
            h, j = y - fit_end, ALL_YEARS.index(y)
            m_hat = project_m(m_act[:, j0], W["b"], W["k_all"][j0], drift, h)
            ape = np.abs(m_hat / m_act[:, j] - 1)
            sd_h = np.sqrt(h * sd ** 2 + h ** 2 * se ** 2)
            k_hat = W["k_all"][j0] + h * drift
            rows.append(dict(basis=name, year=y, h=h,
                             period="normal" if y <= 2018 else ("shock" if y <= 2021 else "after"),
                             mape_all=ape.mean(), mape_working=ape[WORKING].mean(),
                             e0_actual=e0_abridged(m_act[:, j]), e0_forecast=e0_abridged(m_hat),
                             k_actual=W["k_all"][j], k_forecast=k_hat, k_sd=sd_h,
                             z=(W["k_all"][j] - k_hat) / sd_h))
    df = pd.DataFrame(rows)
    df["e0_error"] = df.e0_forecast - df.e0_actual
    df["inside_95"] = df.z.abs() < Z95
    return W, df


def plot_walk_forward(W, df, sex, fit_end=2015):
    yrs = np.array(ALL_YEARS)
    plt.figure(figsize=(10, 4.2))
    plt.plot(yrs, W["k_all"], color="black", marker="o", ms=3, lw=1, label="k(t) on the 2001-2015 basis")
    for name, col in (("sensitivity", "grey"), ("adopted", "tab:blue")):
        d = df[df.basis == name]
        k0 = W["k_all"][ALL_YEARS.index(fit_end)]
        yy = np.r_[fit_end, d.year]
        c = np.r_[k0, d.k_forecast]
        s = np.r_[0, d.k_sd]
        plt.fill_between(yy, c - Z95 * s, c + Z95 * s, color=col, alpha=0.25 if name == "adopted" else 0.15,
                         label=f"95% band from {fit_end}, {name}")
    plt.axvline(fit_end + 0.5, color="black", lw=0.8)
    plt.axvspan(2018.5, 2021.5, color="tab:orange", alpha=0.08, label="2019-2021")
    plt.ylabel("k(t)"); plt.legend(fontsize=8, loc="lower left")
    plt.title(f"Walk-forward: fitted on 2001-{fit_end}, forecast to 2023 -- {sex}")
    plt.tight_layout()
    path = VAL_DIR / f"walk_forward_k_{sex.lower()}.png"
    plt.savefig(path, dpi=130); plt.close()
    return path


# ----------------------------------------------------------------- I2: window sensitivity
WINDOWS = [(2001, 2018, "adopted"), (2001, 2015, "end 2015"), (2001, 2017, "end 2017"),
           (2001, 2019, "end 2019"), (2000, 2018, "start 2000"), (2001, 2023, "2001-2023, C2 rule")]


def window_sensitivity(sex, D_all, E_all):
    m_act = D_all / E_all
    base = None
    rows = []
    for start, end, label in WINDOWS:
        W = fit_window(D_all, E_all, start, end)
        if base is None:
            base = W
        j0 = ALL_YEARS.index(end)
        out = dict(window=label, start=start, end=end, shocks=" ".join(map(str, W["shocks"])),
                   corr_b=np.corrcoef(W["b"], base["b"])[0, 1],
                   max_abs_diff_b=np.abs(W["b"] - base["b"]).max())
        for name in ("adopted", "sensitivity"):
            d, s, se, n = W[name]
            out.update({f"drift_{name}": d, f"sigma_{name}": s, f"se_{name}": se, f"n_{name}": n})
            for y in (2030, 2050):
                out[f"e0_{y}_{name}"] = e0_abridged(project_m(m_act[:, j0], W["b"], None, d, y - end))
        rows.append(out)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- main
def main(sex):
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    D_all = P.load_counts(P.DEATHS_PATH, sex, ALL_YEARS).to_numpy(float)
    E_all = P.load_counts(P.POP_PATH, sex, ALL_YEARS).to_numpy(float)
    tag = sex.lower()

    W, wf = walk_forward(sex, D_all, E_all)
    wf.to_csv(VAL_DIR / f"walk_forward_{tag}.csv", index=False)
    path = plot_walk_forward(W, wf, sex)
    ws = window_sensitivity(sex, D_all, E_all)
    ws.to_csv(VAL_DIR / f"window_sensitivity_{tag}.csv", index=False)

    print(f"\n=== {sex} ===")
    d, s, se, n = W["adopted"]
    print(f"I1 walk-forward: fit 2001-2015 (shocks {W['shocks']}); adopted drift {d:.3f}, sigma {s:.3f} "
          f"from {n} changes (2010-2015); sensitivity drift {W['sensitivity'][0]:.3f}, sigma {W['sensitivity'][1]:.3f}")
    print(f"  {'year':>6}{'period':>8}{'MAPE m all':>12}{'working':>10}{'e0 err':>9}{'z(k)':>8}{'in 95%':>8}"
          f"   | sensitivity: {'e0 err':>7}{'z(k)':>7}")
    a, f = wf[wf.basis == "adopted"].set_index("year"), wf[wf.basis == "sensitivity"].set_index("year")
    for y in a.index:
        r, rf = a.loc[y], f.loc[y]
        print(f"  {y:>6}{r.period:>8}{r.mape_all:>12.1%}{r.mape_working:>10.1%}{r.e0_error:>+9.2f}{r.z:>8.2f}"
              f"{'yes' if r.inside_95 else 'NO':>8}   | {rf.e0_error:>+20.2f}{rf.z:>7.2f}")
    for per in ("normal", "shock", "after"):
        g = a[a.period == per]
        print(f"  mean {per:<7}: MAPE all {g.mape_all.mean():.1%}, working ages {g.mape_working.mean():.1%}, "
              f"mean |e0 error| {g.e0_error.abs().mean():.2f} years")
    print("I2 window sensitivity (adopted = 2001-2018):")
    print(f"  {'window':<20}{'shocks':<16}{'corr b':>8}{'drift':>8}{'sigma':>8}{'n':>4}"
          f"{'drift full':>11}{'sigma full':>11}{'e0 2030':>9}{'e0 2050':>9}")
    for _, r in ws.iterrows():
        print(f"  {r.window:<20}{r.shocks:<16}{r.corr_b:>8.4f}{r.drift_adopted:>8.3f}{r.sigma_adopted:>8.3f}"
              f"{int(r.n_adopted):>4}{r.drift_sensitivity:>11.3f}{r.sigma_sensitivity:>11.3f}"
              f"{r.e0_2030_adopted:>9.2f}{r.e0_2050_adopted:>9.2f}")
    print(f"Saved: {VAL_DIR}/walk_forward_{tag}.csv, window_sensitivity_{tag}.csv, {path}")


if __name__ == "__main__":
    for s in SEXES:
        main(s)