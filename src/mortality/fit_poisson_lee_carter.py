"""
Poisson Lee-Carter (Brouhns, Denuit & Vermunt, 2002) -- main mortality basis.

    D(x,t) ~ Poisson( E(x,t) * exp(a_x + b_x * k_t) )

Fitted by maximum likelihood (Goodman's one-parameter-at-a-time Newton updates)
on the SAME adopted design as the SVD basis in src/mortality/fit_lee_carter.py:
21 abridged ages (0, 1-4, 5-9, ..., 95-99; 100+ dropped), window 2001-2018,
a_x and b_x estimated on the 16 non-shock years (2004 and 2009 excluded).
k_t for the excluded years 2004/2009, and out-of-sample for 2019-2023, is
then re-estimated with a_x, b_x held fixed by solving each year's own Poisson
score equation (the likelihood analogue of the least-squares re-projection).

The SVD + least-squares basis is refitted here as the cross-check, and both
are reported side by side.

Run from the repository root:
    python src/mortality/fit_poisson_lee_carter.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

# Re-use the SVD basis functions so the cross-check is exactly the adopted SVD basis.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # -> src/
from fit_lee_carter import (load_qx_matrix, qx_to_mx, fit_svd,
                            project_k_onto_clean_basis, SEXES, YEARS, SHOCK_YEARS)

# ----------------------------------------------------------------- CONFIG
DEATHS_PATH = Path("data/raw/un_wpp/deaths_single_age_sri_lanka_2000_2023.csv")
POP_PATH = Path("data/raw/un_wpp/population_single_age_sri_lanka_2000_2023.csv")
FIG_DIR = Path("results/diagnostics")
TAB_DIR = Path("results/tables")

OOS_YEARS = list(range(2019, 2024))   # out-of-sample years, 2019-2023
AGE_STARTS = [0, 1] + list(range(5, 100, 5))
AGE_LABELS = ["0", "1-4"] + [f"{s}-{s + 4}" for s in range(5, 100, 5)]


# ----------------------------------------------------------------- P1: deaths and exposures
def single_to_group(age_start):
    """Map a single age (0..99) to the start of its abridged group."""
    if age_start == 0:
        return 0
    if age_start <= 4:
        return 1
    return 5 * (age_start // 5)


def load_counts(path, sex, years):
    """Single-age WPP counts -> 21 abridged groups x years (100+ dropped)."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    sub = df[(df.Sex == sex) & (df.Time.isin(years)) & (df.AgeStart < 100)].copy()
    sub["group"] = sub.AgeStart.apply(single_to_group)
    M = sub.pivot_table(index="group", columns="Time", values="Value", aggfunc="sum")
    M = M.reindex(index=AGE_STARTS, columns=years)
    assert M.shape == (21, len(years)), f"expected 21 x {len(years)}, got {M.shape}"
    assert M.isna().sum().sum() == 0, f"gaps in {path.name}"
    assert (M.to_numpy() > 0).all(), f"non-positive count in {path.name}"
    M.index = AGE_LABELS
    return M


# ----------------------------------------------------------------- P2: Poisson Lee-Carter fit
def poisson_loglik(D, E, a, b, k):
    """Poisson log-likelihood, dropping the constant -log(D!) term."""
    mu = E * np.exp(a[:, None] + np.outer(b, k))
    return (D * np.log(mu) - mu).sum()


def normalise(a, b, k):
    """Lee-Carter identification: sum(b)=1, sum(k)=0. The fitted rates do not change."""
    kbar = k.mean()
    a = a + b * kbar
    k = (k - kbar) * b.sum()
    b = b / b.sum()
    return a, b, k


def fit_poisson_lc(D, E, tol=1e-10, max_iter=50000):
    """Goodman's algorithm, as in Brouhns, Denuit & Vermunt (2002).
    Each update is one Newton step on one parameter group with the others fixed:
        a_x += sum_t (D - Dhat)       / sum_t Dhat
        k_t += sum_x (D - Dhat) b_x   / sum_x Dhat b_x^2
        b_x += sum_t (D - Dhat) k_t   / sum_t Dhat k_t^2
    Started from the SVD of log(D/E), so it converges quickly."""
    logm = np.log(D / E)
    a = logm.mean(axis=1)
    b, k, _ = fit_svd(logm - a[:, None])

    for it in range(1, max_iter + 1):
        a_old, b_old, k_old = a.copy(), b.copy(), k.copy()
        Dhat = E * np.exp(a[:, None] + np.outer(b, k))
        a = a + (D - Dhat).sum(axis=1) / Dhat.sum(axis=1)

        Dhat = E * np.exp(a[:, None] + np.outer(b, k))
        k = k + ((D - Dhat) * b[:, None]).sum(axis=0) / (Dhat * b[:, None] ** 2).sum(axis=0)
        k = k - k.mean()                     # keep sum(k)=0 during iterations

        Dhat = E * np.exp(a[:, None] + np.outer(b, k))
        b = b + ((D - Dhat) * k[None, :]).sum(axis=1) / (Dhat * k[None, :] ** 2).sum(axis=1)

        # stop when no parameter moves by more than tol
        change = max(np.abs(a - a_old).max(), np.abs(b - b_old).max(), np.abs(k - k_old).max())
        if change < tol:
            break
    else:
        raise RuntimeError(f"Poisson Lee-Carter did not converge in {max_iter} iterations")

    a, b, k = normalise(a, b, k)
    return a, b, k, it, poisson_loglik(D, E, a, b, k)


def check_score_equations(D, E, a, b, k):
    """At the MLE the first-order conditions hold: per age, fitted deaths = actual
    deaths summed over years; per year, sum_x b_x (D - Dhat) = 0."""
    Dhat = E * np.exp(a[:, None] + np.outer(b, k))
    rel_age = np.abs((D - Dhat).sum(axis=1)) / D.sum(axis=1)
    score_k = np.abs(((D - Dhat) * b[:, None]).sum(axis=0)) / D.sum(axis=0)
    assert rel_age.max() < 1e-6, f"a_x score not zero (max rel {rel_age.max():.2e})"
    assert score_k.max() < 1e-6, f"k_t score not zero (max rel {score_k.max():.2e})"
    assert abs(b.sum() - 1) < 1e-9 and abs(k.sum()) < 1e-9, "normalisation broken"
    assert (b > 0).mean() > 0.8, "b_x should be predominantly positive"
    return rel_age.max(), score_k.max()


# ----------------------------------------------------------------- P3: k_t with a_x, b_x fixed
def k_given_basis(D_t, E_t, a, b, k0=0.0, tol=1e-12, max_iter=100):
    """One year's k: solve sum_x b_x (D - E exp(a + b k)) = 0 by Newton.
    The log-likelihood is concave in k, so this has a unique root."""
    k = k0
    for _ in range(max_iter):
        Dhat = E_t * np.exp(a + b * k)
        step = (b * (D_t - Dhat)).sum() / (b ** 2 * Dhat).sum()
        k += step
        if abs(step) < tol:
            return k
    raise RuntimeError("k_t Newton step did not converge")


# ----------------------------------------------------------------- P4: deviance and fit
def deviance(D, Dhat):
    """Poisson deviance, total and residuals (signed)."""
    dev_cell = 2 * (D * np.log(D / Dhat) - (D - Dhat))
    resid = np.sign(D - Dhat) * np.sqrt(np.maximum(dev_cell, 0))
    return dev_cell.sum(), resid


# ----------------------------------------------------------------- D2/D4: fit quality by age
D4_AGES = ["0", "25-29", "45-49", "65-69", "85-89"]
WORKING_AGES = ["15-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64"]
R2_FLAG = 0.80


def per_age_r2(D, E, a, b, k):
    """D2 on the Poisson basis: for each age, R2 = 1 - Var(resid) / Var(ln m) over the
    fitted years, with ln m = ln(D/E) and resid = ln m - (a_x + b_x k_t). Same measure
    as the SVD basis, so the two are directly comparable."""
    logm = np.log(D / E)
    resid = logm - (a[:, None] + np.outer(b, k))
    return 1 - resid.var(axis=1) / logm.var(axis=1)


def plot_fit_vs_actual(D_all, E_all, a, b, k_all, years_all, fit_years, sex):
    """D4: actual ln m (points) vs fitted a_x + b_x k_t (line), 2001-2023, for
    representative ages. Hollow points = years NOT used to fit a_x, b_x
    (2004, 2009 and the out-of-sample 2019-2023)."""
    logm = np.log(D_all / E_all)
    fitted = a[:, None] + np.outer(b, k_all)
    in_fit = np.array([y in fit_years for y in years_all])
    fig, axes = plt.subplots(1, len(D4_AGES), figsize=(16, 3.6))
    for ax, lab in zip(axes, D4_AGES):
        i = AGE_LABELS.index(lab)
        ax.plot(years_all, fitted[i], color="tab:blue", lw=1.5, label="fitted")
        ax.scatter(np.array(years_all)[in_fit], logm[i, in_fit], color="black", s=14, label="actual (fitted years)")
        ax.scatter(np.array(years_all)[~in_fit], logm[i, ~in_fit], facecolors="none", edgecolors="tab:red",
                   s=22, label="actual (not used in fit)")
        ax.axvline(2018.5, color="grey", lw=0.8)
        ax.set_title(f"age {lab}"); ax.tick_params(labelsize=7)
    axes[0].set_ylabel("ln m(x,t)")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"Actual vs fitted log death rates, Poisson Lee-Carter -- {sex}")
    fig.tight_layout()
    path = FIG_DIR / f"plc_fit_vs_actual_{sex.replace(' ', '_').lower()}.png"
    fig.savefig(path, dpi=130); plt.close(fig)
    return path

# ----------------------------------------------------------------- P5: random walk with drift
def drift_and_sd(k, years):
    """Same conventions as the SVD basis: endpoint drift over all 18 years;
    innovation SD after replacing 2004 and 2009 by the mean of their neighbours."""
    drift = (k[-1] - k[0]) / (len(years) - 1)
    k_interp = k.copy()
    for y in SHOCK_YEARS:
        i = years.index(y)
        k_interp[i] = (k[i - 1] + k[i + 1]) / 2
    see = np.diff(k_interp).std(ddof=1)
    return drift, see
VIS_THRESHOLD = 2.0   # C2: a year is a visible shock if both its changes exceed 2 robust SDs


def shock_visibility(k, years):
    """C2 decision rule: 'diagnose first, dummy only if visible'.
    Each change dk(t) = k(t) - k(t-1) is standardised against NORMAL years only:
        z(t) = (dk(t) - d_normal) / sd_normal,
    where d_normal and sd_normal are the mean and SD of dk after removing the
    changes into AND out of every candidate shock year. Using the ordinary SD
    would let the spikes inflate the yardstick and hide themselves (masking).
    A candidate year s is VISIBLE if dk(s) is a jump up and dk(s+1) a jump
    down, both beyond VIS_THRESHOLD. The MAD-based SD is a second robust check."""
    years = list(years)
    dk = np.diff(k)
    t = years[1:]
    affected = set(SHOCK_YEARS) | {s + 1 for s in SHOCK_YEARS}
    normal = np.array([y not in affected for y in t])
    d_normal = dk[normal].mean()
    sd_normal = dk[normal].std(ddof=1)
    sd_mad = 1.4826 * np.median(np.abs(dk - np.median(dk)))
    z = (dk - d_normal) / sd_normal
    z_mad = (dk - np.median(dk)) / sd_mad

    verdict = {}
    for s in SHOCK_YEARS:
        z_in, z_out = z[t.index(s)], z[t.index(s + 1)]
        verdict[s] = (z_in > VIS_THRESHOLD) and (z_out < -VIS_THRESHOLD)
    others = {y: z[i] for i, y in enumerate(t) if y not in affected and abs(z[i]) > VIS_THRESHOLD}
    return dict(dk=dk, years_dk=t, z=z, z_mad=z_mad, d_normal=d_normal, sd_normal=sd_normal,
                sd_raw=dk.std(ddof=1), sd_mad=sd_mad, verdict=verdict, others=others)

def fit_rwd_with_dummies(k, years):
    """Lee-Carter (1992) form: random walk with drift plus one intervention
    dummy per shock year, fitted by OLS on the yearly changes of k:
        dk_t = d + sum_s g_s * P_s(t) + e_t,    e_t ~ N(0, sigma^2)
    P_s(t) = +1 in shock year s, -1 in year s+1, 0 otherwise: a one-year spike
    in the LEVEL of k is a jump up and an equal jump back in the CHANGES.
    g_s is the estimated size of shock s in k units, with a standard error."""
    years = list(years)
    dk = np.diff(k)
    t = np.array(years[1:])
    X = np.column_stack([np.ones(len(dk))] +
                        [(t == s).astype(float) - (t == s + 1).astype(float) for s in SHOCK_YEARS])
    res = sm.OLS(dk, X).fit()
    drift = res.params[0]
    sigma = np.sqrt(res.scale)        # SSR / (n - p): 17 changes - 3 parameters = 14 df
    shocks = {s: (res.params[i + 1], res.bse[i + 1]) for i, s in enumerate(SHOCK_YEARS)}

    # Coding check: with this coding OLS gives g_s = k_s - (k_{s-1} + k_{s+1}) / 2 exactly,
    # and the drift is still the plain mean of the changes.
    for s, (g, _) in shocks.items():
        i = years.index(s)
        assert abs(g - (k[i] - (k[i - 1] + k[i + 1]) / 2)) < 1e-8, f"dummy coding check failed for {s}"
    assert abs(drift - dk.mean()) < 1e-9, "dummy drift should equal the mean yearly change"
    return drift, sigma, shocks, int(res.df_resid)

# ----------------------------------------------------------------- plots
def plot_compare_bx(b_p, b_s, sex):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 4))
    plt.plot(AGE_LABELS, b_p, marker="o", label="Poisson LC (adopted)")
    plt.plot(AGE_LABELS, b_s, marker="s", ls="--", label="SVD + least squares (cross-check)")
    plt.xticks(rotation=60); plt.ylabel("b(x)"); plt.legend()
    plt.title(f"b(x): Poisson vs SVD -- {sex}, 16-yr basis")
    plt.tight_layout()
    path = FIG_DIR / f"plc_bx_compare_{sex.replace(' ', '_').lower()}.png"
    plt.savefig(path, dpi=130); plt.close()
    return path


# ----------------------------------------------------------------- F2: peacetime drift and sigma
PEACE_START = 2010   # F2: war ended May 2009; drift/sigma estimated on k(2010..2018)


def fit_rwd_peacetime(k, years, start=PEACE_START):
    """F2 (adopted): random walk with drift estimated on the peacetime years only,
    i.e. the yearly changes dk(start+1) .. dk(2018). No dummies are needed because
    no shock year falls in this period. Returns drift, sigma, SE(drift) and a 95%
    chi-square confidence interval for sigma -- the interval shows how imprecise
    a sigma from so few changes is."""
    years = list(years)
    seg = np.asarray(k)[years.index(start):]
    dk = np.diff(seg)
    n = len(dk)
    drift = dk.mean()
    sigma = dk.std(ddof=1)
    se_drift = sigma / np.sqrt(n)
    lo = sigma * np.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1))
    hi = sigma * np.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1))
    return dict(drift=drift, sd=sigma, se_drift=se_drift, sd_ci=(lo, hi), n=n)


def oos_z(k_all, years_all, drift, sd):
    """z-scores of 2019-2023 against the random-walk forecast from 2018."""
    i18 = years_all.index(2018)
    return {y: (k_all[years_all.index(y)] - (k_all[i18] + drift * (y - 2018))) / (sd * np.sqrt(y - 2018))
            for y in OOS_YEARS}


def plot_compare_kt(years_all, k_p, years_svd, k_s, drift, see, drift_full, see_full, sex):
    plt.figure(figsize=(9, 4))
    plt.plot(years_all, k_p, marker="o", label="Poisson LC")
    plt.plot(years_svd, k_s, marker="s", ls="--", label="SVD + least squares")
    i18 = years_all.index(2018)
    h = np.arange(0, len(years_all) - i18)
    # adopted: peacetime drift/sigma (shaded); sensitivity: full window with dummies (dashed)
    centre = k_p[i18] + drift * h
    plt.fill_between(years_all[i18:], centre - 1.96 * see * np.sqrt(h),
                     centre + 1.96 * see * np.sqrt(h), alpha=0.25,
                     label=f"95% band, peacetime {PEACE_START}-2018 (adopted)")
    centre_f = k_p[i18] + drift_full * h
    for sign in (-1, 1):
        plt.plot(years_all[i18:], centre_f + sign * 1.96 * see_full * np.sqrt(h), color="grey", ls="--", lw=1,
                 label="95% band, full window (sensitivity)" if sign == 1 else None)
    for y in SHOCK_YEARS:
        plt.axvline(y, color="grey", ls=":", lw=1)
    plt.axvline(2018.5, color="black", lw=0.8)
    plt.ylabel("k(t)"); plt.legend(fontsize=8); plt.title(f"k(t): Poisson vs SVD -- {sex}")
    plt.tight_layout()
    path = FIG_DIR / f"plc_kt_compare_{sex.replace(' ', '_').lower()}.png"
    plt.savefig(path, dpi=130); plt.close()
    return path

# ----------------------------------------------------------------- F3: time-series model comparison
def _ar1_trend_profile(phi, k, t, pulses):
    """Trend-stationary AR(1) with shock pulses, Gaussian likelihood of k(2..T)
    conditional on k(1):  u = k - a - d*t - pulses@beta,  u_t = phi*u_(t-1) + e_t.
    For a FIXED phi the model is linear in (a, d, beta), so OLS gives the exact
    conditional MLE; returns (negative log-likelihood, fitted coefficients)."""
    y = k[1:] - phi * k[:-1]
    X = np.column_stack([np.full(len(y), 1 - phi), t[1:] - phi * t[:-1],
                         pulses[1:] - phi * pulses[:-1]])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ coef
    n = len(e)
    return 0.5 * n * (np.log(2 * np.pi * (e @ e) / n) + 1), coef


def compare_ts_models(k, years):
    """F3 (Box-Jenkins step of Lee & Carter): fit candidate models for k(t) on the
    FULL window 2001-2018, all with the same 2004/2009 pulses, all scored on the
    same 17 conditional observations so AIC / AICc / BIC are comparable.
      RW+drift      = ARIMA(0,1,0) with drift (the Lee-Carter choice)
      ARIMA(1,1,0), ARIMA(0,1,1) = random walk plus short-term memory
      AR(1)+trend   = trend-stationary: k reverts to a straight line (RW is phi = 1)
    Also returns Ljung-Box p-values on the RW residuals (no autocorrelation left?)."""
    years = np.asarray(years)
    pulses = np.column_stack([(years == s).astype(float) for s in SHOCK_YEARS])
    n = len(k) - 1
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, order in [("RW+drift", (0, 1, 0)), ("ARIMA(1,1,0)", (1, 1, 0)), ("ARIMA(0,1,1)", (0, 1, 1))]:
            m = sm.tsa.SARIMAX(k, exog=pulses, order=order, trend="c", simple_differencing=True).fit(disp=False)
            coef = {nm: (v, pv) for nm, v, pv in zip(m.model.param_names, m.params, m.pvalues)
                    if nm.startswith(("ar.", "ma."))}
            rows.append(dict(model=name, llf=m.llf, n_par=len(m.params), coef=coef))
            if name == "RW+drift":
                lb = acorr_ljungbox(m.resid, lags=[3, 5], return_df=True)["lb_pvalue"].tolist()

    t = (years - years[0]).astype(float)
    grid = np.linspace(-0.95, 1.0, 1951)                       # profile likelihood over phi
    nll = np.array([_ar1_trend_profile(ph, k, t, pulses)[0] for ph in grid])
    phi_hat = grid[int(np.argmin(nll))]
    rows.append(dict(model="AR(1)+trend", llf=-nll.min(), n_par=3 + len(SHOCK_YEARS) + 1,
                     coef={"phi": (phi_hat, np.nan)}))

    for r in rows:
        kp = r["n_par"]
        r["aic"] = -2 * r["llf"] + 2 * kp
        r["aicc"] = r["aic"] + 2 * kp * (kp + 1) / (n - kp - 1)
        r["bic"] = -2 * r["llf"] + kp * np.log(n)
    llf_rw = rows[0]["llf"]
    lr_ar = 2 * (rows[-1]["llf"] - llf_rw)
    return rows, lb, lr_ar


# ----------------------------------------------------------------- F6/F8: full-horizon forecast
FORECAST_END = 2120          # covers whole life from age 20 to ~110 for policies issued up to ~2030
JUMP_OFF = 2018              # last year of the basis window; forecast h = 1 .. FORECAST_END - JUMP_OFF
Z95 = 1.959964


def forecast_k(k_jump, drift, sd, se_drift, h_max=FORECAST_END - JUMP_OFF):
    """F6: random walk with drift forecast from the jump-off year.
        centre(h) = k(2018) + h * drift
        SD(h)     = sqrt(h * sigma^2 + h^2 * SE(drift)^2)
    The first term is year-to-year randomness (grows with sqrt(h)); the second is
    uncertainty about the trend itself (grows with h, so it dominates far out)."""
    h = np.arange(1, h_max + 1)
    centre = k_jump + h * drift
    sd_h = np.sqrt(h * sd ** 2 + h ** 2 * se_drift ** 2)
    assert np.all(np.diff(sd_h) > 0), "forecast SD must widen with the horizon"
    return h, centre, sd_h


def plot_k_fan(years_hist, k_hist, years_f, fc_adopted, fc_full, sex):
    """F8: k(t) history with the 95% forecast fans to FORECAST_END."""
    (_, c_a, s_a), (_, c_f, s_f) = fc_adopted, fc_full
    plt.figure(figsize=(11, 4.5))
    plt.fill_between(years_f, c_f - Z95 * s_f, c_f + Z95 * s_f, color="grey", alpha=0.15,
                     label="95% band, full window (sensitivity)")
    plt.fill_between(years_f, c_a - Z95 * s_a, c_a + Z95 * s_a, color="tab:blue", alpha=0.3,
                     label=f"95% band, peacetime {PEACE_START}-2018 (adopted)")
    plt.plot(years_f, c_a, color="tab:blue", lw=1.5, label="central forecast (adopted)")
    plt.plot(years_f, c_f, color="grey", lw=1, ls="--", label="central forecast (sensitivity)")
    plt.plot(years_hist, k_hist, color="black", marker="o", ms=3, lw=1, label="k(t), 2001-2023")
    plt.axvline(JUMP_OFF + 0.5, color="black", lw=0.8)
    plt.xlabel("year"); plt.ylabel("k(t)"); plt.legend(fontsize=8, loc="lower left")
    plt.title(f"k(t) forecast to {FORECAST_END}, drift uncertainty included -- {sex}")
    plt.tight_layout()
    path = FIG_DIR / f"plc_k_fan_{sex.replace(' ', '_').lower()}.png"
    plt.savefig(path, dpi=130); plt.close()
    return path

# ----------------------------------------------------------------- F5: statsmodels cross-check
SM_TOL = 1e-6


def statsmodels_crosscheck(k, years, drift_full, see_full, shocks, drift_p, see_p, start=PEACE_START):
    """F5: refit both random walks with statsmodels SARIMAX (an independent
    maximum-likelihood route) and assert it reproduces the hand calculations.
    SARIMAX reports the ML variance SSR/n; rescaling by n/(n - parameters)
    gives the unbiased sigma used in this script."""
    years = list(years)
    yrs = np.asarray(years)
    pulses = np.column_stack([(yrs == s).astype(float) for s in SHOCK_YEARS])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_full = sm.tsa.SARIMAX(k, exog=pulses, order=(0, 1, 0), trend="c",
                                simple_differencing=True).fit(disp=False)
        seg = np.asarray(k)[years.index(start):]
        m_peace = sm.tsa.SARIMAX(seg, order=(0, 1, 0), trend="c",
                                 simple_differencing=True).fit(disp=False)
    pf = dict(zip(m_full.model.param_names, m_full.params))
    pp = dict(zip(m_peace.model.param_names, m_peace.params))
    n_f, n_p = len(k) - 1, len(seg) - 1
    sd_f = np.sqrt(pf["sigma2"] * n_f / (n_f - 1 - len(SHOCK_YEARS)))
    sd_p = np.sqrt(pp["sigma2"] * n_p / (n_p - 1))
    gammas = [pf[f"x{i + 1}"] for i in range(len(SHOCK_YEARS))]

    diffs = {"full drift": pf["intercept"] - drift_full, "full sigma": sd_f - see_full,
             "peace drift": pp["intercept"] - drift_p, "peace sigma": sd_p - see_p}
    diffs.update({f"gamma {s}": g - shocks[s][0] for s, g in zip(SHOCK_YEARS, gammas)})
    for name, d in diffs.items():
        assert abs(d) < SM_TOL, f"F5: statsmodels and hand calculation disagree on {name} by {d:.2e}"
    return max(abs(d) for d in diffs.values())

# ----------------------------------------------------------------- C7: the 2008 question
DIAG_YEAR = 2008   # war-period year with a strong residual band (C7)


def diagnose_2008(D, E, a, b, k_fit, fit_years, vis):
    """C7: is DIAG_YEAR a LEVEL shock (k jumps) or an age-SHAPE anomaly
    (some ages far above the model, others below, with k roughly on trend)?
    (1) misfit of each fitted year = sum of squared deviance residuals,
        divided by the median year;
    (2) actual / fitted deaths by age in DIAG_YEAR vs the typical misfit;
    (3) the C2 rule applied to DIAG_YEAR: a dummy needs a jump up AND a
        jump back down, both beyond VIS_THRESHOLD."""
    Dhat = E * np.exp(a[:, None] + np.outer(b, k_fit))
    _, resid = deviance(D, Dhat)
    misfit = (resid ** 2).sum(axis=0)
    misfit_ratio = misfit / np.median(misfit)
    j = fit_years.index(DIAG_YEAR)

    ratio = D[:, j] / Dhat[:, j]
    other = np.delete(np.abs(D / Dhat - 1), j, axis=1)
    typical_pct = 100 * np.median(other, axis=1)

    t = vis["years_dk"]
    z_in = vis["z"][t.index(DIAG_YEAR)]
    z_next = vis["z"][t.index(DIAG_YEAR + 1)]
    needs_dummy = (z_in > VIS_THRESHOLD) and (z_next < -VIS_THRESHOLD)
    return dict(misfit_ratio=dict(zip(fit_years, misfit_ratio)), ratio=ratio,
                typical_pct=typical_pct, z_in=z_in, z_next=z_next,
                needs_dummy=needs_dummy, total_ratio=D[:, j].sum() / Dhat[:, j].sum())


def refit_without_2008(D_all, E_all, years_all, b_adopted, drift_adopted, see_adopted):
    """C7 sensitivity: refit a(x), b(x) on 15 years (also excluding DIAG_YEAR)
    and compare with the adopted 16-year basis. Small changes = keeping
    DIAG_YEAR in the basis is harmless."""
    excl = set(SHOCK_YEARS) | {DIAG_YEAR}
    idx = [years_all.index(y) for y in YEARS if y not in excl]
    a15, b15, _, _, _ = fit_poisson_lc(D_all[:, idx], E_all[:, idx])
    k15 = np.array([k_given_basis(D_all[:, years_all.index(y)], E_all[:, years_all.index(y)], a15, b15)
                    for y in YEARS])
    drift15, see15, _, _ = fit_rwd_with_dummies(k15, YEARS)
    return dict(corr_b=np.corrcoef(b_adopted, b15)[0, 1], maxdiff_b=np.abs(b_adopted - b15).max(),
                drift=(drift_adopted, drift15), sd=(see_adopted, see15))

def plot_dk(vis, sex):
    """C1: year-on-year changes in k(t), with the C2 threshold band."""
    t, dk = vis["years_dk"], vis["dk"]
    lo = vis["d_normal"] - VIS_THRESHOLD * vis["sd_normal"]
    hi = vis["d_normal"] + VIS_THRESHOLD * vis["sd_normal"]
    affected = set(SHOCK_YEARS) | {s + 1 for s in SHOCK_YEARS}
    colours = ["tab:red" if y in affected else "tab:blue" for y in t]
    plt.figure(figsize=(9, 4))
    plt.bar(t, dk, color=colours)
    plt.axhline(vis["d_normal"], color="black", lw=0.8, label=f"mean change, normal years ({vis['d_normal']:.2f})")
    plt.axhspan(lo, hi, color="grey", alpha=0.2, label=f"\u00b1{VIS_THRESHOLD:g} robust SD")
    plt.axhline(0, color="grey", lw=0.5)
    plt.xticks(t, rotation=60); plt.ylabel("\u0394k(t) = k(t) \u2212 k(t\u22121)")
    plt.title(f"Year-on-year change in k(t), Poisson basis -- {sex} (red: into/out of 2004, 2009)")
    plt.legend(loc="upper right", fontsize=8); plt.tight_layout()
    path = FIG_DIR / f"plc_dk_{sex.replace(' ', '_').lower()}.png"
    plt.savefig(path, dpi=130); plt.close()
    return path

def plot_deviance_residuals(resid, years, sex):
    plt.figure(figsize=(9, 5))
    lim = np.abs(resid).max()
    plt.imshow(resid, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    plt.colorbar(label="deviance residual")
    plt.yticks(range(21), AGE_LABELS); plt.xticks(range(len(years)), years, rotation=60)
    plt.title(f"Poisson LC deviance residuals -- {sex}, 16 fitted years")
    plt.tight_layout()
    path = FIG_DIR / f"plc_devres_{sex.replace(' ', '_').lower()}.png"
    plt.savefig(path, dpi=130); plt.close()
    return path


# ----------------------------------------------------------------- main
def main(sex):
    years_all = YEARS + OOS_YEARS                                   # 2001-2023
    D_all = load_counts(DEATHS_PATH, sex, years_all).to_numpy(float)
    E_all = load_counts(POP_PATH, sex, years_all).to_numpy(float)

    fit_years = [y for y in YEARS if y not in SHOCK_YEARS]          # 16 years
    fit_idx = [years_all.index(y) for y in fit_years]
    D, E = D_all[:, fit_idx], E_all[:, fit_idx]

    # P2: fit the basis on the 16 clean years
    a, b, k_fit, n_iter, ll = fit_poisson_lc(D, E)
    score_a, score_k = check_score_equations(D, E, a, b, k_fit)

    # P3: k for every year 2001-2023 with a_x, b_x fixed
    k_all = np.array([k_given_basis(D_all[:, j], E_all[:, j], a, b) for j in range(len(years_all))])
    assert np.allclose(k_all[fit_idx], k_fit, atol=1e-6), \
        "re-solved k for the fitted years should reproduce the MLE k"

    # P4: deviance explained vs an age-only model log m = a_x (no time effect)
    Dhat = E * np.exp(a[:, None] + np.outer(b, k_fit))
    dev_lc, resid = deviance(D, Dhat)
    a0 = np.log(D.sum(axis=1) / E.sum(axis=1))
    dev_null, _ = deviance(D, E * np.exp(a0)[:, None])
    dev_explained = 1 - dev_lc / dev_null

    # D2/D4: per-age fit quality on the Poisson basis, and fitted-vs-actual plots
    r2_age = per_age_r2(D, E, a, b, k_fit)
    working = np.array([lab in WORKING_AGES for lab in AGE_LABELS])
    old_ages = np.array([start >= 65 for start in AGE_STARTS])
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"age": AGE_LABELS, "r2": r2_age}).to_csv(
        TAB_DIR / f"plc_r2_age_{sex.replace(' ', '_').lower()}.csv", index=False)
    p5 = plot_fit_vs_actual(D_all, E_all, a, b, k_all, years_all, fit_years, sex)

    # P5: drift and SD on the 18-year window, plus out-of-sample z-scores
    k18 = k_all[:len(YEARS)]
        # C2: dummies are only justified if the shocks are visible in k
    vis = shock_visibility(k18, YEARS)
    for s, ok in vis["verdict"].items():
        assert ok, (f"{s} is NOT a visible shock under the C2 rule -- do not dummy it; "
                    "revisit SHOCK_YEARS and the protocol")
    p4 = plot_dk(vis, sex)
    drift, see, shocks, df_resid = fit_rwd_with_dummies(k18, YEARS)   # adopted (dummy model)
    drift_i, see_i = drift_and_sd(k18, YEARS)                         # interpolation cross-check
    assert abs(drift - drift_i) < 1e-9, "dummy and interpolation drifts should be identical"
    drift_full, see_full = drift, see       # full window with dummies = SENSITIVITY from here on

    # F2 (adopted): drift and sigma from the peacetime years 2010-2018
    peace = fit_rwd_peacetime(k18, YEARS)
    drift_p, see_p = peace["drift"], peace["sd"]
    z_p = oos_z(k_all, years_all, drift_p, see_p)
    z_f = oos_z(k_all, years_all, drift_full, see_full)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"basis": f"adopted: peacetime {PEACE_START}-2018", "n_changes": peace["n"], "drift": drift_p,
         "se_drift": peace["se_drift"], "sd": see_p, "sd_ci_low": peace["sd_ci"][0], "sd_ci_high": peace["sd_ci"][1]},
        {"basis": "sensitivity: full 2001-2018 with 2004/2009 dummies", "n_changes": len(YEARS) - 1,
         "drift": drift_full, "se_drift": np.nan, "sd": see_full, "sd_ci_low": np.nan, "sd_ci_high": np.nan},
    ]).to_csv(TAB_DIR / f"plc_rwd_params_{sex.replace(' ', '_').lower()}.csv", index=False)

    # Fitted vs actual total deaths by year (the quantity Lee & Carter's second stage matches)
    Dhat_all = E_all * np.exp(a[:, None] + np.outer(b, k_all))
    tot_ratio = Dhat_all.sum(axis=0) / D_all.sum(axis=0)

    # F3: which time-series model for k? (full window; parameters then come from F2)
    ts_rows, ts_lb, ts_lr = compare_ts_models(k18, YEARS)
    pd.DataFrame([{k_: v for k_, v in r.items() if k_ != "coef"} |
                  {"extra_coef": "; ".join(f"{nm}={v:.3f}" for nm, (v, _) in r["coef"].items())}
                  for r in ts_rows]).to_csv(TAB_DIR / f"plc_ts_compare_{sex.replace(' ', '_').lower()}.csv",
                                            index=False)
    # F5: independent statsmodels check of both random walks
    f5_maxdiff = statsmodels_crosscheck(k18, YEARS, drift_full, see_full, shocks, drift_p, see_p)    

    # F6/F8: full-horizon forecasts, both parameter sets, drift uncertainty included
    se_full = see_full / np.sqrt(len(YEARS) - 1)   # dummies are orthogonal to the constant
    k_jump = k_all[years_all.index(JUMP_OFF)]
    fc_a = forecast_k(k_jump, drift_p, see_p, peace["se_drift"])
    fc_f = forecast_k(k_jump, drift_full, see_full, se_full)
    years_f = JUMP_OFF + fc_a[0]
    pd.DataFrame({"year": years_f, "h": fc_a[0],
                  "k_adopted": fc_a[1], "sd_adopted": fc_a[2],
                  "lo95_adopted": fc_a[1] - Z95 * fc_a[2], "hi95_adopted": fc_a[1] + Z95 * fc_a[2],
                  "k_sensitivity": fc_f[1], "sd_sensitivity": fc_f[2],
                  "lo95_sensitivity": fc_f[1] - Z95 * fc_f[2], "hi95_sensitivity": fc_f[1] + Z95 * fc_f[2]}
                 ).to_csv(TAB_DIR / f"plc_k_forecast_{sex.replace(' ', '_').lower()}.csv", index=False)
    p6 = plot_k_fan(years_all, k_all, years_f, fc_a, fc_f, sex)
    z21_se = (k_all[years_all.index(2021)] - fc_a[1][2]) / fc_a[2][2]

    # C7: the 2008 question
    d08 = diagnose_2008(D, E, a, b, k_fit, fit_years, vis)
    s08 = refit_without_2008(D_all, E_all, years_all, b, drift, see)
    tag08 = sex.replace(" ", "_").lower()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"age": AGE_LABELS, f"actual_over_fitted_{DIAG_YEAR}": d08["ratio"],
                  "typical_abs_pct_other_years": d08["typical_pct"]}).to_csv(
        TAB_DIR / f"plc_{DIAG_YEAR}_diagnostic_{tag08}.csv", index=False)

    # P6: SVD + least-squares cross-check (the existing adopted basis, from qx)
    Q = load_qx_matrix(sex, YEARS)
    M, _ = qx_to_mx(Q)
    logM = np.log(M)
    keep = np.array([y not in SHOCK_YEARS for y in YEARS])
    a_s = logM[:, keep].mean(axis=1)
    b_s, _, _ = fit_svd(logM[:, keep] - a_s[:, None])
    k_s = project_k_onto_clean_basis(logM, a_s, b_s)
    drift_s, see_s, shocks_s, _ = fit_rwd_with_dummies(k_s, YEARS)
    corr_b = np.corrcoef(b, b_s)[0, 1]
    corr_k = np.corrcoef(k18, k_s)[0, 1]

    # ---- save
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    tag = sex.replace(" ", "_").lower()
    pd.DataFrame({"age": AGE_LABELS, "a_x_poisson": a, "b_x_poisson": b,
                  "a_x_svd": a_s, "b_x_svd": b_s}).to_csv(
        TAB_DIR / f"plc_params_{tag}.csv", index=False)
    k_s_full = np.r_[k_s, [np.nan] * len(OOS_YEARS)]
    pd.DataFrame({"year": years_all, "k_poisson": k_all, "k_svd": k_s_full,
                  "in_fit": [y in fit_years for y in years_all],
                  "deaths_actual": D_all.sum(axis=0), "deaths_fitted": Dhat_all.sum(axis=0)}
                 ).to_csv(TAB_DIR / f"plc_kt_{tag}.csv", index=False)
    p1 = plot_compare_bx(b, b_s, sex)
    p2 = plot_compare_kt(years_all, k_all, YEARS, k_s, drift_p, see_p, drift_full, see_full, sex)
    p3 = plot_deviance_residuals(resid, fit_years, sex)

    # ---- report
    print(f"\n=== {sex} ===")
    print(f"Converged in {n_iter} iterations; log-lik {ll:,.1f}")
    print(f"Score checks: max |a_x score| {score_a:.1e}, max |k_t score| {score_k:.1e}  (PASS)")
    print(f"Deviance explained vs age-only model: {dev_explained:.4%}")
    print(f"Per-age R2 (16 fitted years; flag < {R2_FLAG:.2f}):")
    cells = [f"{lab}: {r:.3f}" + (" <-- LOW" if r < R2_FLAG else "") for lab, r in zip(AGE_LABELS, r2_age)]
    for i in range(0, len(cells), 7):
        print("    " + ",  ".join(cells[i:i + 7]))
    low = [lab for lab, r in zip(AGE_LABELS, r2_age) if r < R2_FLAG]
    print(f"  ages below {R2_FLAG:.2f}: {low if low else 'none'};  "
          f"weakest {AGE_LABELS[int(np.argmin(r2_age))]} ({r2_age.min():.3f});  "
          f"mean working ages 15-64 {r2_age[working].mean():.3f};  mean 65+ {r2_age[old_ages].mean():.3f}")
    print(f"b_x corr Poisson vs SVD: {corr_b:.4f};  max |diff| {np.abs(b - b_s).max():.4f} "
          f"at age {AGE_LABELS[int(np.argmax(np.abs(b - b_s)))]}")
    print(f"k_t corr Poisson vs SVD (2001-2018): {corr_k:.4f}")
    print(f"C2 shock visibility (threshold {VIS_THRESHOLD:g} robust SD; "
          f"normal-year mean change {vis['d_normal']:.3f}, SD {vis['sd_normal']:.3f}; "
          f"ordinary SD {vis['sd_raw']:.3f}, MAD-SD {vis['sd_mad']:.3f}):")
    for s in SHOCK_YEARS:
        i_in, i_out = vis["years_dk"].index(s), vis["years_dk"].index(s + 1)
        print(f"  {s}: z into = {vis['z'][i_in]:6.1f}, z out = {vis['z'][i_out]:6.1f}  "
              f"(MAD: {vis['z_mad'][i_in]:6.1f}, {vis['z_mad'][i_out]:6.1f})  -> "
              f"{'VISIBLE' if vis['verdict'][s] else 'not visible'}")
    if vis["others"]:
        print("  Other changes beyond threshold (not dummied -- see C7/F2): "
              + ", ".join(f"{y}: z = {z:.1f}" for y, z in vis["others"].items()))
    else:
        print("  No other year's change exceeds the threshold.")
    print(f"Random walk with drift + shock dummies ({df_resid} residual df):")
    print(f"{'':<34}{'drift':>10}{'SD':>10}{'g_2004 (SE)':>18}{'g_2009 (SE)':>18}")
    print(f"{'Poisson LC, dummies (sensitivity)':<34}{drift:>10.4f}{see:>10.4f}"
          + "".join(f"{g:>10.3f} ({se:.3f})" for g, se in shocks.values()))
    print(f"{'Poisson LC, interpolation (check)':<34}{drift_i:>10.4f}{see_i:>10.4f}")
    print(f"{'SVD + least squares, dummies':<34}{drift_s:>10.4f}{see_s:>10.4f}"
          + "".join(f"{g:>10.3f} ({se:.3f})" for g, se in shocks_s.values()))
    worst = sorted(d08["misfit_ratio"].items(), key=lambda kv: -kv[1])[:3]
    print(f"C7 {DIAG_YEAR} diagnostic:")
    print("  Misfit vs median year (worst three): "
          + ", ".join(f"{y}: {r:.1f}x" for y, r in worst))
    print(f"  {DIAG_YEAR} actual / fitted deaths by age (typical misfit at that age in brackets):")
    cells = [f"{lab}: {100 * (r - 1):+.0f}% ({tp:.0f}%)"
             for lab, r, tp in zip(AGE_LABELS, d08["ratio"], d08["typical_pct"])]
    for i in range(0, len(cells), 7):
        print("    " + ",  ".join(cells[i:i + 7]))
    print(f"  {DIAG_YEAR} total deaths actual / fitted: {d08['total_ratio']:.3f}")
    print(f"  C2 rule for {DIAG_YEAR}: z into = {d08['z_in']:.1f}, z of next change = {d08['z_next']:.1f} -> "
          f"{'needs a dummy' if d08['needs_dummy'] else 'no spike pattern, no dummy'}")
    print(f"  Sensitivity, basis also excluding {DIAG_YEAR} (15 years): b_x corr {s08['corr_b']:.4f} "
          f"(max |diff| {s08['maxdiff_b']:.4f}); drift {s08['drift'][0]:.3f} -> {s08['drift'][1]:.3f}; "
          f"SD {s08['sd'][0]:.3f} -> {s08['sd'][1]:.3f}")
    print(f"F2 adopted random walk, peacetime {PEACE_START}-2018 ({peace['n']} changes): "
          f"drift {drift_p:.4f} (SE {peace['se_drift']:.4f}), SD {see_p:.4f} "
          f"(95% CI {peace['sd_ci'][0]:.3f} to {peace['sd_ci'][1]:.3f})")
    print(f"   sensitivity, full window with dummies: drift {drift_full:.4f}, SD {see_full:.4f}")
    print("F3 model comparison for k(t), full window 2001-2018 with 2004/2009 pulses (17 obs; lower = better):")
    print(f"  {'model':<14}{'log-lik':>9}{'params':>8}{'AIC':>8}{'AICc':>8}{'BIC':>8}{'dAICc vs RW':>13}"
          "   extra coefficient (p-value)")
    for r in ts_rows:
        extra = ", ".join(f"{nm} = {v:.3f}" + (f" (p {pv:.2f})" if not np.isnan(pv) else "")
                          + ("  [at boundary |1|: unreliable]" if nm.startswith(("ar.", "ma.")) and abs(v) > 0.99 else "")
                          for nm, (v, pv) in r["coef"].items())
        print(f"  {r['model']:<14}{r['llf']:>9.2f}{r['n_par']:>8}{r['aic']:>8.2f}{r['aicc']:>8.2f}{r['bic']:>8.2f}"
              f"{r['aicc'] - ts_rows[0]['aicc']:>13.2f}   {extra}")
    print(f"  Best by AICc: {min(ts_rows, key=lambda r: r['aicc'])['model']}; "
          f"by BIC: {min(ts_rows, key=lambda r: r['bic'])['model']}.  "
          f"LR AR(1)+trend vs RW = {ts_lr:.2f} (unit-root test: non-standard distribution, "
          f"5% critical value well above chi-square's 5.99)")
    print(f"  Ljung-Box p-values on RW residuals (lags 3, 5): {ts_lb[0]:.2f}, {ts_lb[1]:.2f}  (> 0.05 = no autocorrelation left)")
    print(f"F5 statsmodels cross-check (drift, sigma, shock sizes; both random walks): "
          f"PASS, largest difference {f5_maxdiff:.1e}")
    print("Out-of-sample k vs RWD from 2018 (z-score; |z|>1.96 = outside 95% band):")
    print(f"F6 forecast of k(t) from {JUMP_OFF} to {FORECAST_END} (95% half-width = 1.96 x SD, drift uncertainty included):")
    print(f"  {'year':>6}{'h':>5}{'k adopted':>12}{'+/-':>8}{'k sensitivity':>16}{'+/-':>8}{'drift share (adopted)':>24}")
    for hh in (1, 5, 10, 25, 50, 75, FORECAST_END - JUMP_OFF):
        i = hh - 1
        share = (hh ** 2 * peace["se_drift"] ** 2) / fc_a[2][i] ** 2
        print(f"  {JUMP_OFF + hh:>6}{hh:>5}{fc_a[1][i]:>12.2f}{Z95 * fc_a[2][i]:>8.2f}"
              f"{fc_f[1][i]:>16.2f}{Z95 * fc_f[2][i]:>8.2f}{share:>24.0%}")
    print(f"  2021 z with drift uncertainty included (adopted): {z21_se:.2f}")
    print(f"  {'':6}{'k':>9}{'z adopted':>12}{'z full window':>15}")
    for y in OOS_YEARS:
        print(f"  {y}: {k_all[years_all.index(y)]:8.3f}{z_p[y]:12.2f}{z_f[y]:15.2f}")
    print("Fitted / actual total deaths: "
          + ", ".join(f"{y}: {r:.3f}" for y, r in zip(years_all, tot_ratio)
                      if y in SHOCK_YEARS or y in OOS_YEARS))
    print(f"Saved: {p1}, {p2}, {p3}, {p4}, {p5}, {p6}")
    return {"sex": sex, "drift": drift_p, "se_drift": peace["se_drift"], "sd": see_p, "sd_ci": peace["sd_ci"],
            "drift_full": drift_full, "sd_full": see_full,
            "g2004": shocks[2004][0], "g2009": shocks[2009][0]}


if __name__ == "__main__":
    results = [main(s) for s in SEXES]
    print(f"\nSummary -- adopted: Poisson LC, random walk on peacetime {PEACE_START}-2018; "
          "sensitivity: full window with 2004/2009 dummies")
    print(f"{'Sex':<12}{'drift':>9}{'SE':>8}{'SD':>8}{'SD 95% CI':>16}{'drift_full':>12}{'SD_full':>9}"
          f"{'g_2004':>9}{'g_2009':>9}")
    for r in results:
        ci = f"{r['sd_ci'][0]:.3f}-{r['sd_ci'][1]:.3f}"
        print(f"{r['sex']:<12}{r['drift']:>9.4f}{r['se_drift']:>8.4f}{r['sd']:>8.4f}{ci:>16}"
              f"{r['drift_full']:>12.4f}{r['sd_full']:>9.4f}{r['g2004']:>9.3f}{r['g2009']:>9.3f}")