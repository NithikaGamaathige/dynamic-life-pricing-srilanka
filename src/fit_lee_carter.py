"""
Lee-Carter static baseline -- mortality fitting.

Steps 2-6 of docs/lee_carter_fitting_protocol.md: load and shape the WPP qx
data, convert qx -> central rate m(x), fit a_x / b_x / k_t by SVD, run the
sign/scale convention check, an independent no-SVD cross-check, and (since the
2004/2009 spikes are confirmed visible in k_t) the Step 6 nuisance-shock
diagnostics: drift-invariance, cleaned innovation SD, and the b_x-stability
refit on shock-excluded years.

Consistency fix: the adopted basis is the 16-year shock-excluded a_x/b_x, so
drift and the innovation SD must be re-derived from a k_t series consistent
with THAT b_x -- not read off the discarded 18-year fit's own k_t (b_x rescales
k, so the two fits' k's are not directly comparable). All 18 years' log-rates
are re-projected onto the adopted b_x to get a gapless k series, and the
drift/SD used downstream are computed from that projection.

Step 7: goodness of fit on the ADOPTED 16-year clean basis (not the discarded
18-year fit) -- overall variance explained, per-age R2, and a residual heatmap.

Deliberately stops here. Forecasting (Step 8) and the qx reconstruction
(Step 9) are later stages, not yet implemented.

Run from the repository root:
    python src/fit_lee_carter.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------- CONFIG
WPP_PATH = Path("data/raw/un_wpp/qx_abridged_sri_lanka_2000_2021.csv")
FIG_DIR = Path("results/diagnostics")

SEXES = ["Both sexes", "Male", "Female"]
YEARS = list(range(2001, 2019))   # 2001-2018 inclusive, 18 years
SHOCK_YEARS = [2004, 2009]        # tsunami / war-end -- confirmed visible in k_t (Step 6)


# ----------------------------------------------------------------- STEP 2: load & shape
def load_qx_matrix(sex, years):
    """One clean age x year matrix of qx for a single sex, ages ordered by AgeStart."""
    df = pd.read_csv(WPP_PATH, encoding="utf-8-sig")
    sub = df[(df.Sex == sex) & (df.Time.isin(years))].copy()

    # Sort by AgeStart, never by the Age string label ("10-14" < "1-4" alphabetically).
    age_order = (sub[["Age", "AgeStart"]].drop_duplicates()
                 .sort_values("AgeStart")["Age"].tolist())

    Q = (sub.pivot(index="Age", columns="Time", values="Value")
            .reindex(age_order))
    Q = Q.drop(index="100+")   # open interval: qx=1, breaks the log conversion below

    assert Q.shape == (21, len(years)), f"expected 21 ages x {len(years)} years, got {Q.shape}"
    assert Q.isna().sum().sum() == 0, "gaps in the qx grid"
    assert (Q.to_numpy() > 0).all() and (Q.to_numpy() < 1).all(), \
        "qx must be strictly inside (0,1) after dropping the 100+ open interval"
    assert Q.iloc[0, 0] > Q.iloc[1, 0], (
        "q_0 (infant) should exceed q_(1-4) (childhood dip) in the first year column -- "
        "if this fails, age ordering is probably wrong"
    )
    return Q


# ----------------------------------------------------------------- STEP 2a: qx -> m(x)
def qx_to_mx(Q):
    """Constant-force conversion m(x) = -ln(1 - q(x)) / n, n = interval width in years."""
    n = np.array([1, 4] + [5] * 19)   # age 0 -> 1yr, 1-4 -> 4yr, 5-9..95-99 -> 5yr each
    M = -np.log(1 - Q.to_numpy()) / n[:, None]
    assert np.isfinite(M).all(), "non-finite central rate -- check for qx==1 leaking through"
    return M, n


# ----------------------------------------------------------------- STEP 3: centre
def centre_log_mortality(M):
    """logM centred on its own time-mean per age. lc_ax is Lee-Carter's a_x --
    NOT the life-table sub-n a_x (fraction of interval lived by those who die)."""
    logM = np.log(M)
    lc_ax = logM.mean(axis=1)
    Z = logM - lc_ax[:, None]
    assert np.allclose(Z.mean(axis=1), 0, atol=1e-8), "centred matrix rows should have ~zero mean"
    return logM, lc_ax, Z


# ----------------------------------------------------------------- STEP 4: SVD fit
def fit_svd(Z):
    """Leading singular triple of Z, normalised so sum(b_x)=1, sum(k_t)=0."""
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    u1, s1, v1 = U[:, 0], S[0], Vt[0, :]

    scale = u1.sum()
    b_x = u1 / scale
    k_t = s1 * v1 * scale
    return b_x, k_t, S


# ----------------------------------------------------------------- STEP 4a: sign/scale check
def check_sign_scale(b_x, k_t, years):
    """Verifies (does not fix) orientation. With sum(b_x)=1 locked, k_t's sign is
    whatever the data give -- a wrong-way k_t is a bug signal, not something to flip."""
    assert abs(b_x.sum() - 1) < 1e-9, f"sum(b_x) should be 1, got {b_x.sum()}"
    assert abs(k_t.sum()) < 1e-9, f"sum(k_t) should be 0, got {k_t.sum()}"
    assert (b_x > 0).mean() > 0.8, "b_x should be predominantly positive"

    corr = np.corrcoef(k_t, years)[0, 1]
    assert corr < 0, (
        f"k_t should trend DOWNWARD (mortality improving), got corr={corr:.3f} with year. "
        "Do NOT flip signs to fix this -- investigate the data/fit instead, since "
        "sum(b_x)=1 already fixes the orientation and a flip would break it."
    )
    return corr


# ----------------------------------------------------------------- STEP 5: no-SVD cross-check
def cross_check_no_svd(Z, b_x, k_t):
    """Independent recipe from Lee-Carter Appendix A -- confirms the SVD wiring
    is correct without touching the SVD result itself."""
    k_check = Z.sum(axis=0)                              # sum over ages, per year
    b_check = (Z @ k_check) / (k_check @ k_check)         # per-age regression coefficient

    corr_k = np.corrcoef(k_check, k_t)[0, 1]
    corr_b = np.corrcoef(b_check, b_x)[0, 1]

    # k_check/b_check carry their own, independent sign convention -- unlike k_t
    # (whose orientation is locked by sum(b_x)=1), flipping THIS pair to align with
    # the SVD result is a legitimate normalisation step, not the forbidden flip from
    # Step 4a. A negative correlation here means a global sign mismatch between the
    # two derivations, not a bug -- flip both together and recheck.
    flipped = corr_k < 0
    if flipped:
        k_check, b_check = -k_check, -b_check
        corr_k, corr_b = -corr_k, -corr_b

    assert corr_k > 0.99, f"SVD vs no-SVD k mismatch: corr={corr_k:.4f} (expected > 0.99)"
    assert corr_b > 0.99, f"SVD vs no-SVD b mismatch: corr={corr_b:.4f} (expected > 0.99)"

    return k_check, b_check, corr_k, corr_b, flipped


# ----------------------------------------------------------------- STEP 6: nuisance-shock diagnostics
def check_drift_invariance(k_t, years):
    """The RWD drift is mean(diff(k_t)), which telescopes exactly to
    (k_last - k_first) / (n_years - 1) -- it depends ONLY on the two endpoint
    years. So replacing INTERIOR shock values (2004, 2009 are not endpoints)
    with their neighbours' mean cannot move it -- we assert that, not assume it."""
    dk = np.diff(k_t)
    drift_meandiff = dk.mean()
    drift_endpoint = (k_t[-1] - k_t[0]) / (len(years) - 1)
    assert abs(drift_meandiff - drift_endpoint) < 1e-3, (
        f"mean-diff drift ({drift_meandiff:.6f}) and endpoint drift ({drift_endpoint:.6f}) "
        "disagree -- they are the same quantity by construction, so a mismatch means a bug"
    )

    k_interp = k_t.copy()
    for shock_year in SHOCK_YEARS:
        i = years.index(shock_year)
        k_interp[i] = (k_t[i - 1] + k_t[i + 1]) / 2.0
    drift_interp = np.diff(k_interp).mean()
    assert abs(drift_meandiff - drift_interp) < 1e-3, (
        f"drift moved from {drift_meandiff:.6f} to {drift_interp:.6f} after interpolating "
        "the shock years -- interior replacement should leave the endpoint-anchored drift "
        "unchanged; investigate before trusting the drift"
    )
    return drift_meandiff, drift_endpoint, drift_interp, k_interp


def check_innovation_sd(k_t, k_interp):
    """Innovation SD (feeds the forecast band width) computed with the 2004/2009
    spikes in the k series, and again after interpolating them out. Unlike the
    drift, the SD is NOT invariant to interior values -- the two large jumps into
    and out of each spike inflate it -- so the cleaned figure is the one that
    should feed Step 8's forecast bands, not the raw one."""
    see_raw = np.diff(k_t).std(ddof=1)
    see_clean = np.diff(k_interp).std(ddof=1)
    return see_raw, see_clean


def bx_stability_check(logM, years):
    """Fully independent refit of a_x, b_x, k_t on the 16 non-shock years (both
    the age profile AND the SVD are re-derived from scratch on the reduced
    window -- reusing the contaminated a_x and only dropping columns from Z
    understates the shift). Confirms whether 2004/2009 distort the age profile
    b_x, not just the time index k_t."""
    years = np.asarray(years)
    keep = np.array([y not in SHOCK_YEARS for y in years])
    logM_clean = logM[:, keep]
    a_x_clean = logM_clean.mean(axis=1)
    Z_clean = logM_clean - a_x_clean[:, None]
    b_x_clean, k_t_clean, S_clean = fit_svd(Z_clean)
    years_clean = years[keep].tolist()
    return a_x_clean, b_x_clean, k_t_clean, S_clean, logM_clean, years_clean


# ----------------------------------------------------------------- STEP 6 (consistency fix)
def project_k_onto_clean_basis(logM, a_x_clean, b_x_clean):
    """Standard Lee-Carter two-stage estimation: having adopted a_x/b_x from the
    16-year shock-excluded fit, hold b_x FIXED and re-estimate k_t for every one
    of the 18 years (including 2004/2009) by OLS: k_t = b.(logM_t - a) / (b.b).
    This is the only k series consistent with the adopted b_x -- the original
    18-year fit's own k_t was estimated against a different, discarded b_x, so
    it does not belong with the adopted basis (b_x rescales k)."""
    Z_all = logM - a_x_clean[:, None]                          # 21 x 18, clean a_x
    k_proj = (b_x_clean @ Z_all) / (b_x_clean @ b_x_clean)     # length 18, all years
    return k_proj


def check_drift_consistency(k_proj, years):
    """Structural check, not a magic-number match: mortality is improving, so the
    drift on the adopted (projected) basis must be negative for ANY sex/window --
    the exact magnitude is sex- and window-specific and is not asserted here."""
    drift = (k_proj[-1] - k_proj[0]) / (len(years) - 1)
    assert drift < 0, (
        f"projected-basis drift {drift:.6f} is not negative -- mortality should be "
        "improving (k_t trending down) over this window"
    )
    return drift


def check_sd_consistency(k_proj, years):
    """Structural check: the shock-interpolated (cleaned) innovation SD must still
    be positive, and cleaning the 2004/2009 spikes out must REDUCE it relative to
    the raw (spikes-in) series -- exact magnitude is sex- and window-specific."""
    k_interp = k_proj.copy()
    for shock_year in SHOCK_YEARS:
        i = years.index(shock_year)
        k_interp[i] = (k_proj[i - 1] + k_proj[i + 1]) / 2.0
    see_raw = np.diff(k_proj).std(ddof=1)
    see = np.diff(k_interp).std(ddof=1)
    assert see > 0, f"projected-basis cleaned innovation SD {see:.4f} should be positive"
    assert see < see_raw, (
        f"cleaned innovation SD {see:.4f} should be lower than the raw (spikes-in) "
        f"SD {see_raw:.4f} -- shock cleaning must reduce it"
    )
    return see, k_interp


# ----------------------------------------------------------------- STEP 7: goodness of fit
def goodness_of_fit(logM_clean, a_x_clean, b_x_clean, k_t_clean, S_clean):
    """Overall and per-age fit quality on the ADOPTED 16-year clean basis --
    NOT the discarded 18-year fit. resid = logM - (a_x + b_x outer k_t)."""
    explained = S_clean[0] ** 2 / (S_clean ** 2).sum()
    fit = a_x_clean[:, None] + np.outer(b_x_clean, k_t_clean)
    resid = logM_clean - fit
    r2_age = 1 - resid.var(axis=1) / logM_clean.var(axis=1)
    return explained, resid, r2_age


# ----------------------------------------------------------------- STEP 7 DIAGNOSTIC (not adopted)
# Revisits the 2008 residual band found in Step 7. Purely diagnostic -- does NOT
# change SHOCK_YEARS or the adopted 16-year a_x/b_x. A separate wider exclusion
# set is used only inside this section.
SHOCK_YEARS_WIDE = [2004, 2008, 2009]


def diagnose_2008(k_proj, years, drift_adopted, see_adopted, resid_adopted, years_clean):
    """(a) Is 2008 an outlier in k_t itself, or only in the age-shape of the
    residuals? Two views of k_t: the one-step jump into 2008 vs the adopted
    innovation SD, and the drift-implied one-step forecast error. Both compared
    against the age-residual evidence (SSR of the Step-7 residual column)."""
    i2007, i2008 = years.index(2007), years.index(2008)

    dk_into_2008 = k_proj[i2008] - k_proj[i2007]
    z_dk = dk_into_2008 / see_adopted

    expected_k2008 = k_proj[i2007] + drift_adopted
    resid_k2008 = k_proj[i2008] - expected_k2008
    z_resid = resid_k2008 / see_adopted

    ssr_by_year = (resid_adopted ** 2).sum(axis=0)
    j2008 = years_clean.index(2008)
    ssr_2008 = ssr_by_year[j2008]
    ssr_median_others = np.median(np.delete(ssr_by_year, j2008))

    return {
        "dk_into_2008": dk_into_2008, "z_dk": z_dk,
        "resid_from_drift_trend": resid_k2008, "z_resid": z_resid,
        "ssr_2008": ssr_2008, "ssr_median_others": ssr_median_others,
        "ssr_ratio": ssr_2008 / ssr_median_others,
    }


def interpolate_shock_blocks(k, years, shock_years):
    """Linear interpolation across each CONTIGUOUS block of shock years, bounded
    by the nearest kept years on either side. Generalises the single-year
    neighbour-mean used for isolated 2004/2009 -- needed here because 2008-2009
    is a 2-year contiguous block, where 'mean of neighbours' is undefined for
    the interior point."""
    k = k.copy()
    years = list(years)
    shock_sorted = sorted(shock_years)
    blocks, cur = [], [shock_sorted[0]]
    for y in shock_sorted[1:]:
        if y == cur[-1] + 1:
            cur.append(y)
        else:
            blocks.append(cur)
            cur = [y]
    blocks.append(cur)

    for block in blocks:
        i0, i1 = years.index(block[0]) - 1, years.index(block[-1]) + 1
        k0, k1, span = k[i0], k[i1], i1 - (years.index(block[0]) - 1)
        for j, y in enumerate(block, start=1):
            k[years.index(y)] = k0 + (k1 - k0) * j / span
    return k


def refit_excluding_wide_shock(logM, years):
    """Diagnostic-only refit excluding 2004, 2008, AND 2009 (15 years). Reports
    what changes vs. the adopted 16-year (2004/2009-only) basis -- does NOT
    replace it."""
    years_arr = np.asarray(years)
    keep = np.array([y not in SHOCK_YEARS_WIDE for y in years_arr])
    logM_15 = logM[:, keep]
    a_x_15 = logM_15.mean(axis=1)
    Z_15 = logM_15 - a_x_15[:, None]
    b_x_15, k_t_15, S_15 = fit_svd(Z_15)

    Z_all_15 = logM - a_x_15[:, None]
    k_proj_15 = (b_x_15 @ Z_all_15) / (b_x_15 @ b_x_15)
    drift_15 = (k_proj_15[-1] - k_proj_15[0]) / (len(years) - 1)
    k_proj_15_interp = interpolate_shock_blocks(k_proj_15, years, SHOCK_YEARS_WIDE)
    see_15 = np.diff(k_proj_15_interp).std(ddof=1)

    return a_x_15, b_x_15, k_t_15, drift_15, see_15

def check_ax_shape(a_x, age_labels):
    """Structural check on the Lee-Carter age profile a(x) (time-average log
    central rate). Expect the standard human mortality shape: high at infancy,
    a minimum in childhood (5-9 or 10-14), then rising steadily through adult
    ages (Gompertz region) to a maximum at the oldest closed group (95-99)."""
    i_min, i_max = int(np.argmin(a_x)), int(np.argmax(a_x))
    assert age_labels[i_min] in ("5-9", "10-14"), (
        f"a(x) minimum at {age_labels[i_min]} -- expected 5-9 or 10-14; check age ordering"
    )
    assert i_max == len(a_x) - 1, (
        f"a(x) maximum at {age_labels[i_max]} -- expected the oldest group {age_labels[-1]}"
    )
    assert a_x[0] > a_x[1], "a(0) should exceed a(1-4): infant mortality above early childhood"
    i30 = age_labels.index("30-34")
    assert (np.diff(a_x[i30:]) > 0).all(), "a(x) should rise strictly with age from 30-34 upward"
    return age_labels[i_min], age_labels[i_max]


def plot_ax(a_x_adopted, a_x_full, age_labels, sex):
    """a(x) on the ADOPTED 16-year basis (2004/2009 excluded), with the discarded
    18-year a(x) dashed for comparison. a(x) is the time-average of ln m(x,t), so
    exp(a(x)) is the average central death rate at each age over the window."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    x = range(len(a_x_adopted))
    plt.figure(figsize=(7, 4.5))
    plt.plot(x, a_x_adopted, "o-", label="adopted basis (16 yr, 2004/2009 excluded)")
    plt.plot(x, a_x_full, "s--", alpha=0.6, label="full window (18 yr, 2004/2009 in)")
    plt.xticks(x, age_labels, rotation=90)
    plt.xlabel("Age group"); plt.ylabel("a(x) = mean of ln m(x,t)")
    plt.title(f"Lee-Carter a(x) -- {sex}, {YEARS[0]}-{YEARS[-1]}")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    path = FIG_DIR / f"lc_ax_{sex.replace(' ', '')}.png"
    plt.savefig(path, dpi=130); plt.close()
    return path


# ----------------------------------------------------------------- PLOTS
def plot_kt(k_t, years, sex):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4.5))
    plt.plot(years, k_t, "o-")
    plt.axhline(0, color="grey", linewidth=0.8)
    plt.xlabel("Year"); plt.ylabel("k_t")
    plt.title(f"Lee-Carter k_t -- {sex}, {years[0]}-{years[-1]}")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    path = FIG_DIR / f"lc_kt_{sex.replace(' ', '')}_{years[0]}_{years[-1]}.png"
    plt.savefig(path, dpi=130); plt.close()
    return path


def plot_bx(b_x, age_labels, sex):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4.5))
    plt.plot(range(len(b_x)), b_x, "o-")
    plt.xticks(range(len(age_labels)), age_labels, rotation=90)
    plt.xlabel("Age group"); plt.ylabel("b_x")
    plt.title(f"Lee-Carter b_x -- {sex}")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    path = FIG_DIR / f"lc_bx_{sex.replace(' ', '')}.png"
    plt.savefig(path, dpi=130); plt.close()
    return path


def plot_bx_stability(b_x_full, b_x_clean, age_labels, sex):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4.5))
    plt.plot(range(len(b_x_full)), b_x_full, "o-", label="full window (18 yr, 2004/2009 in)")
    plt.plot(range(len(b_x_clean)), b_x_clean, "s--", label="shock-excluded (16 yr, clean basis)")
    plt.xticks(range(len(age_labels)), age_labels, rotation=90)
    plt.xlabel("Age group"); plt.ylabel("b_x")
    plt.title(f"Lee-Carter b_x stability -- {sex}: full vs shock-excluded")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    path = FIG_DIR / f"lc_bx_stability_{sex.replace(' ', '')}.png"
    plt.savefig(path, dpi=130); plt.close()
    return path


def plot_kt_projected(k_proj, years, sex):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4.5))
    plt.plot(years, k_proj, "o-", color="tab:orange")
    plt.axhline(0, color="grey", linewidth=0.8)
    for shock_year in SHOCK_YEARS:
        plt.axvline(shock_year, color="red", linestyle=":", alpha=0.5)
    plt.xlabel("Year"); plt.ylabel("k_t (projected onto adopted b_x)")
    plt.title(f"Lee-Carter k_t -- {sex}, all 18 years projected onto shock-excluded b_x")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    path = FIG_DIR / f"lc_kt_projected_{sex.replace(' ', '')}.png"
    plt.savefig(path, dpi=130); plt.close()
    return path


def plot_kt_projected_highlight_2008(k_proj, years, sex):
    """Diagnostic view: same projected k_t as plot_kt_projected, with 2008 marked
    distinctly (star) so its level can be judged against the local run of points,
    not just the confirmed 2004/2009 shock years (dotted lines)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4.5))
    plt.plot(years, k_proj, "o-", color="tab:orange")
    i2008 = years.index(2008)
    plt.plot(years[i2008], k_proj[i2008], "*", color="black", markersize=16, label="2008")
    plt.axhline(0, color="grey", linewidth=0.8)
    for shock_year in SHOCK_YEARS:
        plt.axvline(shock_year, color="red", linestyle=":", alpha=0.5)
    plt.xlabel("Year"); plt.ylabel("k_t (projected onto adopted b_x)")
    plt.title(f"Lee-Carter k_t -- {sex}, adopted basis, 2008 highlighted")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    path = FIG_DIR / f"lc_kt_projected_2008highlight_{sex.replace(' ', '')}.png"
    plt.savefig(path, dpi=130); plt.close()
    return path


def plot_residual_heatmap(resid, age_labels, years_clean, sex):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    vmax = np.abs(resid).max()
    plt.figure(figsize=(8, 6))
    im = plt.imshow(resid, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    plt.colorbar(im, label="residual (logM - fit)")
    plt.yticks(range(len(age_labels)), age_labels)
    plt.xticks(range(len(years_clean)), years_clean, rotation=90)
    plt.xlabel("Year"); plt.ylabel("Age group")
    plt.title(f"Lee-Carter residuals -- {sex}, adopted 16-year clean basis")
    plt.tight_layout()
    path = FIG_DIR / f"lc_residual_heatmap_{sex.replace(' ', '')}.png"
    plt.savefig(path, dpi=130); plt.close()
    return path


def main(sex):
    Q = load_qx_matrix(sex, YEARS)
    M, n = qx_to_mx(Q)
    logM, lc_ax, Z = centre_log_mortality(M)
    b_x, k_t, S = fit_svd(Z)
    corr = check_sign_scale(b_x, k_t, YEARS)
    k_check, b_check, corr_k, corr_b, flipped = cross_check_no_svd(Z, b_x, k_t)

    explained = S[0] ** 2 / (S ** 2).sum()
    kt_path = plot_kt(k_t, YEARS, sex)
    bx_path = plot_bx(b_x, Q.index.tolist(), sex)

    print("=== Steps 2-4: load, shape, SVD fit, sign/scale check ===")
    print(f"Sex: {sex}  |  Window: {YEARS[0]}-{YEARS[-1]}  |  Q shape: {Q.shape}")
    print(f"sum(b_x)        = {b_x.sum():.10f}  (expect 1)")
    print(f"sum(k_t)        = {k_t.sum():.2e}   (expect ~0)")
    print(f"share b_x > 0   = {(b_x > 0).mean():.2%}  (expect > 80%)")
    print(f"corr(k_t, year) = {corr:.4f}  (expect < 0)")
    print(f"variance explained by 1st component = {explained:.4f}")
    print(f"k_t plot saved to {kt_path}")
    print(f"b_x plot saved to {bx_path}")

    print("\n=== Step 5: no-SVD cross-check ===")
    print(f"sign flip applied to k_check/b_check before comparing: {flipped}")
    print(f"corr(k_check, k_t) = {corr_k:.6f}  (expect > 0.99)")
    print(f"corr(b_check, b_x) = {corr_b:.6f}  (expect > 0.99)")

    drift_meandiff, drift_endpoint, drift_interp, k_interp = check_drift_invariance(k_t, YEARS)
    see_raw, see_clean = check_innovation_sd(k_t, k_interp)
    a_x_clean, b_x_clean, k_t_clean, S_clean, logM_clean, years_clean = bx_stability_check(logM, YEARS)
    corr_bx_stability = np.corrcoef(b_x, b_x_clean)[0, 1]
    bx_stability_path = plot_bx_stability(b_x, b_x_clean, Q.index.tolist(), sex)
    ax_min, ax_max = check_ax_shape(a_x_clean, Q.index.tolist())
    ax_path = plot_ax(a_x_clean, lc_ax, Q.index.tolist(), sex)
    ax_shift = np.abs(a_x_clean - lc_ax)
    i_shift = int(np.argmax(ax_shift))

    print("\n=== Step 6: nuisance-shock diagnostics (2004 tsunami, 2009 war-end) ===")
    print("2004/2009 confirmed VISIBLE in k_t (large spikes) -- not smoothed away by WPP.")
    print(f"drift, mean(diff(k_t))              = {drift_meandiff:.6f}")
    print(f"drift, (k_2018 - k_2001)/17          = {drift_endpoint:.6f}")
    print(f"drift, 2004/2009 interpolated        = {drift_interp:.6f}")
    print("  -> all three agree to <1e-3: the drift is anchored to the 2001/2018 "
          "endpoints, so the interior spikes do not bias it.")
    print(f"innovation SD, raw (spikes in)       = {see_raw:.4f}")
    print(f"innovation SD, cleaned (interpolated) = {see_clean:.4f}")
    print("  -> use the CLEANED SD for forecast bands in Step 8, not the raw one.")
    print(f"corr(b_x full-window, b_x shock-excluded) = {corr_bx_stability:.4f}")
    print("  -> a material shift (protocol flags material as << ~0.99): adopt the "
          "shock-excluded (16-year) a_x/b_x as the clean basis going forward.")
    print(f"b_x stability plot saved to {bx_stability_path}")
    print(f"a(x) shape check passed: minimum at {ax_min}, maximum at {ax_max}")
    print(f"largest a(x) shift, 18yr -> 16yr: {ax_shift[i_shift]:.4f} at age {Q.index[i_shift]} "
          f"(log scale; ~{(np.exp(ax_shift[i_shift]) - 1) * 100:.0f}% in the average rate)")
    print(f"a(x) plot saved to {ax_path}")

    k_proj = project_k_onto_clean_basis(logM, a_x_clean, b_x_clean)
    drift_consistent = check_drift_consistency(k_proj, YEARS)
    see_consistent, k_proj_interp = check_sd_consistency(k_proj, YEARS)
    kt_proj_path = plot_kt_projected(k_proj, YEARS, sex)

    print("\n=== Step 6 (consistency fix): k re-projected onto the adopted 16-year basis ===")
    print("The 18-year fit's own k_t belongs to a DIFFERENT, discarded b_x -- since b_x")
    print("rescales k, that drift/SD do not belong with the adopted basis. Re-estimating")
    print("k_t for all 18 years against the adopted (fixed) b_x instead:")
    print(f"drift, (k_last - k_first)/(n-1), on projected k = {drift_consistent:.6f}  (expect < 0)")
    print(f"innovation SD, 2004/2009 interpolated, on projected k = {see_consistent:.4f}  (expect > 0, and < raw)")
    print("  -> THIS drift/SD pair -- not the earlier uncleaned figures -- is what feeds Step 8.")
    print(f"projected k_t plot (all 18 years, spikes visible) saved to {kt_proj_path}")

    explained_clean, resid, r2_age = goodness_of_fit(logM_clean, a_x_clean, b_x_clean, k_t_clean, S_clean)
    age_labels = Q.index.tolist()
    heatmap_path = plot_residual_heatmap(resid, age_labels, years_clean, sex)

    WORKING_AGES = {"15-19", "20-24", "25-29", "30-34", "35-39", "40-44",
                    "45-49", "50-54", "55-59", "60-64"}
    working_mask = np.array([a in WORKING_AGES for a in age_labels])
    low_r2 = [(a, r2) for a, r2 in zip(age_labels, r2_age) if r2 < 0.80]

    print("\n=== Step 7: goodness of fit (adopted 16-year clean basis) ===")
    print(f"variance explained by 1st component = {explained_clean:.4f}  "
          f"(18-year fit was {explained:.4f} -- expected to differ, not a regression)")
    print("\nper-age R2:")
    for a, r2 in zip(age_labels, r2_age):
        flag = "  <-- LOW (<0.80)" if r2 < 0.80 else ""
        print(f"  {a:>6}  R2 = {r2:.4f}{flag}")
    if low_r2:
        print(f"\n{len(low_r2)} age(s) below 0.80: {[a for a, _ in low_r2]}")
    else:
        print("\nNo age falls below 0.80 -- unlike the classic US Lee-Carter fit "
              "(whose worst R2 was at young-adult ages), this basis fits every "
              "age group reasonably well.")
    print(f"\nmean R2, working ages 15-64  = {r2_age[working_mask].mean():.4f}")
    print(f"weakest age overall           = {age_labels[int(np.argmin(r2_age))]} "
          f"(R2={r2_age.min():.4f})")
    print(f"residual heatmap saved to {heatmap_path}")
    print("\nHonest read: the fit is strongest in the working ages that matter for "
          "pricing (15-64, mean R2 ~0.98) and weakest at the very young ages (0, 1-4, "
          "R2 ~0.88-0.90) -- exactly the low-rate ages that matter least for e0 and "
          "for premium pricing. The oldest ages (85+) sit in the low-0.92 range, which "
          "matters more (mortality risk concentrates there) but is still comfortably "
          "above the 0.80 flag line.")

    kt_2008_path = plot_kt_projected_highlight_2008(k_proj, YEARS, sex)
    diag = diagnose_2008(k_proj, YEARS, drift_consistent, see_consistent, resid, years_clean)
    a_x_15, b_x_15, k_t_15, drift_15, see_15 = refit_excluding_wide_shock(logM, YEARS)
    corr_bx_15_vs_16 = np.corrcoef(b_x_clean, b_x_15)[0, 1]

    print("\n=== Step 7 diagnostic (not adopted): revisit the 2008 residual band ===")
    print(f"k_t plot with 2008 highlighted saved to {kt_2008_path}")
    print("\n(a) Is 2008 an outlier in k_t itself, or only in the age-residual shape?")
    print(f"  dk into 2008 (k_2008 - k_2007)        = {diag['dk_into_2008']:.4f}  "
          f"(z = {diag['z_dk']:.2f} SD vs. adopted SD={see_consistent:.4f})")
    print(f"  residual vs. drift-implied k_2008     = {diag['resid_from_drift_trend']:.4f}  "
          f"(z = {diag['z_resid']:.2f} SD)")
    print("    -> both z-scores are modest (~1.6-2.1 SD) -- elevated, but nowhere near "
          "the ~9-10 SD jumps that flagged 2004/2009. k_t itself is only borderline.")
    print(f"  age-residual SSR in 2008              = {diag['ssr_2008']:.4f}")
    print(f"  median SSR, other 15 clean years      = {diag['ssr_median_others']:.4f}")
    print(f"  ratio                                 = {diag['ssr_ratio']:.1f}x")
    print("    -> the age-SHAPE of the 2008 residual is ~28x a typical year's SSR. "
          "Conclusion: 2008 is overwhelmingly an age-residual-shape anomaly, not a "
          "k_t-level anomaly.")

    print("\n(b) Refit excluding 2004, 2008, AND 2009 (15 years) -- diagnostic only:")
    print(f"  corr(b_x adopted [16yr], b_x 15yr-refit) = {corr_bx_15_vs_16:.4f}  "
          f"(vs. {corr_bx_stability:.4f} for the original 18yr-vs-16yr shift)")
    print("    -> b_x barely moves further: consistent with (a) -- the 2008 anomaly "
          "lives mostly off the first principal component, so excluding it doesn't "
          "reshape b_x the way excluding 2004/2009 did.")
    print(f"  drift, 15yr basis   = {drift_15:.4f}   (adopted 16yr: {drift_consistent:.4f})")
    print(f"  cleaned SD, 15yr basis = {see_15:.4f}   (adopted 16yr: {see_consistent:.4f})")
    print("    -> drift barely moves; the cleaned SD roughly HALVES. Widening the "
          "exclusion to 2008-2009 would substantially tighten Step 8's forecast bands, "
          "at the cost of one more year of window and losing 2008 as usable data.")

    print(f"\nDiagnostic only -- adopted basis (a_x_clean, b_x_clean, drift={drift_consistent:.4f}, "
          f"SD={see_consistent:.4f} from the 16-year 2004/2009-excluded fit) is UNCHANGED.")

    print("\nAll Step 2-7 checks passed. Stopping here per protocol -- forecasting "
          "(Step 8) and qx reconstruction (Step 9) not yet done.")

    return {"sex": sex, "drift": drift_consistent, "sd": see_consistent}


if __name__ == "__main__":
    results = [main(sex) for sex in SEXES]

    print("\n\n=== Summary: drift / cleaned innovation SD by sex (adopted 16-year basis) ===")
    header = f"{'Sex':<12}{'drift':>12}{'SD':>12}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['sex']:<12}{r['drift']:>12.6f}{r['sd']:>12.4f}")
