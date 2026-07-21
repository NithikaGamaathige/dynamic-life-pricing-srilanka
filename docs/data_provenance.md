# Data Provenance

Record of every external dataset used in this project: what it is, where it
came from, when it was accessed, where it lives in the repo, and what it is
used for. Updated as each source is acquired.

---

## 1. UN World Population Prospects 2024 -- abridged qx  (PRIMARY mortality)

- Publisher:   United Nations, Dept. of Economic and Social Affairs, Population Division
- Dataset:     World Population Prospects, 2024 Revision
- Indicator:   Probability of dying q(x,n), abridged  (qx)
- Variant:     Median  (model-based estimates, interpolated to single years)
- Coverage:    Sri Lanka (LKA), 2000-2021, 22 abridged age groups (0, 1-4, ... 100+),
               3 sexes (Male, Female, Both sexes)
- Records:     1,452 rows (22 years x 22 ages x 3 sexes); complete, no missing or duplicate cells
- Source URL:  https://population.un.org/wpp/   (Download Centre / Data Portal)
- Accessed:    2026-06-20
- Repo path:   data/raw/un_wpp/qx_abridged_sri_lanka_2000_2021.csv
- Used for:    Lee-Carter mortality fitting (primary source)
- Validation:  Confirmed full grid; 0 <= q <= 1; q = 1 at open group 100+; dimensions match spec.
- Caveats:     Period (not cohort) life-table values -- cohort enters at the pricing stage.
               Population mortality, used as insured-lives proxy via alpha-scaling
               (alpha in {0.5, 0.6, 0.7}). Abridged 5-year age bands.

---

## 2. DCS Abridged Life Tables  (CROSS-VALIDATION)

- Publisher:   Department of Census and Statistics, Sri Lanka
- Publication: "Life Tables for Sri Lanka 2011-2013, By District and Sex"
               (also reports 2000-2002 figures)
- Indicator:   National "Sri Lanka" abridged life table -- nqx and ex, by sex
- Coverage:    Periods 2000-2002 and 2011-2013; sexes Male and Female;
               ages 0-80 (closed groups) transcribed
- Source URL:  https://www.statistics.gov.lk/   (Vital Statistics -> Life Tables)
- Accessed:    2026-06-20
- Repo path:   data/raw/dcs/dcs_abridged_life_tables.csv
- Used for:    WPP cross-validation, Phase 1 data-integrity gate
               (src/mortality/cross_validation.py)
- Result:      Cross-checked -- e0 agrees with WPP within ~1 year across both periods and
               sexes; working-age qx within ~5-12% relative (largest gaps at low-mortality
               young-adult ages).
- Caveats:     DCS tables are built from the same national death registration, so this is a
               consistency check, not a fully independent one. Table terminates at 85+
               (no 90-100+ rows). e0 read from the published ex column. National table is
               Male/Female only (no Both sexes). Report as "cross-checked", not "verified".

---

## Pending (not yet acquired)

- CBSL macroeconomic indicators -> data/raw/cbsl/   (RL state variables; Phase 2)
- WHO GHO life tables           -> data/raw/who_gho/ (optional independent mortality cross-check)
- IHME GBD estimates            -> data/raw/ihme_gbd/ (optional; Covid excess-mortality context)
- IRCSL industry statistics     -> data/raw/ircsl/   (context only, not for fitting)

## 3. Macroeconomic indicators — RL environment state variables

- Coverage:   Sri Lanka, annual, 2000–2023
- Repo path:  data/raw/cbsl/cbsl_macro_annual_2000_2023.csv
- Built by:   src/utils/build_macro_csv.py
- Used for:   RL environment economic state; 2022 values calibrate the crisis scenario
- Note:       2022 shows the crisis across all four series (growth -7.35%,
              inflation 49.72%, T-bill 29.27%, LKR/USD 322.63).

### 3a. GDP growth, CPI inflation, exchange rate  (World Bank Open Data)
- Source:     World Bank Open Data (origin: Sri Lankan national accounts / CBSL)
- Indicators: NY.GDP.MKTP.KD.ZG (real GDP growth %), FP.CPI.TOTL.ZG (CPI inflation %,
              annual avg), PA.NUS.FCRF (LKR/USD, annual avg)
- Raw files:  data/raw/cbsl/worldbank_gdp_growth_LKA.csv,
              worldbank_inflation_LKA.csv, worldbank_exchangerate_LKA.csv
- Accessed:   2026-07-05
- Convention: annual average
- Caveat:     inflation is general CPI, NOT specifically CBSL's CCPI index —
              re-source from CBSL portal if strict CCPI fidelity is needed.

### 3b. 364-day Treasury-bill yield  (CBSL)
- Source:     CBSL Annual Economic Review 2023, Special Statistical Appendix,
              Monetary Sector (364-day primary-market yield)
- Coverage:   2000–2023, end-year, % p.a.
- Accessed:   2026-07-05
- Convention: END-YEAR (matches AER 2023 p.48 "End 2022/End 2023" figures) —
              differs from the annual-average convention of 3a; minor, documented.

---

## 4. Lee-Carter mortality basis — fitting decisions (Step 6, nuisance-shock diagnostics)

- Basis:      `src/fit_lee_carter.py`, "Both sexes" smoke-test, window 2001–2018
              (per `docs/lee_carter_fitting_protocol.md`).
- Finding:    2004/2009 visible in WPP k_t; b_x refitted on shock-excluded years
              (corr 0.85 with full-window fit) — a material shift.
- Decision:   Adopt the shock-excluded (16-year) a_x/b_x as the clean basis.
              2004/2009 to be handled as intervention dummies in the
              k-forecast model (Step 8), not by dropping them from the SVD fit
              (that's the b_x refit's job, done here).
- Consistency fix: because b_x rescales k, the drift/SD read off the discarded
              18-year fit's own k_t (−0.598, cleaned SD 0.88) do not belong
              with the adopted 16-year a_x/b_x. All 18 years' log-rates were
              re-projected onto the adopted (fixed) b_x — standard Lee-Carter
              two-stage estimation — giving a gapless k_t consistent with the
              adopted basis: drift = **−0.644**, cleaned innovation SD =
              **1.096** (2004/2009 interpolated in this projected k). This
              pair, not the earlier −0.598/0.88, is what feeds Step 8's
              forecast bands. The 18-year figures are superseded, kept in the
              script only as the diagnostic that first demonstrated the
              spikes were interior (endpoint-invariant) rather than a
              fitting bug.
- Diagnostic plots: `results/diagnostics/lc_bx_stability_Bothsexes.png`,
              `results/diagnostics/lc_kt_projected_Bothsexes.png`.

---

## 5. Lee-Carter mortality basis — goodness of fit (Step 7, adopted 16-year clean basis)

- Overall fit: variance explained by the 1st SVD component = 0.9567 (vs. 0.9184
              on the discarded 18-year fit — expected to differ, not a
              regression, since it's a different fit on a different window).
- Per-age R²:  every age clears 0.80 (range 0.8826–0.9967); weakest is 1–4
              (0.8826), strongest is 45–49 (0.9967). Mean R² over working ages
              15–64 = 0.9778. Unlike the classic US Lee-Carter fit (worst R²
              at young-adult ages), no age is a fit-quality concern here.
- Residuals:   heatmap (`results/diagnostics/lc_residual_heatmap_Bothsexes.png`)
              shows no diagonal (cohort-effect) band, but a distinct VERTICAL
              band at 2008 — strongly negative residuals at young ages (0–14),
              strongly positive at young-adult ages (20–39) — a residual
              year-effect not fully absorbed by excluding only 2004/2009 from
              the fit. Plausibly a one-year spillover ahead of the confirmed
              2009 war-end shock. Flagged for the Step 8 dummy specification,
              not resolved here.
- Read:        fit is strongest exactly where pricing needs it (working ages,
              mean R² ~0.98) and weakest at the youngest ages, which matter
              least for e0/pricing. Oldest ages (85+, where mortality risk
              concentrates) sit around R²~0.92–0.94 — acceptable, not flagged.

### 5a. 2008 residual band — diagnostic revisit (basis NOT changed)

- Question:   is 2008 an outlier in k_t itself, or only in the age-residual shape?
- k_t level:   dk into 2008 z≈1.56 SD; residual vs. drift-implied k_2008 z≈2.15 SD
              — both modest, nowhere near the ~9–10 SD jumps that flagged
              2004/2009. k_t itself is only borderline elevated.
- Age-shape:   2008's residual SSR is ~28x the median of the other 15 clean
              years. Conclusion: 2008 is overwhelmingly an age-residual-SHAPE
              anomaly, not a k_t-level anomaly.
- Widened refit (diagnostic, excl. 2004/2008/2009, 15 yr): corr(b_x adopted,
              b_x 15yr) = 0.9940 (vs. 0.8537 for the original 18yr→16yr shift)
              — b_x barely moves further, consistent with the anomaly living
              off the first principal component. Drift barely moves
              (−0.659 vs. adopted −0.644); cleaned innovation SD roughly
              HALVES (0.582 vs. adopted 1.096).
- Decision:   NOT adopted. Basis remains the 16-year (2004/2009-excluded) fit,
              drift −0.644, SD 1.096. Widening to 2008–2009 would meaningfully
              tighten Step 8's forecast bands at the cost of a year of window
              and 2008 as usable data — left as an open call for Step 8.
- Diagnostic plot: `results/diagnostics/lc_kt_projected_2008highlight_Bothsexes.png`.
