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
> **Superseded by §12 (19 Oct 2026):** the adopted basis is now Poisson Lee–Carter with 2004/2009 dummies and peacetime drift/σ. The SVD figures below are kept as the cross-check basis.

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
> **Superseded by §12.1 (19 Oct 2026):** goodness of fit for the adopted Poisson basis is in §12.1; the figures below are for the SVD cross-check basis, Both sexes.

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
> **Resolved by §12.4 (19 Oct 2026):** 2008 kept in the basis with no dummy; the "~9–10 SD" wording below is replaced by the per-sex values in §12.2.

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

---

## 6. DCS annual all-cause deaths — Exhibit A magnitude (motivation evidence)

- Publisher:   Department of Census and Statistics, Sri Lanka
- Publication: "Number of Births, Deaths and Marriages registered by District"
               — two vintages used: 2000–2023 and 2019–2025
- Indicator:   National ("Sri Lanka" row) annual registered deaths, ALL-CAUSE,
               by year of registration
- Coverage:    2015–2021 used. 2015–2018 from the 2000–2023 vintage;
               2019–2021 from the newer 2019–2025 vintage
- Values:      2015 132,011 · 2016 130,912 · 2017 140,357 · 2018 139,498 ·
               2019 146,397 · 2020 132,371 · 2021 163,990
- Source URL:  https://www.statistics.gov.lk/VitalStatistics/StaticalInformation
               (direct PDF, older vintage: http://www.statistics.gov.lk/Resource/en/
               Population/Vital_Statistics/NumberofBirthsDeathsMarriagesDistrict2000-2023.pdf)
- Accessed:    2026-09-13   (set to your actual download date)
- Repo path:   data/raw/dcs/NumberofBirthsDeathsMarriagesDistrict2000-2023.pdf,
               data/raw/dcs/NumberofBirthsDeathsMarriagesDistrict2019-2025.xlsx
- Built into:  data/processed/motivation_annual_2015_2021.xlsx (hand-transcribed)
- Used for:    Exhibit A crude death rate and theta (src/motivation/exhibit_a_magnitude.py)
- Caveats:     Use the national "Sri Lanka" row — do NOT sum districts (district
               figures are by place of occurrence, not registration). 2020–2021 are
               marked provisional in the 2000–2023 vintage (132,431 / 163,936) but are
               NOT asterisked in the 2019–2025 vintage (132,371 / 163,990); the newer
               vintage is adopted for 2019–2021 as the more current revision. Vintages
               differ by a few hundred deaths.

---

## 7. DCS mid-year population — Exhibit A denominator

- Publisher:   Department of Census and Statistics / Registrar General's Department
- Publication: "Mid-year Population Estimates by Age Group and Sex, 2014–2024"
- Indicator:   Total mid-year population (in THOUSANDS); full age structure available
- Coverage:    2015–2021 used
- Values:      2015 20,970 · 2016 21,209 · 2017 21,453 · 2018 21,670 ·
               2019 21,803 · 2020 21,919 · 2021 22,156  (thousands)
- Source URL:  https://www.statistics.gov.lk/Resource/en/Population/Vital_Statistics/
               Mid-year_population_by_age_group_and_sex_2024.pdf
- Accessed:    2026-09-13
- Repo path:   data/raw/dcs/Mid-year_population_by_agegroups_and_sex_2024.pdf
- Built into:  data/processed/motivation_annual_2015_2021.xlsx (Total row per year)
- Used for:    Exhibit A denominator; CDR = deaths / midyear_pop_000 (deaths per 1,000)
- Caveats:     In thousands. Projected from the 2012 Census age distribution — mildly
               overstated before the 2024 Census (which came in lower); affects CDR
               levels slightly, negligible on the 2020→2021 jump.

---

## 8. OWID confirmed COVID-19 deaths — Exhibit B speed

- Publisher:   Our World in Data (compiled from national reports; JHU CSSE for the
               2021 period, WHO thereafter — origin: Sri Lanka Ministry of Health)
- Dataset:     COVID-19 data, cases_deaths/new_deaths.csv ("Sri Lanka" column)
- Indicator:   New confirmed COVID-19 deaths (current vintage stored at WEEKLY resolution)
- Coverage:    Full series; 2021 used for the speed exhibit, 2020 total for Exhibit C
- Values:      2020 total 191 · 2021 total 14,693 · peak week ending 2021-08-29 = 1,409 ·
               Aug–Oct 2021 = 66.0% of the year
- Source URL:  https://github.com/owid/covid-19-data  (raw: https://raw.githubusercontent.com/
               owid/covid-19-data/master/public/data/cases_deaths/new_deaths.csv)
- Accessed:    2026-09-13
- Repo path:   data/raw/owid/new_deaths.csv
- Used for:    Exhibit B weekly/monthly series, peak week, Aug–Oct share
               (src/motivation/exhibit_b_speed.py)
- Caveats:     CONFIRMED deaths only — a lower bound (floor) on true all-cause excess;
               never combine with the DCS all-cause series (§6). Current OWID vintage is
               WEEKLY-resolution (a week's total lands on one date) — no true daily figure;
               use the sitrep (§9) for the daily peak. OWID 2021 total (14,693) differs
               slightly from the Epidemiology Unit summary (14,979 to 31 Dec) — vintage
               reconciliation.

---

## 9. WHO–Sri Lanka situation report (30 Sep 2021) — Exhibit B primary source & cross-check

- Publisher:   WHO Country Office Sri Lanka (data: Ministry of Health / Epidemiology Unit)
- Publication: "COVID-19 Situation Report", 30 September 2021 (data to 29 Sep 2021)
- Indicator:   Daily and cumulative confirmed COVID deaths; peak-day; 7-day moving average
- Key figures: death peak 30 Aug 2021 = 216 deaths, 7-day MA = 204; panel-1 cumulative-death
               progression 7,183 / 8,775 / 10,140 / 11,296 / 12,125 / 12,680
- Source URL:  https://cdn.who.int/media/docs/default-source/searo/sri-lanka/sitrep_30-sep.pdf
- Accessed:    2026-09-13
- Repo path:   data/raw/epid_unit/sitrep_30-sep.pdf
- Derived:     data/raw/epid_unit/sitrep_peak_anchor.csv (six cumulative points hand-keyed
               from panel 1)
- Used for:    (a) primary-source daily-peak citation (216 / 204); (b) cross-validation of
               the OWID weekly series — clean 7-day increments match OWID exactly
               (1,365 / 1,156 / 829 / 555), verdict PASS (src/motivation/exhibit_b_speed.py)
- Caveats:     Confirmed deaths (floor). The first anchor span (21→29 Aug) is 9 days, not a
               clean week — reported but not asserted in the cross-check.

---

## 10. Epidemiology Unit COVID-19 summary (31 Dec 2021) — wave totals & age caveat

- Publisher:   Epidemiology Unit, Ministry of Health, Sri Lanka
- Publication: "COVID-19 Epidemiology Sri Lanka" summary, 31 December 2021
- Indicator:   Confirmed COVID deaths by wave; case-fatality rate; weekly death distribution
               by age; sex split
- Key figures: waves 13 / 591 / 14,375 deaths (total 14,979); CFR 0.38 / 0.64 / 2.92;
               3rd-wave deaths concentrated at older ages
- Source URL:  https://www.epid.gov.lk   (file: en_6401f1862b0cb_esummery-december.pdf)
- Accessed:    2026-09-13
- Repo path:   data/raw/epid_unit/en_6401f1862b0cb_esummery-december.pdf
- Used for:    Wave-total context and the old-age-concentration caveat (explains why the
               shock dilutes in the single-index Lee-Carter k_t); Exhibit B narrative
- Caveats:     Confirmed deaths (floor). Age panel is a percentage distribution, not absolute
               counts. A different document/date from the 30 Sep sitrep (§9) — cite separately.

---

## 11. UN WPP 2024 — single-age deaths and population (exposures for Lee-Carter second stage & stress calibration)

- Publisher:   UN DESA Population Division, World Population Prospects 2024 (UN Data Portal)
- Indicators:  69 "Deaths by 1-year age groups and sex"; 47 "Population by 1-year age groups and sex"
- Coverage:    Sri Lanka, variant Median, 2000-2023 (24 years), ages 0-99 plus 100+ (101 ages),
               Male / Female / Both sexes; 7,272 rows x 27 columns in each file
- Source URL:  https://population.un.org/dataportal/
- Accessed:    2026-10-18
- Repo paths:  data/raw/un_wpp/deaths_single_age_sri_lanka_2000_2023.csv
               data/raw/un_wpp/population_single_age_sri_lanka_2000_2023.csv
               (unmodified downloads, renamed only)
- Used for:    (a) second-stage fit of k_t (Poisson Lee-Carter or death-matching), which needs
               deaths and exposures; (b) 2022-2023 values for the 2022-crisis stress scenario
- Validation:  No duplicates, blanks or negatives; Male + Female = Both; population in persons
               (Both sexes 22.4M in 2019), deaths in counts (151,041 in 2019). Aggregated to the
               abridged age groups, deaths/population agrees with the rate implied by the qx file,
               m = -ln(1-q)/n, to within about +/-1% for ages 0-64.
- Caveats:
    1. Old-age gap: for ages 65+ the ratio of deaths/population to the qx-implied rate falls
       (about 0.97 at 80-84, 0.92 at 95-99). Likely cause: constant-force approximation and
       exposure weighting within wide age groups. Noted, not treated as an error. Rates built
       from deaths/population (Poisson Lee-Carter) avoid it; rates built from qx would
       overstate predicted deaths at 80+ by about 3-8%.
    2. Population exposures are model-based: EstimateMethod is "Interpolation" for 2000-2012
       and "Projection" for 2013-2023 (last census before WPP 2024 was 2012). WPP 2019
       population (22.41M) is about 3% above the DCS mid-year estimate (21.80M); the 2024
       census came in lower still. Treat as a caveat on exposure levels.
    3. WPP deaths are modelled estimates, not observed counts, and differ from DCS registered
       deaths: 2019 151,041 vs 146,397; 2021 169,409 vs 163,990. WPP peaks in 2021 and falls
       in 2022 (159,013), whereas DCS registered deaths rise from 163,990 (2021) to 179,792
       (2022). This is consistent with, but does not prove, some 2021 deaths being registered
       in 2022 (see §6 caveat on registration timing).


---

## 12. Adopted mortality basis — decision record (19 October 2026)

Supersedes the method and figures in §4, §5 and §5a where they conflict. Approved by
Prof. Sanjeewa Perera on 19 Oct 2026, conditional on each decision being documented with
its evidence (below). All six decisions were fixed **before any premium, reserve or RL
result existed**. Script: `src/mortality/fit_poisson_lee_carter.py` (all figures reproduce
from it). Values are Both / Male / Female unless stated.

### 12.1 Estimator — Poisson Lee–Carter (main basis); SVD + least squares (cross-check)

- Method:     D(x,t) ~ Poisson(E(x,t)·exp(a_x + b_x·k_t)), maximum likelihood by Goodman's
              algorithm (Brouhns, Denuit & Vermunt 2002), started from the SVD; Σb_x = 1,
              Σk_t = 0. a_x, b_x on the 16 years 2001–2018 excl. 2004, 2009. k_t for every
              year 2001–2023 by solving each year's Poisson score equation with a_x, b_x fixed.
- Data:       WPP 2024 deaths and population (§11), grouped to 21 ages 0, 1–4, … 95–99.
- Why:        weights each age by its number of deaths (least squares on ln m gives a
              low-death age the same weight as a high-death one); standard modern estimator;
              uses deaths directly, in the spirit of Lee & Carter's second stage.
- Evidence:   converged (9–16 iterations); score equations zero to ~1e-12. Deviance explained
              vs age-only model 95.1% / 94.8% / 99.0%. Agreement with SVD: corr(b_x) 0.9996 /
              0.9995 / 0.9983 (max |diff| ≤ 0.0044); corr(k_t) 0.994 / 0.994 / 0.989. The SVD
              side reproduces the earlier §4 figures exactly.
- Caveats:    WPP deaths are model estimates, so the Poisson likelihood is used as an
              estimation criterion only — no Poisson standard errors, chi-square tests, or
              deviance residuals read as Poisson noise. Exposures are WPP mid-year population,
              a projection after 2012 (§11 caveat 2). Old-age rates from qx run 3–8% above
              deaths/population at 80+ (§11 caveat 1); the Poisson basis avoids this.
- Finding:    with k_t free each year, fitted 2021 deaths are still 2.1% / 2.3% / 1.9% below
              actual — COVID's age pattern does not match b_x.

### 12.2 Shock-visibility rule (C2) — "dummy only if visible", now coded

- Rule:       z(t) = (Δk_t − mean_normal) / SD_normal, where "normal" excludes the changes
              into and out of each candidate year (2004, 2005, 2009, 2010). A year is a
              visible shock only if Δk into it is > +2 and Δk out of it is < −2. MAD-based SD
              reported as a second robust check.
- Why robust: the ordinary SD of Δk (3.69 / 3.24 / 4.52) is inflated by the spikes
              themselves (masking); with it, 2009 would not be flagged for Both sexes.
- Result:     2004 z into/out 10.5/−11.3, 4.7/−5.4, 37.2/−37.5; 2009 5.4/−11.6, 2.6/−8.6,
              19.2/−20.6 → both VISIBLE for every sex (MAD check agrees). Replaces the
              "~9–10 SD" wording in §5a.
- Other years beyond 2 SD: 2008 (z 2.4 Both, 2.5 Male) — see 12.4; Female 2003 (z 2.3,
              single change, no spike pattern — expected about once in 13 by chance).

### 12.3 2004 and 2009 — intervention dummies in the k_t model (Lee & Carter's 1918 method)

- Method:     Δk_t = d + γ_2004·P_2004(t) + γ_2009·P_2009(t) + e_t, with P = +1 in the shock
              year, −1 the year after (a one-year spike in the level of k), OLS, 14 residual df.
              Neighbour interpolation kept as a cross-check.
- Why:        Lee & Carter's treatment of 1918; standard intervention analysis (Box & Tiao
              1975); estimates each shock's size with a standard error; charges the 2 df the
              shock estimates use (interpolation understates σ by √(16/14) ≈ 7%).
- Coding check: γ_s = k_s − (k_(s−1) + k_(s+1))/2 exactly, and drift = mean Δk (asserted);
              an independent statsmodels SARIMAX fit gives identical drift and γ.
- Shock sizes γ (SE): 2004 7.96 (0.74) / 5.50 (1.08) / 11.27 (0.21);
              2009 6.18 (0.74) / 6.13 (1.08) / 6.01 (0.21). All t-ratios ≥ 5.
- Full-window values (now the SENSITIVITY basis, see 12.5): drift −0.635 / −0.664 / −0.513;
              σ 1.045 / 1.524 / 0.290 (interpolation: 0.977 / 1.425 / 0.271).
- Note:       the dummy fits 2004 as a clean spike (leftover in residuals ≈ +0.01), but 2009
              for Both/Male is a spike plus a permanent step down at the end of the war
              (leftover ≈ −2.0 / −2.8 in each of 2009, 2010) — the reason for 12.5.

### 12.4 2008 — age-shape anomaly; kept in the basis, no dummy, all sexes

- Evidence:   2008 deviance misfit 33.7× / 27.6× / 3.9× the median fitted year (next worst
              5.8× / 8.5× / 2.0×). Actual vs fitted 2008 deaths: ages 20–34 +18 to +26% (Both),
              +14 to +17% (Male); ages 0–14 −18 to −26%; 50+ −3 to −8%; Female within ±7%.
              Consistent with war-related young-adult male mortality (cause not provable from
              these data).
- C2 rule:    2008 fails it for every sex (Both: up 2.4 then up again 5.4; Male 2.5 then 2.6;
              Female −1.3) — no up-then-down spike, so no dummy.
- Sensitivity (a_x, b_x also excluding 2008, 15 years): corr(b_x) 0.993 / 0.989 / 1.000;
              drift −0.635→−0.640 / −0.664→−0.685 / −0.513→−0.512; σ 1.045→1.005 /
              1.524→1.524 / 0.290→0.289. Keeping 2008 is harmless.
- Why:        Lee & Carter left age-shape anomalies (young-male mortality, 1960s–80s) in the
              error term; data are scarce. Supersedes the open call in §5a.
- Table:      `results/tables/plc_2008_diagnostic_<sex>.csv`.

### 12.5 Drift and σ — peacetime 2010–2018 (ADOPTED); full window with dummies (SENSITIVITY)

- Adopted:    random walk with drift estimated on the 8 changes 2011–2018:
              drift −0.6462 (SE 0.0909) / −0.6742 (0.1069) / −0.5519 (0.0795);
              σ 0.257 (95% CI 0.170–0.523) / 0.302 (0.200–0.616) / 0.225 (0.149–0.458).
- Why:        the civil war ended in May 2009; every priced policy runs from 2019 under the
              post-war regime. War-era swings are not the ordinary noise of that regime;
              war-type and other catastrophic shocks enter deliberately through the stress
              scenarios — the same logic as 12.3.
- Rejected:   level-shift dummy for the 2010 drop — σ falls (0.709 / 1.055 / 0.290) but the
              drift collapses to −0.373 / −0.288 / −0.488 (−40% to −55%), because the shift
              absorbs the war-end improvement and averages the rest over the flat war years.
- Weakness:   σ from 8 changes is imprecise (CIs above). Even the upper CI is about half the
              full-window σ for Both/Male. Full window reported throughout as sensitivity.
- Consequence (not a reason): 2021 k vs 95% band from 2018, z adopted / full window:
              5.52 / 1.34 (Both), 4.26 / 0.83 (Male), 6.69 / 4.96 (Female). 2019, 2020, 2022,
              2023 inside both bands for every sex (max z 1.55). Whether the static basis
              "covers" COVID therefore depends on the basis and is reported under both.
- Table:      `results/tables/plc_rwd_params_<sex>.csv`.

### 12.6 Time-series model (F3) — random walk with drift retained

- Test:       on the full window with the 2004/2009 pulses, 17 conditional observations,
              compared RW+drift, ARIMA(1,1,0), ARIMA(0,1,1), trend-stationary AR(1)+trend.
- Result:     ΔAICc vs RW: Both +4.02 / +4.01 / +5.54; Male +4.04 / +4.04 / +5.49; RW best by
              AICc and BIC. Female: ARIMA(0,1,1) −0.15 (negligible, MA coefficient at the
              invertibility boundary 1.000 — unreliable), AR(1)+trend +2.42. Extra AR/MA
              coefficients ≈ 0.07–0.17 (p ≥ 0.71). Ljung–Box on RW residuals p ≥ 0.70 (lags
              3, 5). LR AR(1)+trend vs RW 3.52 / 3.58 / 6.65 — below the unit-root (Dickey–
              Fuller type) 5% critical value (~13), so the random walk is not rejected.
- Why RW:     best or tied-best for every sex; no residual autocorrelation; a trend-stationary
              model would cap long-horizon uncertainty, understating risk on long policies;
              mirrors Lee & Carter (AR fitted marginally better, RW chosen). The AR(1)'s
              φ ≈ 0.64 mainly reflects the war hump (k above trend in the war years).
- Scope:      model FORM chosen on the full window (8 points too few to compare models);
              PARAMETERS from 12.5.
- Table:      `results/tables/plc_ts_compare_<sex>.csv`.

### 12.7 DCS cross-check threshold

- Result:     working-age qx gap 6.7–12.0% (above the script's 5% gate); e0 within 0.02–1.09
              years. WPP is 10–35% below DCS at ages 20–29.
- Decision:   reported as "cross-checked", not "verified"; the gate is not used as a pass/fail
              on the basis. The young-adult gap is stated as a limitation (affects young entry
              ages).

### 12.8 Goodness of fit by age — adopted Poisson basis (D2, D4, D5)

- Measure:    per-age R² = 1 − Var(resid)/Var(ln m) over the 16 fitted years, ln m = ln(D/E);
              same measure as §5, so directly comparable. Flag line 0.80.
- Result:     no age below 0.80 for any sex.
              Both:   weakest 1–4 (0.890); working ages 15–64 mean 0.976; 65+ mean 0.941.
              Male:   weakest 1–4 (0.830); 0–14 at 0.83–0.89; working ages 0.978; 65+ mean 0.886
                      (lowest 0.866 at 90–94).
              Female: weakest 95–99 (0.945); working ages 0.986; 65+ mean 0.984.
- Read:       fit is strongest at the working ages that dominate pricing. Male old ages are the
              weakest region that matters for pricing — stated as a limitation.
- Fitted vs actual (D4): `results/diagnostics/plc_fit_vs_actual_<sex>.png`, ages 0, 25–29,
              45–49, 65–69, 85–89, 2001–2023. 2010–2018 tracks closely at every age; 2021 sits well
              above the fitted line at ages 45+; at age 0 the post-2018 decline is faster than
              fitted and the fitted line rises in 2021 only because the single k_t moves all ages
              together — illustrating why COVID is applied as an age-specific shock (§12.1).
- Tables:     `results/tables/plc_r2_age_<sex>.csv`.

### 12.9 Forecast of k(t) — horizon and results (F6, F8)

- Horizon:    2019–2120 (h = 1…102), jump-off k(2018). Chosen to cover whole-life cover from
              age 20 to the closure age for policies issued up to ~2030; longer than needed for
              term products. Materiality of far-future years to be checked in Phase 2 (share of
              APV beyond 50 years).
- Method:     centre = k(2018) + h·drift; SD = √(h·σ² + h²·SE(drift)²); 95% band ± 1.96·SD.
              Both parameter sets (adopted peacetime; sensitivity full window, SE = σ/√17).
- Result:     central paths nearly identical (2120: −71.4 vs −70.3, Both). Adopted bands far
              narrower short/medium term (2028: ±2.4 vs ±8.2, Both). Drift uncertainty's share
              of forecast variance rises from 11% (h=1) to 93% (h=102). Female sensitivity band is
              narrower at long horizons (more precise drift from 17 changes).
- 2021 check: with drift uncertainty included, z = 4.71 / 3.63 / 5.71 (Both / Male / Female):
              still outside the adopted 95% band.
- Limitation: implied improvement exceeds observed 2010–18 improvement at ages 15–29 (male
              ~7–8%/yr implied vs 5.5–6.6% observed); other ages close. To be checked in Stage G
              (G7) and for premium impact in Phase 2; capped improvement as a possible sensitivity.
- Outputs:    `results/tables/plc_k_forecast_<sex>.csv`, `results/diagnostics/plc_k_fan_<sex>.png`.

### 12.10 Forecast qx table — Stage G decisions and results

- Script:     `src/mortality/build_forecast_table.py` (reads the Poisson script's outputs).
- G1 jump-off: actual 2018 single-age rates m = deaths/population (Lee & Miller 2001); fitted
              2018 rates differed from actual by up to 11% at young ages (≈0–1% at 40+).
- G5 single ages: m(x,2018+h) = m(x,2018)·exp(b(x)·(k(2018+h) − k(2018))); b(x) linear between
              abridged-group midpoints; constant-within-group b computed as a check.
- G4 closure: Kannisto logistic fitted to ages 80–99 each year, used for 100–109; q(110) = 1.
- q = 1 − exp(−m). Built for Male and Female, adopted and sensitivity k paths, 2018–2120.
- G7 checks (all pass): q in (0,1]; q falls every year at every age; q rises with age 30–110;
              e0 rises every year; first forecast step ≤ 7.7%. 2018 period e0 73.11 (M) / 79.82 (F)
              vs WPP abridged 73.10 / 79.80. Kannisto join smooth (male q99 0.382, q100 0.395).
- e0 forecast (adopted): male 79.4 (2050), 89.6 (2120); female 84.9 (2050), 92.4 (2120).
- Cohort effect (G6): male age 20, 30-year term from 2019 — P(death in term) 3.1% on the cohort
              diagonal vs 5.8% on the 2019 period column.
- Limitation: very steep young-adult improvement (male q at 20 falls 85% by 2043, 98% by 2068);
              by 2080 young-adult q falls below child q. Linear vs constant-in-group b differs by
              up to 24% in 2043 q at ages 14–15 and 29–30. Planned Phase 2 sensitivity: capped
              young-age improvement and/or b(x) from 2010–2018; report premium impact at young
              entry ages.
- Outputs:    `results/tables/qx_forecast_<sex>_<basis>.csv` (ages 0–110 × 2018–2120),
              `results/tables/qx_cohort_examples_<sex>.csv`, `results/diagnostics/qx_forecast_<sex>.png`.

### 12.11 Saved mortality basis (H1) and the 2001 window start

- Files:      `models/lee_carter_basis_<sex>.npz` (Male, Female) and `_meta.json`, written by
              `src/mortality/basis.py`; loaded in Phase 2 with `load_basis(sex, basis)` and
              `cohort_q(B, age, year, n)`. Contents: a_x, b_x (group and single-age), actual 2018
              single-age rates, k history 2001–2023, forecast k and SD 2019–2120 (adopted and
              sensitivity), q surfaces ages 0–110 × 2018–2120 (both), drift/σ/SE/CI, shock sizes,
              and metadata (every decision with its section here, code commit, SHA-256 of each
              input data file).
- Check:      on save, the file is reloaded; both q surfaces are identical to the Stage G CSVs and
              cohort_q reproduces the G6 examples exactly.
- 2001 start: the window starts in 2001 although WPP data begin in 2000; this is an inherited
              design choice. Tested: starting in 2000 changes b_x by corr 0.9994 (max |diff| ≈ 0.003,
              Male and Female) and does not affect the adopted drift/σ (estimated on 2010–2018).
              Immaterial; kept as is.
- Population mortality: insured-lives α-scaling (0.5, 0.6, 0.7) is applied in Phase 2, not stored
              in the basis.

### 12.12 Validation (Stage I)

- Script:     `src/mortality/validate_basis.py`; outputs in `results/validation/`.
- I1 walk-forward: whole adopted method refitted on 2001–2015 (adopted drift/σ from 2010–2015,
              only 5 changes), forecast 2016–2023 from actual 2015 rates.
              Normal years 2016–18: mean error in m 3.4% (M) / 3.0% (F), e0 error 0.28 / 0.21 yr.
              2021: error 11.6% / 11.4%, e0 error +1.34 / +1.20 yr; male 2021 is the only year
              outside the adopted band (z 3.19). Errors are all in one direction (e0 over-
              forecast): 2010–15 improvement was faster than what followed.
              Female adopted σ (0.19, 5 changes) is too narrow: actual k outside the band in
              normal years 2017, 2019, 2020 — evidence that σ from few peacetime years can
              understate uncertainty; supports reporting all results under both σ values.
- I2 window sensitivity: windows end 2015/2017/2019, start 2000, 2001–2023 with COVID years
              decided by the C2 rule. corr(b) ≥ 0.991 for all. Adopted drift −0.67 to −0.69 (M)
              for all windows except end-2015 (−0.79); e0 2050 (M) 79.4–80.9. In 2001–2023 the
              rule flags 2021 for females (σ 0.21) but not males (2021 z in 1.83 < 2; male σ 0.95).
- The adopted 2001–2018 window reproduces the basis exactly (consistency check).
- I4 reproducibility: full rerun from raw data reproduces every results/tables CSV unchanged;
              basis reload check passes.

### 12.13 Housekeeping (Stage J)

- `fit_lee_carter.py` moved from `src/` to `src/mortality/` (git mv, history kept); earlier
  entries that name `src/fit_lee_carter.py` refer to the old location. Rerun after the move
  reproduces all results/tables CSVs unchanged.
- Protocol: data path and step reference fixed; 2001 window start recorded in §0;
  Steps 8–11 as executed recorded in §14 (Amendment 2), including the single-age method (G5).
- requirements.txt: openpyxl and et_xmlfile pinned; pywinpty kept but marked Windows-only.
- the project notes file: literature folder path corrected to lowercase `docs/literature/`.

## 13. Static baseline (Phase 2) — decision record

- A1 product: n-year level-premium term assurance, S = 1 (reported per LKR 1,000), annual
  premiums in advance, benefit at end of year of death, no lapses/expenses/select period,
  issue 1 January (policy year k = calendar year issue+k). Protocol §1.- A3 interest: flat deterministic i = 9% (pending supervisor approval), sensitivities 6%, 12%
  (α = 0.6, adopted). Evidence: mean 364-day T-bill 2010–2018 = 8.94% (end-year, CBSL), range
  6.01–11.69%; window ends at the 2018 jump-off; 2022 crisis value excluded. Best estimate,
  no prudence margin (consistent with net premium, §4). Environment must credit the same i.
  Protocol §3.
- A4 premium basis: net equivalence-principle premium; no expense, commission, profit or
  contingency loading; no hidden margin in mortality (shock-naive) or interest (best estimate).
  Expected loss under the basis = 0; large-portfolio loss in about half of no-shock outcomes,
  so capital is set from the Stage F loss variance. Protocol §4.
- A5 insured lives: q_ins = α·q_pop, uniform by age and duration, same α for pricing and
  experience; q(110) = 1 kept. α ∈ {0.5, 0.6, 0.7} is an assumed range (no Sri Lankan
  assured-lives data), headline 0.6; α = 1.0 reference row in Phase 2 tables only.
  q- vs force-scaling differ by at most 0.76% on the policy grid. Protocol §5.
- A6 bases: all headline results on both mortality bases, adopted (drift/σ 2010–2018) as
  headline and sensitivity (full window 2001–2018). Same 2018 jump-off; central q differs by
  at most 1.1% (M) / 4.8% (F) on the policy grid. σ differs (M 0.30 vs 1.52) but affects only
  the simulation. Interest and young-age sensitivities on the adopted basis only. Protocol §6.
- A7 protocol locked: Stage A decisions (A1–A6) summarised in protocol §7, failure modes in §8,
  committed before any premium or reserve existed; git tag `phase2-protocol-locked`. Later
  changes go in the protocol's Amendments list with date and reason.
- Supervisor review (30 Oct 2026): Prof. Perera approved Stage A decisions A1–A6, including
  i = 9%, on condition that each is defensible. No values changed; protocol §3 no longer
  pending; open issue #1 resolved. α range evidence (open issue #2) still to be sought.
- B1 mortality input: `src/baseline/mortality_input.py` reads the Phase 1 basis .npz directly
  (NumPy only); exact match to Phase 1 load_basis/cohort_q on all 20 grid diagonals (both
  sexes, both bases); errors instead of truncating off-surface policies; SHA-256 of each basis
  file available for output records. Protocol §9.
- B2 insured cohort mortality: `insured_cohort_q` in `src/baseline/life_functions.py`;
  80 vectors checked against an independent by-label read of the basis .npz; check shown to
  catch a column-instead-of-diagonal error. Protocol §9.
- B3 survival: `survival(q)` in `src/baseline/life_functions.py`; with α = 1 reproduces Phase 1
  qx_cohort_examples (cohort and 2019 period) for 6 policies to 1.8e-15; catches off-by-one
  errors (tested). Protocol §9.
- B4–B6 APVs and net premium: `term_assurance_apv`, `annuity_due_apv`, `net_premium`,
  `price_policy` in `src/baseline/life_functions.py`; vector = independent loop on 240
  combinations; headline P = 2.288 per 1,000 (Male 40/20, adopted, α 0.6, i 9%). Protocol §9.
- B7 engine test suite: `src/baseline/check_life_functions.py` — hand example in exact
  fractions, constant-mortality closed form (P = qv), endowment identity (240 real-basis
  cases, max gap 1.9e-15), zero-interest reduction; reruns B2–B6. Protocol §9.
- B8 equivalence: `expected_loss` and `loss_distribution` added to life_functions.py;
  E[L0] = 0 by formula and by the full loss distribution on 240 real-basis cases (max
  5.6e-17); E[L0] at m·P = (1 − m)·P·ä. Stage B complete. Protocol §9.
- C1 premium grid: `results/tables/static_premium_grid.csv` (100 rows) from
  `src/baseline/static_premium.py`; headline P = 2.288 per 1,000 (Male 40/20, adopted, α 0.6,
  i 9%). Random-k diagnostic P_mc (20,000 paths, seed 20261030): ≤ +0.6% on the adopted basis,
  up to +13% on the male sensitivity basis at 20/30 (open issue #3). `load_k_model` added to
  `mortality_input.py`. Protocol §9.
- C2 premium sanity checks: `src/baseline/check_premium_grid.py`; 8 checks on the C1 grid
  (currency of file, age, sex, α, interest, exact weighted-average bound, bases, prototype)
  all pass; no exceptions. Protocol §9.
- C3 cohort vs period: `results/tables/cohort_vs_period_premium.csv` from
  `src/baseline/cohort_vs_period.py`; period table = actual 2018 rates; period premium is
  comparison only. Period exceeds cohort by 7.5–75% (male), 10–46% (female), narrowing with
  entry age. Protocol §9.
- C4 improvement sensitivity: `results/tables/improvement_sensitivity.csv` from
  `src/baseline/improvement_sensitivity.py`; uses WPP single-age deaths and population
  (2010–2018, ages 15–29) for the observed young-age improvement. A (cap 15–29 at observed):
  ≤ +2.4%; D (all ages fade to an assumed 1.5%/yr over 20 years): up to +14.0% (Male 20/30).
  Open issue #6 resolved. Protocol §9.
- C5 far-future materiality (closes §12.9): share of APV beyond 50 years is 0 for the Phase 2
  grid — last calendar year used 2048, highest age 69; forecast years 2049–2120 and the
  Kannisto closure are unused. Protocol §9.
- C6 figures: `results/figures/premium_by_age_alpha.png`, `premium_cohort_vs_period.png`,
  `premium_improvement_sensitivity.png` from `src/baseline/premium_figures.py` (10-year term
  by age; log scale; values checked against the engine before drawing). Protocol §9.
- C7 frozen static baseline: `models/static_baseline.json` from `src/baseline/freeze_baseline.py`
  (100 premiums, P only; assumptions; SHA-256 of basis files, grid CSV and code). Later phases
  read it only via `static_premium()`, which refuses a changed basis. Tag
  `phase2-baseline-frozen`. Stage C complete. Protocol §9.
- D1 reserves: `results/tables/reserves.csv` (2,000 rows: 100 frozen premiums × durations) from
  `src/baseline/reserves.py`; prospective net premium reserve with the frozen P on the
  locked-in basis; 0V = nV = 0; no negative reserve on the grid. Protocol §9.
- D2 reserve checks: recursion and retrospective formula agree with the D1 prospective reserves
  on all 100 paths (≤ 8.3e-17); prospective ≠ retrospective at 1.01 × P (shown), as theory
  requires. No new output. Protocol §9.
- D3 negative reserves: `results/tables/negative_reserve_scan.csv` (888 of 12,384 scanned
  policies; entry ages 18–27, terms ≤ 15); none on the grid. Decision: environment uses grid
  policies only; liability floored at zero (`liability_reserve`) if an affected policy is
  ever added. Open issue #4 resolved. Protocol §9.
- D4 portfolio cash flows: `results/tables/expected_cashflows.csv` (1,900 rows) from
  `src/baseline/portfolio_cashflows.py`; expected fund = aggregate reserve on all 100 frozen
  premiums; shown for 10,000 policies × LKR 1m (presentation only). Protocol §9.
- D5 (1 Nov 2026): reserve figures `results/figures/reserve_paths_grid.png`, `reserve_by_alpha.png`,
  `reserve_negative_example.png` produced by `src/baseline/reserve_figures.py`; no new external data.
- E1 (1 Nov 2026): `results/tables/static_failure_L_theta.csv` from `src/baseline/static_failure_check.py`;
  θ values 1.08 / 1.48 taken from the motivation evidence (results/motivation/headline_numbers.csv); no new external data.
- E2 (1 Nov 2026): `results/tables/static_failure_channels.csv` from `src/baseline/check_static_failure.py`; derived from the E1 table, no new external data.
- E3 (1 Nov 2026): `results/tables/first_order_bound.csv` and `results/figures/first_order_bound.png` from `src/baseline/first_order_bound.py`; derived from the E1 table, no new external data.
- E4 (1 Nov 2026): `results/tables/shortfall_path.csv` and `results/figures/shortfall_path.png` from `src/baseline/shortfall_path.py`; derived from the frozen baseline and the E1 shock, no new external data.
- F1 (3 Nov 2026): `results/tables/loss_variance.csv`, `portfolio_noise.csv`, `shock_vs_noise.csv` from `src/baseline/loss_distribution.py`; derived from the frozen baseline and the E1 table, no new external data.
- F2 (3 Nov 2026): `results/tables/monte_carlo_check.csv` from `src/baseline/monte_carlo_check.py` (seed 20261103, numpy 2.4.6); simulated, no new external data.
- F3 (3 Nov 2026): `results/tables/ruin_no_shock.csv` and `capital_no_shock.csv` from `src/baseline/ruin_table.py` (seed (20261103, 3), numpy 2.4.6); simulated, no new external data.
- 3 Nov 2026: supervisor-approved Phase 2 decisions and the H1 prediction note recorded in `docs/static_baseline_protocol.md` §10 (no data change).
- G1 (3 Nov 2026): Phase 2 rerun by `src/baseline/run_phase2.py`; all 25 outputs byte-identical; fingerprints in `results/phase2_manifest.sha256`.
- G2 (3 Nov 2026): documentation finished — protocol §11 (departures from the plan), README status and Phase 2 reproduce steps, the project notes file Phase 2 section; no data change.
- G3 (3 Nov 2026): supervisor note added as protocol §12; decisions in §10 approved verbally by Prof. Perera on 3 Nov 2026; no data change.
- G4 (3 Nov 2026): Phase 2 checkpoint, annotated tag `phase2-static-baseline`; final rerun passed; baseline fingerprint recorded in protocol §12.

## 14. Phase 4 stress scenarios — sources and derived inputs (6–7 November 2026)

No new raw data file is added in Phase 4. The scenarios are built from data already logged above
(§§ on UN WPP, DCS and the macro series) and from two cited figures.

**14.1 Solvency II life-catastrophe shock (Easter stress size, B2-a)**
- Publisher: European Union / EIOPA (Solvency II single rulebook)
- Item: Commission Delegated Regulation (EU) 2015/35, Article 143 (life-catastrophe risk
  sub-module): "an instantaneous increase of 0.15 percentage points to the mortality rates"
  (used for the following 12 months)
- Source URL: https://www.eiopa.europa.eu/rulebook/solvency-ii-single-rulebook/article-5763_en
- Accessed: 6 November 2026
- Used for: 15 extra insured deaths per 10,000 policies in 2019 (`p4_easter2019`, `p4_combined`)
- Caveat: a European regulatory calibration, not Sri Lankan; to be replaced before the C6 freeze if
  an IRCSL risk-based-capital catastrophe or pandemic mortality charge is found (protocol B2-a)

**14.1b IRCSL proposed catastrophe charge (same value, Sri Lankan source)**
- Publisher: RBC Task Force, report to the Insurance Regulatory Commission of Sri Lanka (IRCSL)
- Item: "Outcomes of Industry Consultation on proposed RBC refinements by RBC Task Force"
  (21 July 2025), Section 5 "Introduction of catastrophe risk charge for long term insurance
  business": "1.5 per 1000 life insured … applied as an absolute increase of 0.15% in the annual
  mortality rate over the next 12 months"; states the 2015 RBC Rules have no catastrophe charge for
  long-term business
- Source URL: https://ircsl.gov.lk/bfd_download/public-consultation-revision-to-solvency-margin-risk-based-capital-rules-2015
- Accessed: 7 November 2026
- Status: a proposal at the date of the document; adoption to be confirmed
- Used for: confirms the 15 per 10,000 Easter stress (14.1); no file changed

**14.2 Easter Sunday attacks death toll (population-rate calculation only)**
- Item: official toll revised from 359 to 253 on 25 April 2019 (Deputy Defence Minister), as
  reported by Dawn, 26 April 2019; later reports often cite about 269
- Source URL: https://www.dawn.com/news/1478528
- Accessed: 6 November 2026
- Used for: the scenario note only (about 0.12 deaths per 10,000 population, which rounds to 0 at
  N = 10,000); not an input to any file

**14.3 Derived Phase 4 tables and files (no new external data)**
- B1 (6 Nov 2026): `results/tables/p4_theta_pop.csv`, `results/figures/p4_theta_pop.png` from
  `src/stress_tests/theta_engine.py` — WPP 2024 male deaths and population (§ UN WPP) against the
  frozen adopted basis; DCS registered deaths 2015–2023 (Exhibit A table and the DCS 2019–2025
  workbook, 2022–2023 provisional) as a cross-check.
- B7/B8 (7 Nov 2026): `data/stress_scenarios/*.json` (13 files) and
  `results/tables/p4_scenario_summary.csv` from `src/stress_tests/write_scenarios.py`; inputs are
  the B1 table, the frozen basis (fast-improvement dk path), the macro CSV (actual 2019–2023, then
  the 2001–2018 means) and 14.1.
- Amendment 1 (7 Nov 2026): `p4_crisis2022` and `p4_crisis2022_rt` use the DCS registered-death
  ratios 2022–2023 (B1 table, column dcs_ratio; DCS 2019–2025 workbook, provisional) instead of the
  WPP book-age values (protocol §12).
