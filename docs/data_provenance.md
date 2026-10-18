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
