# Motivation Evidence — Within-Cycle Mortality Shocks (Sri Lanka)

*Supporting note for the dissertation introduction and panel response. All figures
are observed, from official sources, and reproduced in this repository at
`src/motivation/` (outputs in `results/motivation/`). Every number is traceable to
the data-source list at the end. Written to establish that the problem is real —
not to claim the proposed method solves it.*

---

## The claim

> A sudden, unforeseen shock can move population mortality sharply upward **within a
> single review cycle** — fast enough and far enough that a periodic, judgement-based
> repricing cannot track it while it unfolds. Sri Lanka's 2021 COVID (Delta) wave is a
> clear instance: all-cause mortality sat near its historical trend through 2020, then
> the crude death rate rose about **10% over the pre-pandemic year** (22.6% over the
> suppressed 2020 level), with the increase **compressed into roughly one quarter**.
> The reported magnitude is a conservative floor.

This is an **existence** claim ("this can happen"), so one clean, observed instance
settles it. It is deliberately *not* a claim about how often such shocks occur.

**What it establishes:** shocks of material magnitude occur on sub-annual timescales;
a periodic review has, by construction, a latency of up to its full cycle length;
therefore a within-cycle mispricing window demonstrably exists in principle.

**What it does not establish:** that a dynamic pricing system outperforms static
pricing under such shocks (that is the open empirical question the dissertation tests,
not an assumption); that any individual insurer's book actually incurred a loss (no
assured-lives or insurer-experience data exist for Sri Lanka); or anything about the
frequency of shocks.

---

## Exhibit A — Magnitude: all-cause mortality broke trend in 2021

*Reproduced by `src/motivation/exhibit_a_magnitude.py` → `results/motivation/exhibit_a_cdr.csv`, `exhibit_a_cdr.png`*

Crude death rate, from DCS registered deaths over DCS mid-year population (both
Registrar-General-sourced, so numerator and denominator are internally consistent):

| Year | All-cause deaths | Mid-year pop (000) | CDR /1,000 |
|------|-----------------:|-------------------:|-----------:|
| 2015 | 132,011 | 20,970 | 6.295 |
| 2016 | 130,912 | 21,209 | 6.172 |
| 2017 | 140,357 | 21,453 | 6.543 |
| 2018 | 139,498 | 21,670 | 6.437 |
| 2019 | 146,397 | 21,803 | 6.715 |
| 2020 | 132,371 | 21,919 | **6.039** |
| 2021 | **163,990** | 22,156 | **7.402** |

*(2020/2021 deaths per the DCS 2019–2025 vintage, adopted as the more current
revision — see caveats.)*

The rate falls to 6.039 in 2020, then jumps to 7.402 in 2021 — **+22.6% year-on-year**,
and **+10.2% over pre-pandemic 2019**. Because population moves under 1% a year, the
count and rate tell the same story: this is a genuine mortality-*rate* change, not a
denominator artefact.

Crucially, this is **all-cause** mortality, which closes the obvious objection that a
COVID spike might have been offset by declines in other deaths. Deaths *did* fall in
2020 (near-zero COVID mortality plus lockdown suppression of road and other deaths),
and 2021 rose sharply anyway. Net mortality increased.

Fitting a linear trend on the pre-pandemic 2015–2019 CDR and projecting to 2021 gives
an expected CDR of **6.874** against the actual **7.402** — a mortality multiplier

- **θ ≈ 1.077** (actual ÷ 2015–2019 trend projection)
- **θ ≈ 1.102** (actual ÷ pre-pandemic 2019)

equivalent to roughly **11,700 excess all-cause deaths** over the trend-expected count
in 2021 alone.

---

## Exhibit B — Speed: the shock was compressed into ~one quarter

*Reproduced by `src/motivation/exhibit_b_speed.py` → `results/motivation/exhibit_b_weekly.csv`, `exhibit_b_monthly.csv`, `exhibit_b_monthly.png`*

The annual θ of ~1.08 **understates** the within-cycle shock, because the excess deaths
were concentrated in a short window rather than spread across the year. Confirmed
COVID-19 deaths (OWID, mirroring Ministry of Health reporting) show:

- **2021 confirmed COVID deaths: 14,693**; 2020: **191** (near-zero — see Exhibit C)
- **Peak week ending 29 August 2021: 1,409** confirmed deaths
- **August–October 2021 held 66.0%** of the year's confirmed COVID deaths

Against a trend-baseline of roughly 2,919 all-cause deaths/week, the peak week's
confirmed-COVID addition implies a peak-week **all-cause multiplier floor of θ ≈ 1.48**
— **this is a confirmed-death floor, so the true peak was higher.**

This is the quantified core of the claim: **a periodic annual review perceives a
diluted θ ≈ 1.08, while the intra-year reality peaked near θ ≈ 1.48** — roughly a
1.4× understatement. Annual aggregation — the resolution at which current reviews
operate — smooths a sharp, claims-generating spike into a mild-looking bump. That gap
between the annual and the intra-year picture is the window a sub-annual dynamic
mechanism is intended to address.

**Independent Sri Lankan cross-check:** the OWID series was validated against the
WHO–Sri Lanka situation report (30 Sep 2021, Ministry of Health / Epidemiology Unit
data). Clean 7-day increments of the sitrep's cumulative-death table match the OWID
weekly sums exactly (1,365 / 1,156 / 829 / 555 deaths) — **cross-check PASS**. The
sitrep also gives the true single-day peak: **216 deaths on 30 August 2021** (7-day
moving average 204) — cited here since OWID's current vintage is weekly-resolution
and cannot itself resolve a daily figure.

---

## Exhibit C — Unforeseeability: no signal at the prior review

A reviewer standing at the end of 2020 had essentially no mortality signal to act on:
confirmed COVID deaths totalled just **191** for the whole of 2020, against roughly
132,000 total all-cause deaths that year. Nothing in the pre-2021 data foreshadowed
the ~15,000 confirmed COVID deaths that arrived in 2021. This is the defining feature
of a shock rather than a trend — a static premium set at the last review was, by
construction, priced on information that gave no warning of what followed.

---

## Cross-check (two independent sources agree)

The net all-cause excess over trend in 2021 is about **+11,700 deaths**, while the
Epidemiology Unit's confirmed third-wave COVID deaths total **14,375** (full-year
confirmed total 14,979). These are the same order of magnitude, so civil registration
and disease surveillance — two independent systems — corroborate each other. That the
all-cause excess is *smaller* than confirmed COVID deaths indicates some offsetting
decline in other causes, which is exactly why the argument is built on all-cause
mortality rather than COVID counts.

---

## Limitations (stated up front)

- **Existence, not frequency.** One instance proves the shock *can* occur within a
  cycle; it says nothing about how often.
- **Population, not insured lives.** Population mortality is a proxy for insured-lives
  mortality; the dissertation carries this through a sensitivity analysis on the
  insured-lives proxy (α ∈ {0.5, 0.6, 0.7}).
- **Old-age concentration.** COVID mortality skews to older ages, so a working-age term
  book would see a damped version of this population signal. The same old-age
  concentration is why the shock is real yet appears diluted in a single-index
  Lee–Carter period effect (kₜ) — the scalar index underweights an age-concentrated
  shock (cf. Robben, Antonio & Devriendt, 2022). This is a property of the data and the
  mortality model, not of dynamic-vs-static pricing.
- **Speed evidence is a floor.** No observed monthly all-cause deaths are published for
  Sri Lanka, so the within-cycle timing uses confirmed COVID deaths, which undercount
  true excess. The direction of the error favours the claim.
- **Data vintage.** DCS revised 2020–2021 figures between publication vintages
  (2020: 132,431→132,371; 2021: 163,936→163,990). The newer (2019–2025) vintage is
  adopted throughout as the more current DCS revision; the difference is immaterial to
  the conclusion (θ changes only in the third decimal place).
- **Provisional / registration timing.** 2020–2021 figures are recorded by year of
  registration; some lockdown-delayed 2020 deaths may sit in 2021. The magnitude far
  exceeds any plausible timing artefact.
- **Population estimates.** DCS mid-year estimates are projected from the 2012 census
  and are mildly overstated before the 2024 census; this affects CDR *levels* slightly
  but not the year-on-year jump.
- **Population level.** This establishes that the mortality environment produces
  within-cycle shocks; it does not, and cannot, demonstrate a loss on any specific
  insurer's book.

---

## Data sources

- **Annual all-cause deaths** — DCS, *Number of Births, Deaths and Marriages
  registered by District*, 2000–2023 vintage (2015–2018) and 2019–2025 vintage
  (2019–2021). https://www.statistics.gov.lk/VitalStatistics/StaticalInformation
- **Mid-year population, 2014–2024** — DCS / Registrar General's Department.
  https://www.statistics.gov.lk/Resource/en/Population/Vital_Statistics/Mid-year_population_by_age_group_and_sex_2024.pdf
- **Confirmed COVID-19 deaths (OWID)** — Our World in Data, cases_deaths/new_deaths.csv.
  https://github.com/owid/covid-19-data
- **WHO–Sri Lanka COVID-19 Situation Report, 30 September 2021** (MoH / Epidemiology
  Unit data) — https://cdn.who.int/media/docs/default-source/searo/sri-lanka/sitrep_30-sep.pdf
- **Epidemiology Unit COVID-19 summary, 31 December 2021** (wave totals, CFR, age
  distribution) — https://www.epid.gov.lk
- **Regional context** (Sri Lanka lowest of five South Asian countries on modelled
  excess per capita) — Kundu et al., *PLOS Global Public Health*, 2023.
  https://journals.plos.org/globalpublichealth/article?id=10.1371%2Fjournal.pgph.0002063
- **Crude-death-rate cross-checks** — CEIC (DCS mirror); World Bank
  (SP.DYN.CDRT.IN, Sri Lanka).

Full provenance, including access dates and repo paths, is logged in
`docs/data_provenance.md`, sections 6–10.
