# Static Baseline — Pricing and Reserving Protocol (Phase 2)

**Scope:** price and reserve the static insurer on the frozen Phase 1 mortality basis
(`models/lee_carter_basis_<sex>.npz`, loaded only via `load_basis` / `cohort_q`).
No mortality refitting. Decisions below are fixed before any premium is computed.

---

## 1 · Product definition (A1)

| Item | Definition |
|---|---|
| Contract | n-year term assurance, single life, priced separately by sex |
| Sum assured | S = 1 in code; premiums reported per LKR 1,000 sum assured |
| Premiums | Level annual net premium P, payable at the start of each policy year k = 0, …, n−1 while the life is alive |
| Benefit | S payable at the end of the policy year of death, if death occurs within the term |
| Decrements | Death only — no lapses, no surrender value |
| Expenses / margins | None (net premium basis; see §4) |
| Underwriting | No select period; insured mortality = α × population mortality (see §5) |
| Timing | Issue on 1 January of the issue year; policy year k coincides with calendar year (issue year + k), and the life is aged x + k throughout it |

**Why this product.** Term assurance is pure mortality risk, so a mortality shock reaches
the insurer's result directly, without the savings element of an endowment diluting it.
It is the contract for which the Static-Failure Proposition is stated, so the numerical
check in Stage E uses exactly the theorem's setting. Annual premiums and end-of-year
benefits match the annual time step of the RL environment and avoid fractional-age
assumptions (UDD, claims acceleration). Lapses and a second product line are excluded
by the research plan's scope rules.

**Stated approximation.** The basis q(x, t) is a period rate for age x last birthday in
calendar year t. Applying it to a life aged exactly x on 1 January treats the Lexis
age–period square as the cohort's path through that year. This is standard practice and
is noted, not corrected.

**Consequence for later steps.** With issue on 1 January of year y, the policy-year-k
mortality rate is q(x + k, y + k): the cohort diagonal returned by `cohort_q(B, x, y, n)`.

## 2 · Representative policies and issue date (A2)

| Item | Definition |
|---|---|
| Policy grid (x, n) | (20, 30), (30, 20), (40, 20), (50, 15), (60, 10) |
| Sexes | Male and Female, priced separately |
| Headline policy | Male, entry age 40, term 20 |
| Issue date | 1 January 2019 |
| Coverage | Maturity ages 50–70; calendar years 2019–2048 |

**Why 2019.** The basis is shock-naive and ends at the 2018 jump-off. A policy issued on
1 January 2019 is priced with no information after 2018, and the three study shocks then
fall inside every term: Easter 2019 (policy year 0), COVID 2020–21 (years 1–2), the 2022
crisis (year 3). This is the "priced before the shock, locked in during it" situation the
Static-Failure Proposition describes.

**Why this grid.** Young entries (20/30, 30/20) carry the steep young-adult improvement
flagged in Phase 1 (provenance §12.10) and are needed for its sensitivity; older entries
(50/15, 60/10) sit where COVID mortality was concentrated; 40/20 is the central case. The
grid contains the Phase 1 cohort examples (20/30, 40/20, 60/10), so results are comparable
across phases.

**Why maturity by age 70.** All grid ages lie in 0–99, where the surface is built from
observed 2018 single-age rates; no grid policy uses the Kannisto closure (ages 100+).

**Check.** For every grid point and both sexes, `cohort_q` returns n values, all strictly
inside (0, 1), and each value equals the surface entry at (age x + k, year 2019 + k).

**Observed (A2 run).** For the 20/30 policy, q falls in the early policy years (male
years 2–8, female years 4–8) before rising, because young-adult improvement outpaces
ageing (provenance §12.10). Policies entering at age 30+ have q rising every year.
Relevant to C4 and D3.