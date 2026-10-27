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