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

## 3 · Interest rate (A3)

| Item | Definition |
|---|---|
| Rate | Flat annual effective rate i, deterministic; v = 1/(1+i), d = i/(1+i) |
| Central | i = 9% |
| Sensitivities | i = 6% and 12% (α = 0.6, adopted basis only) |
| Evidence | Mean end-year 364-day T-bill yield 2010–2018 = 8.94% (range 6.01–11.69%), from `data/raw/cbsl/cbsl_macro_annual_2000_2023.csv` |

**Why flat and deterministic.** Holding interest fixed isolates the mortality channel, which
is the subject of the study and of the Static-Failure Proposition (it shocks q, not i).
Whether the RL environment later uses a stochastic rate is a separate decision.

**Why this evidence window.** 2010–2018 matches the peacetime window used for drift and σ and
ends at the basis jump-off, so no information after the 1 January 2019 issue date enters the
pricing rate. The 2022 crisis value (29.27%) is excluded by construction.

**Why 9%.** The static premium is a net, best-estimate premium with no margins (§4). A
pricing rate below the expected yield would be a hidden margin that partly pre-funds the
shock and biases the comparison toward the static insurer. The central rate is therefore
the 2010–2018 mean T-bill yield (8.94%), rounded to 9%. The sensitivities (6%, 12%) span
the window's observed range (6.01–11.69%).

**Rule carried to the environment.** The RL environment must credit the same rate i on the
insurer's fund, so that the expected loss under the basis is exactly zero.

## 4 · Premium basis (A4)

| Item | Definition |
|---|---|
| Basis | Net premium: P = S · A¹ₓ:ₙ / äₓ:ₙ, so EPV(premiums) = EPV(benefits) on the basis |
| Loadings | None — no expenses, commission, profit loading or contingency margin |
| Hidden margins | None — mortality basis is shock-naive (Phase 1), interest is best estimate (§3) |
| Check | \|S·A¹ − P·ä\| < 1e-12 for every policy (B8) |

**Why net.** The Static-Failure Proposition is stated for the net equivalence-principle
premium, so the empirical baseline must be the same object. Any loading is a cushion that
absorbs part of the shock: the measured static failure would then depend on an arbitrary
margin rather than on mortality. Net pricing also gives the RL action a clean meaning:
action 1.0 is the fair best-estimate premium.

**Consequence.** Under the basis the expected loss is exactly zero, so for a large portfolio
a loss occurs in about half of outcomes even with no shock (a single 40/20 policy makes a loss
only if the life dies in the term). Insolvency in the environment must reflect the shock, not
claim noise: Stage F computes the loss variance, and starting capital is set from it in the
environment phase.

**Limitation.** Market premiums in Sri Lanka are gross (expenses, commission, profit). These
net premiums are a modelling benchmark and are not compared with market rates.

## 5 · Insured-lives mortality (A5)

| Item | Definition |
|---|---|
| Rule | q_ins(x, t) = α · q_pop(x, t), applied to the cohort vector; q = 1 at age 110 kept unscaled |
| Values | α ∈ {0.5, 0.6, 0.7} (pricing, PPO training, stress tests); headline α = 0.6 |
| Reference | α = 1.0 (population mortality as-is), Phase 2 tables only — no PPO agent |
| Scope | One α for all ages and durations; the same α for pricing and simulated experience |
| Code | `insured_q(q_pop, alpha)` in `src/baseline/assumptions.py` — the only place α is applied |

**Why α < 1.** Insured lives have lower mortality than the general population (underwriting,
higher incomes, fewer smokers). There is no Sri Lankan assured-lives table (IRCSL began one in
2026), so the ratio cannot be estimated.

**Why 0.5–0.7.** This is an assumed range in the absence of Sri Lankan assured-lives data, not
an estimate. It is treated as a sensitivity, not a calibration. α = 1.0 is reported as a
reference because it needs no assumption and is the upper bound.

**Decision 1 — scale q, not the force of mortality.** Scaling the force gives
q_ins = 1 − (1 − q)^α. On the policy grid the two differ by at most 0.76% (oldest ages), so the
choice does not affect results. Scaling q matches the research plan and keeps shocks
multiplicative: shocked insured mortality is θ·α·q, and the order of θ and α does not matter.

**Decision 2 — one α for all ages and durations.** Real insured mortality has a select period
and an insured/population ratio that varies with age. Neither can be calibrated without
assured-lives data, so a uniform α is used and the limitation is stated.

**Decision 3 — same α for pricing and experience.** The only error the static insurer faces is
the mortality shock θ, which is the research question. Mis-estimating the insured level
(pricing at one α, experiencing another) is a different question, left as future work.

**What α does and does not change.** α scales the level of mortality, not the relative shock:
a 20% shock is 20% at every α, and the sign of the static loss does not depend on α. α changes
premium levels (roughly proportional) and the size of claim noise relative to the shock
(lower α means fewer deaths and relatively more noise). This is why three values are tested.

**Limitations.** No select effect; constant insured/population ratio by age; a constant α
implies insured mortality improves at the population rate, which need not hold (Browne 2015
found Australian insured-lives mortality improved less than population mortality, 1996–2006).

## 6 · Mortality bases (A6)

| Item | Definition |
|---|---|
| Adopted basis | Drift and σ of k(t) from peacetime 2010–2018 (headline) |
| Sensitivity basis | Drift and σ from the full window 2001–2018 with 2004/2009 dummies |
| Rule | Every headline premium and reserve is computed on both bases |
| Scope of sensitivities | Interest (§3) and the young-age improvement test (C4) run on the adopted basis only |

**Why both.** The Phase 1 walk-forward (provenance §12.12) showed that σ estimated from only
five peacetime changes was too narrow for females, so all results are reported under both
bases. Showing both costs little and answers the examiner question in advance.

**Evidence (A6 run).** Both bases start from the same actual 2018 rates. Along the policy
diagonals the central q differs by at most 1.1% (male) and 4.8% (female; largest at entry age
20, falling to 1.2% at age 60). The static premium therefore depends very little on the basis.

**What differs materially: σ.** Male σ is 0.30 (adopted) against 1.52 (sensitivity), the
latter inflated by the war-era years (provenance §12.5). Static premiums use only the central
path, so this does not affect Phase 2; it will matter when the environment draws random
mortality paths.

**Checks.** The two surfaces must share the 2018 jump-off and must not be identical (a guard
against loading the same basis twice). The check stops if the bases differ by more than 10%
in q on any policy diagonal.

**Open issue — central path vs expected mortality.** Premiums are priced on the central
k path. When k is random, expected q exceeds q at the central path by about
exp(½·b(x)²·Var(k)) (Jensen). On the adopted basis this is ≤ 1% on the grid; on the male
sensitivity basis (σ = 1.52) it reaches 20% late in the 20/30 policy (2.8% for 40/20).
If the environment simulates random k paths, the static premium must be priced on the same
mortality expectation the simulation generates (same rule as interest, §3); otherwise the
static insurer shows losses with no shock. To be decided before the environment phase; the
grid in C1 will report both central-path and expected-q premiums for the sensitivity basis.

## 7 · Decision summary and status (A7)

**Status:** Stage A decisions locked on 30 October 2026, before any premium or reserve was
computed (git tag `phase2-protocol-locked`). Any later change is recorded below as an
amendment with its date, reason and the commit that made it; earlier text is kept.

| Step | Decision | Check in `assumptions.py` |
|---|---|---|
| A1 | n-year level-premium term assurance, S = 1, premiums in advance, benefit at end of year of death, no lapses, issue 1 January | `check_assumptions` |
| A2 | Grid (20,30), (30,20), (40,20), (50,15), (60,10), both sexes; headline Male 40/20; issue 1 Jan 2019 | `check_policy_grid` |
| A3 | Flat i = 9% (best estimate, 2010–18 T-bill mean), sensitivities 6% and 12% | `check_interest` |
| A4 | Net premium, no loadings or margins | `check_premium_basis` |
| A5 | q_ins = α·q, uniform, same α for pricing and experience; α ∈ {0.5, 0.6, 0.7}, headline 0.6; α = 1.0 reference row | `check_alpha` |
| A6 | Both bases; adopted is headline | `check_bases` |

**Open issues (to settle at the stage shown).**

| # | Issue | Settle at |
|---|---|---|
| 1 | Central interest rate 9% — supervisor approval | **Resolved 30 Oct 2026** (see Supervisor review) |
| 2 | α range 0.5–0.7 has no external source — look for UK assured-lives comparisons or practitioner evidence | Before Phase 3 training |
| 3 | Central-path vs expected-q premium on the sensitivity basis (§6) | Before the environment phase |
| 4 | Negative reserves at young entry ages: floor rule for the environment's liability | D3 |
| 5 | Starting capital and portfolio size | Stage F, decided in the environment phase |
| 6 | Method for the young-age improvement sensitivity | C4 |

**Supervisor review.** 30 October 2026 — Prof. Perera approved the Stage A decisions (A1–A6),
on condition that each can be defended. No values changed. The least-supported decision is
the α range (open issue #2); the evidence search there remains open.

**Amendments.** None yet.

## 8 · Common failure modes (check before trusting any number)

1. **Columns instead of diagonals.** Pricing must read q(x + k, 2019 + k) via `cohort_q`, never the 2019 column.
2. **Off-by-one discounting.** Benefits at end of year use v^(k+1); premiums in advance use v^k.
3. **α applied twice, or outside `insured_q`.** α is applied in exactly one function.
4. **Shock applied to population q.** Shocked insured mortality is θ·α·q; both multipliers must be present.
5. **Reserves on a new basis.** The static insurer reserves on the basis locked in at issue, not a basis re-read at the valuation date.
6. **Information after 2018.** No mortality, interest or other data from 2019 onward enters the pricing basis.
7. **Changing an assumption after seeing a result** without an entry in the Amendments list.

## 9 · Implementation notes (Stage B)

**B1 — mortality input (`src/baseline/mortality_input.py`).** The only way Phase 2 reads the
Phase 1 basis. It loads `models/lee_carter_basis_<sex>.npz` directly with NumPy (no
statsmodels or pandas, so scripts start quickly) and never refits anything.
`cohort_q(S, age, year, n)` returns exactly n values along the cohort diagonal and raises an
error if a policy runs off the surface; Phase 1's `cohort_q` silently returns fewer values in
that case. `basis_sha256(sex)` fingerprints the basis file so every output can record which
basis produced it (C7). Check: identical to Phase 1 `load_basis` / `cohort_q` for both sexes,
both bases and all 10 grid policies (20 diagonals). Further Phase 2 files are created at the
step that first uses them, not as empty placeholders.

**B2 — insured cohort mortality (`src/baseline/life_functions.py`).**
`insured_cohort_q(sex, basis, x, n, alpha)` returns q_k = α · q_pop(x + k, 2019 + k) for
k = 0, …, n − 1, combining the B1 loader (diagonal) with `insured_q` (α, §5). Check: 80
vectors (2 sexes × 2 bases × α ∈ {0.5, 0.6, 0.7, 1.0} × 5 policies) equal α × the surface
entries read independently from the .npz by age and year label; α = 1 returns population q
exactly. The check fails if the 2019 column is read instead of the diagonal (tested).
Headline (Male 40/20, adopted, α = 0.6): q₀ = 0.00144 at age 40 in 2019, q₁₉ = 0.00611 at
age 59 in 2038.

**B3 — survival (`survival(q)` in `life_functions.py`).** Returns ₖpₓ for k = 0, …, n
(n + 1 values): ₀pₓ = 1, ₖ₊₁pₓ = ₖpₓ(1 − q_k). Check: for all 80 combinations the vector
starts at 1, has n + 1 values, strictly decreases and has ratio 1 − q_k; with α = 1 on the
adopted basis, 1 − ₙpₓ reproduces Phase 1's `qx_cohort_examples_<sex>.csv` (cohort and 2019
period column) for 20/30, 40/20 and 60/10, both sexes, to < 1e-12 (observed 1.8e-15). The
check fails if p[0] = 1 is omitted or the last year is dropped (tested). Headline (Male
40/20, adopted, α = 0.6): ₂₀p₄₀ = 0.93948, probability of death in term 0.06052.

**B4–B6 — APVs and net premium (`life_functions.py`).**
`term_assurance_apv(q, i)` = Σ v^(k+1)·ₖpₓ·q_k (benefit at end of year of death);
`annuity_due_apv(q, i)` = Σ v^k·ₖpₓ (premiums in advance); `net_premium(q, i)` = S·A¹/ä;
`price_policy(...)` wraps them for one policy. Check: for 240 combinations (2 sexes × 2
bases × 4 α × 5 policies × 3 rates) the vector formulas equal an independent year-by-year
loop to < 1e-14; 0 < A¹ < 1 − ₙpₓ; 1 < ä < n; P > 0; a higher i lowers A¹ and ä. The check
fails if the benefit is discounted with v^k instead of v^(k+1) (tested). Headline (Male
40/20, adopted, α = 0.6, i = 9%): A¹ = 0.022446, ä = 9.809052, P = 2.288 per 1,000 sum
assured — matching an independent prototype computed before the engine was written.

**B7 — closed-form and identity checks (`src/baseline/check_life_functions.py`).** The
engine's test suite; rerun after any change to `life_functions.py`. Four exact checks that do
not depend on the Sri Lankan basis: (1) a 2-year hand example in exact fractions
(A¹ = 29/121, ä = 20/11, P = 29/220); (2) constant mortality gives P = q·v exactly
(64 cases); (3) endowment identity A¹ + vⁿ·ₙpₓ = 1 − d·ä on the real basis (240 cases, max
gap 1.9e-15); (4) at i = 0, A¹ = 1 − ₙpₓ and ä = Σ ₖpₓ (80 cases). The script then reruns
the B2–B6 checks. Discounting the premium annuity with v^(k+1) instead of v^k is caught by
checks 1–3 (tested).

**B8 — equivalence principle (`expected_loss`, `loss_distribution` in `life_functions.py`;
check in `check_life_functions.py`).** E[L₀] = S·A¹ − P·ä = 0 at the net premium, checked two
independent ways on 240 real-basis cases: by the formula, and as the mean of the full loss
distribution (death in year K with probability ₖpₓ·q_K, K + 1 premiums paid; survival with
probability ₙpₓ; probabilities sum to 1). Max |E[L₀]| = 5.6e-17 (< 1e-12). Charging m·P gives
E[L₀] = (1 − m)·P·ä exactly, so the RL action m = 1 is the fair premium. The check fails if
the premium for the year of death is omitted (tested). Headline Male 40/20: loss +0.9151 on
death in year 0, +0.1557 in year 19, −0.0228 on survival; P(loss > 0) = 0.0605, equal to the
probability of death within the term (B3), as stated in §4. `expected_loss` with a fixed P
and shocked q is L(θ) for Stage E; `loss_distribution` feeds the variance in Stage F.

**C1 — premium grid (`src/baseline/static_premium.py` → `results/tables/static_premium_grid.csv`).**
100 rows: 80 at i = 9% (2 sexes × 2 bases × α ∈ {0.5, 0.6, 0.7, 1.0} × 5 policies) and 20
interest-sensitivity rows (α = 0.6, adopted, i = 6%, 12%). P is the net premium on the central
k path — the static baseline. For open issue #3 each row also has P_mc = E[S·A¹]/E[ä] over
20,000 simulated k paths per sex and basis (random walk with drift and drift uncertainty, as
in Phase 1; seed 20261030), reported as mc_ratio = P_mc / P with a batch-means standard error.
P_mc is a diagnostic, not the baseline. `load_k_model` (added to `mortality_input.py`) rebuilds
the saved surface exactly (< 1e-14). Checks: 100 unique complete rows; E[L₀] = 0 on every row;
zero-noise P_mc equals P exactly; simulated E[exp(b·Δk)] matches the lognormal mean within 4
s.e. (a doubled σ fails at 41 s.e., tested); rerun gives a byte-identical CSV.
Headline (Male 40/20, adopted, α 0.6, i 9%): P = 2.288 per 1,000.
**Open issue #3 result:** mc_ratio ≤ 1.006 on the adopted basis (both sexes, all grid
policies); on the male sensitivity basis 1.130 (20/30), 1.048 (30/20), 1.020 (40/20),
1.008 (50/15), 1.004 (60/10); female sensitivity ≤ 1.004. Consequence for the environment
phase: if random k paths are simulated with the male sensitivity σ, the static premium must
be priced on the matching expected mortality (P_mc), or young-male results are biased
against the static insurer by up to 13%.

**C2 — premium sanity checks (`src/baseline/check_premium_grid.py`).** Reads the C1 CSV and
checks: (1) every premium equals a fresh calculation (a stale or altered file fails, tested);
(2) P rises with entry age, on the grid and for a fixed 10-year term (Male, adopted, α 0.6:
0.287, 0.625, 1.717, 4.446, 11.299 per 1,000 at ages 20–60); (3) male P > female P at all 40
points, female/male 0.38–0.54; (4) P rises with α, P(0.7)/P(0.5) = 1.396–1.400 — slightly
below 1.4 because a higher α lowers survival into the later, higher-mortality years;
(5) P falls as i rises, 9% → 6% raises P by 4.6–15.2% (largest for the longest term);
(6) exact bound v·min(q) ≤ P ≤ v·max(q) on all 100 rows, because P = v × the weighted average
of q with weights vᵏ·ₖpₓ; (7) adopted and sensitivity premiums differ by at most 2.59%
(Female 20/30); (8) Male 40/20 at i = 8% reproduces the pre-engine prototype (2.361 and 3.918
per 1,000 at α 0.6 and 1.0). All pass; no exceptions to explain.

**C3 — cohort versus period premium (`src/baseline/cohort_vs_period.py` →
`results/tables/cohort_vs_period_premium.csv`).** Decisions (31 Oct 2026): the period table is
the actual 2018 rates (the last observed table before issue); the period premium is a
comparison only — the cohort premium remains the only static baseline (§7 unchanged).
Result (α 0.6, adopted, i 9%): the period premium exceeds the cohort premium by 75% (Male
20/30), 38%, 23% (Male 40/20), 13%, 7.5% (Male 60/10); female 46%, 28%, 25%, 16%, 10%. The
gap narrows with entry age and barely depends on α (≤ 0.11% between α 0.5 and 0.7). Checks:
period q equals the 2018 column read by label; cohort premiums equal C1; period > cohort for
all policies; gap narrows with age.
**Interpretation.** The static baseline relies heavily on projected improvement, most of all
for young men (partly the steep young-adult improvement of Phase 1 — tested in C4). Sri
Lankan insurers price with imported tables and do not project improvement, so the baseline
is a best-practice static insurer — the cheapest defensible static premium and so the least
protected against a shock. The dynamic-versus-static comparison is therefore against the
strongest-form static pricing, not a weakened one; this is stated as a scope note, and
unprojected practice is discussed as a limitation rather than modelled.

**C4 — improvement sensitivity (`src/baseline/improvement_sensitivity.py` →
`results/tables/improvement_sensitivity.csv`).** Decision (31 Oct 2026): methods A and D.
The basis assumes yearly improvement r(x) = 1 − exp(b(x)·drift) at each age for the whole
term. **A** caps r(x) at ages 15–29 at the rate observed in 2010–18 (log-linear fit of WPP
deaths ÷ population by single age). Basis 6.0–7.7% vs observed 4.6–6.7% (male); 3.4–4.3% vs
2.6–4.9% (female). **D** moves r(x) at every age linearly to an assumed long-term 1.5% a year
over 20 years. Surfaces are rebuilt as m(x, 2018+h) = m₂₀₁₈(x)·Π(1 − r); the adopted basis is
unchanged. Result (α 0.6, adopted, i 9%): A changes P by +2.4% (Male 20/30), +1.7% (Female
20/30), and exactly 0 for entry ages 30+; D changes P by +14.0% (Male 20/30), +5.2% (Male
30/20), +1.6% (Male 40/20), +7.0% (Female 20/30), and ≤ 0.8% in absolute value from age 50
(slightly negative for males at 50/15 and 60/10, where the basis improvement is below 1.5%).
**Open issue #6 resolved:** the steep young-adult improvement flagged in Phase 1 moves
premiums by at most 2.4%, because a policy passes ages 15–29 only in its first years. The
larger sensitivity is the persistence of improvement at all ages (D, up to +14%), the same
effect seen in C3. The 1.5% long-term rate is an assumption, used to measure sensitivity,
not an estimate. Checks: base method reproduces C1 exactly; A changes only ages 15–29 and
never raises improvement (a cap applied at all ages is caught, tested); D reaches 1.5% at 20
years at every age.

**C5 — far-future materiality (closes provenance §12.9).** Phase 1 left open the share of APV
coming from forecast years more than 50 years ahead. For the Phase 2 grid it is zero by
construction: the longest term is 30 years (20/30), so the last calendar year used by any
premium or reserve is 2048 and the highest age is 69. Forecast years 2049–2120 and the
Kannisto closure (ages 100+) are not used. The question reopens only if whole-life or much
longer terms are added, which the scope rules exclude. No code needed; confirmed from
`assumptions.py` (last year 2048, highest age 69, longest term 30).

**C6 — premium figures (`src/baseline/premium_figures.py` → `results/figures/`).** Decisions
(31 Oct 2026): three figures; premium by age uses a fixed 10-year term at every entry age
20–60 (a clean age effect, since the grid terms differ); premium axes on a log scale.
(1) `premium_by_age_alpha.png` — P against entry age for α 0.5/0.6/0.7 (one blue ramp, light
to dark) and α = 1.0 (dashed grey), male and female; near-straight parallel lines on the log
scale (roughly constant growth with age; α scales P by a constant factor). (2)
`premium_cohort_vs_period.png` — C3 as paired dots per policy, labelled with the gap. (3)
`premium_improvement_sensitivity.png` — C4 % changes, methods A and D. Every plotted value is
recomputed from the engine or read from the C3/C4 tables after checking they match the
engine. Colours validated for colour-blind separation and contrast; legends on every figure;
no dual axes. Static PNGs (200 dpi) for the dissertation; rerun reproduces identical files.

**C7 — static baseline frozen (`src/baseline/freeze_baseline.py` → `models/static_baseline.json`).**
Decision (31 Oct 2026): the file holds all 100 C1 premiums (A¹, ä, P, P per 1,000) — P only;
the random-k diagnostic P_mc stays in the CSV. It also records every A1–A6 assumption and
SHA-256 fingerprints of both mortality basis files, the C1 grid CSV and the five code files
(text files with line endings normalised). No timestamp or git commit is stored, so a rerun on
unchanged inputs reproduces the file byte for byte. **Rule for later phases:** the static
premium is read only through `static_premium(sex, basis, alpha, x, n, i)`, which refuses to
run if a mortality basis file has changed since the freeze and raises an error for any
combination that was not frozen (no silent recalculation). Re-freezing requires an entry in
the §7 Amendments list. Checks: reload gives 100 unique premiums; each equals the CSV exactly
and a fresh engine calculation (< 1e-14); a changed basis is refused (tested); an unfrozen
combination is rejected. Headline: static_premium("Male", "adopted", 0.6, 40, 20) = 0.0022883
(2.288 per 1,000). Git tag `phase2-baseline-frozen`.

**D1 — prospective net premium reserve (`src/baseline/reserves.py` → `results/tables/reserves.csv`).**
ₜV = S·A¹ₓ₊ₜ:ₙ₋ₜ − P·äₓ₊ₜ:ₙ₋ₜ for t = 0, …, n, valued just before the premium due at t, on the
basis locked in at issue (the policy's own cohort diagonal, q_t … q_{n−1}), with P the frozen
static premium (C7). Computed for all 100 frozen premiums (2,000 rows). Checks: ₀V = 0 (max
1.4e-17) and ₙV = 0; the formula equals an independent year-by-year loop (max gap 2.5e-17;
a 0.1% error is caught, tested); frozen P equals a fresh premium; |ₜV| < S. Result: the
standard level-premium term-assurance hump — Male 40/20 (α 0.6, adopted, i 9%) 0 → 5.29
(t=5) → 9.59 (t=10) → 9.92 (t=15) → 3.32 (t=19) → 0; peak 10.53 per 1,000 at t=13. No
negative reserve on the grid (lowest interior value +0.029 per 1,000, Female 20/30, t=1,
i 12%); negatives for young entrants on short terms are examined in D3.

**D2 — recursion and retrospective checks (`reserves.py`).** Every D1 reserve path (100) is
recomputed two more ways: the backward recursion (ₜV + P)(1 + i) = q_t·S + p_t·ₜ₊₁V from
ₙV = 0, and the retrospective formula ₜV = [P·äₓ:ₜ − S·A¹ₓ:ₜ]/(vᵗ·ₜpₓ). All three agree (max
gaps 3.3e-17 recursion, 3.1e-17 identity, 8.3e-17 retrospective). A recursion with the
premium wrongly paid at the end of the year is caught (tested). Demonstration that the check
is meaningful: at 1.01 × P (Male 40/20, t = 10) prospective 9.433 vs retrospective 9.975 per
1,000; they agree (9.591) only at the net premium, as the equivalence principle requires.
The recursion is the one-year accounting the RL environment will use, so its core arithmetic
is checked here before the environment exists.

**D3 — negative reserves (`reserves.py` → `results/tables/negative_reserve_scan.csv`).**
Scan of 12,384 policies (entry ages 18–60, terms 5–30, both sexes, both bases, all α, all
rates): 888 have a negative reserve between issue and expiry, all at entry ages 18–27 with
terms of 5–15 years (male, 24 age/term combinations) or 5–10 years (female, 15). Worst
−0.13 per 1,000 (Male 21/10, α 1.0, i 6%); at headline settings Male 21/10 has premium 0.306
per 1,000 a year and a reserve negative throughout (lowest −0.078). Cause: the basis
forecasts mortality to fall over the first decade at these ages (steep young-adult
improvement, provenance §12.10), so a level premium undercharges early. The negative
reserves pass the D2 recursion and retrospective checks — they are genuine, not errors.
**Decision (1 Nov 2026), resolves open issue #4:** the environment uses only the grid
policies, none of which has a negative reserve; if an affected policy is ever added, its
liability is floored at zero via `liability_reserve(V)`; raw signed reserves are kept for
all theory checks. Note that the usual reason for the floor (a policyholder who owes the
insurer can lapse) does not arise inside the model, which has no lapses; the floor is kept
as standard prudent practice. On the grid the rule is inactive (floored = raw, checked).

**D4 — portfolio cash flows, asset share = reserve (`src/baseline/portfolio_cashflows.py` →
`results/tables/expected_cashflows.csv`).** For N policies issued together, expected premiums
(start of year), interest and death claims (end of year) roll a fund forward from zero:
F_{t+1} = (F_t + N·ₜpₓ·P·S)(1 + i) − N·ₜpₓ·q_t·S. Under the basis the fund equals the aggregate
reserve N·ₜpₓ·ₜV·S at every t, for all 100 frozen premiums (max gap 6.8e-17 per unit sum
assured), and is zero at issue and expiry: with no shock the static insurer breaks exactly
even. Crediting interest before adding the premium is caught (tested). Decision (1 Nov 2026):
tables shown for N = 10,000 policies of LKR 1,000,000 each (presentation only). Headline Male
40/20 (α 0.6, adopted, i 9%): premiums ≈ LKR 22.9m a year, expected deaths 14.4–17.2 a year in
2019–2022, fund peaks ≈ LKR 98.8m (2029) and returns to 0 in 2038. This is the deterministic
skeleton of the environment's yearly accounting; the environment replaces expected deaths with
simulated ones and adds the shocks, so any fund-minus-reserve gap there comes only from claim
randomness or the shock.

**D5 — Reserve figures (1 Nov 2026).** `src/baseline/reserve_figures.py` writes three PNGs to
`results/figures/`: `reserve_paths_grid.png` (5 grid policies, male and female),
`reserve_by_alpha.png` (Male 40/20, α = 0.5/0.6/0.7 plus the α = 1.0 population reference) and
`reserve_negative_example.png` (Male 21/10, negative reserve, lowest −0.078 per 1,000 in 2024,
against Male 30/10, with the D3 floored liability). Decisions: these three figures; the horizontal
axis is the calendar year (the reserve at duration t is valued on 1 January 2019 + t), with
2019–22 shaded as the shock years (Easter 2019, COVID 2020–21, economic crisis 2022). The shading
is context only: the static reserves are computed on the central mortality path and do not react
to the shocks. Before drawing, the script checks the plotted grid reserves against `reserves.csv`
(D1). Reruns produce byte-identical PNGs.

**E1 — Shocked basis and L(θ) (1 Nov 2026).** `src/baseline/static_failure_check.py` sets
q′_k = min(θ·q_k, 1) inside a window and keeps the frozen premium P (C7). It computes
L(θ) = S·A¹′ − P·ä′ = S·ΔA + P·|Δä| and writes `results/tables/static_failure_L_theta.csv`
(8,080 rows). Decisions:
- Windows: full term (sustained shock, the setting of the proposition) and 2021 only (policy year
  k = 2). 2020 is not shocked because 2020 all-cause mortality fell (crude death rate 6.7 → 6.0).
- θ grid: 1.00–2.00 in steps of 0.01.
- θ = 1.08 is the evidence value: the annual 2021 all-cause multiplier, range 1.077–1.102.
- θ = 1.48 is labelled a stress value only. It is the peak-week (Aug 2021) multiplier, itself a
  floor, applied to a whole year. No observed year reached it.
- Scope: adopted basis, α = 0.5/0.6/0.7 and 1.0, all 10 grid policies, i = 9%.

Checks:
- the cap at 1 is never reached (max θ·q = 0.0596);
- L(1) = 0;
- the two channels add up to L;
- the 2021 window shocks exactly one year.

Headline (Male 40/20, α = 0.6), as expected loss per 1,000 and share of expected premiums:

| θ | Full term | 2021 only |
|---|---|---|
| 1.08 | 1.781 (7.9%) | 0.100 (0.4%) |
| 1.48 | 10.598 (47.2%) | 0.599 (2.7%) |

**E2 — Checks of the proven properties (1 Nov 2026).** `src/baseline/check_static_failure.py`
reads the E1 table, confirms it equals a fresh calculation, and checks on all 80 curves
(2 sexes × 4 α × 5 policies × 2 windows):
- L(1) = 0 (largest |L(1)| is 1.4e-17);
- both channels are > 0 for every θ > 1;
- L(θ) is strictly increasing on the grid.

All hold. Channel shares at θ = 1.08 and 1.48 are in `results/tables/static_failure_channels.csv`
(160 rows). Extra death benefits give 90–99.9% of L. Lost premiums give 0.15% (Female 20/30) to
9.9% (Male 60/10). For the headline policy the split is 98.6% / 1.4% (full term) and 97.9% / 2.1%
(2021).

Observation, not part of the proposition and not asserted: L(θ) is concave on every full-term
curve and an exact straight line on every one-year (2021) curve. With a single shocked year, A¹′
and ä′ are linear in θ. Decisions: separate checker; channel shares saved only at the two labelled
θ values; curvature reported as an observation.

**E3 — First-order approximation (1 Nov 2026).** `src/baseline/first_order_bound.py` computes the
exact slope L′(1) and checks it against a central finite difference on all 80 curves. The slope
formula, with the shock in window W:

- d ₖpₓ/dθ = −ₖpₓ Σ_{j<k, j∈W} q_j/(1−q_j)
- dA¹/dθ = Σ v^{k+1}[(d ₖpₓ) q_k + ₖpₓ q_k 1{k∈W}]
- dä/dθ = Σ v^k d ₖpₓ
- L′(1) = S·dA¹/dθ − P·dä/dθ

It then compares L(θ) with L′(1)(θ − 1) and writes `results/tables/first_order_bound.csv` (all 80
curves at θ = 1.08, 1.48, 2.00; 240 rows) and `results/figures/first_order_bound.png`.

Results:
- One-year (2021) shock: L is exactly linear in θ, so the line is exact.
- Sustained (full-term) shock: the line lies above the exact loss on all 40 curves, so it
  overstates L. For α = 0.5–0.7 the overstatement is 0.02–0.46% at θ = 1.08, 0.10–2.77% at
  θ = 1.48 and 0.20–5.83% at θ = 2. It is largest for older, shorter policies.
- Headline Male 40/20, α = 0.6: +0.17% at θ = 1.08 and +1.00% at θ = 1.48.

Framing decision: L′(1)(θ − 1) is reported as a first-order approximation, NOT a bound. The
concavity behind the overstatement is observed numerically, not proven. The proposition's claims
stay at sign, decomposition and monotonicity. The global lower bound in (θ − 1) remains disclaimed.

**E4 — Reserve shortfall path (1 Nov 2026).** `src/baseline/shortfall_path.py` rolls the expected
fund forward under the shocked basis (as in D4, with q′ and the frozen P). It compares the fund
with the reserve the static insurer books, R_t = ₜp′ₓ·ₜV: the shocked in-force times the basis
reserve. SF_t = R_t − F′_t, in year-t money, plus PV at issue.

Outputs: `results/tables/shortfall_path.csv` (504 rows: Male 40/20, α = 0.5/0.6/0.7/1.0, both
windows, θ = 1.00/1.08/1.48; 10,000 policies × LKR 1m and per 1,000) and
`results/figures/shortfall_path.png` (α = 0.6).

Checks:
- θ = 1 gives zero shortfall at every date;
- the shortfall is zero at issue, and up to 1 Jan 2021 for the 2021 window;
- the PV of the expiry shortfall equals the E1 L(θ) exactly.

Headline (α = 0.6), shortfall in year-t money:

| θ | Full term, 2022 | Full term, 2032 | Full term, 2039 | 2021 only, 2022 | 2021 only, 2039 |
|---|---|---|---|---|---|
| 1.08 | LKR 4.0m (13% of R) | 37.0m (36%) | 99.8m | 1.3m (4%) | 5.6m |
| 1.48 | 23.9m (76%) | 220.7m | 594.0m | 7.8m (25%) | 33.6m |

Decisions: shocked in-force × basis ₜV; year-t money plus a PV column; headline policy, 4 α,
3 θ; a two-panel figure with the no-shock reserve for scale. This is a deterministic expected
path and the reference for the Phase 4 stochastic mean. "Shortfall" is not insolvency: starting
capital is set later, using Stage F.

**F1 — Loss variance and portfolio noise (3 Nov 2026).** `src/baseline/loss_distribution.py`
computes Var(L₀) for the 40 adopted-basis frozen premiums (10 policies × α 0.5/0.6/0.7/1.0,
i = 9%) two ways:
- direct enumeration over K;
- Hattendorf: Σ v^{2(t+1)} ₜpₓ q_t(1−q_t)(S − V_{t+1})².

They agree to 4.4e-16 (required: 1e-10), and E[L₀] = 0. Portfolio noise for N independent lives
is √N·SD(L₀), reported as SD ÷ EPV premiums, because the mean is 0 and a CV is undefined.
Headline (Male 40/20, α = 0.6): one-life SD is 102.4 per 1,000, 4.6 × EPV premiums. The
portfolio SD is 45.6% / 14.4% / 4.6% / 1.4% / 0.5% of EPV premiums at N = 100 / 1k / 10k /
100k / 1m.

Indicative signal-to-noise: the N at which the E1 shock loss equals k SD of noise is
k²·Var(L₀)/L(θ)². This is an issue-date PV comparison only, not year-by-year detection.
Headline, N for 2 SD:
- sustained θ = 1.08: 13,223;
- sustained θ = 1.48: 373;
- 2021-only θ = 1.08: 4.2 million;
- 2021-only θ = 1.48: 116,965.

Across all 10 policies (α 0.5–0.7), 2021-only θ = 1.08 needs 0.4–38 million policies. A
one-year 2021-type shock is small against random claim noise at realistic book sizes; sustained
shocks are not.

Outputs: `results/tables/loss_variance.csv`, `portfolio_noise.csv`, `shock_vs_noise.csv`.

**F2 — Monte Carlo check (3 Nov 2026).** `src/baseline/monte_carlo_check.py` simulates N = 10,000
policies of LKR 1m, 20,000 runs per case. Deaths are drawn each year as
D_t ~ Binomial(in force_t, q_t), which is statistically identical to independent Bernoulli lives
and is the form the environment's claims module will use. Seed 20261103, logged, with one
SeedSequence stream per case.

Ten cases: Male 40/20 and Male 60/10, α = 0.6, adopted basis, i = 9%. Each was run with no shock
and with θ = 1.08 / 1.48 in the full-term and 2021 windows. Pass rule:
- simulated mean within 3 SE of the exact mean (0 on the basis, N·L(θ) under a shock);
- simulated SD within 2% of the exact SD (F1 method with the shocked q).

All cases pass: largest |z| 1.56, largest SD difference 1.04%.

Results depend on the NumPy version (draws are reproducible only within a version). The pinned
numpy 2.4.6 must be used for byte-identical reruns. Output: `results/tables/monte_carlo_check.csv`.

**F3 — No-shock ruin table and capital (3 Nov 2026).** `src/baseline/ruin_table.py` simulates the
two F2 policies (Male 40/20, Male 60/10; α = 0.6, adopted, i = 9%) for N = 1k / 10k / 100k,
100,000 runs each, with binomial deaths, no shock, and seed SeedSequence((20261103, 3)). Capital u
is invested at 9% and held to expiry.

Ruin: assets u(1+i)^t + F_t fall below the booked reserve IN_t·ₜV at some year-end. Because u
grows at i, ruin ⇔ u < U with U = max_t[−(F_t − IN_t ₜV)v^t]. This shortcut is verified against
the explicit year-by-year test.

Results:
- With u = 0, ruin probability is about 79–82% (the net premium has no margin).
- 99.5% capital ≈ 2.7–2.9 portfolio SDs.
- For 10,000 × LKR 1m: Male 40/20 needs LKR 28.3m (12.6% of EPV premiums); Male 60/10 needs
  59.5m (7.8%).
- As a share of EPV premiums the capital falls with N: 42% / 12.6% / 4.0% for Male 40/20 at
  1k / 10k / 100k.

Indicative comparison with E4 (headline, N = 10,000):
- the sustained θ = 1.08 shortfall (37m by 2032) exceeds the 99.5% no-shock capital;
- the 2021-only shortfall (1.3m) is under 5% of it.

Open issue #5 (capital and portfolio size for the environment) is now informed but NOT decided;
it is decided with the supervisor in the environment phase. Outputs:
`results/tables/ruin_no_shock.csv`, `capital_no_shock.csv`.

## 10 · Supervisor review of Phase 2 results and decisions (3 Nov 2026)

Prof. Perera reviewed the Stage E/F results and approved the decisions below. This section
supersedes the "Open issues" table in §7 for issues #2, #3 and #5. Earlier text is kept unchanged.

| # | Decision | Reason |
|---|---|---|
| 10.1 (issue #5) | Environment book: N = 10,000 policies of LKR 1m (Male 40/20 headline). Starting capital = the 99.5% no-shock level from F3 (≈ 2.75 portfolio SDs, LKR 28.3m, 12.6% of EPV premiums). N = 100,000 as a sensitivity run. Ruin = surplus < 0 at a year-end. | 99.5% is the standard risk-based-capital calibration. At that level the baseline fails 0.5% of the time without a shock, so extra insolvency in a shocked run is shock-driven, not noise. N = 10,000 keeps all Phase 2 numbers comparable. |
| 10.2 (issue #3) | The baseline stays the central-path premium (C7, unchanged). P_mc is a diagnostic only. | It matches deterministic-table practice. On the adopted basis the Jensen gap is ≤ 0.6% (headline 0.07%). Condition: if the environment simulates random k(t), results must report the Jensen loss in no-shock runs. It is negligible on the adopted basis but material on the sensitivity basis (up to 13%, headline 2.0%). |
| 10.3 (issue #2) | α = 0.5–0.7 kept as an openly assumed, unsourced sensitivity range. Practitioner evidence (e.g. SLIC experience, subject to confidentiality) to be sought later. | α changes the size of results, not their direction. Not to be cited: the Bangladesh "50–70%" claim. |
| 10.4 | H1 is kept exactly as pre-registered. See the prediction note below. | Changing a pre-registered hypothesis after seeing related evidence would weaken the pre-registration. A failed H1 is an informative result. |
| 10.5 | Phase 4–5 comparisons use many seeds per scenario (≥ 1,000 simulated books), and dynamic-vs-static differences are reported with confidence intervals. | F1/F2: a one-year 2021 shock at θ = 1.08 is ≈ 0.1 SD of claim noise at N = 10,000. With few seeds, luck cannot be separated from skill. |
| 10.6 | Phase T: L′(1)(θ − 1) is described as a first-order APPROXIMATION, not a bound. Claims stay at sign, decomposition and monotonicity. | E3: L is concave for sustained shocks (the line overstates L: < 0.5% at θ = 1.08, < 3% at 1.48) and exactly linear for one-year shocks. Proving concavity is open-ended and off the timeline. |
| 10.7 | Plan deviations confirmed: the short shock window is 2021 only (2020 mortality fell); θ = 1.48 is a stress value only (peak-week multiplier, a floor). | Both follow the motivation evidence. |
| 10.8 | Environment interest: flat 9% in the cash flows for the main runs; macro variables are observed by the agent. A T-bill-linked stochastic rate is an optional extension. | It isolates the mortality channel (Phase T, frozen baseline). The examiner question "why observe macro variables?" is to be answered in the environment design (e.g. regime signal, 2022). |
| 10.9 | Remaining non-Phase-2 items (DCS threshold wording, preprint/Dong citation, title wording) are deferred to the writing stage. | Not needed for implementation. |

**H1 prediction note (written before any Phase 4 run).** Phase 2 deterministic evidence predicts
the following, with capital at the 99.5% no-shock level and N = 10,000:
- one-year 2021-type shock at θ = 1.08: the static shortfall (E4: about LKR 1.3m in 2022) is
  under 5% of the capital (F3: LKR 28.3m), so H1 may FAIL for this scenario;
- sustained θ = 1.08 shock: the shortfall (E4: LKR 37.0m by 2032) exceeds the capital, so H1 is
  expected to hold.

This note records the expectation. It does not change H1 or the scenarios, and Phase 4 tests H1
as pre-registered.

**G1 — Reproducibility check (3 Nov 2026).** `src/baseline/run_phase2.py` fingerprints the 25
Phase 2 outputs (16 tables, 8 figures, `models/static_baseline.json`) and backs them up outside
the repository. It then reruns the 20 Phase 2 scripts in order from the repository root:
assumptions → mortality_input → life_functions → check_life_functions → static_premium →
check_premium_grid → cohort_vs_period → improvement_sensitivity → premium_figures →
freeze_baseline → reserves → portfolio_cashflows → reserve_figures → static_failure_check →
check_static_failure → first_order_bound → shortfall_path → loss_distribution →
monte_carlo_check → ruin_table.

It confirms every output was rewritten and is byte-identical to the committed version (text files
compared with LF line endings). Result: PASS, with git status clean for all outputs. Nothing was
deleted: the rerun overwrites in place after a backup.

The fingerprints are saved in `results/phase2_manifest.sha256`, so later phases can confirm they
read the tagged Phase 2 outputs. Environment: the pinned `.venv` (numpy 2.4.6, matplotlib 3.11.0).
The Monte Carlo steps (C1 P_mc, F2, F3) and the figures are byte-reproducible only within those
versions.

## 11 · As executed: departures from the Phase 2 plan

Every place where Phase 2 as run differs from the written plan
(Phase2_Static_Premium_and_Reserves_Plan.docx). Details are in the step notes (§9) and the
supervisor decisions (§10). Nothing below changes a locked Stage A decision except where stated.

| Step | Plan said | As executed | Reason | Recorded |
|---|---|---|---|---|
| A3 | Central i = 6%, sensitivities 4% / 8% | Central i = 9%, sensitivities 6% / 12% | 2010–18 T-bill mean ≈ 8.9%; a lower rate would be a hidden margin, contradicting the net basis (A4). Supervisor approved 30 Oct 2026 | §3, §7 |
| B1 | 7 modules | 21 modules (separate checkers, figure scripts, runner) | Each step is checked independently; later steps never require re-pasting earlier files | §9 |
| C1 | 80 premiums (i-sensitivity 4% / 8%) | 100 premiums: adds the α = 1.0 reference rows; i-sensitivity 6% / 12%; adds a P_mc diagnostic column (random k) | α = 1.0 reference decided in A5; P_mc quantifies open issue #3 (Jensen) | §9 (C1), §10.2 |
| C3 | Compare with the 2019 period column | Compares with actual 2018 period rates, as a comparison only | 2018 is the basis jump-off year: the last observed rates, with no projected improvement | §9 (C3) |
| C4 | Cap improvement at ages 15–29 | Two methods: A (cap ages 15–29 at the observed rate) and D (all ages fade to 1.5% a year) | D tests the whole improvement assumption, not only young ages | §9 (C4) |
| C6 | Two figures | Three figures (adds the C4 sensitivity); premium by age uses a fixed 10-year term; log scale | The fixed term isolates the age effect; a log scale shows the young and old ages together | §9 (C6) |
| C7 | JSON includes the code commit | JSON holds SHA-256 fingerprints of the basis files, the C1 CSV and the code (line endings normalised); no commit or timestamp | A commit hash or timestamp would stop byte-identical reruns (G1) | §9 (C7) |
| D3 | Confirm the prototype scan | Scan run and saved (`negative_reserve_scan.csv`); floor rule max(ₜV, 0) for the environment's liability; signed reserves kept for all checks | As planned; the headline policies are unaffected | §9 (D3) |
| D4 | `expected_cashflows_<sex>.csv`, headline policy | One `expected_cashflows.csv` for every frozen premium; shown for N = 10,000 × LKR 1m; separate script `portfolio_cashflows.py` | One table covers all policies; checks run per unit sum assured | §9 (D4) |
| D5 | Grid paths and headline by α | Three figures (adds the D3 negative-reserve example); calendar-year axis with 2019–22 shaded | Shows the negative-reserve finding; places the reserve against the shock years | §9 (D5) |
| E1 | Short window 2020–2021; θ grid plus 1.08 and 1.48 | Short window **2021 only**; θ = 1.48 labelled a **stress** value; scope = adopted basis, 4 α, 10 policies | 2020 all-cause mortality fell; 1.48 is a peak-week multiplier (a floor), never observed as an annual rate | §9 (E1), §10.7 |
| E2 | Check sign, channels, monotonicity | As planned, plus curvature reported as an observation (not asserted): concave for the full term, exactly linear for one year | Unplanned finding that shapes E3 | §9 (E2) |
| E3 | "First-order bound" | Reported as a first-order **approximation**, not a lower bound; exact slope formula, checked numerically | The line lies above the exact loss for sustained shocks (it overstates it) | §9 (E3), §10.6 |
| E4 | Required reserve N·ₜpₓ·ₜV | Required reserve = **shocked** in-force × basis ₜV; year-t money plus a PV column; 4 α | It is the reserve the static insurer actually books; PV at expiry = L(θ) links back to E1 | §9 (E4) |
| F1 | One policy; CV against N | 40 policies; CV replaced by SD ÷ EPV premiums (the mean is 0); adds an indicative shock-vs-noise table | The CV is undefined at zero mean; the shock-vs-noise table links Stages E and F | §9 (F1) |
| F2 | Simulate N Bernoulli lives; basis only | Binomial deaths per year (statistically identical); 10 cases including shocks; 20,000 runs × N = 10,000 | Same distribution, about 10,000× faster; the shocked cases also test Stage E | §9 (F2) |
| F3 | Ruin = fund negative | Ruin = surplus (assets − booked reserve) < 0; adds solved capital at 5% / 1% / 0.5% ruin; capital earns 9% | The usual solvency test; gives the environment its capital input directly | §9 (F3), §10.1 |
| G1 | Delete the outputs, rerun | **Nothing deleted**: backup outside the repo, rerun in place, rewrite check, SHA-256 manifest | The same test without deleting any work | §9 (G1) |
| G2 | Run order of 5 scripts | Run order of 20 scripts, encoded in `src/baseline/run_phase2.py` | The module layout grew (B1) | §9 (G1), README |
| All | — | Monte Carlo steps (C1 P_mc, F2, F3) and the figures are byte-reproducible only with the pinned `.venv` (numpy 2.4.6, matplotlib 3.11.0) | NumPy guarantees identical random streams only within a version | §9 (F2, G1) |

## 12 · Supervisor note (G3)

**One paragraph for Prof. Perera:**

> The static baseline prices n-year level-premium term assurance on 1 January 2019 by the net
> equivalence principle. It uses the Phase 1 Lee–Carter basis read along cohort diagonals, insured
> mortality α·q (α = 0.5–0.7, an openly assumed proxy range, with α = 1 as a population reference),
> and a flat 9% rate (the 2010–18 T-bill mean), with no loadings, so that any loss is attributable
> to mortality alone. The engine is checked against closed forms and identities. The three reserve
> methods agree, and the frozen premiums (`models/static_baseline.json`, fingerprinted to the
> mortality basis) reproduce byte for byte on a full rerun. The headline premium is 2.288 per 1,000
> for Male 40/20 at α = 0.6. On this basis the Static-Failure Proposition holds numerically on
> every policy:
> - L(1) = 0, both loss channels are positive, and L rises with θ.
> - Extra death benefits are 90–99.9% of the loss.
> - The linear formula L′(1)(θ − 1) is a first-order approximation, not a bound: it is exact for a
>   one-year shock and overstates a sustained loss by under 3% at θ = 1.48.
>
> Duration matters more than intensity. A sustained 8% shock costs about 7.9% of expected premiums
> and outruns 99.5% no-shock capital (LKR 28m for 10,000 policies of LKR 1m) by 2032. A one-year
> 2021 shock of the same size costs about 0.4% and is around 0.1 SD of random claim noise. So H1
> is kept as pre-registered, with a recorded prediction that it may fail for the one-year
> scenario, and Phases 4–5 use at least 1,000 seeds per scenario. These results describe the
> deterministic model only. They make no claim about any real insurer, about insolvency (H1,
> Phase 4) or about dynamic pricing being better (Phases 4–5).

**Approval.** The decisions in §10 were discussed with Prof. Perera on 3 November 2026, and he
approved them verbally. No written approval was requested. This note summarises the results
those decisions rest on.

**G4 — Checkpoint (3 Nov 2026).** Phase 2 is tagged `phase2-static-baseline` (annotated), placed on
the commit that adds this note. The final rerun before tagging (`run_phase2.py`) passed: all 25
outputs were byte-identical and git status was clean. The frozen baseline is linked to the tag in
both directions without changing the file (C7 keeps commits and tags out of it so reruns stay
byte-identical):
- tag → file: the tagged commit contains `models/static_baseline.json` with SHA-256
  (line endings normalised) `b51e0959e8de9d8cf6cca7d05998c6aa6039fba741c495d5eaf0a92114db72c8`, as listed in `results/phase2_manifest.sha256`;
- file → tag: this fingerprint identifies the tag that later phases build on.
Phase 3 must check this fingerprint before using the baseline.
