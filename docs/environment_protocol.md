# Environment Protocol — InsurancePricingEnv (Phase 3)

**Status:** LOCKED, 4 November 2026, after supervisor review (§18); git tag
`phase3-env-protocol-locked`. Any change from now on is recorded in §17 (Amendments) with its date,
reason and commit; earlier text is kept.

**Scope:** the design of `InsurancePricingEnv`, the Gymnasium environment in which the PPO agent is
trained (Phase 3 training) and in which the static baseline and the agent are compared (Phase 4).
Plan: `Phase3_Gymnasium_Environment_Plan.docx` (revised 4 Nov 2026). Decision IDs (A1-a, ...)
match the plan.

**Rule carried from Phase 2:** the static premium is read ONLY through `static_premium(...)` /
`load_static_baseline()`. Before use, the SHA-256 (LF-normalised) of `models/static_baseline.json`
must equal `b51e0959e8de9d8cf6cca7d05998c6aa6039fba741c495d5eaf0a92114db72c8`
(`results/phase2_manifest.sha256`). Nothing in Phase 2 is recomputed or edited.

---

## 0 · Inputs fixed by Phase 2 (not open here)

| Item | Value | Source |
|---|---|---|
| Product | n-year level term assurance, single life; premiums annual in advance; benefit at end of year of death; no lapses, expenses or select period | static protocol §1 |
| Issue | 1 January 2019; policy year t = calendar year 2019 + t | §2 |
| Book | N = 10,000 policies of LKR 1m; N = 100,000 as a sensitivity run | §10.1 |
| Capital (99.5% no-shock, F3) | Male 40/20: LKR 28.25m; Male 60/10: LKR 59.49m (α = 0.6, N = 10,000), invested at 9%. Other α: §6 | `capital_no_shock.csv` |
| Ruin | Surplus (assets − booked reserve) < 0 at a year-end | §10.1 |
| Interest | Flat 9% in the cash flows | §3, §10.8 |
| Deaths | D_t ~ Binomial(in-force, q_t) | F2 |
| Insured mortality | q_ins = α·q_pop, α ∈ {0.5, 0.6, 0.7}; shocked q = min(θ·α·q, 1) | §5, §8 |
| Static premium | Central-path net premium. Male 40/20: 2.288 per 1,000; Male 60/10: 11.299 per 1,000 (α = 0.6, adopted, 9%) | C7 |
| EPV premiums of the book at issue (E₀) | Male 40/20: LKR 224.5m; Male 60/10: LKR 758.1m | derived from C7 |
| Random k(t) | If simulated, report the Jensen loss in no-shock runs | §10.2 |
| Shock evidence | θ = 1.08 evidence value (2021 annual); θ = 1.48 stress value only; short window = 2021 only | E1, §10.7 |
| Evaluation seeds | ≥ 1,000 simulated books per scenario in Phases 4–5, with confidence intervals | §10.5 |
| H1 | Kept exactly as pre-registered, with the recorded prediction note | §10.4 |

## 1 · Book, product and episode (A1)

| Item | Decision |
|---|---|
| A1-a Policies supported | Male 40/20 (headline) and Male 60/10. Code is generic; training starts with 40/20 |
| A1-b Contract | **Reviewable premiums on the in-force book:** at each anniversary the premium for every in-force policy may be reset |
| Episode | One closed book of N policies, all issued 1 Jan 2019, run to the end of the term |
| Step | One policy year (annual). Replaces the research plan's 240 monthly steps |
| Config | One object, e.g. `EnvConfig(sex, x, n, alpha, basis, N, capital, i, ...)`; a run is fully described by its config and seed |

**Why 40/20 and 60/10.** Capital, Monte Carlo checks and premiums exist for both in Phase 2. They give
a low-signal case (about 14 expected deaths a year at α = 0.6) and a higher-signal case (about 90),
so results can show whether they depend on how visible a shock is.

**Why reviewable premiums.** It keeps every Phase 2 quantity valid and is the setting of the
Static-Failure Proposition: the same lives in force while the shock happens, one insurer locked at P,
the other free to respond. **Stated assumption:** standard Sri Lankan term products have guaranteed
level premiums, so this describes a product design, not current practice. **Limitation:** with no
lapses, premium increases cause no selective lapsation, which flatters the dynamic insurer.

**Why annual steps.** Premiums are annual and claims are paid at the end of the year. Monthly steps
would need fractional-age assumptions and monthly mortality data that does not exist for Sri Lanka.

**Check.** Config validated against the frozen grid (`static_premium` raises for unfrozen
combinations); capital is read from `capital_no_shock.csv`, never recomputed.

## 2 · Timing and information set (A2)

Order of events in policy year t:

| When | What happens |
|---|---|
| 1 January, before the premium | The agent receives observation s_t, built only from information up to 31 December of year t − 1 |
| 1 January | The agent chooses m_t; each in-force policy pays m_t·P·S |
| During the year | Assets earn 9%; mortality q_t = min(θ_ins,t·α·q(x + t, k_t), 1); deaths D_t ~ Bin(IN_t, q_t) |
| 31 December | Claims D_t·S paid; IN_{t+1} = IN_t − D_t; booked reserve, surplus, ruin test, reward |

A_{t+1} = (A_t + IN_t·m_t·P·S)(1 + i) − D_t·S,  A_0 = u (capital)
Surplus_{t+1} = A_{t+1} − IN_{t+1}·ₜ₊₁V·S;  ruin at t + 1 ⇔ Surplus_{t+1} < 0

| Item | Decision |
|---|---|
| A2-a Year-0 premium | **m₀ = 1 fixed.** Year 0 (2019) is processed inside `reset()`; the agent's first decision is on 1 Jan 2020, using 2019 experience. Episodes have n − 1 agent decisions (19 for 40/20, 9 for 60/10) |
| A2-b Population signal lag | **1 year** in the main runs (year t − 1 known on 1 Jan of year t); **2 years** as a sensitivity run |

**Why m₀ = 1.** On 1 January 2019 there is no experience. Any m₀ > 1 would be a loading with no
evidence, a hidden margin that the net basis (static protocol A4) excludes. Both insurers start
identical, so every later difference comes from evidence.

**Why a 1-year lag, with a 2-year sensitivity.** A 1-year lag is the cleanest information assumption.
It is optimistic for Sri Lankan vital statistics, which the 2-year sensitivity measures.

**Check (D7).** Changing anything dated year t never changes s_t, only s_{t+1}.

## 3 · Action space (A3)

| Item | Decision |
|---|---|
| Space | `Box(low=-1, high=1, shape=(1,), dtype=float32)`, rescaled to m = 1 + 0.2·a |
| A3-a Bounds | **[0.8, 1.2]** |
| A3-b Form | **Absolute:** year-t premium per in-force policy = m_t·P |
| Invalid actions | Out-of-range actions are clipped; NaN raises an error |

**Why a multiplier on P.** m = 1 is the static insurer, and the action has the same meaning at every
α. Charging m·P gives E[L₀] = (1 − m)·P·ä exactly (static protocol B8).

**Stated fact about the bound.** From E1, a sustained θ = 1.08 shock costs 7.9% of EPV premiums and
θ = 1.48 costs 47% (Male 40/20, α = 0.6). The bound 1.2 can offset sustained 8% shocks but not the
1.48 stress value, so the bound partly determines H2 results.

**Why absolute.** Simplest to build, and SHAP explains the level directly. Year-to-year stability is
encouraged by the smoothness penalty (§8), not forced by the action.

**Check.** m = 1 gives exactly P; a = ±1 gives 0.8P and 1.2P.

## 4 · Mortality dynamics (A4)

Three layers, in this order:

1. **Trend.** q_pop(x, t) = 1 − exp(−m_jump(x)·exp(b(x)(k_t − k_2018))), from `load_k_model`.
2. **Insured lives.** α applied only through `insured_q` (static protocol failure mode §8.3).
3. **Shocks.** Population multiplier θ_pop,t from the shock generator; insured multiplier θ_ins,t from
   the basis-risk link (§7); q capped at 1.

| Item | Decision |
|---|---|
| A4-a Trend | **Central path** (k_t = Phase 1 central forecast) in the main runs; **random-walk paths** on the adopted basis (drift and σ with drift uncertainty) as a sensitivity run |
| A4-b Training shock generator | **Explicit mixture:** 50% of training books have no shock; 50% have exactly one shock, with start year uniform over the policy years in which the agent acts, duration uniform on {1, …, 5} years (truncated at the end of the term), and θ_pop ~ Uniform[1.05, 1.50], constant over the shock |
| A4-c Basis | **Adopted** basis only in training; sensitivity basis kept for a later robustness run |

**Why a central trend in the main runs.** Quick check, 4 Nov 2026 (scratch calculation, not a repo
output): with no shocks, m ≡ 1 and N = 10,000, no-shock ruin is 0.50% on the central path (matches F3)
and 2.65% with a random trend (Male 40/20); for 60/10 it is 0.52% and 1.12%. F3 capital covers claim
noise only, so with a random trend the "99.5% capital" label would not hold and part of the shocked
ruin would be trend risk, not shock. The central path keeps the §10.1 comparison clean ("extra ruin
is shock-driven"); the random-trend run measures trend risk and the Jensen loss (§10.2: negligible,
≈ 0.06% of EPV premiums for 40/20 in the same check).

**Why this shock generator.** Sri Lankan history (rough WPP local-trend multipliers, scratch
calculation): 2004 tsunami 1.14 (male 40–59), 1.08 (male 60–69); 2009 war end 1.30 and 1.14; 2021
COVID 1.14 and 1.08. That is about 3 shocks in 22 years, every one lasting a single year. A
history-rate generator (p ≈ 1/7 a year) would put a shock in about 95% of 20-year books, so the agent
would learn a near-permanent margin. The mixture gives enough no-shock books to learn not to
overcharge, and enough sustained shocks to learn a response. **Stated assumptions:** the 50% share,
durations beyond one year, and sizes up to 1.50 go beyond Sri Lankan evidence; they are design
choices. The generator uses no calendar dates and no Phase 4 scenario paths. The θ range includes
the 1.48 stress value as a size, not as a replayed path. The training generator contains no
catastrophe claims (§12); those appear only in Phase 4 scenarios.

**Required report.** The agent's average multiplier in no-shock books (its implicit loading),
reported against the expected shock cost the generator implies, so that "responds to evidence" is
separated from "charges a margin".

**Optional sensitivity (if time allows).** The same generator with 75% no-shock books.

**Observation, not a change.** At ages 40–59 the 2021 multiplier (≈ 1.14) exceeds the all-age
evidence value 1.08. The approved evidence value is unchanged; this is noted for the dissertation.

**Checks (B2, B3).** The central path reproduces `insured_cohort_q` to < 1e-14; the generator's
simulated no-shock share, start years, durations and sizes match the specification within sampling
error; θ·α·q never exceeds 1 on the supported policies.

## 5 · Macro variables (A5)

| Item | Decision |
|---|---|
| A5-a Role | **Observed by the agent, independent of mortality and cash flows** in the main runs |
| Training data | 2001–2018 only, from `data/raw/cbsl/cbsl_macro_annual_2000_2023.csv` (2000 is used only to compute the 2001 depreciation rate). 2019 onward is never used in training |
| Generator method | **Block bootstrap** (B4, 4 Nov 2026): blocks of 3 consecutive real years, uniform start among the 16 possible blocks, the four variables kept together. LKR/USD enters as annual depreciation % (amendment 2, §17) |

**Why.** With flat 9% interest (§10.8) and mortality independent of the economy, the macro variables
affect nothing in the simulated world. This is a deliberate falsification test: a well-trained agent
should learn to ignore them. If SHAP shows reliance, that is spurious reliance and a finding.
A regime-linked version (crisis raising shock probability or size) remains a possible sensitivity,
only if evidence for the link is found. **Answer to the §10.8 examiner question** ("why observe
macro variables?"): to test whether the agent learns to ignore information that is irrelevant in its
world, and as the hook for a regime-linked extension.

**Check (B4).** Generator moments match 2000–2018; an assertion fails if any 2019+ value is drawn in
training.

## 6 · Balance sheet, liability and ruin (A6)

| Item | Decision |
|---|---|
| A6-b Liability | **Static-basis reserve for both insurers:** IN_t·ₜV·S, with ₜV the frozen Phase 2 reserve (`prospective_reserve`) |
| A6-a After ruin | **Config flag.** Training: the episode ends at ruin. Evaluation: the book runs to the end of the term with the premium **frozen at m = 1 after ruin** |
| B1 Capital by α (4 Nov 2026) | **99.5% no-shock capital at every training α.** α = 0.6: the frozen F3 value. α = 0.5 and 0.7: computed in Phase 3 by the F3 method (`results/tables/capital_by_alpha.csv`) |

**Why the static reserve.** One yardstick for both insurers, so a difference in ruin comes only from
the cash collected. **Stated bias:** the dynamic insurer's true prospective reserve allows for its own
higher expected future premiums and would be lower, so the static yardstick slightly understates its
surplus. The bias works against the dynamic insurer.

**Why m = 1 after ruin in evaluation.** The trained agent never sees post-ruin states, so its actions
there would be untrained. Freezing the premium gives post-ruin shortfalls a clear convention ("the
premium is frozen at ruin").

**Checks (B6, D1).** With m ≡ 1, expected deaths and no shock, assets − u(1 + i)^t equals IN_t·ₜV at
every t (static protocol D4); crediting interest before adding the premium is caught (tested).

## 7 · Observation space (A7)

Features, all known on 1 January of year t:

| # | Feature |
|---|---|
| 1 | Time remaining (n − t)/n |
| 2 | Surplus ratio ρ_t = Surplus_t / (u(1 + i)^t): 1 = capital on its no-shock path, 0 = ruin (amendment 1, §17) |
| 3 | Own-book A/E deaths, year t − 1 (actual ÷ expected on the basis) |
| 4 | Cumulative own-book A/E since issue |
| 5 | Moving own-book A/E over the last 3 years (fewer early in the term) (B8, 4 Nov 2026) |
| 6 | National A/E at the book's current age ± 5, year t − 1 (t − 2 in the lag sensitivity) (B2, 4 Nov 2026) |
| 7 | Last year's multiplier m_{t−1} |
| 8–11 | Macro variables of year t − 1: GDP growth, CCPI inflation, 364-day T-bill, LKR/USD depreciation % (amendment 2, §17) |

| Item | Decision |
|---|---|
| A7-a Mortality signals | **Own book and national** in the main runs; **own book only** as a sensitivity run |
| A7-a Basis risk | **Per-shock factor:** θ_ins − 1 = β·(θ_pop − 1), with β ~ Uniform[0.5, 1.5] drawn once per shock |
| A7-b Memory | **Cumulative and moving A/E features** (4, 5). No recurrent (LSTM) policy |
| A7-c Scaling | **Fixed, hand-chosen constants** so every feature is of order 1, recorded here at B8 before training; no running normalisation |

**Why both signals.** Own-book A/E at N = 10,000 is very noisy: about 14 expected deaths a year for
40/20, so one year's A/E has an SD of about 26%, and a θ = 1.08 shock moves it about 0.3 SD. National
deaths at the same ages number in the tens of thousands, so the national A/E is precise. A sensible
insurer uses both; the own-only run shows what national data is worth.

**Why basis risk.** With θ_ins = θ_pop the national signal would read the book's shock almost
exactly, overstating what an insurer knows. Historically, 2004 and 2009 deaths were concentrated in
groups less likely to be insured. **Stated assumption:** the β range has no Sri Lankan data behind it
(no assured-lives table), like α.

**Why the memory features.** `MlpPolicy` has no memory. The cumulative and moving A/E let it use
multi-year evidence, which is how a sustained shock becomes detectable. A recurrent policy is slower
to train, harder to debug and harder to explain with SHAP; it is left as future work.

**Why fixed scaling.** Unscaled features make PPO learn badly. Fixed constants keep SHAP values in
natural units and runs reproducible.

**For H3.** The mortality signals and the surplus ratio are separate features.

**National deaths in simulation (B2, 4 Nov 2026).** The band is the book's current age ± 5 (11 single
ages, male). Deaths ~ Binomial(WPP 2018 population at each age, min(θ_pop·q_pop, 1)); expected deaths
use the central path; exposures are held at 2018 (only the noise level depends on them). About
4,000 deaths a year at ages 35–45, so the national A/E has an SD of about 1.6%.

**Checks (B8).** dtype float32; inside the declared bounds; no look-ahead.

**Scaling (B8, 4 Nov 2026).** Time remaining (n − t)/n; surplus ratio as in feature 2; every A/E
feature as A/E − 1; last multiplier (m_{t−1} − 1)/0.2; macro standardised with the 2001–2018 mean and
SD (ddof = 1): GDP growth 5.43 / 2.49, CCPI inflation 8.29 / 5.15, T-bill 10.59 / 3.84, LKR/USD
depreciation 4.36 / 5.24. All features clipped to [−10, 10]; values outside would indicate a bug.
The national feature is 0 for years before issue (2018 is the basis jump-off).

## 8 · Reward (A8)

A principled surrogate of "minimise ruin subject to fairness" (Phase T, T.5): not an exact equivalence.

r_t = E[γ·Φ(ρ_{t+1}) | s_t, m_t, true q_t] − Φ(ρ_t)
      − λ_fair·O_t − λ_smooth·(m_t − m_{t−1})² − C_ruin·1{ruin at year-end t}

Money terms are expressed as a share of E₀, the book's EPV of premiums at issue (§0).

| Item | Decision |
|---|---|
| A8-a Fairness | **Fair on true future mortality, plus recovery of a capital deficit** (definitions below) |
| A8-b Discount | **γ = 0.99** |
| A8-c Smoothness | **Included from the start**, small weight λ_smooth set by rule at F2 |
| A8-d Ruin penalty | **C_ruin set by a written rule**, checked at F2 so that early ruin never scores better than surviving. Starting point: u expressed in reward units |
| A8-e Shaping | **Potential-based** on the surplus ratio (Ng, Harada & Russell 1999); Φ = 0 at terminal states |
| A8-f Shaping noise | **Exact expectation** of the shaping term over this year's binomial deaths, given the true q. Ruin and the recovery allowance use realised claims |
| A8-g Calibration | **Before training only;** after training, repairs only for pre-written pathologies (below), at most two retrains |

**Fairness (A8-a).**
Overcharge O_t = max(0, m_t − m^ref_t)·IN_t·P·S / E₀, with

m^ref_t = m^f_t + max(0, Def_t) / (IN_t·P·S·ä′_{x+t:n−t})

m^f_t = (S·A′_{x+t:n−t} − ₜV·S) / (P·S·ä′_{x+t:n−t})

Def_t = u(1 + i)^t − Surplus_t

where ′ denotes values on the **fairness mortality** for the remaining term (amendment 3, §17): the
book's true insured mortality, but a shock counts only from the decision after its first year
(start ≤ t − 1), with the rest of its duration known to the simulator, not to the agent; in the
random-trend run the trend is the realised path to year t − 1, then its expected path. The shaping
always uses the true mortality of the current year, which drives that year's deaths.

- With no shock, A′ = A and ä′ = ä, so m^f_t = 1 exactly (because ₜV = S·A − P·ä).
- m^f_t is the level multiplier that, with the reserve already held, funds the remaining benefits on
  true mortality; the deficit term allows the insurer to rebuild capital to its no-shock path over
  the remaining premiums.
- **Stated points.** (1) The deficit includes ordinary claim noise as well as the shock, so
  policyholders also pay for bad luck: normal in experience-rated group business, arguable for
  individual reviewable term. (2) Once a shock has begun, the reference uses the simulator's
  knowledge of how long it lasts; legitimate because the reward defines fairness and is never
  observed by the agent. (3) A one-year shock (e.g. 2021) never raises m^f: by the time it counts it
  is over, so the only response the reward allows is recovery of the capital deficit.
- Undercharging is penalised only through solvency (shaping) and ruin.

**Why γ = 0.99.** Episodes are short (19 or 9 decisions). With γ = v ≈ 0.917 a ruin in year 18 would
carry 0.917¹⁷ ≈ 0.23 of the weight of one in year 1, undervaluing late-term solvency.

**Why expected shaping.** One year's death luck (±26% for 40/20) would otherwise dominate every
reward. Because the exact conditional expectation is used (not Φ at the expected surplus), the
expected return is unchanged and the shaping guarantee still holds. *(Corrected at F2, 6 Nov 2026:
this reason was overstated; the audit measured the effect, and the choice is kept. See §19, Stage F.)*

**Calibration procedure (A8-g).**
1. Each weight is set by a written rule with an actuarial reading, e.g. λ_fair just large enough that
   charging 1.2 forever in a no-shock world scores worse than 1.0; λ_smooth small; C_ruin and the
   shape of Φ by rule.
2. F2 audit with fixed policies only (constant m = 0.8, 0.9, 1.0, 1.1, 1.2; random; the credibility
   rule): sensible policies must score higher by more than the noise; no single term may dominate;
   early ruin must never score better than surviving; the expected-shaping choice must not change
   the ranking. Weights may be adjusted here, because no agent exists yet.
3. Weights, the two reward variants (higher fairness weight; higher solvency weight) and the
   pathology criteria are recorded here before any training.
4. After training the main agent, only the pathology criteria are checked. If none is triggered,
   nothing changes, even if results look weak. If one is triggered, find the cause first (usually a
   bug or scaling), fix it, retrain at most twice, and record an amendment (§17).

**Pathology criteria (thresholds fixed at F2, 6 Nov 2026: see "Weights and Φ" below):**
- the action barely changes across states;
- the action sits at a bound in more than 95% of steps;
- a policy sweep is flat in the mortality signals or in the surplus ratio;
- the premium reverses direction almost every year.

This replaces the research plan's open-ended loop (step 3.4: train, inspect, adjust, 3–5 iterations).

**Checks (B7).** Signs; the discounted shaping terms telescope; the static policy in a no-shock world
has O_t = 0 exactly; m^f_t = 1 exactly with no shock; typical magnitudes of order 1.

**Weights and Φ (fixed at F2, 6 Nov 2026, before training; `src/environment/reward_config.py`):**
in units of the capital u, C_ruin = 1; λ_fair = E₀/u (7.946 for Male 40/20, α 0.6); λ_smooth = 1;
Φ(ρ) = −C_ruin·N(−2.576ρ); γ = 0.99. Variants ×4: fairness (λ_fair × 4), solvency (C_ruin × 4).
Pathology thresholds: P1 SD of m < 0.005; P2 |a| ≥ 0.999 in > 95% of decisions; P3 sweep range of m
< 0.01 (both mortality signals, or the surplus ratio); P4 > 80% of consecutive changes reversing.
Audit and reasons: §19, Stage F.

## 9 · Episode end (A9)

- `terminated = True` at the end of the term, and at ruin when the stop flag is on (training).
- `truncated` is never used: the horizon is the policy term itself.
- Time remaining is in the observation, so the finite horizon is Markov.

**Why.** PPO estimates the value after truncation but not after termination; labelling the end of
the term as truncation would make the agent believe the book continues.

**Check (D7).** The last step sets `terminated`; calling `step` after the end raises an error.

## 10 · Randomness, seeding and pairing (A10)

- `reset(seed=...)` → `np.random.SeedSequence` → separate child streams for trend, shocks
  (including β), macro, own-book deaths and national deaths. Changing one component never shifts
  another.
- **Seeds (C2, 5 Nov 2026): tagged tuples.** Each book's seed is a tuple fed to `SeedSequence`:
  training `(20261105, 1, run, episode)` (run = the integer seed given to `reset`, which
  stable-baselines3 sets to the PPO seed; episode counted by the environment); evaluation
  `(20261105, 2, scenario, j)`; Stage D checks `(20261105, 3, check, j)`. Different tuples give
  independent streams, so training, evaluation and checks never share a book. PPO's own
  randomness comes from its `seed` argument, set to the run number.
- **Structural fact:** with no lapses, deaths do not depend on the premium. The same seed gives
  identical deaths for every pricing policy, so Phase 4 comparisons are exact pairs (common random
  numbers).
- **Consequence:** terminal assets are linear in the actions,
  A_n(m) = A_n(1) + S·P·Σ_t (m_t − 1)·IN_t·(1 + i)^(n − t).
  The learning problem is inference: telling a real shock from noise with lagged, noisy signals,
  traded against fairness.

**Checks (D7, D8).** Same seed → identical trajectory; two different action sequences with the same
seed → identical deaths, and the difference in terminal assets equals the formula to < 1e-9.

## 11 · Benchmarks (A11)

| Policy | Role |
|---|---|
| Static: m ≡ 1 | Primary benchmark (the frozen baseline) |
| Credibility rule (A11-a) | **Secondary benchmark, pre-registered.** m_t = clip(1 + Z·(A/E_cum − 1), 0.8, 1.2). **Decided at E2 (5 Nov 2026):** limited fluctuation, Z = min(1, √(expected deaths so far / 1,082)); own book only, complement = the basis (§19, Stage E) |

**Why.** Without it, "dynamic beats static" cannot be separated from "PPO beats a simple actuarial
rule". H1–H3 are unchanged. Scope to be confirmed with Prof. Perera.

## 12 · Scenarios and evaluation (E1-a, E2-b)

| Item | Decision |
|---|---|
| Scenario format | A file per scenario: θ_pop path by calendar year, k path or "random", macro path, **extra (catastrophe) insured deaths by year (E1-a)**, notes, sources; fingerprinted |
| Calibration | The five stress scenarios are calibrated in Phase 4, not here. Phase 3 builds the interface and two toy scenarios for testing |
| Guard | No scenario path is ever used by the training generator |
| E2-b Evaluation mode | **Deterministic actions:** `model.predict(obs, deterministic=True)` |
| Scenario files (E1, 5 Nov 2026) | JSON in `data/scenarios/`, format and checks in §19 (Stage E); three toy files in Phase 3 |
| Paired statistics (E3, 5 Nov 2026) | Money metrics: paired t interval; ruin: Newcombe's paired-proportion interval (method 10) |

**Why catastrophe claims.** The Easter 2019 attacks are a claims-concentration argument, not a
population-rate argument; a multiplier cannot represent several policyholders killed in one event.

## 13 · Training set-up carried forward (C5-a, T-1)

| Item | Decision |
|---|---|
| C5-a Set-up | Standard: one environment per run (`n_envs = 1`), PyTorch default threading, runs one after another. No speed-ups |
| T-1 Runs | 12 runs, Male 40/20 (below) |

| Run | Configuration | Seeds |
|---|---|---|
| 1–5 | Main: α = 0.6, all main settings | 5 |
| 6 | α = 0.5 | 1 |
| 7 | α = 0.7 | 1 |
| 8 | Reward variant: higher fairness weight | 1 |
| 9 | Reward variant: higher solvency weight | 1 |
| 10 | Sensitivity: 2-year population signal lag (A2-b) | 1 |
| 11 | Sensitivity: random-walk trend (A4-a) | 1 |
| 12 | Sensitivity: own-book signals only (A7-a) | 1 |

**Why 5 seeds on the main agent.** A single PPO run is unreliable; identical settings with different
seeds can give clearly different agents (Henderson et al., 2018, "Deep Reinforcement Learning that
Matters", AAAI). The spread across seeds is reported.

**Reproducibility caveat.** With default PyTorch threading, same-seed runs may differ very slightly
on some machines (like the NumPy-version caveat in Phase 2). Package versions, `n_envs` and threading
are recorded with every run.

**Open, to settle at training time:** whether an agent is trained for Male 60/10, and the optional 75%
no-shock sensitivity (§4). *Decided 6 Nov 2026 (§20, A5): neither.*

## 14 · Limits stated openly

- Reviewable premiums are an assumption; Sri Lankan in-force term premiums are normally guaranteed.
- No lapses: no demand response or selective lapsation; competitiveness exists only in the reward.
- The training shock generator, the 50% no-shock share and the basis-risk range are assumptions; the
  agent's behaviour is conditional on them.
- Macro variables are irrelevant by design in the main runs.
- The static liability yardstick slightly understates the dynamic insurer's surplus.
- The fairness reference uses information the agent does not have; the recovery allowance passes
  claim noise to policyholders.
- Population mortality proxies insured lives; α = 0.5–0.7 is an assumed range.
- All results are conditional on the simulated environment; none is a claim about a real insurer.

## 15 · Values deliberately left to later steps (decided with Nithika at that step, before training)

| Item | Step |
|---|---|
| Macro generator method | B4: **decided** 4 Nov 2026 (block bootstrap) |
| National deaths simulation details | B2: **decided** 4 Nov 2026 (current age ± 5) |
| Moving A/E window k and all scaling constants | B8: **decided** 4 Nov 2026 (k = 3; §7) |
| Seed ranges (training vs evaluation) | C2: **decided** 5 Nov 2026 (tagged tuples, §10) |
| Credibility standard for the secondary benchmark | E2: **decided** 5 Nov 2026 (limited fluctuation, 1,082; own book only) |
| λ_fair, λ_smooth, C_ruin, shape of Φ, the two reward variants, pathology thresholds | F2: **decided** 6 Nov 2026 (§8, §19) |

## 16 · Common failure modes (check before trusting any number)

1. **Look-ahead:** any year-t quantity in s_t.
2. **Year 0 handed to the agent:** m₀ must be 1, processed in `reset()`.
3. **α applied twice or outside `insured_q`.**
4. **θ_pop used for the book's claims:** the book uses θ_ins (basis risk); the national signal uses θ_pop.
5. **Interest credited before the premium is added.**
6. **End of term marked `truncated`.**
7. **Shaping on Φ(expected surplus)** instead of the expected Φ.
8. **Φ not zero at terminal states.**
9. **Training generator reading scenario files or calendar dates.**
10. **Changing a reward weight after seeing agent results** without an amendment.
11. **Shaping γ different from PPO's γ.** Potential-based shaping leaves the best policy unchanged
    only when its γ equals the agent's discount: `RewardParams.gamma` must equal PPO's `gamma`
    (both 0.99); the training script must assert it.
12. **Fairness reference seeing the future** (a shock before its first year is complete, or the
    future trend path): caught by the Stage C and C6 checks.
13. **Evaluation without an explicit scenario.** In evaluation mode, `reset` without a scenario
    draws the book from the training generators (a training shock in half of the books). Every
    Phase 4 evaluation must pass its scenario explicitly; the E2 harness will refuse to run
    without one. Found while building D1, where it moved one no-shock check book.

## 17 · Amendments

**Amendment 1 (4 Nov 2026, step B8).** Feature 2 and the shaping potential use
ρ_t = Surplus_t / (u(1 + i)^t) instead of Surplus_t / u. Reason: with Surplus_t / u a healthy book's
ratio grows from 1 to about 5.6 by year 20 from interest alone; dividing by u(1 + i)^t keeps "on
track" at 1 throughout, so the agent and SHAP read solvency the same way at every duration.
Ruin is unchanged (ρ < 0 ⇔ surplus < 0). Decided with Nithika before any training.

**Amendment 2 (4 Nov 2026, step B4).** The exchange-rate feature is the annual LKR/USD depreciation %,
not the LKR/USD level, and the macro training data are 2001–2018 (depreciation needs the previous
year). Reason: the level drifts from 77 to 162 over the data, so a bootstrapped level would jump
between unrelated years; the rate is stable and comparable. Decided with Nithika before any training.

**Amendment 3 (5 Nov 2026, Stage C review).** The fairness reference (A8-a) uses a separate
fairness mortality: a shock counts only from the decision after its first year (start ≤ t − 1),
with the rest of its duration known to the simulator; in the random-trend run the trend is the
realised path to year t − 1, then its expected path. Reason: as first built, the reference used the
book's true mortality for the whole remaining term, including shocks not yet begun (checked: a
training book with a 2029 shock had m^f = 1.079 in 2020). Loading premiums before any evidence was
then never penalised in shocked books, which would have encouraged a permanent margin, and it did
not match the protocol's wording ("the rest of any shock"). Counting a shock from the decision
after its first year ties fairness to when the first evidence can reach the insurer. The shaping is
unchanged (true current-year mortality). Decided with Nithika before any training.

## 18 · Supervisor review

**To discuss with Prof. Perera before locking:**
- The three decisions flagged IMPORTANT: A4-b (training shock generator), A8-a (fairness with recovery),
  A8-f (expected shaping).
- New assumptions: reviewable premiums (A1-b); basis-risk range β ∈ [0.5, 1.5] (A7-a).
- Scope of the credibility-rule benchmark (A11-a).
- Change from the first plan: the trend is central in the main runs (A4-a), after the no-shock ruin
  check (0.50% central vs 2.65% random trend).

**Approval:** 4 November 2026. Prof. Perera reviewed the Stage A decisions and approved proceeding,
on condition that each decision can be defended. No decision was changed.

## 19 · Step notes

**B1a — capital for every training α (`src/environment/capital_by_alpha.py` →
`results/tables/capital_by_alpha.csv`).** Phase 2 F3 computed the 99.5% no-shock capital only for
α = 0.6. Decision (4 Nov 2026): compute it for α = 0.5 and 0.7 by the F3 method, reusing the F3
functions unchanged (binomial deaths, no shock, capital at 9%, ruin = assets below the booked reserve
at any year-end, 99.5% quantile of the required capital with a 95% distribution-free interval).
Male 40/20 and 60/10, N = 10,000, 100,000 runs, seed SeedSequence((20261104, 1)). Phase 2 is unchanged:
the environment still uses the frozen F3 value for α = 0.6; this script recomputes α = 0.6 only as a
check. Result (99.5%, LKR m): Male 40/20 α 0.5 / 0.6 / 0.7 = 26.15 / 28.56 / 30.59 (F3: 28.25,
z = +1.42); Male 60/10 = 54.69 / 59.47 / 63.63 (F3: 59.49, z = −0.04); about 2.7–2.8 portfolio SDs
throughout. Checks: α = 0.6 agrees with F3 (difference within 3 combined SEs); capital rises with α and
as the ruin level falls; the U > u shortcut equals the explicit year-by-year ruin test; rerun gives a
byte-identical CSV (pinned NumPy 2.4.6).

**B1 — environment inputs (`src/environment/inputs.py`).** `load_env_inputs(EnvConfig(...))` is the
only way the environment reads Phases 1–2. It checks the baseline fingerprint against the tag constant
and `results/phase2_manifest.sha256`, reads P only through `static_premium`, builds the insured basis
q, survival, APVs and the frozen-basis reserves exactly as Phase 2, reads the capital (F3 for α = 0.6,
B1a otherwise) and loads the k model. Supported: Male 40/20 and 60/10; α 0.5 / 0.6 / 0.7; adopted;
i = 9%; N = 10,000 (and 100,000 at α = 0.6). Checks: a changed copy of the baseline file is refused;
all 8 supported configurations load; P equals the frozen premium; reserves equal `reserves.csv`
(< 1e-15); 0V = nV = 0; S·A¹ = P·ä; headline P = 2.288 per 1,000, capital LKR 28.25m,
E₀ = LKR 224.5m; 7 unsupported configurations are refused.

**B2 — mortality module (`src/environment/mortality.py`).** Trend paths in three modes: central (the
Phase 1 forecast), random (random walk with drift; the drift itself drawn once per path from its
estimation uncertainty) and replay. The book's q = min(θ_ins·α·q_pop, 1), with α applied only through
`insured_q`. National deaths at the current age ± 5 (decision above). Checks: the central path
reproduces the frozen insured cohort q for all 8 configurations (max gap 1.1e-16); 40,000 random paths
match the random walk's mean, variance and E[exp(b·Δk)] (max |z| 1.65); replay exact; the largest book
q at the largest possible insured shock (1.75) is 0.0365, so the cap is never reached; the WPP band
total for ages 35–45 is 1,663,798; the simulated national A/E is unbiased at θ = 1 and 1.08 with SD
1.56% ≈ 1/√E (expected 4,046 deaths, Male 2019).

**B3 — shock module (`src/environment/shocks.py`).** The A4-b mixture and the A7-a basis-risk link.
Checks on 200,000 draws per term (n = 20 and 10): no-shock share 0.499 / 0.498; start uniform on
1..n−1; duration uniform on 1..5 (10.4% / 22.3% truncated at the end of the term); θ_pop and β uniform
on their ranges (means 1.275 and 1.000); exact shock windows; θ_ins − 1 = β(θ_pop − 1); no shock in
year 0; training never gives θ < 1; replay accepts θ < 1 and refuses bad input. Note: a shock starting
in the last policy year cannot be responded to (the decision that year sees data only to the year
before); this follows from the uniform start and is kept.

**B4 — macro module (`src/environment/macro.py`).** Block bootstrap of 2001–2018 (decision above).
Checks on 50,000 paths of 20 years: every simulated year is an actual 2001–2018 vector; blocks are
consecutive years; row frequencies match the exact bootstrap weights (max |z| 1.09); the 2022 crisis
vector is never drawn; standardisation gives mean 0 and SD 1 on the training data.

**B5 — claims module (`src/environment/claims.py`).** Binomial deaths and capped catastrophe deaths
(E1-a). Checks (20,000 books of 10,000, static premium, α = 0.6): simulated PV loss matches the exact
mean and SD with no shock and with a sustained θ = 1.08 shock (Male 40/20: exact mean LKR 17.81m,
the E1 value; Male 60/10: 59.94m), all within the F2 rule (|z| < 3, SD within 2%); invalid q refused;
catastrophe deaths never exceed the lives in force.

**B6 — accounts module (`src/environment/accounts.py`).** One policy year in the §2 order. Checks:
m = 1, expected deaths, no shock: asset share = reserve at every year-end on all 8 configurations
(max gap 4.0e-17 per policy), so surplus = u(1 + i)^t; interest credited before the premium is caught;
terminal assets are linear in the actions (200 random paths, error < 1e-12); ruin = surplus < 0, and
zero surplus is not ruin.

**B7 — reward module (`src/environment/reward.py`).** The §8 reward with weights, Φ and C_ruin as
inputs (values at F2). Checks (with a test Φ only): m_f = 1 exactly with no shock; under a sustained
θ = 1.08 shock m_f at issue equals the shocked net premium ÷ P (1.0794 for Male 40/20); after a
one-year shock ends m_f returns to exactly 1; the recovery allowance is positive only with a deficit;
the static m = 1 is never overcharged; the expected shaping over the truncated binomial support equals
the full-support sum and a 200,000-draw Monte Carlo mean (|z| < 1), and differs from Φ at the expected
surplus (the Jensen trap avoided); realised shaping telescopes over 200 episodes (error 2e-16);
component signs correct.

**B8 — observation builder (`src/environment/observation.py`).** The 11 features of §7 with the scaling
above. Checks: values equal a hand calculation; no look-ahead for every decision year with lags 1 and 2
(perturbing any later data leaves the observation unchanged); the national feature is 0 before data
exist; an on-track book reads surplus 1 and A/E 0; clipping; decision years outside 1..n−1 refused.

**B7 change (5 Nov 2026, amendment 3).** `step_reward` gains `q_fair` (default: the true mortality),
used only for the fairness reference; the shaping keeps the true current-year mortality. New check:
q_fair changes the fairness reference and never the shaping.

**B8 change (5 Nov 2026).** `build_observation` gains `terminal=False`. With `terminal=True` it also
accepts t = n, the observation returned with the end of the term, which Gymnasium requires but PPO
does not use for learning (the value of a terminal state is 0). Decision-year observations are
unchanged; one extra check.

**Stage C — `InsurancePricingEnv` (`src/environment/insurance_env.py`).** The class only wires the B
modules together.
- **C1 spaces.** Action `Box(-1, 1, (1,))`, m = 1 + 0.2a; observation `Box(-10, 10, (11,))`, float32.
- **C2 reset.** Draws the whole book from its seed (§10), each part from its own stream: trend, shocks
  (with β), macro, own-book deaths, national deaths. Deaths are drawn at reset because they do not
  depend on the premium, which makes the pairing exact. With a central trend the book's mortality is
  the frozen basis q itself (exact); the k model is used only when the trend departs from central
  (random-trend run, replayed paths). Policy year 0 is processed inside `reset` with m₀ = 1. A ruin in
  year 0 of a training book raises an error: it cannot happen in practice (no year-0 shocks or
  catastrophes in training; it would need about 7 SD of excess deaths).
- **C3 step.** One policy year in the §2 order; reward from B7 with the fairness mortality of
  amendment 3, built for each decision year; `terminated` at the end of the term, and at ruin in
  training; `truncated` never used. In evaluation the book runs to the end of the term with the
  premium frozen at m = 1 after ruin, and the ruin penalty counts only the first ruin. `info` carries
  the year, m, premium, claims, deaths, in-force, assets, liability, surplus, ruin flags, θ_pop,
  θ_ins, the shock details and every reward component (including m^f, m^ref and the deficit).
- **Sensitivity settings.** `lag = 2` (the population signal only; macro keeps a 1-year lag, as A2-b
  is about the population signal); `trend = "random"`; `signals = "own"`, implemented by holding the
  national feature at 0 (a constant carries no information, and the observation keeps the same shape
  as the main runs). Scenarios (θ paths, Δk, macro, catastrophe deaths) are accepted only in
  evaluation. Catastrophe deaths are not part of the expected shaping or the fairness reference;
  this is harmless because rewards are not used in evaluation.
- **C4.** Gymnasium `check_env` and stable-baselines3 `check_env` pass with no warnings (warnings
  treated as failures) for Male 40/20 and 60/10.
- **C5.** `make_env` wraps one environment in `Monitor` (episode returns and lengths). Checked in a
  short PPO run: PPO seed 3 gives books (20261105, 1, 3, 0), (…, 3, 1), …; a rerun with seed 3 gives
  the same books; seed 4 gives different ones.
- **Checks.** Year 0 processed with m₀ = 1; same seed → identical book; the episode counter
  advances; explicit seeds only with tags 2 or 3; scenarios refused in training; a static episode
  runs 19 decisions with m = 1 and zero fairness penalty and ends terminated with time remaining 0;
  step after the end refused; actions clipped; NaN refused; ruin ends a training episode and
  evaluation continues at m = 1; scenario shocks and catastrophe deaths replayed exactly; fairness
  timing: a 2029–33 shock first counts at the 2030 decision, a one-year 2021 shock never raises m^f,
  with no shock q_fair equals the basis exactly, and the random-trend reference is realised to t − 1
  then expected. Reruns give identical output. The checks use the B7 test reward parameters.

**C6 — independent wiring check (`src/environment/check_wiring.py`).** Rebuilds 180 episodes without
the class (3 configurations × 4 settings × 15 books, 84 with a shock; random actions including
out-of-range values), recomputing every observation, reward, asset and surplus by hand from the
protocol formulas (expected shaping over the full binomial support; fairness with amendment 3).
Result: every observation identical; reward 1.1e-15, assets and surplus 0, m^f 6.7e-16. Four planted
bugs were each caught: the fairness reference counting a shock from its start year; the wrong
mortality fed to the reward; expected deaths shifted by a year; the national age band off by one.

**Stage C review (5 Nov 2026).** Before running Stage C, every connection between the class and the B
modules was traced and every concept rechecked against this protocol: timing (year 0 in `reset`;
observations from data to t − 1), surplus and ruin (identical definitions in accounts, reward and
observation), terminal handling (Φ = 0 at the end of the term and at ruin, consistently in the
shaping and in `terminated`), the A/E bases, the national signal (θ_pop, central-path expectation),
the book (θ_ins), the recovery deficit, and stable-baselines3 seeding. One flaw was found and fixed
(amendment 3); three smaller points were recorded (failure mode 11; catastrophe deaths outside the
reward in evaluation; macro lag in the lag-2 run).

**D6 prediction note (written 5 Nov 2026 before any D6 simulation was run, corrected once before
delivery as recorded below; committed to the repository before `constant_policies.py` is run there).** Set-up, decided 5 Nov 2026: constant m = 0.8, 0.9, 1.0, 1.1,
1.2 and a random policy (a_t ~ Uniform[−1, 1] each year), applied at the decisions t = 1, …, n − 1
(year 0 is m = 1); two worlds, no shock and the sustained evidence shock θ = 1.08 over the full term
(Phase 2 E1); Male 40/20 and 60/10, α = 0.6, central trend, N = 10,000, evaluation mode; 5,000
books per world, the same books for every policy.

*Deductive predictions (pass criteria).* With no lapses the deaths do not depend on the premium,
so by the A10 linearity E[A_n(m)] = u(1 + i)^n − N·L(θ)(1 + i)^n + (m − 1)·N·P·Σ_{t=1}^{n−1} ₜp′ₓ(1 + i)^{n−t},
with ₜp′ₓ on the world's mortality and L(θ) the Phase 2 E1 loss (0 with no shock). Expected
terminal assets at expiry, LKR m:

| Policy, world | m = 0.8 | 0.9 | 1.0 | 1.1 | 1.2 | lever per unit of m |
|---|---|---|---|---|---|---|
| Male 40/20, no shock | −67.62 | 45.35 | 158.32 | 271.30 | 384.27 | 1,129.72 |
| Male 40/20, θ = 1.08 sustained | −167.15 | −54.32 | 58.51 | 171.34 | 284.17 | 1,128.30 |
| Male 60/10, no shock | −164.62 | −11.89 | 140.83 | 293.56 | 446.28 | 1,527.26 |
| Male 60/10, θ = 1.08 sustained | −305.34 | −153.21 | −1.08 | 151.06 | 303.19 | 1,521.34 |

The random policy has E[m_t] = 1, independent of the deaths, so its mean equals the m = 1 column.
The table is for the policy charged as intended in every year. In evaluation mode the premium is
frozen at m = 1 after ruin (A6-a); by the same linearity, on every book
A_n(intended) = A_n(charged) + P·Σ_t (m_t intended − m_t charged)·IN_t·(1 + i)^{n−t} exactly, so the
freeze is undone without approximation. Pass criteria: (1) the mean of A_n(intended) of every
policy lies within 3 SE of this table; (2) every paired mean difference from m = 1 lies within 3 SE
of (m − 1) × lever; (3) the freeze effect A_n(charged) − A_n(intended) has the sign of (1 − m) on
every book (0 for m = 1 and for books never ruined), and the multiplier charged equals the one
intended up to the first ruin; (4) ruin is monotone in m on every book (with identical deaths the
surplus at every year-end before a ruin rises with m), so the ruin rate is monotone in m.

*Correction record (5 Nov 2026, before delivery).* The first version of this note compared the
table directly with the simulated terminal assets and so omitted the post-ruin freeze (A6-a).
The first development run of `constant_policies.py` stopped at its first check: for Male 40/20 with
no shock, m = 0.8 lay 135 SE above the table, because most m = 0.8 books are ruined and are then
charged m = 1. The table itself is unchanged; criteria (1)–(3) were rewritten as above (undo the
freeze exactly, then test). No ruin rate or other D6 output was seen before this correction; the
judgement predictions below are unchanged from the first version.

*Judgement predictions (recorded, not pass criteria; rough reasoning from the expected PV surplus
u + E[PV of extra premium] − E[PV loss] against the PV loss SD of Phase 2 F1).* Ruin rates:
- No shock, both policies: m = 1.1 and 1.2 below 0.1%; m = 1 about 0.5% (the capital level).
  Male 40/20: m = 0.9 between 15% and 45%; m = 0.8 above 85%. Male 60/10: m = 0.9 above 60%;
  m = 0.8 above 95%.
- θ = 1.08 sustained: m = 1.1 between 0.2% and 2% for both policies (the 10% loading from year 1
  outweighs the shock cost of about 7.9% of EPV premiums); m = 1.2 below 0.1%; m = 0.9 above 70%
  (40/20) and above 95% (60/10). No prediction is recorded for m = 1 in this world: the D3–D4 runs
  (static policy under the F2 shocks) were seen during development before this note was written.
- Random policy: close to the m = 1 rate in each world (the extra premium noise is small).

**B7 and B8 change (5 Nov 2026, found in D7).** When every life in the book has died (possible only
in an evaluation scenario where θ·q reaches 1), the own-book A/E features were 0/0 = NaN, so the
observation left its declared space and a trained agent would have produced a NaN action (refused by
`step`); the recovery allowance divided by zero. Now an A/E feature with no expected deaths is 0
(no experience to read), a non-finite observation raises an error instead of reaching the agent,
and with no lives left the recovery allowance is 0. No value changes while lives remain in force
(the Stage C and C6 checks give identical output). New checks in B7 and B8.

**Stage D — verification against Phase 2 (the bridge).** All runs use the B7 test reward parameters
(rewards play no part in D1–D6), evaluation mode, an explicit θ scenario, and Stage D book seeds
(20261105, 3, check, j). Phase 2 tables are read, never rewritten.
- **D1–D2 deterministic (`bridge_deterministic.py`).** Inside a context manager the binomial draw is
  replaced by its mean IN_t·q_t; nothing else in the environment changes. D1 (no shock, Male 40/20
  and 60/10 × α 0.5/0.6/0.7): in-force, deaths, premiums, claims, fund and reserve equal Phase 2 D4
  (`expected_cashflows.csv`) in every year, max gap 5.5e-16 per policy; the surplus is u(1 + i)^t;
  every decision observes surplus ratio 1 and A/E 0; m^f = 1 and no fairness penalty. D2 (θ 1.08
  and 1.48, full-term and 2021-only windows, 36 books): the 18 headline paths equal Phase 2 E4
  (`shortfall_path.csv`: shortfall, in-force, reserve) at every 1 January, max gap 7.3e-16 per
  policy; the PV at issue of the expiry shortfall equals N·L(θ) of E1 on every shocked book of both
  policies (max relative difference 1.1e-13); headline sustained θ = 1.08 shortfall on 1 Jan 2032
  LKR 36.95m (E4: 36.95m).
- **D3–D4 Monte Carlo (`bridge_monte_carlo.py` → `results/tables/env_bridge_monte_carlo.csv`).**
  20,000 books per case, static policy. D3 (no shock, 6 cases): mean PV loss within 3 SE of 0
  (largest |z| 1.94); SD within 2% of Phase 2 F1 (largest 0.35%); mean deaths within 3 SE; ruin
  0.45%–0.52%, consistent with 0.5% in every case (largest |z| 1.01; z uses the binomial SE of the
  books plus that of the 100,000-run capital estimate). D4 (the eight shocked F2 cases): the F2 rule
  holds in every case (largest |z| 1.26, largest SD gap 0.92%). Static ruin, recorded: Male 40/20
  sustained θ 1.08: 17.45%, θ 1.48: 100%; 2021-only θ 1.08: 0.71%, θ 1.48: 2.73%. Male 60/10:
  50.97%, 100%, 1.08%, 25.30%.
- **D5 random trend (`random_trend_check.py` → `results/tables/env_random_trend.csv`).** Static,
  no shock, α 0.6, 20,000 books. Jensen loss (trend-only exact valuation, 200,000 paths): Male 40/20
  LKR 0.225m = 0.10% of E₀; Male 60/10 LKR 0.123m = 0.016% of E₀ (the 4 Nov scratch figure for
  40/20, ≈ 0.06%, was a rough estimate). The trend part of the environment's books agrees with it
  (z +1.16 and −0.27). SD of the PV loss 13.81m and 25.15m (claim noise only: 10.24m, 21.91m).
  No-shock ruin with a random trend: 2.60% and 1.15% (central path: 0.5%). Recorded, not tuned to:
  the 99.5% capital label holds on the central path only. *History:* the first version tested the
  raw mean PV loss against the trend-only value; Male 60/10 gave z = −3.09. Decomposing each book's
  PV loss into its trend part (E[PV | path], exact) and claim noise showed the trend part in
  agreement and the claim noise at −3.4 SE on that seed set; two independent replicate seed sets gave
  +0.6 and +1.1 (random trend) and +0.4 and +1.3 (central trend, same death streams), and D3–D4
  test the claim noise on 280,000 books. The check was redesigned to the trend part, which is what D5
  is about; seeds and books were not changed. The raw mean is still reported (z −3.09) as information.
- **D6 constant and random policies (`constant_policies.py` → `results/tables/env_constant_policies.csv`).**
  Every pass criterion of the prediction note holds: all 24 means of A_n(intended) within 3 SE of the
  table (largest |z| 2.35, the 60/10 random policy in the θ 1.08 world); all paired differences
  within 3 SE (largest 2.18); the freeze effect has the sign of (1 − m) on every book; ruin monotone in
  m on every book. Ruin rates, Male 40/20 no shock m = 0.8 / 0.9 / 1.0 / 1.1 / 1.2 / random: 88.42% /
  23.54% / 0.42% / 0% / 0% / 1.42%; θ 1.08: 99.82% / 82.52% / 17.58% / 0.34% / 0% / 21.60%. Male
  60/10 no shock: 99.94% / 59.10% / 0.40% / 0% / 0% / 5.72%; θ 1.08: 100% / 99.82% / 51.34% / 0.20%
  / 0% / 51.90%. Judgement predictions: 9 of the 11 statements held. Missed: Male 60/10 m = 0.9
  with no shock (59.10% against "above 60%"); and the random policy, predicted close to m = 1, was
  close in the θ 1.08 world but ran 3 to 14 times higher with no shock (1.42% against 0.42% for 40/20; 5.72% against 0.40% for
  60/10). Reason, recorded after the run: a premium drawn uniformly on [0.8, 1.2] each year adds
  a premium-income variance of the same order as the claim noise (for 60/10, P·N is large relative
  to u), and ruin depends on the worst year-end, not the mean. Read for later: unsteady pricing costs
  solvency even when it is fair on average, which supports keeping the smoothness term (A8-c).
- **D7–D8 (`check_environment.py`, named tests, warnings as errors).** no_look_ahead (260
  perturbations: θ_ins, θ_pop, catastrophe deaths, dk and macro of year t, every year, both
  policies, lags 1 and 2: s_t never moves; θ_pop reaches the agent exactly at t + lag and never
  moves the book's deaths); same_seed_identical (training and evaluation, fresh instances, reseeding:
  byte-identical); action_clipping; invalid_action (NaN, ±inf, wrong shape); ruin_threshold
  (surplus +1e-9 not ruin, −1e-9 ruin; penalty once; training stops, evaluation continues at m = 1);
  episode_end; q_cap (θ = 10⁶: q capped at 1, the whole book dies, the episode completes with finite
  in-space observations); pairing (400 evaluation books × 3 action sequences: identical deaths and
  in-force, terminal-asset difference equal to the linear formula, max error 5.3e-13). All PASS.
- **Planted bugs, each caught by at least one Stage D check:** interest credited before the premium;
  the book's deaths drawn on θ_pop instead of θ_ins; the macro feature reading year t; no premium
  freeze after ruin; the shock ignored in the book's deaths; capital read at the 99% level; year 0
  charged at m = 1.1; national deaths drawn from the book's death stream.
- **Run times (2-core cloud machine):** D1–D2 1 s; D3–D4 about 17 min; D5 about 3 min; D6 about 9 min;
  D7–D8 about 15 s.

**Stage E — scenarios, evaluation harness and paired statistics.**
- **E1 scenario files (`src/environment/scenarios.py`, `data/scenarios/`).** One JSON file per
  scenario. Required keys: `name` (= the file stem), `status`, `seed_id` (evaluation books use
  (20261105, 2, seed_id, j), so every policy sees the same books), `theta_pop` and optional
  `theta_ins` (calendar year → multiplier; unlisted years 1.0; θ < 1 allowed; default θ_ins = θ_pop),
  `trend` ("central", "random" or a full dk path; central/random must match the environment's
  setting, a mismatch is refused), `macro` ("generator" or a full path of the four variables),
  `extra_deaths_per_10000` (catastrophe deaths per 10,000 policies, scaled to N and rounded), `notes`,
  `sources`. Unknown or missing keys, years outside 2019–2038, non-positive or non-finite values,
  and incomplete dk or macro paths are refused. Fingerprint: SHA-256 with line endings normalised,
  recorded with every evaluation. Three toy files only (seed ids 901–903, labelled toy, not
  calibrated): `toy_sustained_shock` (θ 1.08 in 2021–2025), `toy_catastrophe_improvement` (5 extra
  deaths per 10,000 in 2019; θ_pop 0.95 and θ_ins 0.97 in 2030–2033; an explicit macro path),
  `toy_no_shock`. The five stress scenarios are calibrated in Phase 4. Checks: replay reproduces
  θ_pop, θ_ins, the book's q, catastrophe deaths and macro exactly (40/20, 60/10; N = 10,000 and
  100,000); catastrophe deaths add to the same book's binomial deaths; training mode refuses
  scenarios; the training-path modules never import or read scenario files; 12 malformed files
  refused; the fingerprint ignores line endings and changes with the content.
- **E2 credibility benchmark, decided 5 Nov 2026 (A11-a).** m_t = clip(1 + Z_t(A/E_t − 1), 0.8, 1.2),
  A/E_t over the book's own deaths and expected deaths (in-force × basis q) in years 0 … t − 1;
  Z_t = min(1, √(expected deaths in years 0 … t − 1 / 1,082)): classical limited-fluctuation
  credibility, full credibility at 1,082 expected deaths (90% probability of being within 5%).
  Own book only; the complement of credibility is the basis (m = 1). Reasons: a textbook standard
  that takes no parameter from our own training generator (Bühlmann would); and with the same
  information as the own-only PPO run (run 12) it gives a like-for-like comparison, while the main
  agent against this rule shows the value of the national signal as well as of RL. Expected deaths,
  not observed deaths, set Z, so Z does not move with the A/E it weights. For Male 40/20 (α 0.6),
  Z = 0.116 / 0.274 / 0.424 / 0.711 at the decisions in 2020 / 2024 / 2029 / 2038.
- **E2 evaluation runner (`src/environment/evaluate.py`).** Policies: static, constant m, random,
  credibility, PPO (`predict(obs, deterministic=True)`, E2-b). `evaluate(policy, env, scenario_file,
  books)` refuses to run without a scenario file (failure mode 13), with an environment not in
  evaluation mode, or with no books. Metrics per book: insolvent; ruin year; terminal surplus;
  minimum surplus and minimum surplus ratio; mean multiplier charged; premium volatility (RMS
  year-on-year change in m from m₀ = 1, the quantity the smoothness term penalises); PV at issue of
  the policyholder cost Σ v^t (m_t − 1) IN_t P S; PV of the deficit at expiry; total deaths. All use
  the multiplier charged (m = 1 after ruin). Checks: on 100 books × 4 policies × 2 policies of
  insurance (toy sustained shock) every metric equals a hand calculation from the book; the
  credibility rule equals a recomputation from the book's own A/E; every policy saw the same deaths;
  static on `toy_no_shock`, 5,000 books: ruin 0.50% (z +0.00), mean terminal surplus 158.66m against
  u(1 + i)^n = 158.32m (z +0.41), policyholder cost and volatility exactly 0; deterministic static on
  the toy sustained shock reproduces the Phase 2 expiry value exactly (40/20: 131.7177m; 60/10:
  68.8457m); guards and the PPO wrapper (always deterministic) tested.
- **E3 paired statistics (`src/environment/paired_stats.py`).** Money metrics: mean paired
  difference with a 95% t interval. Ruin: difference of paired proportions with Newcombe's hybrid
  score interval (Newcombe 1998, Statistics in Medicine 17:2635–2650, method 10: Wilson intervals of
  each proportion combined through the pair's correlation, corrected by n/2 when positive). Reason:
  ruin rates are small (0.5% at the capital level), where the Wald interval covers too rarely.
  Checks: reproduces 8 of Newcombe's published Table III method 10 intervals to 4 decimals;
  coverage over 4,000 replications of 1,000 paired books: t interval on a skewed money metric
  0.948 (criterion 0.95 ± 0.015); Newcombe on correlated ruin 0.5% vs 2.0%: 0.963, and 0.5% vs 0.3%:
  0.999 (criterion ≥ 0.93; Wald 0.916 and 0.864); identical policies give exactly 0.
- **Planted bugs, each caught:** θ_ins dropped in replay; catastrophe deaths not scaled to N;
  credibility Z on observed deaths; Newcombe's φ uncorrected; every evaluation book on the same seed.

**Stage F — training readiness.**
- **F1 timing (`timing.py` → `results/tables/f1_timing.csv`).** Measurement only, in the standard
  set-up (C5-a). On the 2-core cloud machine used to build Phase 3: environment alone about 1,600
  steps/s; PPO about 29 min per million steps, so 12 runs take about 5.7 h at 1 million steps each
  (2.9 h at 0.5M, 11.5 h at 2M). The number for Nithika's laptop is in `f1_timing.csv`. The training
  budget (steps per run) is decided at training time with these numbers; nothing here is a result.
- **F2 reward audit (`reward_audit.py` → `results/tables/reward_audit_components.csv`,
  `reward_audit_generator_cost.csv`).** Eight fixed policies (constant m = 0.8, 0.9, 1.0, 1.05, 1.1,
  1.2; random; the credibility rule), 10,000 training-generator books each (the same books for every
  policy; training mode; Male 40/20, α 0.6). With unit weights the discounted overcharge O,
  smoothness M and ruin R are recorded per book, so the score under any weights is −λ_fair·O −
  λ_smooth·M − C_ruin·R plus the shaping. **Shaping (reminder #7):** the shaping adds the same constant
  to every policy, because ρ₁ (after year 0, m₀ = 1) is identical on paired books, so it cannot change
  the ranking under any Φ; measured, every policy's mean shaping is within 3 SE of −E[Φ(ρ₁)] = 0.0071.
  Static ruin in the training mix: 4.37%; credibility rule 1.23%; 1.05 forever 1.12%. The generator's
  shocks cost the static insurer 1.86% of E₀ on average (LKR 4.18m): the reference for the agent's
  implicit loading (§4 required report).
- **F2 weights, decided 6 Nov 2026 before any training (`reward_config.py`).** In units of the
  capital u ("ruin units"): **C_ruin = 1** (ruin costs the capital); **λ_fair = E₀/u** (overcharging
  policyholders by LKR x costs x/u, one for one; Male 40/20, α 0.6: 7.946); **λ_smooth = 1** (a
  one-off 10% premium change costs 1% of a ruin); **Φ(ρ) = −C_ruin·N(−2.576ρ)** (minus an approximate
  probability of eventual ruin given the surplus ratio: 0.5% on the no-shock path, 50% at ρ = 0;
  affects learning only); **γ = 0.99**, equal to PPO's γ (failure mode 11, asserted in the F1 and F3
  scripts and in training). **Variants (runs 8 and 9): ×4** — fairness: λ_fair × 4; solvency:
  C_ruin × 4, with Φ scaled with it. The weights depend on the configuration only through E₀/u.
  Rejected: the plan's example rule (λ_fair just large enough that 1.2 forever loses to 1.0 with no
  shock), which the audit showed makes a permanent margin optimal in the training mix (obstacle #11).
  Audit scores without the common shaping constant (SE), main / fairness / solvency: static −0.039 /
  −0.039 / −0.157; credibility −0.023 / −0.044 / −0.056; 1.05 forever −0.526 / −2.068 / −0.557; 0.9
  forever −0.350 / −0.350 / −1.371; random −0.894 / −2.148 / −0.988. Checks (all pass): static beats
  every permanent margin, every discount and the random policy by more than 2 SE under all three
  weightings; under the main weights the credibility rule beats static (z +7.9), so responding to
  evidence pays; under the fairness variant static beats it (z −2.5), a real trade-off; no single
  term dominates the credibility rule's score (fairness 32%, smoothness 19%, ruin 49%); early ruin
  cannot score better than surviving (−C_ruin·γ^τ is more negative the earlier the ruin, and
  overcharging is never needed to survive: charging up to m^ref costs nothing). A permanent margin
  would pay only if ruin were priced about 18 times higher than the capital.
- **A8-f rationale, corrected (6 Nov 2026; decision unchanged).** The reason given at A8-f ("one
  year's death luck would otherwise dominate every reward") was overstated. Measured in the audit:
  the expected shaping removes this year's death luck from each step's reward, but over an episode
  it adds 5–14% to the SD of the return (static 0.178 → 0.188; credibility 0.096 → 0.109), whereas
  realised shaping telescopes and adds none. Neither can change which policy is best (above), so no
  result depends on the choice; only learning speed can differ, and the direction is not clear for
  PPO's default advantage estimate. The approved choice (expected) is kept. Decided with Nithika.
- **Reminder #8 (recovery allowance), measured.** The credibility rule paid almost no fairness
  penalty (O = 0.0009): it raises premiums mostly when the surplus is below its path, which the
  recovery allowance permits even when the deficit is claim noise (stated point (1) of A8-a). The
  evaluation runner now also reports `pv_above_reference`, the PV of premium charged above m^ref:
  the part of any loading that is a pure margin; the rest of the policyholder cost is recovery or a
  shock response.
- **Pathology criteria, thresholds fixed 6 Nov 2026 (`reward_config.py`, `pathology.py`).** Applied
  after training to the agent's deterministic actions on 1,000 training-generator books (book seeds
  (20261105, 3, 97, j)): P1 flat action, SD of m < 0.005; P2 stuck at a bound, |a| ≥ 0.999 in more
  than 95% of decisions; P3 flat sweep, with the other features at the static policy's median
  observation, the range of m below 0.01 over either both mortality signals (own cumulative A/E − 1
  from −0.5 to +0.5 and national A/E − 1 from −0.1 to +0.3) or the surplus ratio (0 to 2); P4
  oscillation, more than 80% of consecutive changes (both |Δm| > 0.001) reversing direction. The
  detector was checked on known policies: static triggers P1 and P3; constant 1.2 P1, P2, P3;
  alternating 0.9/1.1 P4; a linear evidence rule none.
- **F3 plumbing (`plumbing.py`).** 20,480 PPO steps (run seed 999), saved to `models/f3_plumbing.zip`
  and reloaded (identical deterministic actions on 200 observations), run through the evaluation
  harness, TensorBoard log written. Not a result; the model and log are not kept in git.
- **F4 freeze (`freeze_environment.py` → `models/environment_spec.json`).** Fingerprints of the
  environment code (14 files), the Phase 2 code it reads (5), its data inputs (9) and every scenario
  file; the reward weights for all 8 supported configurations × 3 variants; package versions.
  `check_environment_spec()` refuses to run if anything differs (tested: a changed reward.py, a
  changed scenario, a missing file and a changed weight are refused). The script never overwrites
  the spec; a change needs deletion, re-freezing and a dated amendment.

**Stage G — close-out (6 Nov 2026).**
- **G1 departures from the plan (`Phase3_Gymnasium_Environment_Plan.docx`, 3–4 Nov 2026).**

| Plan | Built | Why |
|---|---|---|
| Research plan: 240 monthly steps | Annual steps (A1) | Premiums annual, claims at year-end; no monthly Sri Lankan mortality |
| T-1: 9 training runs | 12 runs (§13) | Three sensitivities added at Stage A: 2-year lag, random trend, own-book signals |
| A4-b starting point: a shock starts each year with p ≈ 1/15 | Mixture: 50% of books no shock, otherwise one shock (start, duration 1–5, θ_pop ~ U[1.05, 1.50]) with basis risk β ~ U[0.5, 1.5] | Decided at A4-b and approved with Stage A; a fixed no-shock share keeps any margin incentive measurable |
| A4-a recommendation: random trend in training | Central trend in the main runs; random trend as sensitivity run 11 | No-shock ruin 0.50% central against 2.65% random (D5 confirms 2.60%) |
| A8-a: oracle fair multiplier on the true mortality | Fairness mortality counts a shock only from the decision after its first year (amendment 3) | Found in the Stage C review: the reference saw shocks before they began |
| A8-f reason: expected shaping removes death luck | Kept; reason corrected at F2 | The audit measured the effect (5–14% higher episode-return SD); ranking provably unaffected |
| A8-g example rule: λ_fair just large enough that 1.2 loses to 1.0 with no shock | Money equivalence: C_ruin = 1 (the capital), λ_fair = E₀/u | The example rule makes a permanent margin optimal in the training mix |
| Layout: one `check_environment.py` for C4 and D | Separate scripts per step (`check_wiring.py`, `bridge_*.py`, `random_trend_check.py`, `constant_policies.py`, `check_environment.py`) | Long Monte Carlo runs kept apart from fast checks |
| D6 includes the credibility rule | Credibility rule in the F2 audit and the E2 harness | Its standard was fixed only at E2 |
| E1: two toy scenarios | Three (adds `toy_no_shock`) | Needed for the E2 static no-shock check |
| E3: paired confidence intervals | t interval for money; Newcombe (1998, method 10) for ruin | Small ruin rates; Wald covers too rarely (measured) |
| E2 metrics (plan step 4.8) | Adds `pv_above_reference` | Reminder #8: separates a pure margin from recovery |
| Not in the plan | Observation and reward guards for a book with no lives left (D7); failure mode 13 (evaluation without a scenario) | Found while building Stage D |

- **G2 reproducibility (`src/environment/run_phase3.py`).** Checks the environment against
  `models/environment_spec.json`, backs up the 6 result tables and the frozen files outside the
  repository, reruns the 24 check scripts in order (timing excluded), and requires the 6 tables
  byte-identical and the spec and 3 scenario files unchanged. Writes `results/phase3_manifest.sha256`
  (10 lines). Nothing is deleted. On the 2-core cloud machine: 36 minutes, PASS (about twice that on Nithika's laptop).
- **G3 supervisor note (for Prof. Perera).** "Phase 3 is complete. The simulated insurer
  (`InsurancePricingEnv`) implements every Stage A decision you approved on 4 November, with three
  dated amendments made before any training: the surplus scale of the observation, the
  depreciation form of the exchange-rate feature, and a correction so that the fairness reference
  counts a shock only once its first year has been observed. With the premium held at the static
  level it reproduces Phase 2 exactly: deterministic paths to 1e-15 per policy, and the Monte Carlo
  loss, SD and 0.5% ruin within sampling error on 20,000 books per case. Look-ahead, pairing, ruin,
  edge-case and planted-bug tests all pass. The reward weights were fixed on 6 November from an audit
  of eight fixed pricing policies, before any agent exists: ruin is priced at the capital and
  overcharging at its money value, so a permanent margin is clearly penalised while responding to
  evidence is rewarded; two ×4 variants test the trade-off. Pathology criteria for after training are
  written down. The environment is frozen by fingerprint, and the full set of checks reruns with
  byte-identical results. Training (12 runs, about 11.5 hours on my laptop at one million steps each)
  is next; the budget per run will be set from the first learning curve."
- **G3 tag.** `phase3-environment`, on the commit that adds this note and the manifest
  (`models/environment_spec.json` is part of that commit's tree).

## 20 · Training protocol (Phase 3b), locked 6 Nov 2026 before any training run

Plan: `Phase3b_Training_Plan.docx` (6 Nov 2026). Integrity rules: no stress scenario is run during
Phase 3b (validation and pathology checks use training-generator books with check seeds); the
budget rule is fixed here before run 1; nothing about the reward or the environment changes because
results look weak (A8-g); every run is recorded next to its model.

| ID | Decision (6 Nov 2026) | Reason |
|---|---|---|
| A1 PPO hyperparameters | stable-baselines3 2.8.0 defaults, untuned: learning rate 3×10⁻⁴ constant, `n_steps` 2,048, batch 64, 10 epochs, GAE λ 0.95, clip 0.2, entropy 0, value-loss weight 0.5, gradient clip 0.5, advantage normalisation on, `MlpPolicy` (two hidden layers of 64, separate policy and value networks); γ = 0.99 (failure mode 11); no VecNormalize (A7-c); CPU | No researcher degrees of freedom; the constant learning rate makes a checkpoint at step B identical to a B-step run |
| A2 Training budget (IMPORTANT) | Run 1 (main, seed 1) trains to a cap of 2,048,000 steps with a checkpoint every 102,400 steps (50 rollouts of 2,048; 20 checkpoints). Each checkpoint is scored on the same 1,000 validation books from the training generator (book seeds (20261105, 3, 100, j), training mode, main reward, deterministic actions): the mean return. B = the earliest checkpoint ≥ 512,000 such that no later checkpoint's mean return exceeds it by more than 2 paired SE (SE of the per-book difference). If B > 1,536,000, run 1 is retrained from scratch to 4,096,000 (40 checkpoints; the first 2,048,000 reproduce) and the rule is applied again | Too little training would make RL look bad for reasons unrelated to dynamic pricing; the rule reads the learning curve by a criterion fixed before the curve exists. Checkpoints at whole rollouts so a checkpoint equals a run of that length |
| A3 One budget | All runs train exactly B steps; run 1's agent is its checkpoint at B; learning curves of every run are reported | Comparisons differ only in what they are meant to vary |
| A4 Seeds | PPO seed = run number: runs 1–5 (main) seeds 1–5; runs 6–12 seeds 6–12. Seeds 998 (F1) and 999 (F3) are never reused | Independent training books for every run |
| A5 Extra runs | Neither a Male 60/10 agent nor the 75% no-shock run (§4, §13). The 75% share would reopen the frozen environment (the 50% share is a constant in `shocks.py`); the question behind it is answered by each agent's no-shock behaviour against the 1.86% yardstick (`pv_above_reference`, F2). Both listed as future work | Scope; the environment stays frozen |
| A6 Models | Final agents and run 1's checkpoints committed to git under `models/agents/` (about 150 KB each), fingerprints in `models/agents_spec.json`; TensorBoard logs not in git | Retraining may not reproduce byte for byte (C5-a); Phase 4 and SHAP must use the exact files |

**Order of work.** B (code: run table, training script, validation scorer with the budget rule
tested on made-up curves, determinism check) → C (run 1 to the cap; learning curve; B recorded
here and committed before any other run) → D (runs 2–12 at B: main seeds first, then α 0.5 and
0.7, the two variants, the three sensitivities) → E (pathology check of every agent, P1–P4; a fix
only if triggered, at most two retrains, dated amendment) → F (freeze the agents, close out, tag
`phase3-training`).

**Budget B (filled at C3, 6 Nov 2026, before run 2): B = 716,800 steps (7 checkpoints, 350 rollouts).**
Run 1 (main, seed 1) trained to the cap of 2,048,000 steps (about 70 min on Nithika's laptop) and its 20
checkpoints were scored on the 1,000 validation books (`results/tables/learning_curve_run01.csv`,
`results/figures/learning_curve_run01.png`). Mean validation score by checkpoint (×10⁻⁴): −379, −197,
−126, −172, −177, −173, −139, −130, −173, −99, −81, −76, −101, −126, −132, −118, −128, −206, −129, −76;
static premium on the same books −439. The A2 rule gives B = 716,800: no later checkpoint beats it by
more than 2 paired SE. B is below 1,536,000, so no extension. Read with care: later checkpoints have
higher point estimates (best −76 at 1,228,800 and 2,048,000, against −139 at B), but within the
rule's threshold; the curve fluctuates by checkpoint, as PPO policies do. The rule was fixed before
the curve existed and is applied as written. The validation books are training-generator books, so
the comparison with static here is a training diagnostic, not a Phase 4 result.
Consequences (A3, C4): runs 2–12 train exactly 716,800 steps. Run 1's agent is its checkpoint
`models/agents/run_01_checkpoints/step_0716800.zip`; `models/agents/run_01.zip` is the 2,048,000-step
model of the cap run, kept for the record (Stage F's agent loader maps run 1 to the checkpoint).
**B4 on Nithika's laptop (8 torch threads):** the same seed twice gives identical weights, and a
10,240-step run equals the 20,480-step run's checkpoint at 10,240 (largest difference 0 in both). So
the C5-a threading caveat did not arise, and run 1's checkpoint at B is exactly a B-step agent.

**Stage B — training code (6 Nov 2026).**
- **B1 run table (`src/agents/runs.py`).** The 12 rows of §13 with seeds 1–12; the PPO settings of
  A1 written out explicitly (and checked equal to the stable-baselines3 2.8.0 defaults, so a change
  of library default cannot change a run silently); the A2 constants. Checks: seeds unique and never
  998/999; the main runs differ only in seed; every other run differs from main in exactly one
  setting; every row builds its training environment (configuration, settings, reward variant,
  stop at ruin, γ = 0.99); the frozen spec matches.
- **B2 training script (`src/agents/train_agent.py`).** Refuses to run if the frozen spec differs,
  if the step count is not whole rollouts of 2,048, or if the run's files already exist (no
  overwriting). Asserts every A1 setting in force and γ equal to the reward's. Checkpoints are saved
  at the start of the rollout after each 102,400 steps, i.e. after the update for all earlier
  rollouts. Writes `models/agents/run_XX.zip` and `run_XX_meta.json` (run row, steps, PPO
  settings, reward weights, environment-spec fingerprint, model and checkpoint fingerprints,
  episodes, times, machine, threads, package versions). TensorBoard to `logs/agents/`.
- **B3 validation scorer and budget rule (`src/agents/validate.py`).** Score of an agent on a
  validation book = its discounted return Σ 0.99^k r_k in the run's own training environment
  (training mode, deterministic actions), book seeds (20261105, 3, 100, j), 1,000 books. The rule
  picks the right checkpoint on made-up learning curves (rises then flat → the flattening point;
  flat → the floor; rises then falls → the peak; still rising → extension), and the 2-SE threshold
  behaves as specified (1 SE better: B stays; 3 SE better: B moves). Property recorded: on pure
  noise (300 replications) B is at the floor 80% of the time and later 20% (many later comparisons),
  so the rule errs towards more training, never less, and never triggers the extension. The C2 path
  (score every checkpoint, write `results/tables/learning_curve_run01.csv` and
  `results/figures/learning_curve_run01.png`) was tested on a tiny run.
- **B4 determinism (`src/agents/check_training.py`).** On the 2-core cloud machine: the same seed
  twice gives identical network weights, and a 10,240-step run gives exactly the weights of a
  20,480-step run's checkpoint at 10,240 (largest difference 0 in both). So a checkpoint at step B is
  exactly the agent a B-step run gives. Result on Nithika's laptop: recorded at Stage C.
- **`.gitignore`.** Trained agents in `models/agents/` are tracked (A6); other model zips stay ignored.

**Stage E — after training (6 Nov 2026).**
- **E1 pathology check (`src/agents/after_training.py` → `results/tables/pathology_report.csv`).**
  All 12 agents (loaded through `agents.load_agent`, fingerprints checked), deterministic actions,
  1,000 pathology books. P1 (flat action), P2 (stuck at a bound) and P4 (oscillation) were not
  triggered by any agent (SD of m 0.040–0.105; at a bound 0–17.7% of decisions; reversals 34–49%).
  **P3 was triggered for runs 5 and 12**: at the static policy's median observation, the premium
  moved by less than 0.01 over both the cumulative own A/E sweep (0.002; 0.003) and the national A/E
  sweep (0.008; 0.001, run 12 has no national signal by design). Every agent responded strongly to
  the surplus ratio (0.145–0.242). As A8-g requires, the script stopped and nothing was changed.
- **E2 diagnosis of the P3 trigger (`src/agents/diagnose_p3.py` → `results/tables/p3_diagnosis_*.csv`,
  `results/figures/p3_diagnosis_event_study.png`).** No change and no retraining; training-type
  books only. Findings: (1) the agents use the last-year and moving own A/E more than the cumulative
  one that P3 sweeps: for run 5 the last-year sweep moves m by up to 0.043 and all mortality inputs
  together by up to 0.052; for run 12 all own inputs together move m by up to 0.060 in other states
  (it is flat only at the median state); every agent exceeds the threshold for all mortality inputs
  together (0.043–0.195 over 9 states). (2) The mortality inputs vary in the books (national A/E SD
  0.078, up to +0.52; own cumulative A/E SD 0.11), so they could be learned. (3) In an event study of
  sustained shocks, every agent raises its premium from the first decision with evidence (k = 1),
  from about 0.99 to 1.05–1.11 within 4–5 years, more than the credibility rule (about 1.04 on the
  same books); none stays flat while the surplus falls. **Cause:** P3 sweeps one of three
  correlated own-experience inputs, in one state; the agents spread their use of mortality evidence
  across the others. A limitation of the test, not a defect of the agents.
- **Decision (6 Nov 2026, with Nithika).** No agent is changed or retrained. P3's definition is not
  rewritten after the fact; the trigger and its diagnosis are both reported. This is A8-g as
  written: the cause was found first, and it is not in the agents, so there is nothing to fix.
- **E3 training diagnostics (`results/tables/training_diagnostics.csv`,
  `results/figures/training_curves_all_runs.png`; reported, not results).** Validation score, main
  seeds 1–5: −0.0099 (SD 0.0043 across seeds), static −0.0439 on the same books. In no-shock books
  (toy scenario, 1,000 books) the agents' mean multiplier is 0.96–1.01, so the policyholder cost
  against static ranges from −2.97% to +0.71% of E₀, all within the 1.86% yardstick: no permanent
  margin was learned (#11); several agents give small discounts, which the reward does not penalise.
  From the diagnosis: the agents' premium depends most on last year's multiplier (gradual changes,
  consistent with the smoothness term); early in a shock they respond more slowly than fairness
  allows (about 1.00–1.03 at k = 1 against m_f 1.12); after the shock ends they keep the premium up
  (about 1.05–1.09) while the surplus is behind its path, which the recovery allowance permits (#8).

**Stage F — freeze and close-out (6 Nov 2026).**
- **F1 agents frozen (`src/agents/freeze_agents.py` → `models/agents_spec.json`).** For each of the 12
  runs: the agent file and its SHA-256 (run 1: `run_01_checkpoints/step_0716800.zip`), the run's
  metadata and its fingerprint, and the run row; run 1's cap model and its 20 checkpoints; B; the
  environment-spec fingerprint; package versions. `agents.load_agent` checks every load against the
  spec once it exists (and against the metadata always); Phase 4 and SHAP code call it with
  `require_spec=True`. Tested: a changed model, a missing model and a changed spec entry are refused.
  The script never overwrites the spec.
- **F2 reproducibility (`src/agents/run_phase3b.py` → `results/phase3b_manifest.sha256`).** Checks both
  specs, backs up the 7 Phase 3b result tables outside the repository, re-runs B1, B3, B2/B4, C2,
  E1/E3, E2 and F1, requires the recorded outcomes (B = 716,800; exactly the P3 trigger of runs 5
  and 12) and byte-identical tables. Training itself is not re-run (B4 shows it is deterministic on
  the laptop; the agents are kept). Nothing is deleted.
- **Departures from `Phase3b_Training_Plan.docx` (6 Nov 2026).**

| Plan | Built | Why |
|---|---|---|
| A2: checkpoints every 100,000 to a 2M cap | Every 102,400 (50 rollouts) to 2,048,000; floor 512,000; extension above 1,536,000 to 4,096,000 | Whole rollouts, so a checkpoint equals a run of that length (B4 confirmed) |
| Time: 57 min per million steps | 34 min per million after the power settings; run 1 about 70 min; runs 2–12 about 4.5 h | Energy saver had been on during F1 |
| E1: if a criterion is triggered, find the cause, fix, retrain | P3 triggered (runs 5, 12); a diagnosis script (not in the plan) found the cause in the narrowness of the P3 sweep; nothing changed | A8-g: the cause is not in the agents |
| E3: no-shock behaviour on no-shock validation books | On the toy no-shock scenario through the evaluation harness, central trend for every run (including run 11) | The harness requires a scenario file (failure mode 13) |
| F1: a loader like `static_premium` | `agents.load_agent`: metadata check always, spec check once frozen, `require_spec=True` for Phase 4 | The spec exists only after F1 |

- **Supervisor note (for Prof. Perera).** "PPO training is complete. Following the training protocol
  locked before any run (§20), the first main agent trained to 2 million steps and the budget for
  all twelve runs was read off its learning curve by the pre-written rule: 716,800 steps, recorded
  and committed before the other runs started. Training is deterministic on my laptop (same seed,
  identical weights). All twelve agents were checked against the four pathology criteria fixed
  before training. One criterion (a flat response to the mortality signals) was triggered for two
  agents; a diagnosis found that the test had varied only one of three closely related own-experience
  inputs, while the agents use the others, and all agents raise premiums after sustained shocks, by
  more than the credibility rule. Nothing was changed or retrained, and the trigger and its diagnosis
  are both reported. The agents are frozen by fingerprint and every Phase 3b check re-runs with
  identical results. Phase 4, the stress-test comparison, starts from frozen agents."
- **Tag** `phase3-training` on the commit that adds this note, the agents spec and the manifest.
