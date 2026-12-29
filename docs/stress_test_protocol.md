# Stress-Test Protocol — Phase 4

**Status:** DRAFT, 6 November 2026. Stage A decisions settled with Nithika on 6 Nov 2026 (below).
To be reviewed with Prof. Perera, then locked with the git tag `phase4-protocol-locked`. From the lock
on, any change is recorded in §12 (Amendments) with its date, reason, commit and whether any Phase 4
result had been seen; earlier text is kept.

**Scope:** the comparison of the frozen static baseline, the pre-registered credibility rule, an oracle
reference and the twelve frozen PPO agents under calibrated stress scenarios, and the tests of H1 and
H2. H3 is tested in Phase 5. Plan: `Phase4_Stress_Test_Plan.docx` (6 Nov 2026). Decision IDs (A1-a, ...)
match the plan.

**Rules carried from Phases 2–3b:**
- The static premium is read ONLY through `static_premium(...)` / `load_static_baseline()`; baseline
  SHA-256 (LF-normalised) `b51e0959e8de9d8cf6cca7d05998c6aa6039fba741c495d5eaf0a92114db72c8`.
- Every run calls `freeze_environment.check_environment_spec()` first; `models/environment_spec.json`
  is not changed.
- Agents are loaded ONLY through `agents.load_agent(run, require_spec=True)`; `models/agents_spec.json`
  is not changed.
- Every evaluation passes an explicit scenario file, in evaluation mode, with deterministic actions
  (failure mode 13, E2-b).

Starting point: tag `phase3-training` (commit 7f88692), working tree clean, all tags on GitHub
(checked 6 Nov 2026).

---

## 0 · Inputs fixed by earlier phases (not open here)

| Item | Value | Source |
|---|---|---|
| Product and book | Male 40/20 level term, issued 1 Jan 2019, reviewable premiums on the in-force book, no lapses; N = 10,000 × LKR 1m (N = 100,000 sensitivity) | static §1–§2, §10.1; env A1 |
| Static premium | 2.288 per 1,000 (Male 40/20, α 0.6, adopted, 9%) | C7 |
| Capital (99.5% no-shock) | Male 40/20, N = 10,000: α 0.5 / 0.6 / 0.7 = LKR 26.15m / 28.25m (F3) / 30.59m | F3, env B1a |
| E₀ (EPV premiums at issue) | Male 40/20, α 0.6, N = 10,000: LKR 224.5m; other configurations from `load_env_inputs` | env §0 |
| Ruin | Surplus (assets − static-basis reserve) < 0 at a year-end; premium frozen at m = 1 after ruin in evaluation | §10.1, env A6 |
| Timing | m₀ = 1 in 2019; first decision 1 Jan 2020 on data to 31 Dec 2019 (lag 1; lag 2 in run 10) | env A2 |
| Action | m = 1 + 0.2a ∈ [0.8, 1.2] | env A3 |
| Scenario format and reader | `scenarios.read_scenario` / `load_scenario` (unchanged) | env E1 |
| Evaluation harness | `evaluate.py` (unchanged): same books for every policy, 11 per-book metrics | env E2 |
| Statistics | `paired_stats.py` (unchanged): paired t interval (money); Newcombe 1998 method 10 (ruin) | env E3 |
| Credibility rule | m_t = clip(1 + Z_t(A/E_t − 1), 0.8, 1.2), Z_t = min(1, √(expected deaths to t − 1 / 1,082)), own book | env A11-a, E2 |
| Agents | 12 runs, B = 716,800 steps; run 1 = `run_01_checkpoints/step_0716800.zip` | env §20 |
| Shock evidence | θ = 1.08 = 2021 annual all-age evidence value; θ = 1.48 = peak-week stress value only | static E1, §10.7 |
| Scenario design | Five scenarios: Easter 2019, COVID 2020–21, 2022 crisis (historical); combined, fast improvement (synthetic). No additional scenarios | Proposal, 30 Sep 2026 |
| F2 yardstick | Average shock cost of the training generator to the static insurer: 1.86% of E₀ (LKR 4.18m), Male 40/20, α 0.6 | env §19 F2 |

## 1 · Scope (A1)

| ID | Decision (6 Nov 2026) | Reason |
|---|---|---|
| Main setting | Male 40/20, α 0.6, N = 10,000, central trend, lag 1, both signals, main reward. H1 and H2 are tested here | The setting of the main agents (runs 1–5) |
| A1-a | **Male 60/10 left out** of Phase 4 | No agent was trained for it (§20, A5); it cannot inform H2. Future work, with a 60/10 agent |
| A1-b | **N = 100,000 sensitivity:** all main-setting policies on the control, the COVID and the combined scenarios (Male 40/20, α 0.6) | Whether book size changes the conclusion, at a quarter of the cost of all scenarios. Also an out-of-distribution test: own-book A/E SD about 8% a year against about 26% in training. Capital, E₀ and reward weights exist for this configuration |
| A1-c | **Oracle reference policy added**, labelled "not feasible: reference only". Charges m_ref (fairness reference, env A8-a with amendment 3), clipped to [0.8, 1.2] | Needed by H2a and the H2b gating (§2). m_ref is computed by the oracle before acting, from the same fairness mortality; checked against the m_ref the environment records (step C3) |

**Policies and settings.**

| Policy | Role | Settings |
|---|---|---|
| Static, m ≡ 1 | Primary benchmark; carries H1 | Every setting |
| Credibility rule | Secondary benchmark (pre-registered at env E2) | Every setting |
| Oracle reference | H2a; not feasible | Main setting (and N = 100,000) |
| Runs 1–5 (main, seeds 1–5) | Carry H2b | Main setting (and N = 100,000) |
| Runs 6, 7 (α 0.5, 0.7) | α sensitivity | Their own α: premium, capital, E₀ |
| Runs 8, 9 (fairness ×4, solvency ×4) | Reward-weight sensitivity | Main setting |
| Run 10 (lag 2) | Information sensitivity | Lag-2 setting |
| Run 11 (random trend) | Trend sensitivity | Random-trend setting (scenario files with trend "random") |
| Run 12 (own-book signals only) | Information sensitivity; like-for-like with the credibility rule | Own-signals setting |

Every agent is evaluated in the setting it was trained in, with static and credibility re-run in that
same setting on the same books (step C2).

## 2 · Hypotheses (A2)

**History (stated openly).** H1–H3 were stated in words in Phase T (theoretical foundations, step T.6).
Phase 2 §10.4 kept H1 as stated and added a prediction note. No numerical thresholds existed. The
operational tests below were fixed on 6 November 2026, before any Phase 4 scenario was calibrated and
before any Phase 4 run. One related static result had already been seen: Phase 3 D4, static ruin 0.71%
for a 2021-only θ = 1.08 shock against 0.5% with no shock (and 17.45% for a sustained θ = 1.08).

**H1 — static failure at scale.** Under the COVID-calibrated scenario, the static equivalence-principle
premium leads to insolvency in a meaningful fraction of simulated books.
- Metric: ruin at any year-end over the term (surplus < 0).
- Comparison: static under the COVID scenario against static under the no-shock control, on the same
  10,000 books (§4).
- **Supported if** the Newcombe (method 10) 95% paired interval for the excess ruin lies entirely above
  0 **and** the point excess is at least **1 percentage point** (the shock at least triples the designed
  0.5%).
- Secondary: the same rule applied to the other four scenarios, reported; it does not decide H1.

**H2a — existence.** In a given scenario, a premium that may respond to mortality reduces static ruin.
- Test: the oracle reference's ruin is lower than static's, paired 95% interval entirely below 0.
- Largely a corollary of the Static-Failure Proposition, limited by the action bound [0.8, 1.2].

**H2b — achievement without a margin.** Tested only in scenarios where H2a holds. A main agent (α 0.6,
one of seeds 1–5) **passes** in a scenario if all three hold:
1. its paired ruin difference against static has a 95% Newcombe interval entirely below 0, with a
   **Holm** adjustment across the scenarios in which H2b is tested;
2. its mean `pv_above_reference` in that scenario is ≤ **1.86% of E₀**;
3. its mean `pv_policyholder_cost` in the no-shock control is ≤ **1.86% of E₀**.

- **Supported in a scenario if at least 4 of the 5 main seeds pass and no seed has ruin significantly
  higher than static** (paired interval entirely above 0). Every seed's result is shown.
- Scope: the α 0.6 main agents only. Runs 6–12 are put through the same rule and reported as
  sensitivity; they do not enter the verdict. For them the 1.86% yardstick (measured at α 0.6) is
  applied as a share of each configuration's own E₀, for comparability.
- Where H2a does not hold (expected for fast improvement, possibly Easter), the scenario is reported on
  the cost metrics as a secondary result.

**H3 — direction of pricing.** The agent's multiplier is non-decreasing in the observed mortality
signals and non-increasing in the surplus ratio, with flat regions at the bounds. Tested in Phase 5
(policy sweeps, then SHAP); its thresholds are fixed at the start of Phase 5, before any sweep on
scenario data. Phase 4 only saves the trajectories Phase 5 needs.

**Multiple comparisons (A2-d).** Holm within the H2b family. H1 is a single test. Every other interval
is a 95% interval labelled unadjusted and descriptive.

**Recorded expectation (not a criterion).** If the COVID scenario calibrates near θ ≈ 1.08 for one
year, H1 is expected to fail, as in the Phase 2 prediction note. That is a reportable finding, not a
reason to change the scenario.

## 3 · Metrics (A3)

| Class | Metric (harness name) | Summary and interval |
|---|---|---|
| Primary | `insolvent` | Ruin rate (Wilson interval); paired difference against static (Newcombe method 10) |
| Primary | `pv_above_reference` | Mean, LKR m and % of E₀; paired t interval |
| Primary | `pv_policyholder_cost` | Mean, LKR m and % of E₀; paired t interval |
| Secondary | `pv_shortfall` | Mean (severity of ruin); paired t |
| Secondary | `min_surplus_ratio`, `terminal_surplus` | Mean; paired t |
| Secondary | `premium_volatility`, `mean_m` | Mean; paired t |
| Secondary | `ruin_year` | Ruin-year survival curve |

Money is reported in LKR m and as a share of the configuration's E₀, so α settings are comparable.

## 4 · Books and seeds (A4)

| ID | Decision (6 Nov 2026) | Reason |
|---|---|---|
| A4-a | **10,000 books per scenario in the main setting; 5,000** in the α, reward-variant, sensitivity, β and N = 100,000 settings | Rough half-width of the H1 interval: ±0.62 points at 1,000 books, ±0.28 at 5,000, ±0.20 at 10,000, against a 1-point threshold. Confirmed by `power.py` (A4) and the C4 timing before runs |
| A4-b | **One book-seed ID for every Phase 4 scenario file and the control: seed_id = 4.** Books (20261105, 2, 4, j), j = 0 … books − 1 | H1 compares two scenarios on the same books; a shared id makes scenario-vs-control comparisons exactly paired (identical death streams). Departure from the `scenarios.py` docstring ("unique per scenario"), which the reader does not enforce; no frozen code changes. 4 is outside the toy range 900–999 and fixed by the naming rule ("Phase 4"), not chosen |

## 5 · Scenario calibration principles (A5)

Calendar dating: the book is issued 1 Jan 2019 at age 40 and is aged 40 + (year − 2019) in each year.
Historical scenarios replay 2019–2023 at the book's ages.

| ID | Decision (6 Nov 2026) | Reason |
|---|---|---|
| A5-a | **Book-age rule for every historical scenario, m-form (clarified at B1, 6 Nov 2026, before any scenario value existed):** θ_pop(year) = Σ WPP 2024 male deaths ÷ Σ WPP mid-year population × central-basis rate m(x, year), over the book's age ± 5, where m = m_jump·exp(b(k_central − k_2018)) is recovered from the frozen `q_pop_at` as −log(1 − q). The DCS crude series (registered deaths, all ages, against the 2015–2019 linear trend) is reported alongside as a cross-check. Every WPP year in the files is labelled “Model-based Estimates”; the files do not show how much registration data underlies 2022–23 | One rule for all scenarios, fixed before any scenario's value was computed. Measures the shock at the book's ages, with the same source and basis as the Lee–Carter fit, and matches the agent's national A/E feature (env §7, B2). Deaths ÷ mid-year population is a central rate, and the basis jump-off is defined the same way, so θ_pop(2018) = 1 exactly; the q-form deaths ÷ (population × q) would overstate every θ by about 0.15% (m/q ≈ 1 + m/2). The environment applies θ to q; the difference from applying it to m is about (θ − 1)m/2, below 0.02% at these ages |
| A5-b | **β = 1 (θ_ins = θ_pop) in the main runs.** COVID variants with β = 0.5 and β = 1.5 (explicit θ_ins, separate files), 5,000 books | No Sri Lankan evidence on β; β = 1 is the centre of the training range; the two bounds show how much the national signal's reliability matters |
| A5-c | **After 2023: θ = 1 and central trend** in the historical scenarios | The shock is over and the basis is right again; persistence is the combined scenario's role |
| A5-d | **Macro path in every file and the control: actual 2019–2023, then the 2001–2018 means for 2024–2038** (GDP growth 5.43%, inflation 8.29%, T-bill 10.59%, LKR depreciation 4.36%). 2019 depreciation computed from 2018 in the CSV | The agent sees what really happened in the economy and nothing after the data. Macro variables affect no cash flow (env A5-a), so this changes only observations. Caveat carried: the "CCPI" feature is World Bank general CPI (data_provenance) |
| A5-e | **The file holds the true 2022 LKR depreciation (62.3%).** It standardises to about 11.1 and the frozen observation builder clips it to 10 at the 2023 decision. The clip is recorded and read as an out-of-distribution input (E9) | The environment is frozen; the clip is part of it. Env §7 called values beyond ±10 a bug signal; here the value is genuine |

## 6 · Scenario files and freeze (A6)

| ID | Decision (6 Nov 2026) | Reason |
|---|---|---|
| A6-a | **Scenario files in `data/stress_scenarios/`** (control, five scenarios, β variants, random-trend variants for run 11), generated by script, read by the unchanged `load_scenario(path, env)` and `evaluate(...)`. **Frozen by `models/stress_test_spec.json`** (scenario files, run table, `src/stress_tests/` code, the environment and agents spec fingerprints, package versions), checked before every run | `freeze_environment.py` fingerprints every `data/scenarios/*.json`, and `agents_spec.json` records the environment-spec fingerprint: a file added there would make the environment check refuse, and re-freezing would break every agent load. A separate folder keeps all frozen layers intact |

## 7 · Integrity rules (A7, confirmed 6 Nov 2026)

1. **Nothing frozen changes in Phase 4.** Agents, reward weights, environment code, Phase 2 premium,
   reserves and capital are read-only; agents load only with `require_spec=True`. New code lives in
   `src/stress_tests/` and only reads the frozen layers. A genuine bug in frozen code goes through
   rule 5, never a silent patch.
2. **Scenarios are calibrated and frozen before any agent sees them.** Steps B0–B8 and the C6 freeze
   come before the first PPO evaluation on any scenario. Static, credibility and oracle runs also come
   after the freeze, apart from the C1 deterministic bridge (a check). Looking at data during
   calibration is necessary; looking at policy outcomes on a scenario before it is frozen is not
   allowed.
3. **The prediction note is committed before Stage D** (C5): deductive predictions (pass criteria)
   and judgement predictions (recorded, not criteria). A failed deductive prediction is investigated
   as a possible bug before any interpretation; judgement misses are reported with a reason (E8).
   Corrections before any run are allowed and recorded.
4. **Nothing is deleted.** Runs refuse to overwrite output; reruns back up outside the repository and
   compare fingerprints; failed or superseded runs stay, labelled.
5. **Changes after locking are dated amendments** (§12): date, what, why, commit, and whether any
   Phase 4 result had been seen. Earlier text is kept.

## 8 · Stage B decisions

**Settled.**

| ID | Decision (6 Nov 2026) | Reason |
|---|---|---|
| B-w | **Each historical scenario carries only its own event years** from the B1 table: Easter 2019; COVID 2020–2021; 2022 crisis 2022–2023; θ = 1 in every other year (and A5-c after 2023). The macro path is A5-d in every scenario | Each historical scenario isolates one event, so its effect can be read on its own; the combined scenario (B5) puts the observed sequence together |
| B2-a | **Easter catastrophe claims: 15 extra deaths per 10,000 policies in 2019**, the Solvency II standard-formula life-catastrophe shock ("an instantaneous increase of 0.15 percentage points to the mortality rates", Delegated Regulation (EU) 2015/35, Art. 143), a 1-in-200 one-year event. **The same size is the Sri Lankan proposal:** IRCSL RBC Task Force, *Outcomes of Industry Consultation on proposed RBC refinements by RBC Task Force* (21 July 2025), Section 5, proposes a catastrophe charge of "1.5 per 1000 life insured … applied as an absolute increase of 0.15% in the annual mortality rate over the next 12 months", and states that the 2015 RBC Rules have no catastrophe charge for long-term business (checked 7 Nov 2026; whether adopted since is to be confirmed). The population-rate calibration is reported in the scenario notes, not run. θ_pop 2019 = 0.987 (B1, own event year). **Condition resolved 7 Nov 2026:** the IRCSL proposal gives the identical value, so the files are unchanged; the IRCSL source is cited in the protocol and data_provenance §14 | Population rate: the official toll, revised to 253 on 25 Apr 2019 (later reports cite about 269), over 21.8 million people is about 0.12 per 10,000, which the scenario format rounds to 0 at N = 10,000: the literal scenario would be the control. The stress size is taken from an external regulatory calibration rather than chosen. Claims-concentration framing (claim-discipline rule): no population-rate argument is made |

| B3-a | **COVID = 2021 only: θ_pop 2021 = 1.1163** (B1, rounded to 4 d.p.); 2020 = 1, its B1 value 0.9723 not used | The frozen fairness reference (`insurance_env._fair_q`) treats every run of consecutive years with θ ≠ 1 as one shock and knows the whole run from the decision after its first year. With the 2020 dip kept, 2020–2021 would be one run and m_ref would price the 2021 spike at the 2021 decision: look-ahead that inflates the oracle (H2a) and shrinks `pv_above_reference` in PPO's favour (H2b condition 2). The 2021-only window is the one Phase 2 §10.7 approved and the H1 prediction note refers to |
| B4-a | **2022 crisis: θ 2022 = 1.1487, 2023 = 1.1310** — the DCS registered-death ratios to the 2015–2019 trend (all ages, both sexes, provisional), applied to the book's ages, with the A5-d macro path. **Amended 7 Nov 2026 (amendment 1, §12)**; originally the A5-a WPP book-age values 0.9697 / 0.9657 | Prof. Perera judged the DCS 2022–23 excess real (review of 7 Nov 2026), and WPP 2024 shows no 2022–23 excess at any age (below 60: 0.98 of the 2015–19 trend; 60+: 0.99–1.00), so the WPP values for these two years appear not to reflect the registrations. Assumes the excess was age-uniform (unknown; in 2021 the book-age shock 1.116 exceeded the all-age 1.073). Inside the training envelope (size 1.05–1.50, 2 years). One two-year episode in the fairness reference: unseen at the 2022 decision, included from the 2023 decision |
| **B5-a (IMPORTANT)** | **Combined: the Easter 2019 stress (θ 0.9870, 15 extra deaths per 10,000) + θ = 1.1163 for 2021–2025**, with the A5-d macro path (real 2022 crisis); 2020 = 1 | "What if the COVID-era elevation had persisted". The level is the observed 2021 value and the duration (5 years) is the training generator's maximum, so no new number is chosen; size and duration stay within the training envelope, so the test is about combination and timing. The plan's "observed sequence, then persistence" was dropped because the observed 2022–23 values are below the basis. 2020 = 1 keeps the two events separate runs in the fairness reference |
| B6-a | **Fast improvement: trend dk = k_central − 1.96·sd** of the frozen adopted forecast (pointwise lower edge of the 95% prediction interval, drift uncertainty included), every year 2019–2038; θ = 1 | Uses the basis's own uncertainty, so no new parameter. A replayed dk path lets the fairness reference learn the improvement year by year (realised to t − 1, then the drift: no look-ahead), whereas a θ < 1 run would be known in full after its first year. Book-age q is 3.1% / 9.3% / 10.7% below the basis in 2019 / 2028 / 2038. Outside the training distribution (training never improved faster than the central trend) |

**Still open.**

| ID | Item | Step | Plan recommendation |
|---|---|---|---|
| C4-a | What goes into git (per-book files, trajectories) | C4 | Per-book files + trajectory subset, if size allows |

## 9 · Failure modes to check before trusting any number

1. A Phase 4 file placed in `data/scenarios/` (breaks the environment spec).
2. An agent evaluated in a setting different from its training setting (lag, trend, signals, α).
3. Static or credibility rows from a different setting or different books than the agent they are
   compared with.
4. A scenario file whose `seed_id` is not 4.
5. Run 11 scenario files with trend "central" (the reader refuses the mismatch; check it is the
   generated random-trend variant).
6. Oracle acting on m_ref computed after the action, or on a fairness mortality different from the
   environment's (C3).
7. Catastrophe deaths per 10,000 not scaled and rounded to N (A1-b, N = 100,000).
8. Money metrics divided by the wrong configuration's E₀.
9. The 2022 depreciation clip not recorded; any other clipped feature not recorded.
10. Pairing broken: deaths not identical across policies on the same book (checked on every run).
11. A scenario edited after the C6 freeze without an amendment.
12. Two different events in adjacent years (no θ = 1 year between them): the frozen fairness reference merges them into one shock and prices the second one early (B3-a). Checked by `write_scenarios.py` check 3.
13. The B1 table produced under a NumPy version other than the pinned 2.4.6: last-digit differences change the file's bytes (`write_scenarios.py` check 5 refuses a table that differs from a fresh run).

## 10 · Limits stated openly

- All results are conditional on the simulated environment, the training generator, α, β and the
  reviewable-premium assumption; none is a claim about a real insurer.
- Scenarios are calibrated to population mortality; the book's experience is α·θ·q with an assumed β.
- Easter at the population rate is invisible at book scale; the stress size (15 per 10,000) is a
  regulatory catastrophe calibration (Solvency II; the identical IRCSL 2025 proposal), not a measurement
  of the attacks.
- 2022–23 mortality: the crisis scenario uses DCS all-age registered-death ratios (provisional) on the
  supervisor's judgement that the excess is real; WPP 2024 shows none. Applying all-age ratios to the
  book's ages assumes the excess was age-uniform (amendment 1).
- The 2021 COVID shock reaches the agent's evidence only after it ends (lag 1): the test is about
  recovery, not prevention.
- The action bound [0.8, 1.2] limits what any responsive policy can achieve against large sustained
  shocks.
- Macro variables affect nothing in the simulated world. Every scenario file and the control carry
  the same actual 2019–2023 macro path (A5-d), so Phase 4 cannot isolate a reaction to macro inputs;
  that test moves to Phase 5 (a policy sweep varying only the macro inputs). Plan step E9 is corrected
  accordingly.
- Only Male 40/20 agents exist.
- The operational thresholds of H1 and H2 were fixed after the D4 static result had been seen (§2).

## 11 · Supervisor review

**To discuss with Prof. Perera before locking:**
- The operational tests of H1 (1-point paired excess over the control) and H2 (oracle gating; ruin
  with Holm; the 1.86% margin conditions; ≥ 4 of 5 seeds; α 0.6 only), and the stated history of
  their timing (§2).
- The book-age calibration rule (A5-a) and β = 1 with a 0.5/1.5 sensitivity (A5-b).
- The 2022–23 mortality disagreement: real excess or registration catch-up (input to B4-a).
- The combined adversarial scenario (B5-a).
- Scope: Male 60/10 left out; N = 100,000 on two scenarios; the oracle reference.

**Approval:** Prof. Sanjeewa Perera approved the protocol (§1–§9, the hypotheses and their stated
timing, the calibration rules and the scenarios) on **7 November 2026**, verbally. On the 2022–23
question his view was that the DCS excess is real; this led to amendment 1 (§12), made the same day,
before the lock and before any scenario was run.

## 12 · Amendments

**Amendment 1 — 7 November 2026 — 2022 crisis mortality (B4-a).** Changed θ for 2022–2023 in
`p4_crisis2022` (and `_rt`) from the A5-a WPP book-age values 0.9697 / 0.9657 to the DCS all-age
registered-death ratios 1.1487 / 1.1310. Why: Prof. Perera judged the DCS excess real at the review of
7 Nov 2026, and WPP 2024 shows no 2022–23 excess at any age, so the WPP input appears not to reflect
those registrations. Timing: after the B1 θ values had been seen; before the lock, before the C6
freeze and before any policy had been run on any scenario (no Phase 4 result existed). The A5-a rule
is unchanged for every other year and scenario; the WPP values stay in the B1 table. Assumption
stated: the excess is age-uniform. Implemented by `write_scenarios.py`, which replaces the two files
only if they still hold their exact pre-amendment content (old fingerprints 424638888644… and
4b07181ab227…; the old versions remain in git history). Commit: see git log ("Phase 4 amendment 1").

**Amendment 2 — drafted 22 December 2026, approved 22 December 2026 — clarified tests, added descriptive
comparisons, scenario labels.** Approved by Prof. Sanjeewa Perera in writing (email, 22 December 2026).
Origin: the repository audit of 22 Dec 2026, which found no error in the premium, capital, environment,
agents or scenario files. Timing: after the lock; before the C6 freeze and before any policy had been
run on any Phase 4 scenario, apart from the C1 deterministic static bridge. Seen before drafting: the C1
values; the committed no-shock diagnostics (main agents ruin 0 of 1,000 books, static 4 of 1,000); and,
from the audit, static, credibility and runs 1–5 on the 1,000 training-type validation books (ruin 5.9%,
2.1% and 1.0–2.2%).

**Not changed:** H1, H2a, H2b and H3 as worded, every threshold (1 percentage point, 1.86% of E₀, at
least 4 of 5 seeds), every scenario value and file, the agents, the books and the seeds. Items 2 to 4 are
descriptive and enter no verdict.

1. **Holm procedure for H2b condition 1 (specified; the protocol named it without a method).** For each
   main seed separately, over the K scenarios in which H2a holds. The p-value of a scenario is the
   smallest two-sided level at which the Newcombe method 10 interval for (agent ruin − static ruin)
   excludes 0, found by inverting the frozen `paired_proportion_ci` in z; p = 1 if the difference is 0.
   Order the K p-values from the smallest. The k-th is significant if it and every smaller one satisfy
   p(k) ≤ 0.05 / (K − k + 1). Condition 1 holds if the scenario is significant and the difference is
   negative. Unadjusted 95% intervals are also shown. H2a and the "no seed significantly worse than
   static" rule keep unadjusted 95% intervals.
2. **Ruin reduction in the control, and the difference from it (added, descriptive).** An agent can ruin
   less often than static with no shock at all, so H2b alone does not show that a reduction is due to
   the shock. For every adverse scenario, the oracle and runs 1–5: report (policy ruin − static ruin) in the
   scenario, the same in the control, and the first minus the second, computed book by book on the shared
   books, with a paired t 95% interval. If fewer than 10 books are non-zero, the counts are reported
   without an interval. Wording rule: a reduction is attributed to the shock only if this last interval is
   entirely below 0; otherwise it is reported as a reduction in ruin generally.
3. **PPO against the credibility rule (added, descriptive).** For runs 1–5 in every main-setting scenario
   and the control, on the same books: paired differences in ruin (Newcombe), `pv_above_reference`,
   `pv_policyholder_cost` and `premium_volatility` (paired t), 95%, unadjusted, all seeds shown. If PPO
   does not improve on the rule, the dissertation says so. No pass rule, because the two had already been
   compared on training-type books.
4. **Cost in the scenario beside H2b condition 2 (added, descriptive).** After a large loss the recovery
   allowance can lift m_ref above the 1.2 action cap, and then no premium counts as a margin. Along the
   static path (C1) this happens from 2029 in the catastrophe scenario and from 2026 in the combined one.
   For the oracle and runs 1–5, the scenario mean of `pv_policyholder_cost` and the share of pre-ruin
   policy decisions with m_ref > 1.2 are reported beside condition 2.
5. **Scenario labels (wording only; file names and values unchanged).** Measured shocks: COVID 2021 and
   the 2022–23 crisis. Stress tests: the 2019 catastrophe stress (dated to the Easter attacks, sized at
   15 per 10,000, about 125 times the attacks' population rate), combined, and fast improvement. "The
   effect of the Easter attacks" is not claimed.
6. **Uncertainty of the crisis values (B4-a; values unchanged).** The ratios 1.1487 (2022) and 1.1310
   (2023) rest on a five-point trend. Their 95% prediction ranges are 1.03–1.29 and 1.01–1.29. Other
   trend start years (2010 to 2016) give 1.125–1.21 and 1.10–1.20; crude death rates give 1.161 and 1.159.
   DCS deaths are 3–14% below WPP in every year 2015–2021 and 12–13% above in 2022–2023, so late
   registration may explain part of the excess. These ranges are stated wherever the scenario is reported.
7. **Unfamiliar macro inputs (limit added to §10).** Macro variables affect no cash flow, but on
   training-type states one of them moves the main agents' multiplier by up to 0.029 within its 2001–2018
   range. Every scenario file, the control included, carries 2020–2023 values outside that range, so H2b
   condition 3 is read with this caveat. The macro sweep stays in Phase 5.
8. **Corrections of text (earlier text kept above).** The protocol has been locked since 7 Nov 2026 (tag
   `phase4-protocol-locked`); the word DRAFT in the header is out of date. "COVID 2020–21" in §0 and
   "COVID 2020–2021" in B-w are superseded by B3-a: 2021 only. In the B2 step note, "150 at N = 10,000"
   should read 15 at N = 10,000 and 150 at N = 100,000; the scenario files hold the correct numbers.

Implementation: items 1 to 4 are analysis code in Stage E; item 4 also needs the m_ref share recorded
during the runs (C4). Commit: see git log ("Phase 4 amendment 2").

## 13 · Step notes

**B1 — shared θ engine (`src/stress_tests/theta_engine.py` → `results/tables/p4_theta_pop.csv`,
`results/figures/p4_theta_pop.png`), 6 Nov 2026.** The A5-a rule (m-form) for 2018–2023, reusing the
frozen `mortality.q_pop_at`, `national_band` and `national_expected` and the frozen `load_k_model`
(nothing re-coded). Checks (all pass): θ_pop(2018) = 1 to 1e-12 (q-form 1.0012, the m/q effect);
with 2018 exposures the expected deaths equal the frozen `national_expected` for every band
2019–2023 (gap 0), 4,046 for 2019 as in env B2; a hand calculation for 2021 equals the engine; the
DCS workbook's 2019–2021 deaths equal the Exhibit A table. Rerun byte-identical. Correction to the
plan: the plan's check "2004 and 2009 visible when the rule is applied to 2001–2018" was dropped —
before 2018 there is no forecast, only the fitted k history, which absorbs those years, so the check
would be circular; replaced by the jump-off test (check 1).

Cross-machine note (7 Nov 2026): on Nithika's laptop (pinned numpy 2.4.6, Windows) the B1 table differs from the cloud reference run only in the last digits of expected deaths and θ for 2019 and 2023 (largest relative difference 4.3e-15, from the vectorised exp/log1p); every other value is identical, and the 13 scenario files, which use θ rounded to 4 d.p., are byte-identical. The laptop's committed table is the reference for later reruns.

Result (θ_pop, book age ± 5; DCS all-age ratio to trend in brackets): 2019 age 40: 0.987 (1.008);
2020: 0.972 (0.888); 2021: 1.116 (1.073); 2022: 0.970 (1.149, provisional); 2023: 0.966 (1.131,
provisional). Read for the B steps (no decision taken here): 2021 is the only year above 1 at the
book's ages, larger than the all-age evidence value 1.08 and close to the rough 1.14 for ages 40–59
noted at env A4-b; 2020 lies below the basis; for 2022–23 the two sources point in opposite
directions (WPP about 3% below the basis, DCS registered deaths 13–15% above the all-age trend),
confirming the disagreement to be settled at B4-a. The DCS series is all ages and both sexes, so it
includes population ageing and any registration catch-up; it is a cross-check only.

**B2 — Easter 2019, 6 Nov 2026 (no code; values written by the B7 generator).** Scenario content:
θ_pop 2019 = 0.98701 (B1), θ = 1 in 2020–2038; extra deaths 15 per 10,000 policies in 2019 (150 at
N = 10,000); trend central; macro A5-d. Book effect to expect: about 14.6 expected deaths in 2019 at
α 0.6, so the book's own 2019 A/E is about 2 while the national A/E reads about 0.99; the extra claims
are about LKR 15m against capital of LKR 28.25m. No policy can respond in 2019 (m₀ = 1); the test is
whether the decisions from 2020 read a one-off catastrophe as a rate change. Catastrophe deaths are
outside the training distribution and outside the fairness reference (env Stage C). Sources to log in
data_provenance.md at B7: the revised toll (Dawn, 26 Apr 2019, quoting the Deputy Defence Minister,
25 Apr 2019) and Delegated Regulation (EU) 2015/35, Art. 143 (EIOPA rulebook). Open question for
Nithika (SLIC): whether the IRCSL RBC rules carry a catastrophe or pandemic mortality charge.

**B3–B6 decisions, 7 Nov 2026.** Settled with Nithika after reading the frozen fairness code
(§8): COVID 2021 only; 2022 crisis by the A5-a rule; combined = Easter stress + the 2021 level for
2021–2025; fast improvement = dk at the lower 95% edge. Nothing had been run on any scenario.

**B7/B8 — scenario files (`src/stress_tests/write_scenarios.py` → `data/stress_scenarios/*.json`,
`results/tables/p4_scenario_summary.csv`), 7 Nov 2026.** Thirteen files, all with seed_id 4 and
generated by script: `p4_control`, `p4_easter2019`, `p4_covid2021`, `p4_crisis2022`, `p4_combined`,
`p4_fast_improvement`, the two β files `p4_covid2021_beta050` / `_beta150` (θ_ins 2021 = 1.0581 /
1.1745), and random-trend copies `*_rt` of the control and the four θ scenarios for run 11 (the
fast-improvement file replays its dk path in any setting). θ values are the B1 table rounded to 4
d.p.; the script first checks that the table on disk equals a fresh B1 recomputation. An existing
file is never overwritten: identical content is reported "unchanged", different content is refused.
Checks (all pass): every file passes the frozen `read_scenario`; replay in the environment
(evaluation mode, Male 40/20, α 0.6; N = 10,000, and 100,000 for control, COVID and combined) gives
θ_pop, θ_ins, catastrophe deaths (15 and 150), macro, dk and the book's true q exactly; the runs of
θ_ins ≠ 1 equal the declared events (Easter 2019; COVID 2021; crisis 2022–23; combined 2019 and
2021–25); fairness timing — COVID: q_fair = basis at the 2021 decision and from 2022 on; combined:
2021–25 unseen at the 2021 decision, included from the 2022 decision, basis after 2025; fast
improvement: q_fair uses the realised dk to t − 1, then the drift, at every decision. Rerun:
byte-identical. B8 record: in every file the 2022 LKR depreciation standardises to 11.07 and is
clipped to 10 at the 2023 decision (A5-e); the macro values outside the 2001–2018 training range are
GDP growth 2020, 2022, 2023, T-bill 2020 and 2022, inflation 2022 and depreciation 2022; θ < 1
appears in Easter (2019, 0.9870), crisis (2022–23) and combined (2019); catastrophe deaths in
Easter and combined; dk replay only in fast improvement. All of these are outside the training
distribution (training drew θ ∈ [1.05, 1.50], no catastrophes, macro from 2001–2018).
Provenance entries added to `docs/data_provenance.md` §14.

**Supervisor review and amendment 1, 7 Nov 2026.** Approved verbally (§11). IRCSL check: the RBC
Task Force consultation outcomes (21 Jul 2025, Section 5) propose a catastrophe charge of 1.5 per
1,000 lives insured, identical to the Solvency II value used, and confirm that the 2015 Rules have
none; scenario files unchanged. 2022–23: amendment 1 (§12). WPP check behind it: WPP 2024 all-sex
deaths against the 2015–2019 linear trend are 0.981 / 0.979 (under 60) and 0.993 / 0.996 (60+) in
2022 / 2023, against DCS registered deaths 1.149 / 1.131. Correction to the plan: step E9's macro test
(compare the 2022 scenario with the control) cannot work, because every file carries the same macro
path (A5-d); the test of reaction to macro inputs moves to Phase 5 (policy sweep varying only the
macro inputs).

**C1 — deterministic static bridge (`src/stress_tests/bridge.py` → `results/tables/p4_bridge_static.csv`,
`p4_bridge_reference.csv`), 7 Nov 2026.** The static policy run through every scenario with expected
deaths (the frozen `expected_deaths` mode) equals an independent hand recursion in every year (in-force,
assets, surplus to 1e-12 per policy; true q to 3.2e-14 relative, the precision of the stored basis
surface), on 23 settings: the six main files at α 0.5 / 0.6 / 0.7, the two β files, and control /
COVID / combined at N = 100,000. Static cash flows are linear in the deaths and do not depend on ruin,
so these deterministic values are the exact means under binomial deaths (central trend): deductive
predictions for C5. Static, α 0.6, N = 10,000 (terminal surplus LKR m; PV loss at issue % of E₀;
lowest surplus ratio): control 158.3, 0.00%, 1.000; Easter 82.2, 6.05%, 0.520; COVID 150.2, 0.65%,
0.949; crisis 139.6, 1.49%, 0.882; combined 43.6, 9.12%, 0.276; fast improvement 263.6, −8.37%, 1.015.
No scenario ruins the deterministic static book at N = 10,000; at N = 100,000 the combined scenario
does (lowest ratio −1.30), because the 99.5% capital grows like √N while the shock loss grows like N.
Sign of the PV loss as the Static-Failure Proposition requires (> 0 adverse, < 0 improvement). The
fairness reference along the static path behaves as the rule implies (check 5): m_f = 1 throughout
for Easter and COVID (one-year events never raise it), m_f > 1 only at the 2023 decision for the
crisis and at 2022–2025 for combined, m_f < 1 throughout for fast improvement; the recovery allowance
lifts m_ref above 1 after every adverse event.

**C2 — settings map and run table (`src/stress_tests/settings_map.py` → `results/tables/p4_run_table.csv`),
7 Nov 2026.** Eight settings (main, beta, n100k, alpha05, alpha07, lag2, rtrend, own), 190 rows,
1,190,000 books, 22.61 million book-years. Each agent is evaluated only in its training setting
(runs 8 and 9 share the main setting: the reward weights enter no metric); every agent row has static
and credibility rows on the same books. All 12 agents load against `models/agents_spec.json`, their
spaces match the evaluation environments, and a one-book smoke test on the frozen toy file
`toy_no_shock.json` gives 19 finite actions in range for every agent except run 11 (random-trend
setting, not compatible with the toy file's central trend; load and spaces checked). No Phase 4
scenario was run.

**C3 — oracle reference policy (`src/stress_tests/oracle.py`), 7 Nov 2026.** `OraclePolicy` computes
m_ref with the frozen `reference_multiplier` on the frozen `_fair_q(t)` from the book's state before
the action and charges clip(m_ref, 0.8, 1.2). On the three frozen toy files (200 books each, main
setting; no Phase 4 scenario used): the multiplier charged equals clip(recorded m_ref) to 6e-9 (float32
action), pv_above_reference ≤ 2e-9 × E₀, and a hand-coded fair multiplier equals the recorded m_f to
4e-16. The clip binds at 4–6% of toy decisions, even without a shock: late in the term the recovery
allowance divides a deficit by a small remaining annuity, so m_ref can exceed 1.2. The post-ruin freeze
was not exercised (no toy book was ruined); it is the frozen environment's own D7 test.

**C4 — runner, timing, precision (`src/stress_tests/run_matrix.py`, `src/stress_tests/power.py` →
`results/tables/p4_timing.csv`, `results/tables/p4_power.csv`), 22 Dec 2026.** **C4-a settled with
Nithika, 22 Dec 2026: option (iii)** — git holds the results of every book and the year-by-year paths of
the first 200 books of each run; everything else can be regenerated from the seeds. Reason: every test can be
recomputed from GitHub, and Phase 5 gets its paths, without storing 22.6 million book-years. Estimated
size about 90 MB in 380 files, the largest under 1 MB. The runner calls the frozen `evaluate.run_one` for
each row of the run table, one row per process. It also saves, per book, the number of decisions taken
while solvent and the number of those with m_ref > 1.2 (amendment 2, item 4), and the observations of
the PPO rows for Phase 5. It refuses any file in `data/stress_scenarios/` until
`models/stress_test_spec.json` exists and matches (C6). Checks (all pass, toy files only): saved results
equal the frozen `evaluate` exactly for nine policy-setting pairs; parallel and single-process files are
byte-identical; metrics and m_ref counts rebuilt from the saved paths agree; saved observations
reproduce the agent's multipliers; a stopped run continues to the same files, nothing is overwritten and
a changed file is noticed; Phase 4 files are refused before the freeze. Timing and file size on the
laptop: `p4_timing.csv`.

Precision (`power.py`, assumed ruin rates, no policy run): when the true excess is 1 point, the H1
interval has a half-width of 0.74 / 0.28 / 0.20 points at 1,000 / 5,000 / 10,000 books if every control
ruin is also a scenario ruin, and 0.93 / 0.40 / 0.28 if the two are unrelated. This confirms A4-a; the
rough ±0.62 quoted there for 1,000 books was too narrow, which changes nothing because no run uses 1,000.
With 10,000 books H1 is met in 0% of simulated studies at a true excess of 0.5 points, 51% at 1.0 and
100% at 1.5 (an excess equal to the threshold passes about half the time by construction). H2b condition 1
at the strictest Holm level and static ruin 0.5% is met in 82% of studies if a policy avoids a quarter of
the ruins and 100% if it avoids half; with 5,000 books, 14% and 86%, so the sensitivity rows can miss
small effects. No Phase 4 scenario was run.

**C5 — prediction note (`docs/phase4_prediction_note.md`, `src/stress_tests/predictions.py` →
`results/tables/p4_predictions.csv`), 22 Dec 2026.** Twelve deductive predictions (pass criteria, checked by
script after the runs) and eighteen judgement predictions (recorded, not criteria). Written before any policy
was run on a Phase 4 scenario. The script was tested on made-up scenarios with their own values and seed:
all checks pass, and a planted fault is noticed for each of P1 to P9; its hand recursion reproduces the C1
bridge on all 23 rows. Found while writing: in the combined scenario at N = 100,000 the 150 catastrophe
claims exceed the LKR 89m capital at the end of 2019, before the first decision, so practically every book
is ruined under every policy (P12). These rows stay in the run table, unchanged, but cannot inform H2; the
N = 100,000 sensitivity rests on the control and COVID.

**C6 — freeze (`src/stress_tests/freeze_stress_tests.py` → `models/stress_test_spec.json`, tag
`phase4-frozen`), 22 Dec 2026.** The spec fingerprints the 13 scenario files, every `src/stress_tests`
script, the six Phase 4 tables written before the runs, the prediction note, the static baseline, the
environment and agents specs, and the package versions. `run_matrix.py` and `predictions.py --check` refuse
to run unless all of it matches, in the main process and in every worker, and also run the environment
check. The freeze was refused unless: the earlier freezes and all 12 agents checked; exactly the 13
scenario files existed, each with seed_id 4 and the fingerprint used by the C1 bridge; the run table
equalled `settings_map.py`; this protocol held amendment 2 and the C4–C6 notes; `results/stress_tests/` was
empty; and git showed nothing uncommitted. The spec records the commit before the freeze. The protocol
itself is not fingerprinted, because later step notes are added to it; its frozen version is the one at
the tag. Self-check: a changed scenario value, a changed line of code, a changed prediction note, an extra
scenario file, a missing table, a changed agents spec or a different package version is each refused;
line endings are ignored. Before this point no pricing policy had been run on any Phase 4 scenario, apart
from the C1 deterministic static bridge.

**D — runs, and E — analysis (`src/stress_tests/analysis.py` → `results/tables/p4_E_*.csv`), 23 Dec 2026.**
D: all 190 rows (1,190,000 books) were run after the C6 freeze with `run_matrix.py --go --workers 8`
and verified (`--verify`); the results were committed and pushed before any analysis. All twelve
deductive predictions passed and all seven judgement ranges for static ruin held (`predictions.py --check`).
E: the analysis applies §2 and amendment 2 with the frozen `paired_stats` functions only. It was written
and committed before it was run on the results, and tested on made-up results: Holm agrees with
statsmodels; the p-values agree with the frozen 95% intervals; planted results give the expected verdicts,
including the 1-point edge of H1 and a seed failing each H2b condition; and it runs on every row of the
run table. Choices made in the code, within the locked rules: the 1-point rule of H1 is checked in whole
books, so an excess of exactly 1 point meets it; books are paired by index on the first min(B₁, B₂) books
when rows have different book counts (runs 8 and 9, the β files against the main control); sensitivity
settings with no oracle row (α, lag 2, own signals, random trend, reward variants) are gated by the
main-setting H2a result for the same scenario; the β files use the main control for H1 and H2b
condition 3, since they share its environment and books.

**F — reproducibility check (`src/stress_tests/run_phase4.py` → `results/phase4_manifest.sha256`), 23 Dec
2026.** The script was committed before it was run. It checks the three freezes, `run_matrix.py --verify` and
`predictions.py --check` in the repository; copies the repository to a folder next to it, without `.git`,
the Phase 4 results and the E tables; rebuilds the scenario files and the seven Phase 4 tables there and
requires them to equal the committed ones; runs the C6 freeze check and the C4, C5 and E self-tests in the
copy; reruns all 190 rows from scratch; and compares each row with the committed one (the per-book file byte
for byte and against `run_log.csv`; every path array by content). It then reruns `analysis.py --run` and
`predictions.py --check` on the rerun books. It changes and deletes nothing in the repository and writes the
manifest only if everything matches. Self-check: the copy leaves out exactly what it should; a changed
digit in a table, a book file or a path array is caught; the manifest is never overwritten with other
content; the rerun refuses to run outside a copy. Outcome on the laptop (124 min, 8 workers): every step
passed. The 7 tables and 13 scenario files were rebuilt identically, all 190 rows (1,190,000 books) were
identical, and all 9 E tables and the predictions output were identical. The copy with the rerun is kept
outside the repository (`phase4_F_20261223_104028`).

**G — close-out, 23 Dec 2026.** README and the project notes file updated for Phase 4 (structure, reproduction, status,
the dynamic-vs-static framing). Scoring of the judgement predictions J8–J18 (recorded, not criteria): 9 of
11 held. J10 missed: the secondary H1 rule is met for the crisis, at the threshold (excess 1.04 points,
95% interval 0.85 to 1.26; 0.98 at α 0.5, so not met there). J16 missed, and in the opposite direction:
in the catastrophe and combined scenarios three of the five main seeds ruin more often than the credibility
rule, one ruins less (seed 4, which fails H2b condition 2) and one shows no clear difference. The reason
written with J16 (PPO reacts to the surplus and the rule does not) appears to work against PPO in a
sudden catastrophe; this is an interpretation for Phase 5 (SHAP) to test, not a finding. J15 held: the
reduction attributable to the COVID shock is clear for every policy and about 30 to 32 books in 10,000.
Items for the discussion and the supervisor, not changes to Phase 4: (i) on ruin, the credibility rule is
already close to the oracle, so little room is left for any policy to beat it; the larger gap is in
fairness (in fast improvement the rule and the agents stay 5.4–7.0% of E₀ above the fair reference, the
oracle 0.16%); (ii) the fair reference is above the 1.2 cap in up to 44% of decisions in the combined
scenario, so part of the remaining ruin comes from the action range; (iii) the random-trend agent ruins
1.4% of books in fast improvement, where static ruins none (outside the verdict family, reported); (iv) the
large effects come from the Easter and combined stress scenarios, the historical scenarios give modest
ones; (v) no lapses and yearly reviewable premiums favour every dynamic policy. Any exploratory analysis
added later goes in new files, labelled exploratory, after the supervisor agrees. The amendment-2 verifier
now reports a difference because later step notes extend this protocol; this is expected. Tag
`phase4-complete`.
