# Phase 5 protocol: explaining the pricing agents (H3, macro test, SHAP)

**Status.** Decisions taken by Nithika on 23 December 2026, before any Phase 5 sweep, macro test or SHAP
value was computed. Prof. Perera asked on 22 December 2026 that she take decisions herself where she can
defend them. Locked by the commit tagged `phase5-protocol-locked`. After that tag, §1–§9 change only by a
dated amendment (§11); step notes go in §12.

**Depends on.** `docs/stress_test_protocol.md` (H3 in §2, amendment 2), `docs/environment_protocol.md`
(observation §7, reward §8, training §20) and decision D3 in `docs/phase4_exploratory.md`. None of them is
edited. Plan: `Phase5_Explainability_Plan.docx`. Predictions: `docs/phase5_prediction_note.md`.

## 1 · Questions and scope

1. **H3.** Is the premium multiplier non-decreasing in the mortality signals and non-increasing in the
   surplus ratio? (Sweeps, §4.)
2. **Macro test.** Do the agents ignore the four macro inputs, which affect nothing in the simulated world?
   (§5.)
3. **Explanation.** How much does each input contribute to a premium? (SHAP, §6.)

- **Agents.** Runs 1–5 (α 0.6, seeds 1–5) carry every result. Run 12 (own-book signals) is descriptive
  only. Runs 6–11 are not analysed (D3).
- Nothing frozen changes: no retraining, no change to a Phase 4 table, no change to the H1, H2a or H2b
  verdicts, whatever Phase 5 shows.

## 2 · What was already known when these rules were fixed

The thresholds were **not** chosen blind. This is everything already seen that bears on §4 to §6.

**Phase 3b, training-type books only** (`results/tables/p3_diagnosis_*.csv`, `pathology_report.csv`).
Range of m over a sweep, lowest and highest of the five main agents:

| Input swept | At the median state | Largest over 9 states |
|---|---|---|
| Surplus ratio | 0.139–0.232 | 0.148–0.260 |
| Own A/E, last year | 0.002–0.018 | 0.007–0.043 |
| Own A/E, cumulative | 0.001–0.027 | 0.005–0.053 |
| Own A/E, 3-year | 0.005–0.013 | 0.009–0.035 |
| Own A/E, all three together | 0.002–0.023 | 0.010–0.065 |
| National A/E | 0.007–0.021 | 0.019–0.059 |
| All four mortality inputs together | 0.010–0.043 | 0.050–0.123 |

These are ranges only; the direction of the curves was not recorded. A straight-line fit of m on the 11
inputs gave, for a rise of one SD (lowest and highest of the five agents):

| Input | Change in m | Agrees with H3? |
|---|---|---|
| Surplus ratio | −0.0093 to −0.0053 | Yes, all five |
| Own A/E, last year | +0.0035 to +0.0093 | Yes, all five |
| Own A/E, cumulative | −0.0064 to −0.0005 | **No, opposite sign in all five** |
| Own A/E, 3-year | +0.0007 to +0.0052 | Yes, all five |
| National A/E | +0.0025 to +0.0051 | Yes, all five |
| Last year's multiplier | +0.0322 to +0.0523 | Not part of H3 |
| Each macro input | −0.0061 to +0.0053 | Not part of H3 |

The three own A/E inputs are correlated, so these signs are hints, not results.

- **Event study.** In sustained training-type shocks every main agent raised its premium from the first
  decision with evidence, reaching 1.05–1.11 four years after the shock began (credibility rule: 1.04).
- **P3.** Triggered for run 5 (and run 12); the cause was the narrow sweep, at one state.

**Phase 4.** Amendment 2, item 7: one macro input moves a main agent's multiplier by up to 0.029 within
its 2001–2018 range, on training-type states. J16: after a catastrophe, seeds 1–3 ruined more often than the
credibility rule and seed 4 less often. All Phase 4 ruin and cost results are known.

**23 December 2026, while planning Phase 5.** The saved observations of runs 1–5 and 12 were fed back
through the agents and reproduced the Phase 4 premiums (largest difference 5e-8). The number of solvent
decisions and the ranges and correlations of the inputs were inspected (run 1). The 2019–2023 macro values
were standardised. No sweep, input swap or SHAP value was computed on any agent.

**How the rules respond.** Cumulative A/E is judged on its own although the fit suggests it may fail. The
0.01 tolerance is the P3 threshold fixed on 6 November 2026, before training. The macro limit stays at 0.01
although 0.029 has already been seen.

## 3 · The nine decisions

| # | Decision | Chosen | Main reason |
|---|---|---|---|
| 1 | How H3 is judged | Five signals separately; joint sweeps shown beside them | H3 says "signals"; a combined test would look chosen to pass |
| 2 | Tolerance | A wrong-way movement of up to 0.01 in m counts as flat | Network curves have small wiggles; 0.01 was fixed before training |
| 3 | Pass rule | At least 95% of an agent's decisions; at least 4 of 5 agents | 4 of 5 is the H2b rule; 95% is a judgement and is stated as one |
| 4 | Decisions swept | All saved solvent decisions, six main scenarios, equal weight | Real situations; the single median state misled P3 |
| 5 | SHAP reference | 200 no-shock control decisions | φ then means "compared with a no-shock book" |
| 6 | Macro rule | Swap in each real year 2001–2018, all four inputs together | One-at-a-time changes create economies that never occurred |
| 7 | Macro-blind rerun | Yes, descriptive | Shows whether macro reactions changed ruin or cost |
| 8 | Worked examples | Chosen by the rule in §6.4 | No hand-picked cases |
| 9 | J16 explanation | Tested by the rule in §7 | Written before looking, so it can fail |

## 4 · H3: policy sweeps

### 4.1 Policy and decisions
- The policy is m(x) = 1 + 0.2 · clip(a(x), −1, 1): the premium charged, with the deterministic action a and
  the agent loaded by `load_agent(run, require_spec=True)`.
- Decision t (t = 1..19) is taken on 1 January of year 2019 + t.
- **State set:** every decision taken before ruin in books 0–199 of runs 1–5 in the six main-setting
  scenarios (control, Easter, COVID, crisis, combined, fast improvement): 113,766 decisions. After ruin the
  premium is set to 1 by rule and is not the agent's choice.
- **Weights:** every share or average is taken within a scenario first, then averaged over the six
  scenarios with equal weight.

### 4.2 Sweeps
Each sweep replaces the named inputs and keeps the others at their actual values. Grids have 21 equal steps
over the ranges fixed in Phase 3 (`reward_config.SWEEPS`).

| Signal | Input | Range | Decisions | H3 direction |
|---|---|---|---|---|
| Surplus ratio | 2 | 0 to 2 | All | Non-increasing |
| Own A/E − 1, last year | 3 | −0.5 to 0.5 | t ≥ 4 | Non-decreasing |
| Own A/E − 1, cumulative | 4 | −0.5 to 0.5 | t ≥ 4 | Non-decreasing |
| Own A/E − 1, 3-year | 5 | −0.5 to 0.5 | t ≥ 4 | Non-decreasing |
| National A/E − 1 | 6 | −0.1 to 0.3 | All | Non-decreasing |

**Why t ≥ 4.** At t = 1 the three own A/E inputs are equal by construction, and at t = 2 and 3 the
cumulative and 3-year ones are. Moving one alone would create a state that cannot occur.

### 4.3 Measures, for one curve m₁, …, m₂₁ (input increasing)
- **Wrong-way movement** W: the largest m_i − m_j over i < j for a mortality signal; the largest m_j − m_i
  over i < j for the surplus ratio. W = 0 if there is none.
- **Range** R: the largest m minus the smallest m.
- A decision **passes** if W ≤ 0.01. It is **responsive** if R ≥ 0.01. (A margin of 1e-9 absorbs rounding.)

### 4.4 Verdicts
- An agent **passes a signal** if its weighted share of passing decisions is at least 95%.
- An agent is **responsive to a signal** if its weighted share of responsive decisions is at least 50%.

| Signal result | Rule |
|---|---|
| Supported | At least 4 of the 5 agents both pass and are responsive |
| Right direction but weak | At least 4 of the 5 pass, but fewer than 4 both pass and are responsive |
| Not supported | Fewer than 4 of the 5 pass |

- **H3 supported:** no signal is "not supported", the surplus ratio is "supported", and at least one
  mortality signal is "supported".
- **H3 not supported:** the surplus ratio is "not supported", or all four mortality signals are.
- **H3 partly supported:** anything else; the signals are named.

There are no p-values: a sweep of a fixed network has no sampling error. The verdict covers these five
agents in these states, not PPO in general.

### 4.5 Reported beside the verdict, never part of it
- **Joint sweeps** on all decisions: the three own A/E inputs together (same value, −0.5 to 0.5); all four
  mortality inputs together (own −0.5 to 0.5 while national goes −0.1 to 0.3).
- **Extended sweeps:** the own A/E sweeps, single and joint, from −0.5 to 2.0 in steps of 0.05, because the
  Easter catastrophe takes A/E − 1 above 0.5.
- **Long-run response:** at each grid point m is fed back as last year's multiplier until it changes by
  less than 1e-6 (at most 200 rounds, starting from the actual value). Cases that do not settle are counted.
- **Other tolerances:** pass shares with W ≤ 0.005 and W ≤ 0.02, so a reader can see how much 0.01 matters.
- Results split by scenario and by decision year.

## 5 · Macro test

- **M1, real years.** For every decision in the state set, inputs 8–11 are replaced by each of the 18
  standardised vectors of 2001–2018. R is the range of m over the 18 versions. An agent **ignores macro** if
  R < 0.01 in at least 95% of its decisions (weights as in §4.1); otherwise it **reacts**. The result is
  given per agent, with the number that ignore macro. There is no overall verdict.
- **M2, unfamiliar years.** m with each actual 2019–2023 vector, as the agent sees it (clipped to ±10),
  minus m with all four at 0 (the 2001–2018 mean). Reported as average change and average absolute change.
- **M3, scale.** The M1 range beside the ranges for surplus and for the joint mortality sweeps.
- **M4, macro-blind rerun.** Runs 1–5 on the six main scenarios, same books and seeds, 10,000 books each,
  with inputs 8–11 set to 0 before the agent acts. The frozen `evaluate` functions are used through a
  wrapper. Paired differences against the committed Phase 4 rows: ruin (Newcombe), policyholder cost and
  charge above reference (paired t), all unadjusted and descriptive. Saved in a new folder. **H2b is not
  re-judged.**

**Known before running.** Only the decisions of 1 January 2020–2024 (t = 1..5) see non-zero macro values,
because the scenario files use the 2001–2018 means from 2024 on. The 2022 vector (GDP −5.1, inflation 8.0,
T-bill 4.9, depreciation 11.1 clipped to 10, in SDs) enters at t = 4 in every scenario, the control
included.

## 6 · SHAP

### 6.1 Definition
For a decision x and a set S of inputs, v(S) is the average of m over the reference group when the inputs in
S are taken from x and the others from a reference decision. φ_i is the Shapley value of input i under v,
computed exactly over all 2¹¹ = 2,048 sets. The φ add up to m(x) minus the reference average.

Inputs left out are drawn without conditioning on the inputs kept (Janzing, Minorics & Blöbaum 2020),
because the question is what the agent's function does. The cost is that some combinations are unrealistic
when inputs are related (Aas, Jullum & Løland 2021). The grouped values in §6.3 address this.

### 6.2 Reference groups (seeds in §8)
- **Main:** 200 solvent control decisions of runs 1–5: two for each of the 95 agent-by-year pairs, and one
  more for 10 pairs drawn at random. The same 200 are used for all five agents.
- **Sensitivity:** 200 decisions drawn the same way from training-type books.
- **Run 12** uses its own 200 control decisions. Its national input is always 0, while the main agents' is
  not, so sharing their group would credit it with a signal it never receives.

### 6.3 Outputs
- **Checks:** the reference average plus the φ equals m within 1e-6 for every decision; 200 decisions agree
  with the exact explainer of `shap` 0.52.0 within 1e-6.
- **Grouped values,** each group treated as one player (32 sets): own experience (inputs 3–5), national
  (6), surplus (2), macro (8–11), and time with last multiplier (1, 7).
- **Importance:** the average |φ| per agent, weighted as in §4.1. Intervals: 95% percentile bootstrap with
  1,000 resamples of whole books, the same books across scenarios and agents. Agreement between the five
  agents: Kendall's W over the 11 inputs.
- **Direction:** Spearman correlation between each H3 signal and its φ, per agent, on the decisions of §4.2.
  It is shown beside the sweep result. **The sweep decides H3**; a disagreement is reported and explained.

### 6.4 Worked examples
For Easter, COVID, crisis and combined, with seed 5:
- **Book:** among books 0–199, the one ranked 100th by `min_surplus_ratio` (lowest first).
- **Decisions:** (a) the first after shock deaths enter the book's own data: 1 January 2020 for Easter and
  combined, 2022 for COVID, 2023 for the crisis; (b) the solvent decision with the highest m. If they
  coincide, (b) is the next highest; ties go to the earlier year.
- The other four agents are explained at the same book and years in the appendix. An agent already ruined
  there is marked as such.

The crisis example (a) is also the decision that sees the 2022 macro vector, so mortality and macro effects
appear together there. SHAP separates them, and the text must say so.

## 7 · Test of the J16 explanation

**Explanation tested.** After a catastrophe the agents react more to the surplus than to deaths, which makes
them slower than the credibility rule.

**Data.** Easter and combined; the decisions of 1 January 2020 and 2021; books 0–199 that are solvent at
both decisions under the credibility rule and all five agents. m is averaged over books and both decisions.

**Supported only if all of these hold for each of seeds 1, 2 and 3, in both scenarios:**
1. its average m is below the credibility rule's;
2. its average m is below seed 4's;
3. its average |φ| for the surplus group is above that for the own-experience group (main reference).

Otherwise it is **not supported**, and the conditions that failed are listed. This is explanatory: it does
not change any Phase 4 result.

## 8 · Seeds, files and order

| Use | Seed |
|---|---|
| Main reference group | (20261105, 5, 1) |
| Bootstrap of importance | (20261105, 5, 2) |
| Training-type books (1,000 per agent, evaluation mode, training generator) | (20261105, 3, 105, j) |
| Sensitivity reference group | (20261105, 5, 3) |
| Run 12 reference group | (20261105, 5, 4) |
| 200 decisions for the library check | (20261105, 5, 5) |

Tag 5 is new and is used only for draws outside the environment. The frozen environment accepts explicit
book seeds with tag 2 or 3 only, so the training-type books use tag 3 with check number 105, which has not
been used before. Phase 4 books keep their own seeds.

- Code goes in `src/explainability/`, tables in `results/tables/p5_*.csv`, figures in
  `results/figures/p5_*.png`, large files and the macro-blind rerun in `results/explainability/`.
- **Coverage (B3):** the share of Phase 4 decisions outside the lowest and highest value each input takes in
  the training-type books, by input and year. It is quoted beside the results it affects.
- **Order:** this protocol and the prediction note are tagged; the code is tested on made-up policies and
  tagged `phase5-code-frozen`; H3 sweeps; macro test; SHAP; J16; run 12; reproducibility check; close-out.

**Rules**
1. No sweep, input swap or SHAP value on any agent before `phase5-code-frozen`.
2. Finished results are never overwritten or deleted.
3. A code fault found later is fixed openly: dated note, reason, and both results kept.
4. Every agent is always shown. No result is dropped because it is inconvenient.
5. Analyses thought of after seeing results go in new files labelled exploratory.

## 9 · What could go wrong, and limits

| Risk | Safeguard |
|---|---|
| The code explains something other than the premium charged | Replay of saved observations must match Phase 4 within 1e-6 |
| The code cannot see a fault | Made-up policies: static, linear, planted wrong direction, planted GDP reaction |
| A flat premium passes H3 | The "responsive" condition in §4.4 |
| Impossible states | t ≥ 4 for single own A/E sweeps; joint sweeps; whole macro years |
| Decisions after ruin included | Removed from the state set |
| SHAP read as a cause of deaths, losses or ruin | Wording rule: SHAP describes the agent's decision only |

**Limits, stated with the results**
- Sweeps change one thing and hold the rest fixed. They describe the agent's function, not a forecast.
- Each agent is swept in the states its own pricing led to, so the agents' state sets differ slightly.
- The states come from designed scenarios. Outside the training range (catastrophe A/E, 2020–2023 macro), a
  network's behaviour is extrapolation.
- 95%, 50% and 4 of 5 are judgements, fixed before the results.
- Five seeds, one product (Male 40/20) and one α. Results do not speak for PPO in general.

## 10 · Details fixed here that the plan did not spell out

| Point | Fixed as | Why |
|---|---|---|
| "Supported" for a signal | The same agents must both pass and respond, at least 4 of 5 | The plan left the number of responsive agents open |
| J16 test | Every condition in both scenarios, for each of seeds 1–3 | The plan did not say whether an average would do |
| Run 12 reference group | Its own control decisions | Its national input is always 0 (§6.2) |
| Tolerances 0.005 and 0.02 | Reported beside the verdict | Shows how much the 0.01 matters |
| Book rank for examples | 100th of 200 | With 200 books there is no single middle one |

## 11 · Amendments

**Amendment 1 (23 December 2026, decided by Nithika before any sweep).** Step B3 showed that the locked H3
grids leave the agents' training range at a few points: national A/E − 1 at −0.10, −0.08 and −0.06 (training
minimum −0.052), and the surplus ratio at 0, 1.9 and 2.0 (training range about 0.004–0.021 to 1.82–1.88). A
signal could therefore fail only because of points the agent never saw.
1. **The rule and the verdict of §4.4 do not change.** Beside them, W, R, the pass shares and the resulting
   H3 result are also reported using only the grid points at which every swept input lies inside that
   agent's own training range (`p5_training_range.csv`). If the two results differ, both are stated.
2. For M2 (§5), the effect is also reported on the decisions that really saw each macro vector (1 January
   2020–2024): the premium charged minus the premium with macro at 0. This adds a number; no rule uses it.

## 12 · Step notes

**A1, 23 December 2026.** Phase 4 confirmed closed: working tree clean, `main` level with `origin/main`, and
all tags present on GitHub, `phase4-frozen` and `phase4-complete` included.

**A2–A4, 23 December 2026.** Prior evidence recorded (§2), rules fixed (§3–§9), prediction note written. No
Phase 5 result existed at this point.

**B1 and B2, 23 December 2026** (`policy_fn.py`, `state_set.py`). The premium function reproduces the Phase 4
premiums for runs 1–5 and 12; the largest gap is 4.8e-8, so Q1 holds. The state set has 113,766 decisions, so
Q2 holds, and 22,800 for run 12. Ten of the 11 saved inputs were recomputed from the saved paths and agree
exactly; the national input was not saved separately and could not be recomputed.

**B3, 23 December 2026** (`training_range.py`). 1,000 training-type books per agent, 509 of them with a
shock. The range is the lowest and highest value over all years, separately for each agent. In runs 1–5,
29.7% of the Phase 4 decisions have at least one input outside it (shares weighted as in §4.1):
- 1 January 2021, 2023 and 2024 in every scenario, the control included: the macro values of 2020, 2022 and
  2023;
- 1 January 2020 in Easter and combined (68% of decisions): own A/E after the catastrophe;
- fast improvement from 2025 on (92% in 2025, 99.7% on average after that): national A/E below anything in
  training, because the training generator only draws upward shocks.
This is quoted beside the results it affects. It changes no Phase 4 result.

**B4, 23 December 2026** (`reference_groups.py`). The three groups of 200 decisions were drawn and saved. The
main group's control decisions include those that saw the 2019–2023 macro values, so its macro inputs do not
average 0 (GDP −0.79, inflation +0.44, T-bill +0.16, depreciation +0.61 SD). For an agent that reacts to
macro, the macro φ can therefore differ from 0 even in years when its macro inputs are 0. The training-type
group shows how much this matters.

**B5, part 1, 23 December 2026** (`guard.py`, `sweeps.py`, `macro_test.py`, `macro_blind.py`). Written and
tested on made-up policies only. `guard.py` refuses any trained agent until the B6 freeze. Planted faults that
are found: a wrong direction in one signal that the joint sweep hides, a flat policy, a wrong direction only
outside the training range, a GDP reaction, four macro reactions too small to see one at a time, and unpaired
books. The whole calculation was also run in a scratch copy with untrained networks in place of the agents.

**B5, part 2, 23 December 2026** (`shap_values.py`, `shap_analysis.py`, `examples.py`, `j16_test.py`,
`freeze_phase5.py`). Written and tested on made-up policies only. The Shapley weights equal the definition (the
average over all orders), a linear policy gives weight × (value − reference average), and for an untrained
network the values agree with the exact explainer of the `shap` library. Choices made in the code, within the
rules above:
- the grouped values use 32 of the same 2,048 sets, so they are exact too;
- all decisions of runs 1–5 are explained against both the main and the training-type reference group, and
  run 12 against its own;
- ties in the choice of the example book go to the lower book number;
- in the J16 test, equal averages count as "not below" and "not above".
The whole of stages C to E was also run in a scratch copy with untrained networks in place of the agents.
Scripts written later that only draw figures from saved tables are not part of the B6 freeze.

**Note on §7 (J16), 23 December 2026, before any SHAP value.** Easter and combined are identical until the end
of 2020 (the combined scenario adds its elevated mortality from 2021), so the decisions of 1 January 2020 and
2021 are the same in both for every policy. The rule is unchanged, but its two scenarios give the same nine
comparisons twice. The result is to be read as nine comparisons, not eighteen, and prediction K12's "six
comparisons on each of three conditions" is really three.

**B6, 23 December 2026** (`models/explainability_spec.json`, tag `phase5-code-frozen`). The spec fingerprints 30
files and 6 package versions. It was committed, tagged and pushed before the first sweep.

**C, 23 December 2026** (`sweeps.py --go` → `p5_sweep_*.csv`, `p5_h3_verdict.csv`). **H3 is partly supported.**

| Signal | Result | Agents that pass | Agents responsive |
|---|---|---|---|
| Surplus ratio | Supported | 5 of 5 | 5 of 5 |
| National A/E | Right direction but weak | 5 of 5 | 3 of 5 |
| Own A/E, last year | Not supported | 2 of 5 | 2 of 5 |
| Own A/E, cumulative | Not supported | 2 of 5 | 2 of 5 |
| Own A/E, 3-year | Not supported | 1 of 5 | 3 of 5 |

- The results are the same inside the training range (amendment 1).
- Average range of m: surplus 0.126 to 0.213; any single mortality signal 0.004 to 0.026.
- Other tolerances (beside the verdict): surplus and national pass for all five agents at 0.005 and at 0.02.
  At 0.02, own last-year would pass for 5 agents and own cumulative for 4, but own 3-year for only 3. H3 overall
  would be partly supported at all three tolerances.
- Joint sweeps (beside the verdict): with the three own A/E inputs moved together, 2 of 5 agents pass; with all
  four mortality inputs together, 4 of 5 pass.
- Where the failures lie: last-year and 3-year A/E mostly in the later policy years; cumulative A/E mostly in
  the Easter and combined scenarios.
- §2 pointed to cumulative A/E as the likely failure. All three own signals fail, and 3-year A/E, which had the
  expected sign in the Phase 3b fit, has the fewest agents passing.
- Checks: the shares were recomputed by separately written code that uses neither the project's functions nor
  its network wrapper; the largest difference is below 1e-13. This was done on a second computer, where every
  printed number equals the laptop's except one (own last-year, run 4: 85.3% there, 85.2% on the laptop). Its
  share lies almost exactly on that rounding edge. The committed files are the laptop's. No result changes.

**D, 23 December 2026** (`macro_test.py --go`, `macro_blind.py --go` → `p5_macro_*.csv`). **None of the five
main agents ignores macro**, although the macro inputs affect nothing in the simulated world.

| Agent | Decisions where m moves < 0.01 | Average range over 18 real years | 2022 values: effect on 1 Jan 2023 |
|---|---|---|---|
| Run 1 | 3.2% | 0.034 | −0.006 |
| Run 2 | 4.0% | 0.038 | +0.004 |
| Run 3 | 4.3% | 0.030 | −0.082 |
| Run 4 | 1.9% | 0.039 | +0.026 |
| Run 5 | 10.5% | 0.023 | +0.009 |
| Run 12 (descriptive) | 13.0% | 0.026 | +0.050 |

- **M1.** This happens within the 2001–2018 values the agents were trained on, so it is a false pattern learned
  in training and not only extrapolation.
- **M2.** Averages hide size: over all decisions the 2022 vector moves m by 0.022 to 0.091 on average (absolute
  change), with different signs in different agents.
- **M3.** The macro range is larger than the range for the three own A/E inputs together in all five agents, and
  larger than that for all four mortality inputs together in runs 1, 2 and 3. Surplus remains far larger
  (0.126 to 0.213). The ranges depend on the width of each sweep, so this is a comparison of scale only.
- **M4, macro-blind rerun** (300,000 books; every book has the same deaths as in Phase 4). Ruin in %, Phase 4 →
  macro-blind, with the paired difference in points and its unadjusted 95% interval:

| Agent | Easter | Combined |
|---|---|---|
| Run 1 | 0.60 → 0.21 (−0.39, −0.53 to −0.28) | 3.38 → 1.31 (−2.07, −2.37 to −1.80) |
| Run 2 | 0.60 → 0.47 (−0.13, −0.22 to −0.06) | 2.94 → 2.42 (−0.52, −0.70 to −0.35) |
| Run 3 | 1.25 → 0.46 (−0.79, −0.98 to −0.63) | 7.07 → 2.28 (−4.79, −5.22 to −4.38) |
| Run 4 | 0.09 → 0.05 (−0.04, −0.11 to +0.01) | 0.40 → 0.36 (−0.04, −0.12 to +0.04) |
| Run 5 | 0.27 → 0.14 (−0.13, −0.22 to −0.06) | 1.43 → 0.92 (−0.51, −0.67 to −0.38) |

  In the other four scenarios no difference exceeds 0.06 points. No agent is clearly ruined more often when
  blind. Policyholder cost changes by −0.63% to +0.79% of E₀.
- **Reading.** Part of the ruin of the PPO agents in the catastrophe scenarios, and part of the spread between
  seeds, comes from reacting to macro values that carry no information. **H1, H2a and H2b are not re-judged**,
  and Phase 4's PPO-versus-credibility comparison stands as it was made. The macro-blind ruin was not tested
  against the credibility rule. Setting inputs to 0 is not the same as training an agent without them; that is
  future work.
- **Checks.** M1 and the 1 January 2023 effects were recomputed with separately written code, and three rows of
  the rerun (runs 1, 3 and 5, combined) were repeated on a second computer: all printed numbers agree.

**E, 24 December 2026** (`shap_values.py`, `shap_analysis.py`, `j16_test.py`, `examples.py` → `p5_shap_*.csv`,
`p5_j16.csv`, `p5_examples.csv`). 250,332 exact explanations. The parts add up to the premium charged (largest
gap 4.7e-8, Q3), run 12's national part is 0 up to rounding (2.3e-9, Q5), and 200 decisions agree with the
`shap` library (largest gap 2.0e-9). `j16_test.py` was run before `examples.py`; neither reads the other's output.

Average abs(φ) × 1000, main reference group:

| Group | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 |
|---|---|---|---|---|---|
| Time and last multiplier | 17.3 | 20.4 | 29.4 | 25.9 | 29.3 |
| Surplus | 16.6 | 18.4 | 24.3 | 19.4 | 20.9 |
| Macro | 3.0 | 6.8 | 8.8 | 4.1 | 3.0 |
| Own experience | 2.9 | 2.1 | 1.6 | 3.7 | 3.0 |
| National | 0.5 | 1.0 | 1.1 | 1.9 | 0.6 |

- **Importance.** All five agents rank last year's multiplier first and the surplus second; in runs 1 and 2 the
  two are almost level. Agreement between agents: Kendall's W 0.73 (inputs) and 0.97 (groups).
- **Macro against own experience.** Macro ranks above own experience in 4 of 5 agents with the main reference
  group and in 3 of 5 with the training-type group. The first two places do not depend on the reference group.
- **Direction.** Surplus and national have the H3 sign in all five agents, as in the sweeps. Own last-year has
  it in 4, own cumulative clearly in 2 and weakly in 1 (run 4, +0.17), own 3-year in 1. This agrees with stage C.
- **J16 explanation: supported** (all nine comparisons, §7). Average premium over 1 January 2020 and 2021:
  seeds 1–3 1.060, 1.056 and 1.030; seed 4 1.108; credibility rule 1.100.
- **What the J16 test does not show.** (i) Condition 3 also holds for seeds 4 and 5, so "surplus more than
  deaths" does not separate the better seed from the others; seed 4 reacts more strongly to the surplus and also
  to its own deaths. (ii) Seed 5 charged less than seeds 1 and 2 at these two decisions, yet was ruined less
  often, so early speed is not the whole story. (iii) Stage D shows that macro reactions also played a part.
- **Examples.** On 1 January 2023 run 3 charged 6.7% below the static premium, of which macro accounts for −7.7
  points. On 1 January 2020 in the Easter example, own deaths far above expected *lowered* run 3's premium by
  0.4 points, while the surplus raised it by 3.8.
- **Checks.** The grouped values were recomputed with separately written code, from the definition over player
  orders: J16 averages for all books, group rankings on every fourth book, and two examples. All agree.

**F, 24 December 2026** (run 12, own-book signals, descriptive only). Surplus ranks first and last year's
multiplier second. All its single and joint own-experience sweeps pass in at least 93.9% of decisions, and all
three together pass in 100%. It reacts to macro like the others (13.0% of decisions below 0.01; +0.050 on
1 January 2023 from the 2022 values). **Caution:** it is one seed, and its Phase 4 results used 5,000 books. Its
low ruin may be luck; it does not show that leaving out national data improves pricing.

**G2, prediction score, 24 December 2026.** All of Q1–Q6 hold. Of the judgement predictions, 10 of 12 held.

| # | Outcome | # | Outcome |
|---|---|---|---|
| K1 | Held | K7 | Held (all 5 agents) |
| K2 | Held | K8 | Held (largest change 0.02 points) |
| K3 | **Missed**: own last-year is not supported | K9 | Held (5 of 5) |
| K4 | Held | K10 | Held (5 of 5) |
| K5 | Held | K11 | Held |
| K6 | Held (all 5 agents) | K12 | **Missed**: the J16 explanation is supported |

K1, K2 and K6 rested on evidence already seen, so they show little foresight.

**Figures, 24 December 2026** (`figures.py`, captions in `docs/phase5_figure_captions.md`). Five figures, drawn
only from saved tables. Two changes from the plan: the H3 figure has no 5–95% band, because the band showed the
level of premiums and not their direction; and SHAP importance is a dot plot with intervals instead of a beeswarm,
so that all five agents can be compared. In the importance figure the intervals of last year's multiplier and the
surplus overlap in runs 1, 2 and 3, so the order of these two is clear only for runs 4 and 5. Both are far above
every other input in all five agents.

**G1, 24 December 2026** (`run_phase5.py --full --workers 8`, 391 minutes). PASS. In a copy without any Phase 5
result, every step was run again on the same computer: the state set, training range and reference groups (11
files), the sweep, macro, SHAP, example and J16 results (18), the macro-blind rerun (30 files, 300,000 books), the
exact SHAP values (66 files, 250,332 explanations) and the figures (5). All 130 files are identical to the
committed ones: text, `.csv.gz` files and figures byte for byte, `.npz` files by content. Fingerprints are in
`results/phase5_manifest.sha256`.

**G3, 24 December 2026.** README, the project notes file and the literature index updated; tag `phase5-complete`. Phase 5 is
closed. Still open for the writing stage: the four new references (nos. 17–20) and Lundberg & Lee (2017) are not
yet read.
