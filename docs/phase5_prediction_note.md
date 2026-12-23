# Phase 5 prediction note

Written on 23 December 2026, before any Phase 5 sweep, macro test or SHAP value was computed. The rules are
in `docs/explainability_protocol.md`, and what was already known is listed there in §2. Predictions in part B
are recorded and scored. They are **not** criteria and cannot change a verdict.

## A · Must hold (if one fails, the code is wrong)

| # | Prediction | Reason |
|---|---|---|
| Q1 | Replaying the saved observations gives the Phase 4 premiums within 1e-6 for runs 1–5 and 12 | Same agents, same inputs |
| Q2 | The state set has 113,766 decisions | Counted from the saved paths |
| Q3 | The reference average plus the φ equals m within 1e-6, for single inputs and for groups | Property of Shapley values |
| Q4 | Setting the macro inputs to 0 leaves m unchanged for every saved decision from 1 January 2025 on | They are already 0 there |
| Q5 | Run 12's national φ is 0 for every decision | Its national input is 0 in every decision and in its reference group |
| Q6 | With the swept inputs at their actual values, the sweep code returns the premium charged | A sweep only replaces inputs |

## B · Judgement (may be wrong)

| # | Prediction | Confidence | Basis |
|---|---|---|---|
| K1 | Surplus ratio: supported | High | Phase 3b sweeps of 0.14–0.23 and negative signs in all five agents |
| K2 | Own cumulative A/E: anything but "supported" | High | Opposite sign in all five agents; small ranges in three |
| K3 | Own last-year A/E: at least right direction | Medium | Positive sign in all five agents |
| K4 | National A/E: at least right direction | Medium | Positive sign in all five agents |
| K5 | H3 overall: partly supported | Medium | Follows from K1 and K2, unless cumulative A/E is only weak |
| K6 | At least one main agent reacts to macro | High | 0.029 already seen (amendment 2) |
| K7 | The 2022 vector moves m by at least 0.01 on average (absolute change) in at least 3 of 5 agents | Medium | Far outside training |
| K8 | Macro-blind rerun: control ruin changes by less than 0.1 point for every main agent | Medium | Control ruin is already 0.00–0.02%; only five decisions see macro values |
| K9 | Last year's multiplier has the largest average abs(φ) of the 11 inputs in at least 4 of 5 agents | Medium | Largest effect in the Phase 3b fit |
| K10 | The surplus group ranks above the own-experience group in at least 4 of 5 agents | Medium | Phase 3b sweep ranges |
| K11 | The long-run range is larger than the one-year range for surplus in all five agents | High | Agents change premiums gradually |
| K12 | The J16 explanation is not fully supported | Low | Six comparisons must hold on each of three conditions |

K1, K2 and K6 rest on evidence already seen, so they show little foresight if they hold. K5, K7, K8, K10 and
K12 are the more informative ones.

## C · Scoring

Each prediction is marked held or missed at step G2, in `docs/explainability_protocol.md` §12, misses
included.
