# Phase 4 prediction note (step C5)

Written 22 December 2026, before any pricing policy was run on any Phase 4 scenario. Committed before the
C6 freeze and the runs. Corrections before the runs are allowed and recorded; nothing changes afterwards.

**What had been seen when this was written:** the C1 deterministic static bridge; the Phase 3 results
(static ruin 0.50% with no shock, 0.71% for a 2021-only θ = 1.08, 2.73% for a 2021-only θ = 1.48, 17.45%
for a sustained θ = 1.08, 2.60% for a random trend); the no-shock diagnostics of the 12 agents; and, from
the audit of 22 December, static, credibility and runs 1–5 on 1,000 training-type validation books.

## 1 · Deductive predictions (pass criteria)

These follow from the construction of the model. If one fails, it is investigated as a possible bug
before any result is interpreted. Checked by `src/stress_tests/predictions.py --check`.

| ID | Prediction | Why it must hold |
|---|---|---|
| P1 | Deaths are identical for every policy on the same book, setting and scenario | Deaths are drawn before any premium decision |
| P2 | Static mean terminal surplus equals the C1 bridge value within 4 standard errors, in all 23 bridge rows | Static cash flows are linear in the deaths, so the deterministic value is the exact mean. Chance of a false alarm about 0.15% in all |
| P3 | On every book, terminal surplus minus static's equals (1 + i)²⁰ × the PV of the extra premium paid | Same deaths, same reserves: only premiums differ |
| P4 | Static charges m = 1, costs nothing extra, and has no margin, except possibly for fast improvement and the random trend | m_ref cannot fall below 1 when mortality is not below the basis |
| P5 | The oracle charges no margin, except in fast improvement | It charges m_ref; in fast improvement m_ref falls below the 0.8 floor from 2035 |
| P6 | The oracle never ruins a book that static does not ruin, and never earlier (except fast improvement) | It never charges less than static there |
| P7 | No policy reacts before the shock year is over: premiums match the no-shock (or Easter-only) run through the shock's first year | Information arrives one year late |
| P8 | Books ruined in 2019 are the same for every policy | The first decision is in 2020 |
| P9 | Static and credibility give identical results in the main, lag-2 and own-signals settings | They use neither the national signal nor the macro inputs |
| P10 | Static ruin in the control is 0.2–0.9% (10,000 books) or 0.1–1.0% (5,000) | Capital was set at the 99.5% no-shock level; the range covers sampling error in both |
| P11 | Every multiplier is in [0.8, 1.2] and equals 1 after ruin | Action bound and post-ruin rule |
| P12 | Combined at N = 100,000: at least 99.9% of books are ruined in 2019 under every policy | 150 extra claims of LKR 1m exceed the capital of LKR 89m before the first decision |

**Consequence of P12, stated in advance.** The combined scenario at N = 100,000 cannot say anything about
dynamic pricing, because no policy can act before the ruin. The rows are run and reported as planned, but
the N = 100,000 sensitivity rests on the control and COVID. The reason is that 99.5% capital per policy
falls as the book grows, while a catastrophe of 15 per 10,000 does not.

## 2 · Judgement predictions (recorded, not criteria)

A miss is reported with a reason. It does not count as an error and changes nothing.

**Static ruin.** Expected ranges, from the committed Phase 2 and 3 results and the bridge's lowest surplus
ratios, scaled by a normal approximation:

| ID | Scenario | Expected static ruin |
|---|---|---|
| J1 | COVID 2021 | 0.5–1.1% |
| J2 | Crisis 2022–23 | 0.9–2.0% |
| J3 | Catastrophe stress (2019) | 9–17% |
| J4 | Combined | 25–48% |
| J5 | Fast improvement | 0–0.2% |
| J6 | COVID, N = 100,000 | 1.2–2.6% |
| J7 | Control, random trend | 1.7–3.6% |

**Hypotheses.**

| ID | Prediction | Confidence |
|---|---|---|
| J8 | **H1 is not supported.** The excess ruin under COVID is above 0 but below 1 percentage point (about 0.2–0.5) | High |
| J9 | The secondary H1 rule is met for the catastrophe and combined scenarios | High |
| J10 | The secondary H1 rule is not met for the crisis (excess about 0.5–1.4 points, near the threshold) | Low |
| J11 | H2a holds for COVID, the crisis, the catastrophe and combined, and not for fast improvement | High; for COVID medium |
| J12 | H2b is supported in the scenarios where H2a holds | Medium |
| J13 | All five main agents meet H2b condition 3 (cost in the control at most 1.86% of E₀) | High; it was −0.65% to +0.19% without a shock, but on ordinary macro inputs |

**Added comparisons (amendment 2).**

| ID | Prediction | Confidence |
|---|---|---|
| J14 | The extra ruin reduction compared with the control is clear for the crisis, the catastrophe and combined | High |
| J15 | It is also clear for COVID in most seeds, but small: about 20 to 40 of 10,000 books | Medium |
| J16 | PPO ruins less often than the credibility rule in the catastrophe and combined scenarios, because it reacts to the surplus and the rule does not | Medium |
| J17 | For COVID, PPO does not clearly ruin less often than the credibility rule | Low |
| J18 | After the catastrophe, policyholders pay more under the agents than under static. In fast improvement they pay less | High |

**No prediction** is made on the direction in which the unfamiliar 2020–2023 macro inputs move the agents.

## 3 · What each outcome would mean

- **H1 not supported:** for this product, one year of the 2021 excess mortality does not seriously threaten
  an insurer that holds 99.5% capital. It does not show that static pricing is safe against larger or
  longer shocks.
- **H2b not supported where H2a holds:** a responsive premium could have helped, but the trained agents did
  not achieve it by the pre-set rule.
- **PPO not better than the credibility rule:** the benefit comes from responding, not from
  reinforcement learning.
