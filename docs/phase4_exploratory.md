# Phase 4 — decisions after the results, and exploratory analyses

**Who decided, and when.** Prof. Perera asked on 22 Dec 2026 that, while he is busy, Nithika take the
remaining decisions herself where she can defend them. The three decisions below were taken by Nithika on
23 Dec 2026, after the Phase 4 results (tag `phase4-complete`) had been seen. They change nothing frozen.

## D1 · Framing of the conclusion

**Decision.** The dissertation concludes that formal dynamic pricing clearly beats static pricing under the
Sri Lankan stress scenarios; that a transparent credibility rule captures most of the solvency benefit; and
that the PPO agents reach a different cost/ruin trade-off without beating the rule on ruin.

**Reasons.** The research question was dynamic against static from the start, and the title deliberately
leaves out reinforcement learning. The credibility rule was pre-registered (Phase 3, A11) so that "dynamic
beats static" could be told apart from "PPO beats a simple rule". Framing PPO as the headline would claim
more than the results show (protocol §13, Stage G: J16 missed).

## D2 · Two exploratory, descriptive analyses

**Decision.** Add two descriptive analyses, labelled exploratory everywhere they appear, made by
`src/stress_tests/exploratory.py` from `results/tables/p4_E_rows.csv` only:

1. `results/tables/p4_X_oracle_gap.csv`: for the main setting (α 0.6, 10,000 books), each of static, the
   credibility rule, the oracle and the five main PPO seeds in each of the six scenarios: ruin (with its
   95% Wilson interval), ruin minus the oracle's, policyholder cost and charge above the fair reference (as
   % of E₀), and the latter minus the oracle's.
2. `results/figures/p4_X_ruin_cost.png`: ruin against policyholder cost, one panel per scenario, ruin on a
   symmetric-log scale (linear below 0.1%), with the Wilson intervals.

**Reasons.** They show directly how close each policy is to the best achievable (the oracle) on solvency and
on fairness, and the cost/ruin trade-off behind the PPO-versus-credibility result, which the discussion
rests on. They use results that already exist: no new runs, no tests, no p-values, no change to any frozen
table. They were chosen after the results were seen, and are reported as such.

**Not done.** No new statistical comparison; no other setting than the main one; no change to H1–H3.

## D3 · Scope of Phase 5

**Decision.** H3 (direction of pricing: policy sweeps, then SHAP) and the macro sweep are run on the five
main agents (α 0.6, seeds 1–5). Run 12 (own-book signals only) is added as a descriptive case only, outside
any verdict. Runs 6–11 are not analysed in Phase 5.

**Reasons.** The H2b verdict rests on the five main agents, so Phase 5 explains the same agents. The H3
wording (stress-test protocol §2) names no agents, and leaves its thresholds to be fixed at the start of
Phase 5. Run 12 is included because it had the lowest ruin of any agent in the catastrophe and combined
scenarios, using its own book's signals alone, which makes its pricing worth describing. Time left before submission is the
practical reason for not analysing runs 6–11.
