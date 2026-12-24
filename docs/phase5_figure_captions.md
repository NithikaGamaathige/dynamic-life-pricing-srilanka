# Phase 5 figure captions (draft)

"Agent" means PPO seed 1 to 5 (runs 1–5). Main setting: Male 40/20, α = 0.6. Shorten or reword as needed.

**`p5_F1_h3_sweeps.png`** (main text, H3). The agents lower the premium when the surplus is stronger, but react
weakly and inconsistently to their own deaths. Average premium change from the static premium when one input is
moved and the others keep their actual values, over the saved decisions before ruin in six scenarios, equally
weighted. "Pass" means that at least 95% of an agent's decisions move the wrong way by no more than 1% of the
static premium; averages can hide opposite movements in single decisions. The surplus panel has its own vertical scale. The last panel is
descriptive and not part of H3.

**`p5_F2_macro.png`** (main text, macro test). All agents react to macro inputs that have no effect in the
simulated world. (a) Average range of the premium over each sweep, or over the 18 real macro years 2001–2018.
(b, c) Ruin in Phase 4 and with the macro inputs switched off, same 10,000 books; bars are 95% Wilson intervals of
each share. The paired differences are in `p5_macro_blind.csv`. Descriptive.

**`p5_F3_shap_importance.png`** (main text, SHAP). Last year's premium and the surplus dominate in every agent.
Average absolute SHAP value of each input, six scenarios equally weighted, compared with 200 no-shock decisions.
Bars are 95% intervals from resampling whole books. SHAP describes the agent's decision, not what causes deaths or
losses.

**`p5_F4_examples_seed5.png`** (main text, worked examples). How seed 5 arrived at eight premiums. Top: first
decision after the shock deaths appear in the book. Bottom: decision with the highest premium. Books and decisions
were chosen by a rule fixed before any SHAP value was computed. Contributions are exact grouped SHAP values and add
up to the premium charged, apart from rounding.

**`p5_F5_examples_all.png`** (appendix). The same eight decisions for all five agents.

**If a run 3 case is used in the text** (for example 1 January 2023, macro −7.7 points), say that it was picked
because it is the most striking case. Seed 5 is the example chosen by the rule.
