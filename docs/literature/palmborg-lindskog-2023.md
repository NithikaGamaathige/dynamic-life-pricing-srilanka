# Palmborg & Lindskog (2023) — "Premium Control with Reinforcement Learning"

## 1. Full citation & status

Palmborg, Lina, and Filip Lindskog. "Premium Control with Reinforcement Learning." *ASTIN Bulletin*, vol. 53, no. 1, 2023, pp. 233–257. DOI: 10.1017/S0515036123000132. It is a peer-reviewed journal article in *ASTIN Bulletin*.

## 2. One-line summary

The paper uses reinforcement learning to learn premium-setting policies for an insurer in a stochastic control framework when classical dynamic-programming methods are impractical.

## 3. Research problem & motivation

They are solving a discrete-time premium control problem for an insurance company facing random claims, investment earnings, premium feedback, and solvency risk. The motivation is that optimal premium rules from classical control can be too complex or unrealistic in larger, more realistic models because the state space is large and transition probabilities are not explicitly available. They also want premiums to be low and smooth over time, while keeping the probability of default small.

## 4. Method — core mechanism

They formulate the problem as a Markov decision process with a state that includes surplus and, depending on the model, previous premium, customer counts, and claim-development variables. The paper explicitly says it focuses on temporal-difference control algorithms SARSA and Q-learning, and for the main approximate solution it uses **SARSA with function approximation**, not PPO. The reward/cost is based on an increasing, strictly convex premium cost function, plus either a constraint that expected next surplus be nonnegative or a terminal-state penalty for default; the paper also says the exact choice of cost function and penalty must be tuned case by case. The underlying dynamics come from three insurance environment models of increasing complexity: a simple model with fixed policyholders, an intermediate model with stochastic policy counts and delayed claim payments, and a realistic model with continuous investment returns and cumulative claims. A key assumption is that the environment is stationary/time-homogeneous, and the simple and intermediate models rely on explicit parametric distributional assumptions for claims and investment earnings.

## 5. Key results

They find that in the simplified setting, the approximate RL premium rule is close to the true optimal premium rule, which validates the approximation approach. In the more realistic settings, the approximate RL rule outperforms benchmark premium rules, which is the main practical result. The paper also reports that premiums tend to increase when surplus or the previous premium is low, and that the average premium level is close to expected cost per contract in the simple model. I am not confirming any exact numerical performance metric here because the excerpt I accessed did not provide a single consolidated table of quantitative gains.

## 6. Validation approach

They validate in two ways: first, by comparing the approximate RL rule to the true optimal rule in the simple model; second, by testing the learned rule against benchmark rules in the more realistic models. They also compare policy-iteration solutions in the simple model against the RL-based approximate solution. The paper explicitly focuses on a terminal-state formulation as the more appropriate setup for realistic use.

## 7. Direct relevance to MY work

This is your primary comparator because it is the clearest published paper on premium control as an RL problem in insurance, and it already frames premium setting as a stochastic control problem with surplus protection and premium smoothing. That maps directly to your own setup where premiums are adjusted dynamically rather than fixed annually, and where solvency matters alongside pricing objectives. It is especially useful because it gives you an actuarial-language bridge between RL and premium control rather than a generic ML framing.

## 8. How MY work differs

Your work adds **mortality-model uncertainty**, whereas this paper's uncertainty is about claims, policy counts, and investment earnings in a non-life-style insurance dynamics model. You add **mortality, reserves, and macroeconomic indicators** as state variables; their state is built from surplus, premium history, and insurance-system variables, not mortality or macro conditions. You also add a **Sri Lankan calibration** with real shocks; this paper uses stylised insurance environment models and does not claim Sri Lanka-specific calibration. You add a **SHAP explainability layer** for interpreting premium decisions; this paper does not provide SHAP or any similar post-hoc explanation layer. Structurally, your RL setup is also different because you are using **PPO**, while they use **SARSA with function approximation** and also discuss Q-learning mainly as a comparison or alternative.

## 9. What I can BORROW or build on

You can borrow their framing of premium control as a Markov decision process with surplus, premium smoothing, and solvency as competing objectives. The terminal-state idea is especially reusable as a clean way to encode default/ruin penalties without requiring an explicit constraint on every action choice. Their discussion of how the convexity of the cost function affects premium stability is also useful as a conceptual guide for reward shaping in your own PPO setup. Their validation pattern is another good template: benchmark against classical/hand-crafted pricing rules, and then show that the RL policy is close to optimal in a simplified case before moving to realistic stress scenarios.

## 10. Lineage note

They explicitly say Martin-Löf (1983, 1994) was a source of inspiration for the premium control problem. I will treat Martin-Löf as a lineage note only, not as core literature, per your instruction.

## 11. Open questions / things to verify

I would verify the exact volume/issue/page format before final citation, because the OCR I accessed clearly shows *ASTIN Bulletin* 2023, 53, pp. 233–257, but OCR noise can distort punctuation. I would also re-check the exact wording of the cost function in Section 5 if you plan to describe it mathematically in your dissertation, because the paper notes that the function was taken from Martin-Löf with adjusted parameter values. If you need a formal statement of their benchmark rules or their exact numerical results, those should be extracted directly from the figures/tables in the PDF rather than inferred from the prose.

## 12. Exact-wording extracts

"Premium control with reinforcement learning" appears as the title on page 1. "We consider a premium control problem in discrete time" is a safe short phrase to quote from the abstract. "SARSA combined with function approximation" is also explicitly stated and can be quoted if needed.
