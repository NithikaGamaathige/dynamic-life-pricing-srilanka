# Literature Index — Dynamic Life Insurance Premium Pricing under Mortality Model Uncertainty in Sri Lanka

This index tracks the base literature set (14 sources) used for this dissertation. Each entry links to its detailed note (one `.md` file per paper under this folder). Tier reflects *read/load-bearing priority*, not journal prestige — Tier 1 papers are built on or directly benchmarked against; Tier 2 are core support read in full; Tier 3 are reference/contextual, consulted as needed.

Status legend: ✅ note written · 📝 reading in progress · ⬜ not yet started

---

## Tier 1 — Read first; directly shape design and positioning

| # | Paper | Role | Note | Status |
|---|-------|------|------|--------|
| 1 | Palmborg, L. & Lindskog, F. (2023). "Premium Control with Reinforcement Learning." *ASTIN Bulletin*, 53(1), 233–257. | Primary comparator — closest peer-reviewed precedent for RL premium control (uses SARSA w/ function approximation, not PPO) | [palmborg-lindskog-2023.md](./palmborg-lindskog-2023.md) | ✅ |
| 2 | Lee, R. D. & Carter, L. R. (1992). "Modeling and Forecasting U.S. Mortality." *JASA*. | Mortality-modelling foundation — basis for the modified Lee-Carter model | [lee-carter-1992.md](./lee-carter-1992.md) | ⬜ |
| 3 | Schulman, J., Wolski, F., Dhariwal, P., Radford, A. & Klimov, O. (2017). "Proximal Policy Optimization Algorithms." | RL algorithm used in this work (PPO) | [schulman-et-al-2017.md](./schulman-et-al-2017.md) | ⬜ |
| 4 | Dong, S. C. (2025/26 — version TBC, preprint). "Adaptive Insurance Reserving with CVaR-Constrained Reinforcement Learning under Macroeconomic Regimes." | Closest published match to the joint mortality + reserves + macro integration novelty; targets reserving, not pricing | [dong-2025-26.md](./dong-2025-26.md) | ⬜ |

---

## Tier 2 — Core support; read thoroughly

| # | Paper | Role | Note | Status |
|---|-------|------|------|--------|
| 5 | Sagidolla, B. & Kadyrov, S. (2026). "Deterministic solvency thresholds and RL-based premium calibration for life insurance under age-structured epidemics." *ERA*. | Closest peer-reviewed neighbour on full combination (PPO + life solvency + mortality shocks); one-shot/deterministic vs. our dynamic/stochastic design | [sagidolla-kadyrov-2026.md](./sagidolla-kadyrov-2026.md) | ⬜ |
| 6 | Sutton, R. S. & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. | RL theoretical grounding (policy-gradient / actor-critic chapters) | [sutton-barto-2018.md](./sutton-barto-2018.md) | ⬜ |
| 7 | Lundberg, S. M. & Lee, S.-I. (2017). "A Unified Approach to Interpreting Model Predictions." *NeurIPS*. | SHAP method foundation — canonical citation for explainability validity | [lundberg-lee-2017.md](./lundberg-lee-2017.md) | ⬜ |
| 8 | Richman, R. & Wüthrich, M. V. (2023). [SHAP in actuarial settings — peer-reviewed]. | Peer-reviewed actuarial-SHAP application (fills the gap left by the tutorial/grey-literature SHAP sources) | [richman-wuthrich-2023.md](./richman-wuthrich-2023.md) | ⬜ |
| 9 | Dickson, D. C. M., Hardy, M. R. & Waters, H. R. (2020). *Actuarial Mathematics for Life Contingent Risks* (3rd ed.). Cambridge University Press. — selected chapters | Actuarial bedrock (APV, reserves, equivalence principle); anchors the static baseline and the Static-Failure Proposition | [dickson-hardy-waters-2020.md](./dickson-hardy-waters-2020.md) | ⬜ |

---

## Tier 3 — Reference / contextual; consult as needed

| # | Paper | Role | Note | Status |
|---|-------|------|------|--------|
| 10 | Booth, H. (2022). "Thirty years on: A review of the Lee–Carter method for forecasting mortality." *International Journal of Forecasting*. | Situates our Lee-Carter modifications within the 30-year extension literature | [booth-2022.md](./booth-2022.md) | ⬜ |
| 11 | Robben, J., Antonio, K. & Devriendt, S. (2022). "Assessing the impact of the COVID-19 shock on a stochastic multi-population mortality model." *Risks*, 10(2), 26. | Method reference for handling 2019–2021 shock years; supports the Covid-indicator robustness check | [robben-antonio-devriendt-2022.md](./robben-antonio-devriendt-2022.md) | ⬜ |
| 12 | Mayer, M., Meier, D. & Wüthrich, M. V. (2023). "SHAP for Actuaries: Explain any Model." SSRN 4389797. | Actuarial SHAP workflow tutorial (not peer-reviewed — working paper) | [mayer-meier-wuthrich-2023.md](./mayer-meier-wuthrich-2023.md) | ⬜ |
| 13 | Baeder, L., Brinkmann, P. & Xu, E. (2021). "Interpretable Machine Learning for Insurance: An Introduction with Examples." SOA Research Report. | SHAP/IML diagnostics on a life-mortality case study; correlation-robustness best practice | [soa-2021-interpretable-ml.md](./soa-2021-interpretable-ml.md) | ⬜ |
| 14 | Li, Z., Shen, Y. & Su, J. (2025). "Optimal consumption and annuity equivalent wealth with mortality model uncertainty." *Insurance: Mathematics and Economics*, 120, 159–188. | Justifies the multiplicative shock θ·q structure in the Static-Failure Proposition (worst-case mortality = proportional shift) | [li-shen-su-2025.md](./li-shen-su-2025.md) | ⬜ |

---

## Method references added during Lee–Carter fitting (Oct 2026)

| # | Paper | Role | Note | Status |
|---|-------|------|------|--------|
| 15 | Brouhns, N., Denuit, M. & Vermunt, J. K. (2002). "A Poisson log-bilinear regression approach to the construction of projected lifetables." *Insurance: Mathematics and Economics*, 31(3), 373–393. | Estimator of the adopted mortality basis (Poisson Lee–Carter) — provenance §12.1 | [brouhns-denuit-vermunt-2002.md](./brouhns-denuit-vermunt-2002.md) | 📝 |
| 16 | Box, G. E. P. & Tiao, G. C. (1975). "Intervention analysis with applications to economic and environmental problems." *JASA*, 70(349), 70–79. | Intervention (dummy) method for the 2004/2009 shocks in k_t — provenance §12.3 | [box-tiao-1975.md](./box-tiao-1975.md) | 📝 |

## Method references added during Phase 5 (Dec 2026)

| # | Paper | Role | Note | Status |
|---|-------|------|------|--------|
| 17 | Beechey, D., Smith, T. M. S. & Şimşek, Ö. (2023). "Explaining Reinforcement Learning with Shapley Values." *ICML*, PMLR 202, 2003–2014. | Shapley values for RL policies; candidate for the explainable-RL gap below | — | ⬜ |
| 18 | Janzing, D., Minorics, L. & Blöbaum, P. (2020). "Feature relevance quantification in explainable AI: A causal problem." *AISTATS*, PMLR 108, 2907–2916. | Supports how inputs are "left out" in our SHAP values (Phase 5 protocol §6.1) | — | ⬜ |
| 19 | Aas, K., Jullum, M. & Løland, A. (2021). "Explaining individual predictions when features are dependent." *Artificial Intelligence*, 298, 103502. | The opposing view on related inputs; the reason for our grouped SHAP values (§6.3) | — | ⬜ |
| 20 | Goldstein, A., Kapelner, A., Bleich, J. & Pitkin, E. (2015). "Peeking Inside the Black Box." *Journal of Computational and Graphical Statistics*. | One curve per decision instead of only an average, as in the H3 sweeps (§4) | — | ⬜ |

---

## Known gaps (tracked, not yet filled)

- **Sri Lanka / emerging-market specific literature.** No scholarly (non-data-source) citation on Sri Lankan or developing-country mortality/insurance context. IRCSL/DCS/CBSL are data sources, not literature citations.
- **Explainable-RL / SHAP-on-policy reference.** All current SHAP sources (Lundberg & Lee, Mayer/Meier/Wüthrich, SOA 2021, Richman & Wüthrich) explain supervised regressors, not RL policies. Worth one citation acknowledging SHAP-on-a-policy attributes to a *decision*, not a *risk prediction*. **Dec 2026: candidate found, Beechey et al. (2023), no. 17; still to be read.**

## Deliberately excluded

- **Islam, M. R. et al. — "RL-Insure: Reinforcement Learning for Dynamic Insurance Premium Optimization."** Removed — still a preprint, not peer-reviewed. Replaced in positioning role by Sagidolla & Kadyrov (2026).
- **Martin-Löf, A. (1983, 1994).** Checked via Palmborg & Lindskog's citation wording ("a source of inspiration for our work") — lineage-level only, not foundational even to our primary comparator. Not added as core literature. See note 10 in `palmborg-lindskog-2023.md`.

---

*Last updated: reflects the tier ranking revision where Sagidolla & Kadyrov (2026) was moved to the top of Tier 2 in recognition of its peer-reviewed status and four-way topical overlap (PPO + life insurance + solvency + mortality shocks), while remaining outside Tier 1 because it is a differentiation point rather than a method built upon.*
