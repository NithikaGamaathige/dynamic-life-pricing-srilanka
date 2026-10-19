# Brouhns, Denuit & Vermunt (2002) — "A Poisson log-bilinear regression approach to the construction of projected lifetables"

## 1. Full citation & status

Brouhns, N., Denuit, M. & Vermunt, J. K. (2002). "A Poisson log-bilinear regression approach to the construction of projected lifetables." *Insurance: Mathematics and Economics*, 31(3), 373–393. Peer-reviewed journal article. (Citation checked against the RePEc/IDEAS record; verify page range against the PDF before final submission.)

## 2. One-line summary

Replaces Lee & Carter's SVD + least-squares fit with a Poisson model for death counts, D(x,t) ~ Poisson(E(x,t)·exp(a_x + b_x·k_t)), estimated by maximum likelihood, to build projected life tables.

## 3. Research problem & motivation

Lee–Carter fitted by SVD on log central rates assumes errors of equal variance at every age. In reality log rates are far noisier at ages with few deaths than at ages with many. Modelling the death counts directly as Poisson gives each age a weight that reflects how much information it carries, and removes the need for Lee–Carter's separate second-stage adjustment of k_t.

## 4. Method — core mechanism

- Model: D(x,t) ~ Poisson(μ(x,t)), with μ(x,t) = E(x,t)·exp(a_x + b_x·k_t); E = central exposure.
- Same identification as Lee–Carter: Σ b_x = 1, Σ k_t = 0.
- Estimation: maximum likelihood by an iterative algorithm that updates a_x, k_t and b_x in turn, one Newton step each with the others held fixed (Goodman's algorithm).
- Forecasting: k_t projected with a time-series model, as in Lee–Carter, then converted into projected life tables.

## 5. Key results

To extract from the PDF: the data set used, comparison with classical Lee–Carter, and any numerical results. Not recorded here to avoid stating them from memory.

## 6. Validation approach

To extract from the PDF.

## 7. Direct relevance to MY work

This is the estimator of the **adopted mortality basis** (provenance §12.1, protocol §13). Implemented in `src/mortality/fit_poisson_lee_carter.py` (functions `fit_poisson_lc`, `k_given_basis`), on WPP 2024 deaths and population for Sri Lanka, 21 abridged ages, a_x and b_x on 2001–2018 excluding 2004 and 2009.

## 8. How MY work differs

- My deaths and exposures are **WPP model estimates**, not registered counts, so I use the Poisson likelihood only as an estimation criterion (quasi-likelihood): no Poisson standard errors, chi-square goodness-of-fit tests, or deviance residuals interpreted as Poisson noise.
- Exposures are WPP mid-year population (a projection after 2012), not observed person-years.
- I keep the SVD + least-squares fit as a cross-check: corr(b_x) ≥ 0.998, corr(k_t) ≥ 0.989.
- The k_t time series uses Lee–Carter-style intervention dummies for 2004 and 2009, and drift/σ from the 2010–2018 peacetime years (provenance §12.3, §12.5).

## 9. What I can BORROW or build on

- The estimator itself, and the argument for it: weighting by deaths, and a likelihood-based replacement for the Lee–Carter second stage.
- The iterative update scheme (implemented directly, started from the SVD solution).
- The first-order (score) conditions as an implementation check: at the maximum, fitted deaths equal actual deaths summed over years at each age (checked to about 1e-12 in my code).

## 10. Lineage note

Builds on Lee & Carter (1992), and on Wilmoth (1993) and Alho (2000), who argued for weighted or Poisson-based estimation. Later extension: a bootstrap for parameter uncertainty (Brouhns, Denuit & Van Keilegom 2005), relevant to protocol step F7 (optional bootstrap). Verify these lineage citations in the paper's reference list.

## 11. Open questions / things to verify

- Exact page range and issue.
- How the paper handles exposure (central exposure vs mid-year population), to state precisely how my use of mid-year population differs.
- Whether the paper discusses overdispersion. Relevant to my quasi-likelihood caveat.

## 12. Exact-wording extracts

To extract from the PDF. None recorded yet.
