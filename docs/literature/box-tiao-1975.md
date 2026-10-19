# Box & Tiao (1975) — "Intervention analysis with applications to economic and environmental problems"

## 1. Full citation & status

Box, G. E. P. & Tiao, G. C. (1975). "Intervention analysis with applications to economic and environmental problems." *Journal of the American Statistical Association*, 70(349), 70–79. Peer-reviewed journal article. (Verify volume/issue/pages against the PDF before final submission.)

## 2. One-line summary

Shows how to model the effect of a known, dated event (an "intervention") on a time series by adding indicator (dummy) variables to an ARIMA model, and how to estimate the size of the effect.

## 3. Research problem & motivation

Real time series are hit by identifiable events, such as a policy change, a strike or a disaster. Ignoring them biases the estimated time-series model and inflates its noise; treating them as ordinary noise wrongly assumes they will recur at random. Intervention analysis separates the known event from the underlying stochastic process.

## 4. Method — core mechanism

- The series is modelled as a dynamic response to one or more indicator variables plus an ARIMA noise process.
- Two basic indicators: a **pulse** (1 in the event period, 0 otherwise) for a temporary effect, and a **step** (0 before, 1 from the event on) for a permanent shift.
- Effect sizes are estimated jointly with the ARIMA parameters, with standard errors.

## 5. Key results

To extract from the PDF: the applied examples and their estimates. Not recorded here to avoid stating them from memory.

## 6. Validation approach

To extract from the PDF.

## 7. Direct relevance to MY work

The general framework behind my treatment of 2004 (tsunami) and 2009 (war end) in the k_t random walk (provenance §12.3):
- A one-year **pulse in the level of k_t**, inside a random walk, appears in the yearly changes as +1 in the shock year and −1 the year after. This is the coding I use, verified two ways: an exact identity, and an independent statsmodels SARIMAX fit.
- The **step** indicator is exactly the "level-shift dummy from 2010" option I considered for the war end and rejected, because it cut the drift by 40–55% (provenance §12.5).

## 8. How MY work differs

Applied to an estimated mortality index (Lee–Carter k_t) rather than an observed economic series, and inside a random walk with drift. The interventions are nuisance events to remove from the trend and volatility, not the object of study. The study's own shock (COVID) is handled outside the k_t model, as an age-specific stress scenario.

## 9. What I can BORROW or build on

- The justification for dummies over interpolation: the effect size gets an estimate and a standard error; the noise variance is estimated with correct degrees of freedom.
- The pulse-versus-step distinction, used to frame the 2009 war-end decision.

## 10. Lineage note

Lee & Carter (1992) treated the 1918 influenza year with a dummy variable in their k_t model; this paper is the standard general reference for that technique.

## 11. Open questions / things to verify

- Exact citation details.
- Whether the paper discusses interventions inside differenced (integrated) models specifically, which would make the +1/−1 coding argument cite-able directly from it.

## 12. Exact-wording extracts

To extract from the PDF. None recorded yet.
