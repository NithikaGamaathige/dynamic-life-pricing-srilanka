# Lee–Carter Static Baseline — Fitting Protocol

**Scope:** produce and validate the **mortality basis** (fitted `a\_x`, `b\_x`, `k\_t` and a forecast `q\_x` surface) that the *static* equivalence-principle premium will be priced on. Basis window: **2001–2018**. This protocol stops at the validated mortality basis; premium solving is the downstream Phase-2 step, flagged at the handoff.

**Data:** `qx\_abridged\_sri\_lanka\_2000\_2021.csv` (UN WPP 2024, abridged `q(x,n)`, Sri Lanka, 2000–2021). Complete grid: 22 years × 3 sexes × 22 age groups, no gaps, values in (0, 1].

\---

## 0 · Decisions locked before you touch code

> \*\*Amended 19 Oct 2026:\*\* the fitting space, shock treatment and drift/σ period below are superseded by §13 (Amendment 1). The table is kept as the original plan.

Read this box first. Every choice here is a defensible decision you must be able to justify to Prof. Perera and an examiner — record each one in `docs/data\_provenance.md`.

|Decision|Choice|Why|
|-|-|-|
|**Basis window**|2001–2018 (18 years)|Shock-naive trend. 2019–2021 excluded so COVID/Easter/crisis cannot inflate the pricing basis. Cleaner than dummying 3 shock years — truncation removes them at *every* level of the fit at once.|
|**Layer the shocks live in**|Stress scenario (θ·q), **not** the fit|Your 2022 crisis scenario has no 2021< data to fit anyway, so shocks were always going to enter as calibrated multipliers on top of a clean trend.|
|**Nuisance shocks (2004 tsunami, 2009 war-end)**|Sit inside the window → **diagnose first, dummy only if visible** (Step 6)|They contaminate the basis trend if real. But WPP is model-interpolated and may have smoothed them — check before dummying. Do not dummy reflexively.|
|**Fitting space**|`ln m(x,t)` (convert qx→m first) — **primary**|Faithful to Lee-Carter's published formulas; the constant-force conversion is standard actuarial machinery (DHW). qx-direct is an acceptable simpler alternative — see Step 2 note.|
|**Open interval 100+**|Excluded from the fit (qx=1, zero variance, breaks conversion)|Fit uses **21 age groups** (0 … 95–99). Close the table separately for pricing.|
|**Sex**|Fit **Male** and **Female** separately; use **Both sexes** as an initial smoke-test|`b\_x` age-response differs by sex; pricing is sex-distinct. Get the pipeline working on Both-sexes, then loop over M/F.|
|**Period vs cohort**|Fit the **period** surface; read **cohort** survival off diagonals of the forecast surface downstream|LC produces period rates. Your cohort requirement is satisfied at the pricing stage, not the fitting stage.|

**Notation clash to avoid:** Lee-Carter's `a\_x` (the fixed age profile of log-mortality) is **not** the life-table `ₙaₓ` (fraction of the age interval lived by those who die). When you build life tables for validation, keep them clearly named (`lc\_ax` vs `nax`).

\---

## 1 · Prerequisites

* Environment (pin in `requirements.txt`): `numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`. (SHAP / stable-baselines3 are for later phases.)
* Repo layout already scaffolded: `data/`, `src/`, `docs/`, `results/`, `models/`.
* Put the raw CSV in `data/raw/un_wpp/`. Never edit it in place.
* Everything below is deterministic (SVD + closed-form drift) — no random seed needed **unless** you bootstrap parameter intervals (Step 8, optional), where you must set and log a seed.

\---

## 2 · Load and shape the data → an age × year matrix

**Goal:** one clean matrix `M` with rows = age groups (ordered), columns = years (2001–2018), for one sex, holding `q\_x` values.

```python
import pandas as pd, numpy as np

df = pd.read\_csv("data/raw/qx\_abridged\_sri\_lanka\_2000\_2021.csv")

SEX = "Both sexes"          # smoke-test first; later loop over "Male","Female"
YEARS = list(range(2001, 2019))   # 2001..2018 inclusive

sub = df\[(df.Sex == SEX) \& (df.Time.isin(YEARS))].copy()

# CRITICAL: order ages by AgeStart, never by the string label.
age\_order = (sub\[\["Age","AgeStart"]].drop\_duplicates()
             .sort\_values("AgeStart")\["Age"].tolist())

Q = (sub.pivot(index="Age", columns="Time", values="Value")
        .reindex(age\_order))      # rows in true age order

# Drop the open interval 100+ (qx=1, constant, breaks conversion)
Q = Q.drop(index="100+")
```

**Checks before continuing (do not skip):**

* `Q.shape == (21, 18)` — 21 age groups, 18 years.
* `Q.isna().sum().sum() == 0` — no gaps.
* `(Q > 0).all().all()` and `(Q < 1).all().all()` — strictly inside (0,1) after dropping 100+.
* Eyeball the first column: `q\_0` (infant) should be the largest among the young ages, then a childhood dip — sanity that ordering is right.

### 2a · Convert qx → central rate m(x) (constant-force assumption)

Interval widths `n`: age 0 → **1**, age 1–4 → **4**, all others (5–9 … 95–99) → **5**.

```
m(x) = -ln(1 - q(x)) / n          # constant force of mortality over the interval
```

```python
n = np.array(\[1,4] + \[5]\*19)          # length 21, matches age\_order minus 100+
M = -np.log(1 - Q.values) / n\[:, None]   # 21 x 18 central-rate matrix
```

Back-conversion (used in Step 9 to return to qx for pricing):

```
q(x) = 1 - exp(-n \* m(x))
```

> \*\*Honest caveat on constant force:\*\* the assumption is weakest at \*\*age 0\*\* (and to a lesser extent 1–4), where deaths are front-loaded within the interval rather than uniform, so `m(0)` is only approximate. It's fine for fitting the \*trend\* (the approximation error is roughly constant across years and gets absorbed into `a\_x`), but if infant mortality matters to your pricing, note the limitation and consider a separate infant assumption downstream. Verified: on this data the conversion is finite and well-behaved at every age after dropping 100+.

> \*\*Alternative (document, don't silently switch):\*\* fit directly on `ln q\_x` (no conversion). Simpler and pricing uses qx directly, but forecast `ln q\_x` can drift above 0 (qx > 1) at old ages in extreme scenarios and must be capped; `logit(q\_x)` avoids that but departs from LC's additive-log form. Primary path here is `ln m`. Raise the qx-vs-m choice explicitly with Prof. Perera and record which you used.

\---

## 3 · Build the log-mortality matrix and centre it

```python
logM = np.log(M)                 # 21 x 18
a\_x  = logM.mean(axis=1)         # LC age profile = time-mean of each age's log-rate
Z    = logM - a\_x\[:, None]       # centred matrix fed to SVD
```

**Check:** each row of `Z` has (near) zero mean across years. `Z.mean(axis=1)` ≈ 0.

\---

## 4 · Fit `b\_x` and `k\_t` by SVD

```python
U, S, Vt = np.linalg.svd(Z, full\_matrices=False)

# leading singular triple
u1, s1, v1 = U\[:, 0], S\[0], Vt\[0, :]

# normalise so that sum(b\_x) = 1, sum(k\_t) = 0
scale = u1.sum()
b\_x = u1 / scale
k\_t = s1 \* v1 \* scale            # absorbs s1 and the scale; sum(k\_t)=0 automatically
```

### 4a · Sign / scale convention check — **run this every fit**

Key fact, easy to get wrong: once you impose `sum(b\_x) = 1`, the **orientation of `k\_t` is fixed by the data** — you do *not* get to flip it independently. Flipping both `b\_x` and `k\_t` to force `k` downward would turn `sum(b\_x)` into −1 and break the normalisation you just set. So this step **verifies** orientation; it does not flip it.

The `sum(b\_x)=1` normalisation itself already tends to produce the right orientation (it forces `b\_x` to sum positive, and for improving mortality `k\_t` then trends down). What you check is that this actually happened:

```python
assert abs(b\_x.sum() - 1) < 1e-9 and abs(k\_t.sum()) < 1e-9, "normalisation broken"
assert (b\_x > 0).mean() > 0.8, "b\_x should be predominantly positive"
assert np.corrcoef(k\_t, YEARS)\[0, 1] < 0, (
    "k\_t should trend DOWNWARD (mortality improving). "
    "If it trends up with sum(b\_x)=1, do NOT flip — investigate the data/fit, "
    "because a flip would break the sum(b\_x)=1 convention."
)
```

> Why not just flip? With `sum(b\_x)=1` locked, `k\_t = s1 · v1 · sum(u1)` — its sign is whatever the data give. A `k` that trends the wrong way is a \*diagnostic signal\* (bad column, sign error upstream, or a genuinely pathological series), not a nuisance to silently negate. On this dataset `k\_t` trends down cleanly (verified), so the asserts pass as-is.

**Also plot, don't just assert:**

* `k\_t` vs year → a broadly downward, near-linear line.
* `b\_x` vs age → typically higher at young/working ages, lower at the oldest ages; no wild negatives.

\---

## 5 · Independent cross-check (the no-SVD recipe)

Confirms your SVD wiring before you trust anything downstream. From Lee-Carter Appendix A:

```python
k\_check = (logM - a\_x\[:, None]).sum(axis=0)        # sum over ages
# regress (logM - a\_x) on k\_check, no intercept, per age -> b\_check
b\_check = ((logM - a\_x\[:, None]) @ k\_check) / (k\_check @ k\_check)
```

**Check:** after matching normalisation/sign, `k\_check` and `b\_check` should track the SVD `k\_t`, `b\_x` closely (correlation > 0.99). If they diverge, you have a bug — stop and fix before proceeding.

\---

## 6 · Nuisance-shock diagnostics (2004, 2009) — check *then* decide

Do **not** dummy blindly. First look at whether the shocks are even visible in the fitted index.

1. Plot `k\_t` and its year-on-year differences `Δk\_t`.
2. Ask: do 2004 and/or 2009 show a spike clearly outside the run of the other differences (e.g. > \~2 standard deviations of `Δk`)?
* **If visible** → treat as intervention dummies in the k-forecast model (Step 8) and, because these years also feed the SVD, run the **b\_x-stability check**: refit `b\_x` with 2004 \& 2009 columns excluded and confirm `b\_x` barely moves. If `b\_x` shifts materially, down-weight those years in the decomposition (the Robben et al. 2022 mechanism) rather than only dummying `k\_t`.
* **If not visible** (WPP interpolation may have smoothed them) → note that in the provenance log and skip the dummy. Absence is a finding, not a failure.

Record the decision either way, with the plot committed to `results/diagnostics/`.

\---

## 7 · Goodness of fit — before you forecast anything

**Overall variance explained** (fraction carried by the first component):

```python
explained = S\[0]\*\*2 / (S\*\*2).sum()      # Lee-Carter-style overall measure
```

Report this number. For US data LC got \~0.93; for a shorter, single-country series expect it to be high but state whatever you get honestly.

**Per-age fit** — reconstruct and compute a per-row R²:

```python
fit = a\_x\[:, None] + np.outer(b\_x, k\_t)     # fitted logM
resid = logM - fit
r2\_age = 1 - resid.var(axis=1) / logM.var(axis=1)   # per age group
```

* Flag any age with low R² (LC's worst was young-adult ages, where rates are low and matter least for e0).

**Residual inspection:**

* Plot `resid` as a heatmap (age × year). Look for structure — a diagonal band would hint at a cohort effect LC's period model can't capture; a vertical band at 2004/2009 confirms a nuisance shock.
* Note (as LC did) that residuals are typically correlated across ages — acknowledge, don't try to model it away here.

**Figures to save:** fitted-vs-actual log rates for a few representative ages over time; the `a\_x`, `b\_x`, `k\_t` profiles. (These are your analogues of LC Figures 2–4.)

\---

## 8 · Forecast `k\_t` — random walk with drift
> **Amended (see §14):** as executed, drift and σ are adopted from 2010–2018 with +1/−1 dummies; the full window is the sensitivity; horizon 2019–2120.

The basis needs `k` projected past 2018 to build the forward mortality surface a policy is priced against.

```python
dk    = np.diff(k\_t)                   # 17 first differences (dk\[i] is year YEARS\[i+1] minus YEARS\[i])
drift = dk.mean()                      # d̂  (no-dummy case)
see   = dk.std(ddof=1)                 # innovation SD -> 1-yr forecast SD
sec   = see / np.sqrt(len(dk))         # SE of the drift estimate
```

> \*\*If Step 6 said "dummy 2004/2009":\*\* a single anomalous \*level\* in `k` perturbs \*\*two\*\* consecutive differences (into the shock year and out of it), so naively dropping one `dk` element is not quite right. Prefer the intervention route — fit `statsmodels` `ARIMA(k\_t, order=(0,1,0), trend='t')` with the shock years passed as an `exog` 0/1 dummy — and read `drift`/`see` off that. That handles the level shock cleanly and matches how Lee-Carter treated 1918. If Step 6 said the shocks aren't visible in WPP, use the plain three lines above and record that.

**h-step forecast and bands:**

```
k̂\_{2018+h} = k\_2018 + h \* drift
SD(k̂)      = sqrt( h\*see^2 + (h\*sec)^2 )      # drop 2nd term for innovation-only band
```

* Equivalent `statsmodels` route: `ARIMA(k\_t, order=(0,1,0), trend='t')` — use it to cross-check `drift` and `see`. If you dummy shock years, pass them as `exog`.
* **Optional (Appendix B):** bootstrap `b\_x` variance (400 resamples of residual columns, re-SVD each) if you want full parameter-uncertainty bands. Set and log a seed. For a first baseline, the k-only band is adequate at the horizons you price over — note the short-horizon caveat.

**Check:** forecast `k` should continue the historical slope smoothly; the band should widen with √h. No discontinuity at the 2018 join.

\---

## 9 · Reconstruct the forecast mortality surface → back to qx
> **Amended (see §14):** as executed, the surface starts from the actual 2018 rates, is built at single ages 0–110 (G5) and is closed with Kannisto. The code below is the original outline.

For each future year `t` in your pricing horizon:

```python
logM\_hat = a\_x\[:, None] + np.outer(b\_x, k\_hat)     # 21 x H forecast log-rates
M\_hat    = np.exp(logM\_hat)
Q\_hat    = 1 - np.exp(-n\[:, None] \* M\_hat)          # back to qx for pricing
```

* **Close the table** for ages ≥ 100 (excluded from the fit): simplest defensible choice is `q = 1` at the terminal age, or extend with a standard old-age method (Coale–Guo / Kannisto) if pricing is sensitive to the tail. Document which.
* **Cohort handoff:** the static premium reads **cohort** survival off the *diagonals* of this period surface — a life aged `x` in issue year `t₀` experiences `q(x, t₀)`, `q(x+1, t₀+1)`, … Extract diagonals, not columns. This is where your cohort requirement is met.

> \*\*Handoff to Phase 2 (pricing).\*\* The static premium `P` solves EPV(premiums) = EPV(benefits) under `Q\_hat` (cohort diagonals) — that solve is the next phase, not this protocol. What you deliver here is a \*\*validated `Q\_hat` surface + fitted `a\_x`, `b\_x`, `k\_t`\*\*, saved to `models/lee\_carter\_basis\_<sex>.npz` with the provenance entry.

\---

## 10 · Validation battery
> **Amended (see §14):** as executed, the walk-forward test runs to 2023 and the window set is wider; results in provenance §12.12.

You asked for all of it. Four distinct tests, each answering a different question.

### 10a · Walk-forward validation (validates the *forecasting engine*)

This is a **separate fit** from the basis — its job is to show Lee-Carter forecasts Sri Lankan mortality sensibly, *before* you rely on it.

* **Fit** on **2001–2015** (dummy 2004/2009 per Step 6), forecast **2016–2021**.
* **Reconstruct** `Q\_hat` for 2016–2021, compare to actual `q\_x`.
* **Report two things separately:**

  * **2016–2018 (normal years):** forecast accuracy — MAPE / RMSE on `q\_x` per age, optionally life expectancy `e\_0`. This earns trust in the engine.
  * **2019–2021 (shock years):** the *divergence* — how far actual mortality ran above the trend forecast. This is your thesis appearing in real data, and it motivates the whole study.
* Save the actual-vs-forecast plot straddling the 2018→2019 boundary (your analogue of LC Figure 5).
* **State the limit honestly:** only 3 clean test years before the shocks — the normal-year validation is thin.

### 10b · Window-sensitivity analysis (defends the *short window*)

18 years is short for Lee-Carter — the drift and variance are the fragile parts (LC saw instability only below \~20-year bases; you are near that zone). So treat the window as a sensitivity axis, not a single decision.

* Fit the basis three ways: **2001–2015**, **2001–2018**, **2001–2021 with 2019–2021 dummied**.
* Report how `drift`, the reconstructed near-term `q\_x`, and (once Phase 2 exists) the priced `P` and the dynamic-vs-static gap move across the three.
* **Interpretation:** if your headline comparison survives all three, the short window becomes a demonstrated robustness result. If it doesn't, you need to know before an examiner does.

### 10c · DCS cross-validation (already run — reference and fold in)

* You have this: `e\_0` agrees with WPP within \~1 year across periods/sexes; working-age `q\_x` within \~5–12% relative. Cite it as a **consistency check**, not independent verification (DCS shares the underlying death registration). Keep the "cross-checked, not verified" wording.

### 10d · Reproducibility \& convention checks

* Re-run end-to-end from the raw CSV → identical `a\_x`, `b\_x`, `k\_t` (deterministic).
* Sign/scale check (Step 4a) passes on every sex.
* SVD `k` vs no-SVD `k` correlation > 0.99 (Step 5).
* Normalisation identities hold to machine precision.

\---

## 11 · Outputs, provenance, and the supervisor note

**Commit to the repo:**

* `models/lee\_carter\_basis\_<sex>.npz` — `a\_x`, `b\_x`, `k\_t`, `drift`, `see`, `sec`, `Q\_hat`, plus metadata (window, sex, dummy decision, fitting space).
* `results/diagnostics/` — the k-plot, Δk diagnostic, residual heatmap, fit figures, walk-forward plot.
* `results/validation/` — walk-forward metrics table, window-sensitivity table.

**`docs/data\_provenance.md` entries (one line each):**

* Basis window 2001–2018; 2019–2021 excluded so the pricing basis stays shock-naive; shocks enter downstream as θ·q.
* 2004/2009 dummy decision (with the diagnostic result that drove it).
* Fitting space (`ln m` via constant-force qx→m; back-conversion `q = 1 − e^{−nm}`).
* 100+ excluded from fit; table closed by `<method>` for pricing.
* Sign/scale convention verified; SVD vs no-SVD cross-check passed.

**One paragraph for Prof. Perera** (pre-empts the obvious objections):

> The static baseline is fitted on 2001–2018, excluding 2019–2021 so the pricing basis reflects trend only; the study shocks are reintroduced at the stress-scenario layer as θ·q, consistent with the 2022 crisis scenario for which no fitting data exists. 2004 and 2009 are handled as \[dummied / not visible in WPP], verified against a b\_x-stability check. The short window is treated as a sensitivity axis (2001–2015 / 2001–2018 / 2001–2021-dummied), and the mortality basis is a documented population-mortality proxy for insured lives (α-scaling sensitivity applied later), cross-checked against DCS. The central claim is comparative — static vs dynamic on a shared basis — so basis-level imprecision largely cancels in the difference.

\---

## 12 · Common failure modes (the ones that will actually bite)

1. **Age mis-ordering** — sorting by the string `Age` puts "10-14" before "1-4". Always sort by `AgeStart`. Symptom: a jagged, nonsensical `a\_x` profile.
2. **Forgetting to drop 100+** — `ln(1 - 1) = -inf` poisons the whole matrix. Symptom: NaNs everywhere after the log.
3. **Sign flip left unchecked** — `k\_t` trending *upward* means mortality "worsening"; every downstream forecast is then backwards. Run Step 4a every time.
4. **Mixing the two `a\_x`** — LC `a\_x` vs life-table `ₙaₓ` in the same script. Name them distinctly.
5. **Dummying reflexively** — check 2004/2009 are actually anomalous in *this* interpolated series first (Step 6).
6. **Leaking the shock into the basis** — never let 2019–2021 into the basis fit un-dummied; that pre-funds the static premium against the very shock it should fail against.
7. **Columns vs diagonals** — pricing reads cohort diagonals of `Q\_hat`, not period columns. Getting this wrong silently breaks your cohort requirement.
8. **Over-claiming the basis** — it's a proxy trend from a short window; present it as calibrated-and-stress-tested, not as a validated Sri Lankan table.

\---

## Verification note

Steps 2–7 in this protocol were executed against the actual WPP CSV (`Both sexes`, 2001–2018) before finalising: the fit matrix is 21×18 with no gaps, qx→m is finite at every age, normalisation holds (Σb=1, Σk=0), the first component explains **\~0.918** of variance, the sign/scale asserts pass (`b\_x` all positive, `k\_t` trends down), and the SVD fit matches the no-SVD cross-check at correlation \~0.996 (`k`) and \~0.9995 (`b`). The numbers you get for `Male`/`Female` will differ slightly but should show the same structure. If any of the Step-4/5 asserts fail, treat it as a real problem and stop — don't work around it.



\---

## 13 · Amendment 1 (19 October 2026) — adopted method

Approved by Prof. Perera on 19 Oct 2026. Fixed before any pricing result. Evidence and all
figures: `docs/data\_provenance.md` §12. Code: `src/mortality/fit\_poisson\_lee\_carter.py`.
Earlier sections are kept unchanged as the original plan; where they conflict, this
section governs.

|Item|Original plan|Adopted (Amendment 1)|Provenance|
|-|-|-|-|
|Estimator / fitting space (§0, §3–5)|SVD on ln m from qx|**Poisson Lee–Carter** (MLE on WPP deaths and exposures); SVD + least squares kept as cross-check|§12.1|
|Shock visibility (§6)|"Dummy only if visible" (rule not specified)|Robust-SD rule: Δk into > +2 and Δk out < −2, SD from normal years only|§12.2|
|2004 / 2009 (§6, §8)|Dummy or interpolate|**+1/−1 intervention dummies**; interpolation as cross-check|§12.3|
|2008 (§7)|Open|Age-shape anomaly: **kept in a\_x, b\_x, no dummy**, all sexes|§12.4|
|Drift and σ (§8)|Full window 2001–2018|**Peacetime 2010–2018 (adopted)**; full window with dummies (sensitivity)|§12.5|
|Time-series model (§8)|RW with drift, assumed|**RW with drift, tested** against ARIMA(1,1,0), ARIMA(0,1,1), AR(1)+trend|§12.6|
|DCS gate (§10c)|qx gap < 5%|Reported as "cross-checked"; not a pass/fail|§12.7|

Steps still governed by the original text: §9 (reconstruct q\_x — note the Poisson a\_x, b\_x
are now the inputs), §10a–b (walk-forward and window sensitivity — run both the adopted and
the sensitivity random-walk parameters), §11 (outputs — the basis file must store both
parameter sets and the estimator/shock metadata).

Not yet decided (record here when settled): forecast jump-off point (fitted vs actual 2018
rates); closure above age 100; abridged-to-single-age conversion method.


**Caveats on the Poisson estimator (E9; detail in provenance §12.1).** WPP deaths are model
estimates, not registered counts, so the Poisson likelihood is used only as an estimation
criterion: no Poisson standard errors, chi-square goodness-of-fit tests, or deviance
residuals read as Poisson noise. Exposures are WPP mid-year population, a projection after
2012. Rates from WPP qx exceed deaths/population by 3–8% at ages 80+; the Poisson basis
avoids this.

**Supervisor paragraph (final, replaces the §11 template).**
> The static mortality basis is a Poisson Lee–Carter model (Brouhns, Denuit & Vermunt 2002) fitted
> to UN WPP 2024 Sri Lankan deaths and population in 21 age groups over 2001–2018; 2019–2023 are
> excluded so the pricing basis is shock-naive, and the study shocks are reintroduced at the
> stress-scenario layer. The 2004 tsunami and 2009 war-end years are excluded from a(x) and b(x),
> which they would otherwise distort (correlation 0.85–0.89), and are handled in the k(t) random
> walk by intervention dummies after passing a pre-specified robust visibility rule; 2008 is an
> age-shape anomaly and stays in the basis. The random walk with drift was retained after comparison
> with ARIMA alternatives; its drift and volatility are estimated on the post-war years 2010–2018,
> with the full window as a sensitivity case, a choice fixed before any pricing result existed. The
> pricing table starts from actual 2018 single-age rates, is closed above age 99 with Kannisto, and
> is read along cohort diagonals to 2120. The basis is population mortality used as a proxy for
> insured lives (α-scaling sensitivity in Phase 2), cross-checked — not verified — against DCS life
> tables. Because the static and dynamic strategies are evaluated on the same simulated basis, error
> in the basis itself is not tested by the comparison; this is a stated limitation, addressed by the
> window and parameter sensitivity runs and the planned young-age improvement sensitivity.

---

## 14 · Amendment 2 — Steps 8–11 as executed (Stages F–I)

| Step | Original plan | As executed | Why |
|---|---|---|---|
| 8 Forecast | Random walk with drift on 2001–2018; dummies if Step 6 says so | Random walk with drift and +1/−1 pulse dummies for 2004 and 2009. **Adopted** drift/σ from 2010–2018 (8 changes, chi-square CI for σ); **sensitivity** = full window with dummies. Cross-checked against statsmodels ARIMA(0,1,0) with a trend term. Horizon 2019–2120. SD(h) = √(hσ² + h²SE²). | War-era years inflate σ; peacetime is the relevant regime for pricing (provenance §12.5, §12.9). |
| 9 Rebuild q | a(x) + b(x)·k̂ at the 21 groups; close 100+ | **Jump-off** at actual 2018 rates: m(x,t) = m(x,2018)·exp(b(x)·(k̂ₜ − k₂₀₁₈)). **Single ages 0–99 (G5):** b(x) interpolated linearly between age-group midpoints, applied to single-age 2018 rates. **Closure:** Kannisto logistic fitted to ages 80–99 each year, used for 100–109; q(110) = 1. q = 1 − exp(−m). Cohort q read along diagonals (`cohort_q`). | Avoids a jump at 2018 (Lee & Miller 2001); pricing needs single ages and a closed table (provenance §12.10). |
| 10a Walk-forward | Fit 2001–2015, test 2016–2021 | Same fit, test extended to **2016–2023** (normal / shock / after); measured on deaths ÷ population. | WPP 2024 provides 2022–2023, a real post-shock check. |
| 10b Windows | 2001–2015 / 2001–2018 / 2001–2021 dummied | End 2015 / 2017 / 2019, start 2000, and **2001–2023 with 2019+ years decided by the C2 rule** (not dummied by default). | Same "diagnose first" principle as Step 6. |
| 10d Reproducibility | Rerun → identical parameters | Full rerun from raw data reproduces every `results/tables/` CSV byte for byte; the saved basis reloads identically. | |
| 11 Outputs | `.npz` with parameters and Q | `models/lee_carter_basis_<sex>.npz` + `_meta.json` (decisions, input SHA-256 hashes, code commit); loaded in Phase 2 via `load_basis` / `cohort_q` in `src/mortality/basis.py`. | Phase 2 never refits the mortality model. |

**Scripts (all in `src/mortality/`, run in this order):** `fit_lee_carter.py` (SVD cross-check), `fit_poisson_lee_carter.py` (adopted basis, Steps 2–8), `build_forecast_table.py` (Step 9), `basis.py` (Step 11), `validate_basis.py` (Step 10a, 10b, 10d); `cross_validation.py` is Step 10c.

**Findings carried to Phase 2:** (1) steep implied young-adult improvement (male q at age 20 falls 85% by 2043; up to 24% sensitivity to the b(x) interpolation), so a young-age improvement sensitivity is planned; (2) the walk-forward shows that σ from only five peacetime changes was too narrow for females, so headline results are reported under both the adopted and sensitivity parameters.
