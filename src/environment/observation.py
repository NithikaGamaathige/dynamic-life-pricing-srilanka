"""
B8 -- observation builder (protocol §7; scaling decided 4 Nov 2026).

    python src/environment/observation.py        (runs the B8 checks)

The observation for the decision on 1 January of policy year t (t = 1..n-1) uses ONLY data dated
year t - 1 or earlier (national data: year t - lag). Eleven features, each scaled to order 1:

    1  time remaining              (n - t) / n                     1 at issue -> 0 at expiry
    2  surplus ratio               Surplus_t / (u (1 + i)^t)       1 = capital on its no-shock path, 0 = ruin
    3  own A/E, year t-1           D_{t-1} / E_{t-1} - 1           0 = as expected on the basis
    4  own A/E, cumulative         sum D / sum E - 1  (years 0..t-1)
    5  own A/E, moving 3 years     sum D / sum E - 1  (years t-3..t-1, fewer early in the term)
    6  national A/E, year t-lag    D_nat / E_nat - 1  (0 for years before issue: 2018 is the basis jump-off)
    7  last multiplier             (m_{t-1} - 1) / 0.2             -1 .. +1
    8-11 macro, year t-1           (value - 2001-18 mean) / 2001-18 SD: GDP growth, CCPI inflation,
                                   364-day T-bill, LKR/USD depreciation
Every feature is clipped to [-10, 10]; values that far out would indicate a bug.
E_t is the expected deaths on the basis: IN_t * alpha * q_pop(central) (B2).
If no lives were in force in the years an A/E feature covers (expected deaths 0, possible only in
an evaluation scenario where q reaches 1), that feature is 0: there is no experience to read
(Stage D7 change, 5 Nov 2026). A non-finite feature raises an error instead of reaching the agent.

Protocol: docs/environment_protocol.md section 7.
"""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
from macro import standardise

FEATURES = ["time_remaining", "surplus_ratio", "own_ae_last", "own_ae_cumulative", "own_ae_moving3",
            "national_ae", "last_multiplier", "macro_gdp_growth", "macro_ccpi_inflation",
            "macro_tbill_364d", "macro_lkr_depreciation"]
N_FEATURES = len(FEATURES)
OBS_LOW, OBS_HIGH = -10.0, 10.0
MOVING_WINDOW = 3
ACTION_HALF_RANGE = 0.2


def _ae_minus_1(deaths, expected):
    """A/E - 1, or 0 when nothing was expected (no lives in force: no experience)."""
    return deaths / expected - 1.0 if expected > 0 else 0.0


def build_observation(t, n, surplus_t, u, i, own_deaths, own_expected, national_ae, m_prev, macro,
                      lag=1, window=MOVING_WINDOW, terminal=False):
    """Observation for the decision at the start of policy year t (1 <= t <= n - 1).
    own_deaths, own_expected, national_ae: arrays by policy year; macro: (n x 4) raw values.
    Only entries for years < t (national: <= t - lag) are read.
    terminal=True also allows t = n: the observation returned with the end of the term (C3), which
    Gymnasium requires but PPO does not use for learning (the value of a terminal state is 0)."""
    if not (1 <= t <= n - 1 or (terminal and t == n)):
        raise ValueError(f"decision year t = {t} outside 1..{n - 1}")
    D = np.asarray(own_deaths[:t], dtype=float)
    E = np.asarray(own_expected[:t], dtype=float)
    y_nat = t - lag
    nat = 0.0 if y_nat < 0 else float(national_ae[y_nat]) - 1.0
    w0 = max(0, t - window)
    x = np.empty(N_FEATURES)
    x[0] = (n - t) / n
    x[1] = surplus_t / (u * (1 + i) ** t)
    x[2] = _ae_minus_1(D[-1], E[-1])
    x[3] = _ae_minus_1(D.sum(), E.sum())
    x[4] = _ae_minus_1(D[w0:].sum(), E[w0:].sum())
    x[5] = nat
    x[6] = (m_prev - 1.0) / ACTION_HALF_RANGE
    x[7:11] = standardise(macro[t - 1])
    if not np.all(np.isfinite(x)):
        raise ValueError(f"non-finite observation at t = {t}: {x}")
    return np.clip(x, OBS_LOW, OBS_HIGH).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# B8 checks
# ---------------------------------------------------------------------------------------------

def check_b8():
    from macro import MACRO_MEAN, MACRO_SD, training_matrix
    n, u, i = 20, 28.25, 0.09
    _, X = training_matrix()
    rng = np.random.default_rng(np.random.SeedSequence((20261104, 9)))
    own_E = np.linspace(14.4, 25.0, n)
    own_D = rng.poisson(own_E).astype(float)
    nat = 1.0 + rng.normal(0, 0.015, size=n)
    macro = X[rng.integers(0, len(X), size=n)]

    # (1) shape, dtype, bounds, hand-computed values at t = 5
    t = 5
    s_t = 1.1 * u * (1 + i) ** t
    obs = build_observation(t, n, s_t, u, i, own_D, own_E, nat, 1.05, macro)
    assert obs.shape == (N_FEATURES,) and obs.dtype == np.float32
    assert np.all(obs >= OBS_LOW) and np.all(obs <= OBS_HIGH)
    hand = np.array([(n - t) / n, 1.1, own_D[4] / own_E[4] - 1, own_D[:5].sum() / own_E[:5].sum() - 1,
                     own_D[2:5].sum() / own_E[2:5].sum() - 1, nat[4] - 1, 0.25,
                     *((macro[4] - MACRO_MEAN) / MACRO_SD)])
    assert np.allclose(obs, hand.astype(np.float32), atol=1e-6), "feature values differ from hand calculation"

    # (2) no look-ahead: perturbing any year >= t (national: >= t - lag + 1) leaves obs_t unchanged
    for lag in (1, 2):
        for t in range(1, n):
            base = build_observation(t, n, s_t, u, i, own_D, own_E, nat, 1.0, macro, lag=lag)
            D2, E2, N2, M2 = own_D.copy(), own_E.copy(), nat.copy(), macro.copy()
            D2[t:] += 50; E2[t:] *= 3; N2[t - lag + 1:] += 0.5; M2[t:] += 99
            pert = build_observation(t, n, s_t, u, i, D2, E2, N2, 1.0, M2, lag=lag)
            assert np.array_equal(base, pert), f"look-ahead at t = {t}, lag = {lag}"
    # ... and the data that SHOULD matter does change it
    D3 = own_D.copy(); D3[t - 1] += 5
    assert not np.array_equal(build_observation(t, n, s_t, u, i, D3, own_E, nat, 1.0, macro),
                              build_observation(t, n, s_t, u, i, own_D, own_E, nat, 1.0, macro))

    # (3) lag: national feature is 0 before issue data exist (t = 1 with lag 2), and uses t - lag otherwise
    assert build_observation(1, n, s_t, u, i, own_D, own_E, nat, 1.0, macro, lag=2)[5] == 0.0
    assert np.isclose(build_observation(1, n, s_t, u, i, own_D, own_E, nat, 1.0, macro, lag=1)[5], nat[0] - 1)

    # (4) on-track book: surplus ratio 1, A/E features 0, multiplier feature 0
    on = build_observation(3, n, u * (1 + i) ** 3, u, i, own_E, own_E, np.ones(n), 1.0, macro)
    assert np.isclose(on[1], 1.0) and np.allclose(on[2:7], 0.0)

    # (5) clipping and bad t
    big = build_observation(3, n, 1e6 * u, u, i, own_D, own_E, nat, 1.0, macro)
    assert big[1] == OBS_HIGH
    for bad_t in (0, n):
        try:
            build_observation(bad_t, n, s_t, u, i, own_D, own_E, nat, 1.0, macro)
            raise AssertionError("decision year outside 1..n-1 NOT refused")
        except ValueError:
            pass
    # (6) the terminal observation (t = n) is allowed only when asked for, with time remaining 0
    term = build_observation(n, n, s_t, u, i, own_D, own_E, nat, 1.0, macro, terminal=True)
    assert term[0] == 0.0 and term.shape == (N_FEATURES,)
    # (7) a book with no lives left (q capped at 1 in a scenario): A/E features 0, never NaN;
    #     a non-finite input is refused rather than passed to the agent
    D0, E0 = own_D.copy(), own_E.copy()
    D0[6:], E0[6:] = 0.0, 0.0                                   # everyone died in year 5
    for t0 in (7, 8, 9, 12):
        o = build_observation(t0, n, s_t, u, i, D0, E0, nat, 1.0, macro)
        assert np.all(np.isfinite(o)) and o[2] == 0.0
        assert o[4] == (0.0 if t0 >= 9 else np.float32(_ae_minus_1(D0[t0 - 3:t0].sum(), E0[t0 - 3:t0].sum())))
    try:
        build_observation(5, n, np.nan, u, i, own_D, own_E, nat, 1.0, macro)
        raise AssertionError("non-finite observation NOT refused")
    except ValueError:
        pass
    return obs


def main():
    obs = check_b8()
    print("B8 observation builder:")
    print(f"  {N_FEATURES} features, float32, clipped to [{OBS_LOW:.0f}, {OBS_HIGH:.0f}]: " + ", ".join(FEATURES))
    print("  example (t = 5): " + " ".join(f"{v:+.3f}" for v in obs))
    print("  values equal a hand calculation; no look-ahead for every t (lags 1 and 2); the national "
          "feature is 0 before data exist")
    print("  on-track book reads surplus 1 and A/E 0; extreme values clipped; decision years outside 1..n-1 refused "
          "(t = n allowed only as the terminal observation)")
    print("  no lives left: A/E features read 0 (no experience), never NaN; non-finite values refused")
    print("B8 observation builder: PASS")


if __name__ == "__main__":
    main()
