"""
B7 -- reward module (protocol §8). Weights, the shape of Phi and C_ruin are set at F2; here they are
inputs (RewardParams), and the checks use a test Phi only.

    python src/environment/reward.py        (runs the B7 checks)

Per agent step (policy year t, decision m_t):
    r_t = E[ gamma * Phi(rho_{t+1}) | state, m_t, true q_t ] - Phi(rho_t)            shaping (A8-e, A8-f)
          - lam_fair * O_t                                                            fairness (A8-a)
          - lam_smooth * (m_t - m_{t-1})^2                                            smoothness (A8-c)
          - C_ruin * 1{ruin at the end of year t}                                     ruin (A8-d)
with
    rho_t = Surplus_t / (u (1 + i)^t)          1 = capital on its no-shock path, 0 = ruin (B8)
    Phi   = 0 at terminal states (end of term; ruin when the episode stops at ruin)
    O_t   = max(0, m_t - m_ref_t) * IN_t * P * S / E0
    m_ref_t = m_f_t + max(0, Def_t) / (IN_t * P * S * a'_{x+t:n-t})
    m_f_t   = (S * A'_{x+t:n-t} - tV * S) / (P * S * a'_{x+t:n-t})
    Def_t   = u (1 + i)^t - Surplus_t
' = on the FAIRNESS mortality q_fair for the remaining term (amendment 3, 5 Nov 2026): the book's
true insured mortality, but counting a shock only from the decision after its first year, and in the
random-trend run the realised trend to the last completed year, then its expected path. The
environment builds q_fair for each decision; this module only uses it. The shaping always uses the
TRUE mortality of the current year, because that is what drives the year's deaths.

The expected shaping is the EXACT expectation over this year's binomial deaths (sum over the
binomial support with mass below 1e-15 at each end dropped), not Phi at the expected surplus.
Catastrophe claims (scenarios only) are not part of this expectation; training has none.
With no lives left (possible only in a scenario where q reaches 1) the recovery allowance is 0
(Stage D7 change, 5 Nov 2026): there are no premiums left to recover from.

Protocol: docs/environment_protocol.md section 8.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.stats import binom

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "baseline"))
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
import assumptions as A

TAIL = 1e-15


@dataclass(frozen=True)
class RewardParams:
    lam_fair: float
    lam_smooth: float
    c_ruin: float
    phi: Callable[[np.ndarray], np.ndarray]
    gamma: float = 0.99
    stop_at_ruin: bool = True


def surplus_ratio(surplus, u, i, t):
    return surplus / (u * (1 + i) ** t)


def remaining_apvs(q_true, t, i):
    """A'_{x+t:n-t} and a'_{x+t:n-t} on the true insured q for policy years t..n-1 (per unit)."""
    q = np.asarray(q_true[t:], dtype=float)
    v = 1.0 / (1.0 + i)
    p = np.concatenate([[1.0], np.cumprod(1.0 - q)])[:-1]          # jpx, j = 0..n-t-1
    j = np.arange(len(q))
    return float(np.sum(v ** (j + 1) * p * q)), float(np.sum(v ** j * p))


def fair_multiplier(q_true, V, P, t, i, S=A.SUM_ASSURED):
    A1, a = remaining_apvs(q_true, t, i)
    return (S * A1 - V[t] * S) / (P * S * a)


def reference_multiplier(q_true, V, P, t, i, in_force, surplus_t, u, S=A.SUM_ASSURED):
    """(m_ref, m_f, deficit): the fair multiplier plus the recovery allowance."""
    _, a = remaining_apvs(q_true, t, i)
    m_f = fair_multiplier(q_true, V, P, t, i, S)
    deficit = u * (1 + i) ** t - surplus_t
    if in_force <= 0:                     # no lives left (scenario with q = 1): nothing to recover from
        return m_f, m_f, deficit
    return m_f + max(0.0, deficit) / (in_force * P * S * a), m_f, deficit


def overcharge(m, m_ref, in_force, P, E0, S=A.SUM_ASSURED):
    return max(0.0, m - m_ref) * in_force * P * S / E0


def _next_ratios(state, m, deaths, P, V, i, u, S=A.SUM_ASSURED):
    """rho_{t+1} for an array of possible death counts this year."""
    assets = (state.assets + state.in_force * m * P * S) * (1 + i) - deaths * S
    surplus = assets - (state.in_force - deaths) * V[state.t + 1] * S
    return surplus_ratio(surplus, u, i, state.t + 1), surplus


def _phi_next(params, rho_next, surplus_next, t_next, n):
    phi = np.asarray(params.phi(rho_next), dtype=float)
    terminal = np.full(phi.shape, t_next == n)
    if params.stop_at_ruin:
        terminal = terminal | (surplus_next < 0)
    return np.where(terminal, 0.0, phi)


def expected_shaping(params, state, m, q_t, P, V, i, u, n, full_support=False):
    """E[gamma Phi(rho_{t+1})] - Phi(rho_t), exact over this year's Binomial(IN_t, q_t) deaths."""
    IN = int(round(state.in_force))
    if full_support:
        k = np.arange(IN + 1)
    else:
        lo, hi = binom.ppf(TAIL, IN, q_t), binom.isf(TAIL, IN, q_t)
        k = np.arange(int(max(0, lo)), int(min(IN, hi)) + 1)
    w = binom.pmf(k, IN, q_t)
    rho_next, s_next = _next_ratios(state, m, k, P, V, i, u)
    phi_next = _phi_next(params, rho_next, s_next, state.t + 1, n)
    rho_now = surplus_ratio(state.assets - state.in_force * V[state.t], u, i, state.t)
    return params.gamma * float(np.sum(w * phi_next)) - float(params.phi(np.array([rho_now]))[0])


def realised_shaping(params, rho_now, rho_next, surplus_next, t_next, n):
    """gamma Phi(rho_{t+1}) - Phi(rho_t) on the realised next state (used only in checks)."""
    phi_next = _phi_next(params, np.array([rho_next]), np.array([surplus_next]), t_next, n)[0]
    return params.gamma * phi_next - float(params.phi(np.array([rho_now]))[0])


def step_reward(params, state, m, m_prev, q_true, P, V, i, u, n, E0, ruin_this_year, q_fair=None):
    """Total reward for one agent step and its components. q_true drives the shaping (this year's
    true mortality); q_fair (default: q_true) defines the fairness reference (amendment 3)."""
    q_fair = q_true if q_fair is None else q_fair
    surplus_t = state.assets - state.in_force * V[state.t]
    m_ref, m_f, deficit = reference_multiplier(q_fair, V, P, state.t, i, state.in_force, surplus_t, u)
    comp = {
        "shaping": expected_shaping(params, state, m, q_true[state.t], P, V, i, u, n),
        "fairness": -params.lam_fair * overcharge(m, m_ref, state.in_force, P, E0),
        "smoothness": -params.lam_smooth * (m - m_prev) ** 2,
        "ruin": -params.c_ruin * float(ruin_this_year),
    }
    comp["total"] = sum(comp.values())
    comp.update({"m_ref": m_ref, "m_f": m_f, "deficit": deficit})
    return comp


# ---------------------------------------------------------------------------------------------
# B7 checks (with a TEST Phi only; the real Phi and weights are set at F2)
# ---------------------------------------------------------------------------------------------

def _test_phi(rho):
    return -np.maximum(0.0, 1.0 - np.asarray(rho, dtype=float))      # kinked at the no-shock path


TEST = RewardParams(lam_fair=1.0, lam_smooth=1.0, c_ruin=1.0, phi=_test_phi)


def check_b7():
    from accounts import BookState, roll_year, start_state
    from inputs import EnvConfig, load_env_inputs
    import life_functions as L
    res = {}
    for x, n in ((40, 20), (60, 10)):
        d = load_env_inputs(EnvConfig(x=x, n=n))
        c, P, V, q, u, E0 = d["config"], d["P"], d["V"], d["q_basis"], d["capital"], d["E0"]
        # (1) no shock: m_f = 1 exactly at every t
        gap = max(abs(fair_multiplier(q, V, P, t, c.i) - 1.0) for t in range(n))
        assert gap < 1e-12, f"{x}/{n}: m_f differs from 1 with no shock by {gap:.2e}"
        # (2) sustained shock: m_f_0 = shocked net premium / P
        qs = np.minimum(1.08 * q, 1.0)
        mf0 = fair_multiplier(qs, V, P, 0, c.i)
        assert abs(mf0 - L.net_premium(qs, c.i) / P) < 1e-12
        # (3) a one-year shock in policy year 2: m_f > 1 up to year 2, exactly 1 afterwards
        q2 = q.copy(); q2[2] *= 1.08
        mf = [fair_multiplier(q2, V, P, t, c.i) for t in range(n)]
        assert all(v > 1 for v in mf[:3]) and max(abs(v - 1) for v in mf[3:]) < 1e-12
        res[(x, n)] = (gap, mf0, mf[2])

    d = load_env_inputs(EnvConfig())
    c, P, V, q, u, E0, n = d["config"], d["P"], d["V"], d["q_basis"], d["capital"], d["E0"], d["config"].n
    # (4) recovery: no deficit -> m_ref = m_f; deficit -> m_ref > m_f; static m = 1 never overcharges
    st = BookState(t=5, in_force=9_900.0, assets=0.0)
    on_path = u * (1 + c.i) ** 5 + st.in_force * V[5]
    for assets, expect_gt in ((on_path + 1.0, False), (on_path - 1.0, True)):
        s_t = assets - st.in_force * V[5]
        m_ref, m_f, de = reference_multiplier(q, V, P, 5, c.i, st.in_force, s_t, u)
        assert (m_ref > m_f) == expect_gt and (de > 0) == expect_gt
        assert overcharge(1.0, m_ref, st.in_force, P, E0) == 0.0
    assert overcharge(1.2, 1.0, 1000, P, E0) > 0
    # no lives left (Stage D7 change): no recovery allowance, no division by zero, no overcharge
    m_ref, m_f, de = reference_multiplier(q, V, P, 5, c.i, 0.0, -5.0, u)
    assert m_ref == m_f and de > 0 and overcharge(1.2, m_ref, 0.0, P, E0) == 0.0

    # (5) expected shaping: truncated support = full support (< 1e-12) and = Monte Carlo mean
    st = start_state(c.N, u)
    st, _ = roll_year(st, 1.0, 14.0, P, V, c.i)                     # policy year 1, slightly lucky
    st = BookState(t=st.t, in_force=st.in_force, assets=st.assets - 0.5 * u)  # below path: kink active
    for qt in (q[1], 1.3 * q[1]):
        e_trunc = expected_shaping(TEST, st, 1.05, qt, P, V, c.i, u, n)
        e_full = expected_shaping(TEST, st, 1.05, qt, P, V, c.i, u, n, full_support=True)
        assert abs(e_trunc - e_full) < 1e-12, "truncated binomial support changes the expectation"
        rng = np.random.default_rng(np.random.SeedSequence((20261104, 7)))
        k = rng.binomial(int(st.in_force), qt, size=200_000)
        rho_now = surplus_ratio(st.assets - st.in_force * V[st.t], u, c.i, st.t)
        rho_n, s_n = _next_ratios(st, 1.05, k, P, V, c.i, u)
        real = TEST.gamma * _phi_next(TEST, rho_n, s_n, st.t + 1, n) - _test_phi(np.array([rho_now]))[0]
        z = (real.mean() - e_trunc) / (real.std(ddof=1) / np.sqrt(len(real)))
        assert abs(z) < 4, f"expected shaping differs from Monte Carlo, z = {z:.2f}"
        # Jensen trap: Phi at the expected surplus is NOT the same thing
        rho_mean, s_mean = _next_ratios(st, 1.05, np.array([st.in_force * qt]), P, V, c.i, u)
        wrong = TEST.gamma * _phi_next(TEST, rho_mean, s_mean, st.t + 1, n)[0] - _test_phi(np.array([rho_now]))[0]
        res.setdefault("shaping", []).append((qt, e_trunc, abs(e_trunc - e_full), z, wrong - e_trunc))

    # (6) telescoping of realised shaping over simulated episodes: sum gamma^j F_j = -Phi(s_first)
    rng = np.random.default_rng(np.random.SeedSequence((20261104, 8)))
    worst = 0.0
    for _ in range(200):
        st = start_state(c.N, u)
        st, _ = roll_year(st, 1.0, rng.binomial(c.N, q[0]), P, V, c.i)
        rho0 = surplus_ratio(st.assets - st.in_force * V[st.t], u, c.i, st.t)
        total, j = 0.0, 0
        while st.t < n:
            rho_now = surplus_ratio(st.assets - st.in_force * V[st.t], u, c.i, st.t)
            st, f = roll_year(st, rng.uniform(0.8, 1.2), rng.binomial(int(st.in_force), 1.4 * q[st.t]), P, V, c.i)
            rho_next = surplus_ratio(f["surplus"], u, c.i, st.t)
            total += TEST.gamma ** j * realised_shaping(TEST, rho_now, rho_next, f["surplus"], st.t, n)
            j += 1
            if f["ruin"]:
                break
        worst = max(worst, abs(total + _test_phi(np.array([rho0]))[0]))
    assert worst < 1e-12, f"shaping does not telescope: {worst:.2e}"
    res["telescope"] = worst

    # (7) component signs in step_reward
    st = start_state(c.N, u)
    st, _ = roll_year(st, 1.0, 14.0, P, V, c.i)
    r = step_reward(TEST, st, 1.2, 1.0, q, P, V, c.i, u, n, E0, ruin_this_year=True)
    assert r["fairness"] < 0 and r["smoothness"] < 0 and r["ruin"] == -1.0
    r1 = step_reward(TEST, st, 1.0, 1.0, q, P, V, c.i, u, n, E0, ruin_this_year=False)
    assert r1["fairness"] == 0.0 and r1["smoothness"] == 0.0 and r1["ruin"] == 0.0
    res["components"] = r

    # (8) q_fair is used only for the fairness reference; the shaping keeps the true mortality
    q_shock = q.copy(); q_shock[1:6] *= 1.3
    a = step_reward(TEST, st, 1.1, 1.0, q_shock, P, V, c.i, u, n, E0, False)                # fair = true
    b = step_reward(TEST, st, 1.1, 1.0, q_shock, P, V, c.i, u, n, E0, False, q_fair=q)      # fair = basis
    assert a["shaping"] == b["shaping"], "q_fair changed the shaping"
    assert a["m_f"] > 1.0 and abs(b["m_f"] - 1.0) < 1e-12 and b["fairness"] < a["fairness"] + 1e-15
    return res


def main():
    r = check_b7()
    print("B7 reward module (checks use a TEST Phi = -max(0, 1 - rho) and unit weights; real values at F2):")
    for (x, n) in ((40, 20), (60, 10)):
        gap, mf0, mf2 = r[(x, n)]
        print(f"  Male {x}/{n}: no shock m_f = 1 at every t (max gap {gap:.1e}); sustained theta 1.08: "
              f"m_f at issue {mf0:.4f} (= shocked net premium / P); one-year shock in year 2: "
              f"m_f(2) {mf2:.4f}, exactly 1 afterwards")
    print("  recovery: deficit > 0 raises m_ref above m_f, none otherwise; static m = 1 never overcharged")
    for qt, e, g, z, w in r["shaping"]:
        print(f"  expected shaping (q = {qt:.5f}): {e:+.6f}; truncated vs full support {g:.1e}; "
              f"vs Monte Carlo z {z:+.2f}; Phi-at-mean would differ by {w:+.2e}")
    print(f"  realised shaping telescopes over 200 episodes (max error {r['telescope']:.1e}); Phi = 0 at terminal states")
    print("  component signs correct; static m = 1 with no ruin: fairness, smoothness and ruin terms all 0")
    print("  q_fair (amendment 3) changes only the fairness reference, never the shaping")
    print("  no lives left: no recovery allowance and no division by zero")
    print("B7 reward module: PASS")


if __name__ == "__main__":
    main()
