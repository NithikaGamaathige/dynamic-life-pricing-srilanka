"""
B6 -- accounts module: one policy year of the insurer's balance sheet.

    python src/environment/accounts.py        (runs the B6 checks)

Order of events in policy year t (protocol §2):
    premium income     = IN_t * m_t * P * S                     (start of year)
    assets at year-end = (A_t + premium income)(1 + i) - D_t * S  (interest, then claims)
    in-force           IN_{t+1} = IN_t - D_t
    booked liability   IN_{t+1} * V_{t+1} * S                   (frozen static-basis reserve, A6-b)
    surplus            assets - liability;  ruin <=> surplus < 0 (§10.1)
A_0 = u (starting capital). S = 1 = LKR 1m, so money is in LKR m.

`roll_year` works with whole-number deaths (simulation) or fractional expected deaths
(deterministic mode, used for the Phase 2 bridge in Stage D).

Checks: (1) with m = 1, expected deaths and no shock, assets - u(1+i)^t equals the aggregate reserve
IN_t * tV at every year-end (Phase 2 D4: asset share = reserve), so surplus = u(1+i)^t; (2) crediting
interest before adding the premium is caught; (3) terminal assets are linear in the actions
(protocol A10); (4) the ruin flag is exactly surplus < 0.

Protocol: docs/environment_protocol.md sections 2 and 6.
"""

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "baseline"))
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
import assumptions as A


@dataclass(frozen=True)
class BookState:
    t: int              # policy year about to start (0..n)
    in_force: float     # lives in force at the start of year t
    assets: float       # assets at the start of year t, before the premium (LKR m)


def start_state(N, capital):
    return BookState(t=0, in_force=float(N), assets=float(capital))


def surplus(state, V, S=A.SUM_ASSURED):
    """Assets minus the booked liability at the start of year t (= end of year t - 1)."""
    return state.assets - state.in_force * V[state.t] * S


def roll_year(state, m, deaths, P, V, i, S=A.SUM_ASSURED):
    """Advance one policy year. Returns (new_state, flows dict)."""
    if not (0 <= deaths <= state.in_force):
        raise ValueError("deaths must lie between 0 and the lives in force")
    premium = state.in_force * m * P * S
    assets = (state.assets + premium) * (1 + i) - deaths * S
    in_force = state.in_force - deaths
    liability = in_force * V[state.t + 1] * S
    s = assets - liability
    new = BookState(t=state.t + 1, in_force=in_force, assets=assets)
    return new, {"premium": premium, "claims": deaths * S, "assets": assets,
                 "liability": liability, "surplus": s, "ruin": bool(s < 0)}


# ---------------------------------------------------------------------------------------------
# B6 checks
# ---------------------------------------------------------------------------------------------

def _roll_year_wrong_order(state, m, deaths, P, V, i, S=A.SUM_ASSURED):
    """Deliberately wrong (interest credited before the premium is added): must be caught."""
    premium = state.in_force * m * P * S
    assets = state.assets * (1 + i) + premium - deaths * S
    in_force = state.in_force - deaths
    return BookState(state.t + 1, in_force, assets), {"surplus": assets - in_force * V[state.t + 1] * S}


def bridge_gap(d, roll=roll_year):
    """Max |(assets - u(1+i)^t) - IN_t tV| over the term with m = 1 and expected deaths."""
    c, P, V, q, u = d["config"], d["P"], d["V"], d["q_basis"], d["capital"]
    st, gap = start_state(c.N, u), 0.0
    for t in range(c.n):
        exp_deaths = st.in_force * q[t]
        st, _ = roll(st, 1.0, exp_deaths, P, V, c.i)
        fund = st.assets - u * (1 + c.i) ** st.t
        gap = max(gap, abs(fund - st.in_force * V[st.t]))
    return gap


def check_b6():
    from inputs import load_env_inputs, supported_configs
    res = {}
    # (1) Phase 2 D4 bridge on all supported configurations
    worst = 0.0
    for c in supported_configs():
        d = load_env_inputs(c)
        worst = max(worst, bridge_gap(d) / c.N)
    assert worst < 1e-12, f"asset share differs from reserve by {worst:.2e} per policy"
    res["bridge"] = worst
    # (2) the wrong order of events is caught
    d = load_env_inputs(supported_configs()[1])           # headline
    wrong = bridge_gap(d, _roll_year_wrong_order) / d["config"].N
    assert wrong > 1e-6, "interest-before-premium error NOT caught"
    res["wrong"] = wrong
    # (3) linearity in the actions with a fixed death sequence (protocol A10)
    c, P, V, u = d["config"], d["P"], d["V"], d["capital"]
    rng = np.random.default_rng(np.random.SeedSequence((20261104, 6)))
    deaths = rng.integers(5, 25, size=c.n)                 # any fixed sequence of deaths
    worst_lin = 0.0
    for _ in range(200):
        m = rng.uniform(0.8, 1.2, size=c.n)
        m[0] = 1.0
        s1, s2 = start_state(c.N, u), start_state(c.N, u)
        IN = []
        for t in range(c.n):
            IN.append(s1.in_force)
            s1, _ = roll_year(s1, 1.0, deaths[t], P, V, c.i)
            s2, _ = roll_year(s2, m[t], deaths[t], P, V, c.i)
        formula = P * sum((m[t] - 1) * IN[t] * (1 + c.i) ** (c.n - t) for t in range(c.n))
        worst_lin = max(worst_lin, abs((s2.assets - s1.assets) - formula))
    assert worst_lin < 1e-9, f"linearity fails by {worst_lin:.2e}"
    res["linear"] = worst_lin
    # (4) ruin flag equals surplus < 0; zero surplus is not ruin
    st = BookState(t=3, in_force=100.0, assets=0.0)
    V0 = np.zeros(c.n + 1)
    _, f = roll_year(st, 1.0, 0.0, 0.0, V0, 0.0)
    assert f["surplus"] == 0.0 and f["ruin"] is False
    _, f = roll_year(replace(st, assets=0.5), 1.0, 1.0, 0.0, V0, 0.0)
    assert f["surplus"] == -0.5 and f["ruin"] is True
    try:
        roll_year(st, 1.0, 101.0, P, V, c.i)
        raise AssertionError("more deaths than lives in force NOT refused")
    except ValueError:
        pass
    return res


def main():
    r = check_b6()
    print("B6 accounts module:")
    print(f"  m = 1, expected deaths, no shock: asset share = reserve at every year-end on all 8 "
          f"configurations (max gap {r['bridge']:.1e} per policy); surplus = u(1+i)^t")
    print(f"  interest credited before the premium is caught (gap {r['wrong']:.1e} per policy)")
    print(f"  terminal assets linear in the actions (200 random action paths, max error {r['linear']:.1e})")
    print("  ruin flag = surplus < 0 (zero surplus is not ruin); impossible deaths refused")
    print("B6 accounts module: PASS")


if __name__ == "__main__":
    main()