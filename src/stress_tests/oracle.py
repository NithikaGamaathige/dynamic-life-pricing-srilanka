"""
C3 -- the oracle reference policy (protocol A1-c) and its checks.

    python src/stress_tests/oracle.py        (from the repository root; about 1 minute)

OraclePolicy charges the fairness reference of the environment, clipped to the action range:

    m_t = clip(m_ref_t, 0.8, 1.2),   m_ref_t = m_f_t + max(0, Def_t) / (IN_t P S a'_{x+t:n-t})

computed with the frozen reward.reference_multiplier on the frozen insurance_env._fair_q(t) (the
amendment-3 fairness mortality), from the book's state at the decision on 1 January of year t --
before the action, so it is the same number the environment records afterwards in
info["reward_components"]["m_ref"]. It uses information the agent never sees (the true shock), so it
is NOT a feasible pricing policy: a reference only, used for H2a and the H2b gating (protocol §2).
After a ruin the environment freezes the premium at m = 1 whatever the policy asks (A6-a).

Checks (all must pass). They use the three frozen Phase 3 toy scenarios only (data/scenarios/toy_*),
never a Phase 4 scenario (integrity rule 2: no policy is run on a Phase 4 scenario before the C6
freeze). Main setting (Male 40/20, alpha 0.6, N = 10,000, evaluation mode), 200 books per toy file:
  1. at every decision before ruin the multiplier charged equals clip(m_ref recorded by the
     environment) to 1e-6 (the action passes through float32; the gap is about 1e-8)
  2. pv_above_reference is at most 1e-6 x E0 on every book (the oracle never charges a margin)
  3. an independent hand calculation of m_f (own survival and annuity loops) equals the recorded
     m_f to 1e-12 at every decision of book 0 of each toy file
  4. after a ruin the multiplier charged is 1 (exercised only if a toy book is ruined)
Reported: how often the clip binds (m_ref above 1.2 or below 0.8) on the toy files.

Protocol: docs/stress_test_protocol.md §1 (A1-c) and the C3 step note.
"""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("baseline", "environment", "agents"):
    sys.path.insert(0, str(REPO_ROOT / "src" / sub))
from evaluate import m_to_action, run_one                               # frozen (read only)
from insurance_env import EnvSettings, InsurancePricingEnv               # frozen
from reward import reference_multiplier                                  # frozen
from runs import get_run                                                 # frozen
from scenarios import load_scenario                                      # frozen

M_LO, M_HI = 0.8, 1.2
TOY = ["toy_no_shock", "toy_sustained_shock", "toy_catastrophe_improvement"]
CHECK_BOOKS = 200


class OraclePolicy:
    """Reference policy: charges clip(m_ref, 0.8, 1.2). Needs the environment it acts in."""
    name = "oracle"

    def __init__(self, env):
        self.env = getattr(env, "unwrapped", env)

    def begin_book(self, seed_id, j):
        pass

    def m_ref(self):
        env = self.env
        b, d, c = env._book, env.inputs, env.config
        st = b["state"]
        surplus_t = st.assets - st.in_force * d["V"][st.t]
        m_ref, m_f, deficit = reference_multiplier(env._fair_q(st.t), d["V"], d["P"], st.t, c.i,
                                                   st.in_force, surplus_t, d["capital"])
        return m_ref, m_f, deficit

    def act(self, obs, known):
        m_ref, _, _ = self.m_ref()
        return m_to_action(float(np.clip(m_ref, M_LO, M_HI)))


def main_env(N=10_000):
    run = get_run(1)                     # main setting; the reward weights do not affect m_ref
    cfg = run.config()
    if N != cfg.N:
        from dataclasses import replace
        cfg = replace(cfg, N=N)
    return InsurancePricingEnv(run.reward(stop_at_ruin=False), cfg,
                               EnvSettings(mode="evaluate", lag=run.lag, trend=run.trend, signals=run.signals))


def hand_m_f(q, V, P, t, i):
    """(A'_{x+t:n-t} - tV) / (P a'_{x+t:n-t}) with explicit loops (per unit sum assured)."""
    v, surv, A1, a = 1.0 / (1.0 + i), 1.0, 0.0, 0.0
    for j, qj in enumerate(q[t:]):
        a += v ** j * surv
        A1 += v ** (j + 1) * surv * qj
        surv *= 1.0 - qj
    return (A1 - V[t]) / (P * a)


def check():
    env = main_env()
    oracle = OraclePolicy(env)
    d, i, n = env.inputs, env.config.i, env.n
    out = {}
    for name in TOY:
        path = REPO_ROOT / "data" / "scenarios" / f"{name}.json"
        sc, spec, _ = load_scenario(path, env)
        worst_m, worst_pv, binds, decisions, ruined_books, worst_mf = 0.0, 0.0, 0, 0, 0, 0.0
        for j in range(CHECK_BOOKS):
            metrics, rec = run_one(oracle, env, sc, spec["seed_id"], j)
            ruin_t = None if metrics["ruin_year"] == "" else metrics["ruin_year"] - 2019
            for t in range(1, n):
                if ruin_t is not None and t > ruin_t:
                    assert rec["m"][t] == 1.0, f"{name} book {j}: premium not frozen at 1 after ruin"   # check 4
                    continue
                want = float(np.clip(rec["m_ref"][t], M_LO, M_HI))
                worst_m = max(worst_m, abs(rec["m"][t] - want))
                binds += int(rec["m_ref"][t] > M_HI or rec["m_ref"][t] < M_LO)
                decisions += 1
            worst_pv = max(worst_pv, metrics["pv_above_reference"] / d["E0"])
            ruined_books += int(metrics["insolvent"])
            if j == 0:                                                   # check 3: hand m_f, book 0
                oracle.begin_book(spec["seed_id"], 0)
                env.reset(options={"book_seed": env._book["seed"], "scenario": sc})
                for t in range(1, n):
                    _, m_f, _ = oracle.m_ref()
                    worst_mf = max(worst_mf, abs(hand_m_f(env._fair_q(t), d["V"], d["P"], t, i) - m_f))
                    env.step(np.array([oracle.act(None, None)], dtype=np.float32))
        assert worst_m < 1e-6, f"{name}: charged m differs from clip(m_ref) by {worst_m:.2e}"          # check 1
        assert worst_pv <= 1e-6, f"{name}: pv_above_reference {worst_pv:.2e} x E0"                   # check 2
        assert worst_mf < 1e-12, f"{name}: hand m_f differs by {worst_mf:.2e}"                         # check 3
        out[name] = (worst_m, worst_pv, worst_mf, binds, decisions, ruined_books)
    return out


def main():
    out = check()
    print(f"C3 oracle reference policy (main setting, {CHECK_BOOKS} books per frozen toy scenario):")
    for name, (wm, wpv, wmf, binds, dec, ruined) in out.items():
        print(f"  {name:28s} |m - clip(m_ref)| <= {wm:.1e}; pv_above_reference <= {wpv:.1e} x E0; "
              f"hand m_f gap {wmf:.1e}; clip binds at {binds}/{dec} decisions; ruined books {ruined}")
    print("  check 1: charged multiplier = clip(recorded m_ref) at every decision before ruin (float32 only)")
    print("  check 2: no pure margin charged (pv_above_reference ~ 0)")
    print("  check 3: hand-calculated fair multiplier = recorded m_f to 1e-12")
    total_ruined = sum(v[5] for v in out.values())
    print("  check 4: premium frozen at m = 1 after ruin" + ("" if total_ruined else
          " (not exercised: no toy book was ruined; the freeze is the frozen environment's own D7 test)"))
    print("  no Phase 4 scenario was used (integrity rule 2)")
    print("C3 oracle: PASS")


if __name__ == "__main__":
    main()
