"""
F2 -- the pathology check (A8-g step 4): the ONLY thing examined after training before any change.

    python src/environment/pathology.py        (runs the detector checks on known policies, ~1 minute)

`pathology_report(policy, ...)` applies the four criteria fixed in reward_config.PATHOLOGY to a
policy acting on observations (a trained agent: PPOPolicy from evaluate.py), on 1,000
training-generator books (book seeds (20261105, 3, 97, j), training mode, deterministic actions):
  P1 flat action, P2 stuck at a bound, P3 flat sweep (mortality signals, or surplus ratio),
  P4 oscillation. Thresholds and definitions: reward_config.py docstring and protocol §8.
The sweeps hold the other features at the median decision-time observation of the static policy on
the same books, so every agent is swept around the same point.

Check of the detector itself (so a triggered criterion means something): on known policies
  static (a = 0)            P1 and P3 triggered (it never moves), P2 and P4 not
  constant 1.2              P1, P2 and P3 triggered
  alternating 0.9 / 1.1     P4 only (it keeps alternating during the sweep too, so P3 is not triggered;
                            a trained agent is a fixed function of the observation)
  a linear evidence rule    none triggered  (a = clip(2 x own cumulative A/E-1 + 2 x national A/E-1
                                             - 0.5 x (surplus ratio - 1)))
Protocol: docs/environment_protocol.md §8 (A8-g) and the Stage F notes.
"""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
from inputs import EnvConfig, load_env_inputs
from insurance_env import SEED_ROOT, TAG_CHECK, EnvSettings, InsurancePricingEnv
from observation import ACTION_HALF_RANGE
from reward_config import PATHOLOGY, PATHOLOGY_BOOKS, PATHOLOGY_CHECK, SWEEPS, reward_params


def _m(a):
    return 1.0 + ACTION_HALF_RANGE * float(np.clip(np.float32(a), -1.0, 1.0))


def collect(policy, env, books):
    """Decision-time observations, actions and multipliers over the books (training mode)."""
    obs_all, a_all, m_paths = [], [], []
    for j in range(books):
        policy.begin_book(PATHOLOGY_CHECK, j)
        obs, info = env.reset(options={"book_seed": (SEED_ROOT, TAG_CHECK, PATHOLOGY_CHECK, j)})
        ms = []
        for t in range(1, env.n):
            a = policy.act(obs, None)
            obs_all.append(obs)
            a_all.append(float(np.clip(np.float32(a), -1, 1)))
            obs, _, term, _, info = env.step(np.array([a], dtype=np.float32))
            ms.append(info["m"])
            if term:
                break
        m_paths.append(np.array(ms))
    return np.array(obs_all), np.array(a_all), m_paths


def pathology_report(policy, config=EnvConfig(), settings=EnvSettings(mode="train"), books=PATHOLOGY_BOOKS,
                     median_obs=None):
    env = InsurancePricingEnv(reward_params(load_env_inputs(config)), config, settings)
    obs, a, m_paths = collect(policy, env, books)
    m = 1.0 + ACTION_HALF_RANGE * a
    rep = {}
    rep["P1_sd_m"] = float(m.std())
    rep["P1"] = rep["P1_sd_m"] < PATHOLOGY["P1_sd_m"]
    rep["P2_bound_share"] = float(np.mean(np.abs(a) >= PATHOLOGY["P2_bound_a"]))
    rep["P2"] = rep["P2_bound_share"] > PATHOLOGY["P2_bound_share"]
    if median_obs is None:
        from evaluate import StaticPolicy
        median_obs = np.median(collect(StaticPolicy(), env, books)[0], axis=0)
    ranges = {}
    for name, (k, lo, hi) in SWEEPS.items():
        vals = []
        for x in np.linspace(lo, hi, 21):
            o = median_obs.astype(np.float32).copy()
            o[k] = x
            vals.append(_m(policy.act(o, None)))
        ranges[name] = float(max(vals) - min(vals))
    rep["P3_ranges"] = ranges
    flat_mort = ranges["own_ae_cumulative"] < PATHOLOGY["P3_range_m"] and ranges["national_ae"] < PATHOLOGY["P3_range_m"]
    flat_surplus = ranges["surplus_ratio"] < PATHOLOGY["P3_range_m"]
    rep["P3"] = bool(flat_mort or flat_surplus)
    rev = tot = 0
    for ms in m_paths:
        dm = np.diff(np.concatenate([[1.0], ms]))
        for d1, d2 in zip(dm[:-1], dm[1:]):
            if abs(d1) > PATHOLOGY["P4_min_step"] and abs(d2) > PATHOLOGY["P4_min_step"]:
                tot += 1
                rev += np.sign(d1) != np.sign(d2)
    rep["P4_reversal_share"] = float(rev / tot) if tot else 0.0
    rep["P4"] = rep["P4_reversal_share"] > PATHOLOGY["P4_reversal_share"]
    rep["triggered"] = [p for p in ("P1", "P2", "P3", "P4") if rep[p]]
    return rep, median_obs


# ---------------------------------------------------------------------------------------------
# detector checks on known policies
# ---------------------------------------------------------------------------------------------

class _Fixed:
    def __init__(self, name, fn):
        self.name, self.fn = name, fn

    def begin_book(self, seed_id, j):
        self.k = 0

    def act(self, obs, known):
        self.k += 1
        return self.fn(obs, self.k)


def check_pathology(books=300):
    policies = {
        "static": (_Fixed("static", lambda o, k: 0.0), {"P1", "P3"}),
        "constant 1.2": (_Fixed("1.2", lambda o, k: 1.0), {"P1", "P2", "P3"}),
        "alternating": (_Fixed("alt", lambda o, k: 0.5 if k % 2 else -0.5), {"P4"}),   # stateful: sweep moves
        "linear rule": (_Fixed("lin", lambda o, k: float(np.clip(2 * o[3] + 2 * o[5] - 0.5 * (o[1] - 1), -1, 1))), set()),
    }
    out, med = {}, None
    for name, (pol, expect) in policies.items():
        rep, med = pathology_report(pol, books=books, median_obs=med)
        assert set(rep["triggered"]) == expect, f"{name}: triggered {rep['triggered']}, expected {sorted(expect)}"
        out[name] = rep
    return out


def main():
    r = check_pathology()
    print("F2 pathology detector (300 training-generator books; thresholds of reward_config.PATHOLOGY):")
    for name, rep in r.items():
        rg = rep["P3_ranges"]
        print(f"  {name:<13} triggered {', '.join(rep['triggered']) or 'none':<12} sd(m) {rep['P1_sd_m']:.4f}  "
              f"at bound {rep['P2_bound_share']:.0%}  sweep ranges own {rg['own_ae_cumulative']:.3f} / national "
              f"{rg['national_ae']:.3f} / surplus {rg['surplus_ratio']:.3f}  reversals {rep['P4_reversal_share']:.0%}")
    print("  each known policy triggers exactly the criteria it should")
    print("F2 pathology detector: PASS")


if __name__ == "__main__":
    main()
