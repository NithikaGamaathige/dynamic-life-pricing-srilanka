"""
Phase 5 B1 -- the premium as a function of the observation (docs/explainability_protocol.md §4.1).

    python src/explainability/policy_fn.py --test       checks on untrained networks (under a minute)
    python src/explainability/policy_fn.py --replay     saved decisions through the agents: must give the
                                                        Phase 4 premiums (prediction Q1; needs B2's files)

    from policy_fn import load_policy
    f = load_policy(1)          # run 1, loaded with load_agent(run, require_spec=True)
    m = f(x)                    # x: (decisions x 11) observations -> premium multipliers in [0.8, 1.2]

m(x) = 1 + 0.2 * clip(a(x), -1, 1): the premium charged, with the agent's deterministic action a.
Sweeps and SHAP need billions of evaluations, so f is the agent's own network written out in numpy
(two tanh layers and a linear output, the agent's own weights, float32 as in training). It is only used
because it gives the same premium as the agent's predict(); f.by_predict(x) is that slower reference.

--replay changes no input: it puts back the observations the agents already priced in Phase 4. It writes
results/tables/p5_replay_check.csv (never overwritten with other content).
"""

import argparse
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                                        # as in the Phase 4 runs

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("baseline", "environment", "agents", "explainability"):
    if str(REPO_ROOT / "src" / _sub) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / _sub))
from observation import ACTION_HALF_RANGE, FEATURES, N_FEATURES           # frozen

REPLAY = REPO_ROOT / "results" / "tables" / "p5_replay_check.csv"
TOL = 1e-6
CHUNK = 65_536


def premium(action):
    """The multiplier the environment charges for an action (same formula as InsurancePricingEnv.step)."""
    return 1.0 + ACTION_HALF_RANGE * np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)


class PremiumFunction:
    """m(x) of one agent. Refuses a network that is not the one written out here."""

    def __init__(self, model, name):
        import torch
        self.model, self.name = model, name
        pol = model.policy
        layers = [type(k).__name__ for k in pol.mlp_extractor.policy_net]
        if layers != ["Linear", "Tanh", "Linear", "Tanh"] or type(pol.action_net).__name__ != "Linear":
            raise RuntimeError(f"{name}: unexpected network {layers}")
        if type(pol.features_extractor).__name__ != "FlattenExtractor" or pol.squash_output or pol.use_sde:
            raise RuntimeError(f"{name}: unexpected policy settings")
        net, out = pol.mlp_extractor.policy_net, pol.action_net
        with torch.no_grad():
            self.w = [(k.weight.numpy().T.copy(), k.bias.numpy().copy()) for k in (net[0], net[2], out)]
        if self.w[0][0].shape[0] != N_FEATURES or self.w[2][0].shape[1] != 1:
            raise RuntimeError(f"{name}: network is not {N_FEATURES} inputs to 1 action")

    def _checked(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != N_FEATURES or not np.all(np.isfinite(x)):
            raise ValueError(f"observations must be finite, (decisions x {N_FEATURES}); got shape {x.shape}")
        return x

    def __call__(self, x):
        x = self._checked(x)
        out = np.empty(len(x))
        (w1, b1), (w2, b2), (w3, b3) = self.w
        for k in range(0, len(x), CHUNK):
            h = np.tanh(x[k:k + CHUNK] @ w1 + b1)
            h = np.tanh(h @ w2 + b2)
            out[k:k + CHUNK] = premium(h @ w3 + b3)
        return out

    def by_predict(self, x):
        x = self._checked(x)
        return np.concatenate([premium(self.model.predict(x[k:k + CHUNK], deterministic=True)[0])
                               for k in range(0, len(x), CHUNK)])


def load_policy(run):
    from agents import load_agent
    model, r = load_agent(run, require_spec=True)
    return PremiumFunction(model, r.name())


# ------------------------------------------------------------------------------------------ replay (Q1)
def largest_gap(f, x, m):
    return float(np.abs(f(x) - m).max()), float(np.abs(f.by_predict(x) - m).max())


def replay():
    from state_set import MAIN_RUNS, load_states, save_text_once
    print("B1 replay: the saved decisions through the frozen agents (no input is changed)")
    lines, worst = ["run,decisions,within_1e-6"], 0.0
    for which, runs in (("main", MAIN_RUNS), ("run12", (12,))):
        s = load_states(which)
        for run in runs:
            k = s["run"] == run
            f = load_policy(run)
            fast, slow = largest_gap(f, s["x"][k], s["m"][k])
            ok = max(fast, slow) <= TOL
            print(f"  run {run:>2}: {k.sum():>6,} decisions, largest gap from the Phase 4 premium: "
                  f"{fast:.1e} (this function), {slow:.1e} (the agent's predict)", flush=True)
            if not ok:
                raise RuntimeError(f"run {run}: does not give the Phase 4 premiums within {TOL}")
            lines.append(f"{run},{k.sum()},yes")
            worst = max(worst, fast, slow)
    print(f"  {REPLAY.relative_to(REPO_ROOT).as_posix()}: " + save_text_once(REPLAY, "\n".join(lines) + "\n"))
    print(f"  prediction Q1 holds: largest gap {worst:.1e}, limit {TOL:.0e}")
    print("B1 replay: PASS")


# ------------------------------------------------------------------------------------------ checks
def untrained(seed, size):
    """A PPO model that was never trained, its output scaled by `size` so that premiums move."""
    import torch
    from runs import get_run
    from stable_baselines3 import PPO
    model = PPO("MlpPolicy", get_run(1).make_env(), seed=seed, device="cpu")
    with torch.no_grad():
        model.policy.action_net.weight *= size
    return model


def test():
    from inputs import load_env_inputs
    from insurance_env import SEED_ROOT, TAG_CHECK, EnvSettings, InsurancePricingEnv
    from reward_config import reward_params
    from runs import get_run
    rng = np.random.default_rng(np.random.SeedSequence((SEED_ROOT, 5, 98)))
    x = rng.normal(0, 1, size=(5_000, N_FEATURES)).astype(np.float32)
    x[:500] *= 8                                                          # far outside the usual inputs
    # (1) same premium as predict(); bounds respected. Size 400 gives output weights about 7 times the largest
    #     of the trained agents; float32 rounding grows with them, so far larger networks would exceed TOL
    for seed, size in ((1, 100.0), (2, 100.0), (3, 400.0)):
        f = PremiumFunction(untrained(seed, size), f"untrained {seed}")
        assert np.abs(f(x) - f.by_predict(x)).max() < TOL
        assert f(x).min() >= 0.8 and f(x).max() <= 1.2 and f(x).std() > 0.01
    assert np.isclose(f(x), 0.8).any() and np.isclose(f(x), 1.2).any(), "the bounds were never reached"
    # (2) same premium as the frozen environment charges, year by year
    f = PremiumFunction(untrained(4, 100.0), "untrained 4")
    run = get_run(1)
    cfg = run.config()
    env = InsurancePricingEnv(reward_params(load_env_inputs(cfg), run.variant, stop_at_ruin=False), cfg,
                              EnvSettings(mode="evaluate", lag=run.lag, trend=run.trend, signals=run.signals))
    obs_all, m_all = [], []
    for j in range(20):
        obs, info = env.reset(options={"book_seed": (SEED_ROOT, TAG_CHECK, 106, j)})
        for t in range(1, env.n):
            if info["ruined"]:
                break
            obs_all.append(obs)
            obs, _, _, _, info = env.step(f.model.predict(obs, deterministic=True)[0])
            m_all.append(info["m"])
    obs_all, m_all = np.array(obs_all), np.array(m_all)
    fast, slow = largest_gap(f, obs_all, m_all)
    assert max(fast, slow) < TOL and m_all.std() > 0.005
    # (3) planted faults are visible: another agent, inputs in another order, last year's multiplier unscaled
    other = PremiumFunction(untrained(5, 100.0), "untrained 5")
    assert largest_gap(other, obs_all, m_all)[0] > 1e-3
    order = [0, 1, 3, 2, 4, 5, 6, 7, 8, 9, 10]
    assert largest_gap(f, obs_all[:, order], m_all)[0] > 100 * TOL
    raw = obs_all.copy()
    raw[:, FEATURES.index("last_multiplier")] = 1 + 0.2 * raw[:, FEATURES.index("last_multiplier")]
    assert largest_gap(f, raw, m_all)[0] > 100 * TOL
    # (4) bad input is refused
    for bad in (x[0], x[:, :10], np.where(np.arange(N_FEATURES) == 3, np.nan, x[:2])):
        try:
            f(bad)
        except ValueError:
            continue
        raise AssertionError("bad observations NOT refused")
    print("B1 checks (untrained networks and check books only; no agent is loaded):")
    print("  same premium as predict(), also for extreme inputs; bounds 0.8 and 1.2 reached and never passed")
    print(f"  same premium as the frozen environment charges: {len(m_all)} decisions, largest gap {max(fast, slow):.1e}")
    print("  planted faults noticed: another network, two inputs exchanged, last year's multiplier unscaled")
    print("  observations with the wrong shape or a missing value are refused")
    print("B1 test: PASS")


def main():
    p = argparse.ArgumentParser(description="Phase 5 B1: the premium as a function of the observation")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--test", action="store_true")
    g.add_argument("--replay", action="store_true")
    a = p.parse_args()
    test() if a.test else replay()


if __name__ == "__main__":
    main()
