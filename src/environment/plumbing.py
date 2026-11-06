"""
F3 -- PPO plumbing test: learn -> save -> load -> predict, and TensorBoard logging, end to end.

    python src/environment/plumbing.py        (about 1-3 minutes)

A tiny run (20,480 steps, default PPO, gamma 0.99, main reward weights, Male 40/20, alpha 0.6) only
to prove the pipeline works. Explicitly NOT a result: nothing from it is reported or kept in git
(the model goes to models/f3_plumbing.zip and the log to logs/, both ignored by git).
Checks: PPO's gamma equals the shaping gamma (failure mode 11); the model saves and reloads; the
reloaded model gives identical deterministic actions on 200 observations; it runs through the
evaluation harness (5 books of the toy sustained shock, PPOPolicy, deterministic); a TensorBoard
event file was written. Run seed 999 (training books (20261105, 1, 999, k), never used by a real run).
"""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
from evaluate import PPOPolicy, evaluate
from inputs import EnvConfig, load_env_inputs
from insurance_env import EnvSettings, InsurancePricingEnv, make_env
from reward_config import reward_params
from scenarios import SCENARIO_DIR

STEPS, SEED = 20_480, 999
MODEL_PATH = REPO_ROOT / "models" / "f3_plumbing.zip"
LOG_DIR = REPO_ROOT / "logs" / "f3_plumbing"


def main():
    from stable_baselines3 import PPO
    d = load_env_inputs(EnvConfig())
    params = reward_params(d)
    model = PPO("MlpPolicy", make_env(params), seed=SEED, gamma=params.gamma, verbose=0, device="cpu",
                tensorboard_log=str(LOG_DIR))
    assert model.gamma == params.gamma, "PPO gamma differs from the shaping gamma (failure mode 11)"
    model.learn(total_timesteps=STEPS, tb_log_name="run")
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save(MODEL_PATH)
    loaded = PPO.load(MODEL_PATH, device="cpu")
    assert loaded.gamma == params.gamma
    env = InsurancePricingEnv(reward_params(d, stop_at_ruin=False), EnvConfig(), EnvSettings(mode="evaluate"))
    rng = np.random.default_rng(np.random.SeedSequence((20261105, 3, 98)))
    obs = rng.uniform(-2, 2, size=(200, env.observation_space.shape[0])).astype(np.float32)
    a1, _ = model.predict(obs, deterministic=True)
    a2, _ = loaded.predict(obs, deterministic=True)
    assert np.array_equal(a1, a2), "reloaded model predicts differently"
    rows, meta = evaluate(PPOPolicy(loaded), env, SCENARIO_DIR / "toy_sustained_shock.json", books=5)
    assert len(rows) == 5 and all(0.8 <= r["mean_m"] <= 1.2 for r in rows)
    events = list(LOG_DIR.rglob("events.out.tfevents.*"))
    assert events, "no TensorBoard event file written"
    print("F3 PPO plumbing test (NOT a result):")
    print(f"  learned {STEPS:,} steps (gamma {model.gamma} = shaping gamma); saved to models/f3_plumbing.zip and reloaded")
    print("  reloaded model gives identical deterministic actions on 200 observations")
    print(f"  evaluation harness ran the reloaded agent on {meta['scenario']} (5 books); TensorBoard log written "
          f"({len(events)} event file)")
    print("F3 PPO plumbing test: PASS")


if __name__ == "__main__":
    main()
