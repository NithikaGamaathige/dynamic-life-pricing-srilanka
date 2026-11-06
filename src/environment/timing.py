"""
F1 -- training time, measured only (protocol C5-a: standard set-up, nothing optimised).

    python src/environment/timing.py        (about 1-3 minutes)

Measures, on this machine, in the standard set-up (one environment, PyTorch default threading,
default PPO hyperparameters except gamma = 0.99, main reward weights, Male 40/20, alpha 0.6):
  * environment speed alone: 1,000 training episodes with the static action;
  * PPO speed: one learn() of 20,480 steps (10 rollouts of 2,048 steps) from a fresh model;
then extrapolates to 0.5, 1 and 2 million steps per run for the 12 runs of T-1. The training budget
(steps per run) is decided at training time with these numbers in hand; nothing here is a result.
Writes results/tables/f1_timing.csv (this machine's numbers, with the versions and thread count).
Run seed 998 (training books (20261105, 1, 998, k), never used by a real training run).
"""

import csv
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
from inputs import EnvConfig, load_env_inputs
from insurance_env import InsurancePricingEnv, EnvSettings, make_env
from reward_config import reward_params

RUNS = 12
PPO_STEPS = 20_480
SEED = 998


def main():
    import gymnasium
    import stable_baselines3
    import torch
    from stable_baselines3 import PPO
    params = reward_params(load_env_inputs(EnvConfig()))
    env = InsurancePricingEnv(params, EnvConfig(), EnvSettings(mode="train"))
    env.reset(seed=SEED)
    t0, steps = time.perf_counter(), 0
    for _ in range(1_000):
        done = False
        while not done:
            _, _, done, _, _ = env.step(np.zeros(1, dtype=np.float32))
            steps += 1
        env.reset()
    env_rate = steps / (time.perf_counter() - t0)
    model = PPO("MlpPolicy", make_env(params), seed=SEED, gamma=params.gamma, verbose=0, device="cpu")
    assert model.gamma == params.gamma, "PPO gamma differs from the shaping gamma (failure mode 11)"
    t0 = time.perf_counter()
    model.learn(total_timesteps=PPO_STEPS)
    ppo_s = time.perf_counter() - t0
    per_million_min = ppo_s / PPO_STEPS * 1e6 / 60
    row = {"machine": platform.node(), "processor": platform.processor() or platform.machine(),
           "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(), "python": platform.python_version(),
           "torch": torch.__version__, "stable_baselines3": stable_baselines3.__version__,
           "gymnasium": gymnasium.__version__, "numpy": np.__version__,
           "env_steps_per_s": round(env_rate, 1), "ppo_steps": PPO_STEPS, "ppo_seconds": round(ppo_s, 1),
           "minutes_per_million_steps": round(per_million_min, 1)}
    for m in (0.5, 1, 2):
        row[f"hours_12_runs_{m}M"] = round(RUNS * m * per_million_min / 60, 1)
    with open(REPO_ROOT / "results" / "tables" / "f1_timing.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    print("F1 training time (standard set-up: 1 environment, default threads, default PPO, gamma 0.99):")
    print(f"  machine: {row['processor']}, {row['cpu_count']} logical CPUs, torch threads {row['torch_threads']}")
    print(f"  environment alone: {env_rate:,.0f} steps/s")
    print(f"  PPO: {PPO_STEPS:,} steps in {ppo_s:.0f} s = {per_million_min:.1f} min per million steps")
    print("  12 runs (T-1): " + "; ".join(f"{m}M steps each = {row[f'hours_12_runs_{m}M']} h" for m in (0.5, 1, 2)))
    print("  written: results/tables/f1_timing.csv (measurement only; the budget is decided at training time)")
    print("F1 training time: DONE")


if __name__ == "__main__":
    main()
