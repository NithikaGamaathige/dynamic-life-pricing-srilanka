"""
B1 -- the run table for Phase 3b (protocol §13 and §20). The single source of truth for training.

    python src/agents/runs.py        (runs the B1 checks)

Each run is fully described by its row: configuration, environment settings, reward variant and
PPO seed. All runs: Male 40/20, issued 2019, N = 10,000, training mode (stop at ruin).

    run  label                     alpha  variant    lag  trend    signals  seed
    1-5  main                      0.6    main       1    central  both     1-5
    6    alpha 0.5                 0.5    main       1    central  both     6
    7    alpha 0.7                 0.7    main       1    central  both     7
    8    fairness x4               0.6    fairness   1    central  both     8
    9    solvency x4               0.6    solvency   1    central  both     9
    10   lag 2                     0.6    main       2    central  both     10
    11   random trend              0.6    main       1    random   both     11
    12   own-book signals only     0.6    main       1    central  own      12

PPO settings (A1): the stable-baselines3 2.8.0 defaults, written out explicitly so that a change of
library default can never change a run silently; gamma = 0.99 = the reward's gamma (failure mode
11); CPU; default threading (C5-a); no VecNormalize.
Budget constants (A2): checkpoints every 102,400 steps (50 rollouts of 2,048), cap 2,048,000,
floor 512,000, extension above 1,536,000 to 4,096,000; validation on 1,000 training-generator books
with book seeds (20261105, 3, 100, j).

Checks: 12 unique runs with seeds 1-12 (never 998 or 999); the five main runs differ only in seed;
each row builds an environment of the right configuration, settings and reward variant, in training
mode; the explicit PPO settings equal the library's defaults; the budget constants are whole
rollouts; the frozen environment matches models/environment_spec.json.
"""

import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
from inputs import EnvConfig, load_env_inputs
from insurance_env import EnvSettings, InsurancePricingEnv, make_env
from reward_config import GAMMA, reward_params

# ---------------------------------------------------------------- A1: PPO settings (explicit)
POLICY = "MlpPolicy"
PPO_KWARGS = {"learning_rate": 3e-4, "n_steps": 2048, "batch_size": 64, "n_epochs": 10, "gamma": GAMMA,
              "gae_lambda": 0.95, "clip_range": 0.2, "clip_range_vf": None, "normalize_advantage": True,
              "ent_coef": 0.0, "vf_coef": 0.5, "max_grad_norm": 0.5, "use_sde": False, "target_kl": None,
              "policy_kwargs": None, "device": "cpu"}
ROLLOUT = PPO_KWARGS["n_steps"]

# ---------------------------------------------------------------- A2: budget constants
CHECKPOINT_EVERY = 50 * ROLLOUT          # 102,400
CAP = 20 * CHECKPOINT_EVERY              # 2,048,000
EXTENDED_CAP = 40 * CHECKPOINT_EVERY     # 4,096,000
FLOOR = 5 * CHECKPOINT_EVERY             # 512,000
EXTENSION_ABOVE = 15 * CHECKPOINT_EVERY  # 1,536,000
SE_MULTIPLE = 2.0
VALIDATION_BOOKS = 1_000
VALIDATION_CHECK = 100                   # book seeds (20261105, 3, 100, j)
RESERVED_SEEDS = (998, 999)              # F1 timing, F3 plumbing


@dataclass(frozen=True)
class Run:
    run: int
    label: str
    alpha: float
    variant: str
    lag: int
    trend: str
    signals: str
    seed: int

    def config(self):
        return EnvConfig(sex="Male", x=40, n=20, alpha=self.alpha)

    def settings(self):
        return EnvSettings(mode="train", lag=self.lag, trend=self.trend, signals=self.signals)

    def reward(self, stop_at_ruin=True):
        return reward_params(load_env_inputs(self.config()), self.variant, stop_at_ruin=stop_at_ruin)

    def make_env(self):
        """The training environment (Monitor-wrapped), exactly as Phase 3 defined it."""
        return make_env(self.reward(), self.config(), self.settings())

    def name(self):
        return f"run_{self.run:02d}"


RUNS = {r.run: r for r in [
    *(Run(k, "main", 0.6, "main", 1, "central", "both", k) for k in range(1, 6)),
    Run(6, "alpha 0.5", 0.5, "main", 1, "central", "both", 6),
    Run(7, "alpha 0.7", 0.7, "main", 1, "central", "both", 7),
    Run(8, "fairness x4", 0.6, "fairness", 1, "central", "both", 8),
    Run(9, "solvency x4", 0.6, "solvency", 1, "central", "both", 9),
    Run(10, "lag 2", 0.6, "main", 2, "central", "both", 10),
    Run(11, "random trend", 0.6, "main", 1, "random", "both", 11),
    Run(12, "own-book signals only", 0.6, "main", 1, "central", "own", 12),
]}


def get_run(run_id):
    if run_id not in RUNS:
        raise ValueError(f"run {run_id} is not in the run table (1-12)")
    return RUNS[run_id]


def check_b1():
    import inspect
    from freeze_environment import check_environment_spec
    from stable_baselines3 import PPO
    check_environment_spec()
    assert sorted(RUNS) == list(range(1, 13)), "runs must be 1-12"
    seeds = [r.seed for r in RUNS.values()]
    assert len(set(seeds)) == 12 and all(s == r for r, s in zip(sorted(RUNS), seeds))
    assert not set(seeds) & set(RESERVED_SEEDS)
    base = {k: v for k, v in asdict(RUNS[1]).items() if k not in ("run", "seed")}
    for k in range(2, 6):
        assert {k2: v for k2, v in asdict(RUNS[k]).items() if k2 not in ("run", "seed")} == base, "main runs differ"
    # each non-main run differs from the main run in exactly one field (what it is meant to vary)
    for k in range(6, 13):
        diff = [f for f, v in asdict(RUNS[k]).items() if f not in ("run", "seed", "label") and v != base[f]]
        assert len(diff) == 1, f"run {k} differs from main in {diff}"
    for r in RUNS.values():
        env = r.make_env()
        inner = env.unwrapped
        assert isinstance(inner, InsurancePricingEnv)
        assert inner.config == r.config() and inner.settings == r.settings() and inner.settings.mode == "train"
        assert inner.params == r.reward() and inner.params.stop_at_ruin and inner.params.gamma == GAMMA
    sig = inspect.signature(PPO.__init__).parameters
    for k, v in PPO_KWARGS.items():
        if k != "device":
            assert sig[k].default == v, f"PPO default for {k} is {sig[k].default!r}, run table has {v!r}"
    assert CAP % ROLLOUT == 0 and CHECKPOINT_EVERY % ROLLOUT == 0 and FLOOR % CHECKPOINT_EVERY == 0
    assert (CAP, FLOOR, EXTENSION_ABOVE, EXTENDED_CAP) == (2_048_000, 512_000, 1_536_000, 4_096_000)


def main():
    check_b1()
    print("B1 run table:")
    print("  run  label                   alpha  variant   lag  trend    signals  seed")
    for r in RUNS.values():
        print(f"  {r.run:>3}  {r.label:<22}  {r.alpha:.1f}    {r.variant:<9} {r.lag}    {r.trend:<8} {r.signals:<8} {r.seed}")
    print("  seeds 1-12 (998, 999 reserved); main runs differ only in seed; every other run in exactly one setting")
    print("  every row builds its training environment (config, settings, reward variant, stop at ruin, gamma 0.99)")
    print(f"  PPO settings = stable-baselines3 defaults (written out); checkpoints every {CHECKPOINT_EVERY:,} steps, "
          f"cap {CAP:,}, floor {FLOOR:,}")
    print("  frozen environment matches models/environment_spec.json")
    print("B1 run table: PASS")


if __name__ == "__main__":
    main()
