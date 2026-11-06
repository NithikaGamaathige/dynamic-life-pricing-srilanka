"""
B2 -- train one run of the Phase 3b run table (protocol §20), in the standard set-up (C5-a).

    python src/agents/train_agent.py --run 1 --steps 2048000 --checkpoints      (run 1, Stage C)
    python src/agents/train_agent.py --run 2 --steps <B>                         (runs 2-12, Stage D)

What it does, in order:
  1. refuses to run unless the frozen environment matches models/environment_spec.json (F4);
  2. refuses a step count that is not a whole number of rollouts (2,048), and refuses to overwrite an
     existing model (a deliberate retrain means deleting the old files first, with a reason);
  3. builds the run's training environment from the run table (runs.py) and PPO with the explicit
     A1 settings and the run's seed; asserts PPO's gamma equals the reward's (failure mode 11);
  4. trains for exactly --steps steps; with --checkpoints, saves the agent after every 102,400 steps
     (after the update that ends each 50th rollout, so a checkpoint at step S is the agent a run of S
     steps would give);
  5. saves models/agents/run_XX.zip and run_XX_meta.json: the run row, steps, PPO settings, seed,
     package versions, thread count, the environment-spec fingerprint, fingerprints of the model and
     every checkpoint, start and end time. TensorBoard logs go to logs/agents/ (not in git).
An interrupted run is restarted from the beginning (delete its partial files first).
"""

import argparse
import datetime
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
sys.path.insert(0, str(REPO_ROOT / "src" / "agents"))
from runs import CHECKPOINT_EVERY, POLICY, PPO_KWARGS, ROLLOUT, get_run

AGENT_DIR = REPO_ROOT / "models" / "agents"
LOG_DIR = REPO_ROOT / "logs" / "agents"
SPEC_PATH = REPO_ROOT / "models" / "environment_spec.json"


def file_fp(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkpoint_name(steps):
    return f"step_{steps:07d}.zip"


def make_checkpoint_callback(folder, every):
    from stable_baselines3.common.callbacks import BaseCallback

    class AfterUpdateCheckpoint(BaseCallback):
        """Saves the model at the START of a rollout whose step count is a multiple of `every`: the
        update for all earlier rollouts has then been applied, and nothing of the next one has."""

        def __init__(self):
            super().__init__()
            self.saved = []

        def _on_rollout_start(self):
            t = self.model.num_timesteps
            if t > 0 and t % every == 0 and t not in self.saved:
                self.model.save(folder / checkpoint_name(t))
                self.saved.append(t)

        def _on_step(self):
            return True

    return AfterUpdateCheckpoint()


def train(run_id, steps, checkpoints=False, agent_dir=AGENT_DIR, log_dir=LOG_DIR, checkpoint_every=CHECKPOINT_EVERY,
          spec_path=SPEC_PATH, tensorboard=True):
    import gymnasium
    import numpy as np
    import stable_baselines3
    import torch
    from freeze_environment import check_environment_spec
    from stable_baselines3 import PPO
    check_environment_spec(spec_path=spec_path)
    run = get_run(run_id)
    if steps <= 0 or steps % ROLLOUT != 0:
        raise ValueError(f"--steps must be a positive multiple of {ROLLOUT} (whole rollouts), got {steps}")
    if checkpoints and (checkpoint_every % ROLLOUT != 0 or steps % checkpoint_every != 0):
        raise ValueError(f"with checkpoints, --steps must be a multiple of {checkpoint_every}")
    agent_dir = Path(agent_dir)
    model_path, meta_path = agent_dir / f"{run.name()}.zip", agent_dir / f"{run.name()}_meta.json"
    ck_dir = agent_dir / f"{run.name()}_checkpoints"
    existing = [p for p in (model_path, meta_path, ck_dir) if p.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite: " + ", ".join(str(p) for p in existing)
                              + " (delete deliberately, and record why, to retrain)")
    agent_dir.mkdir(parents=True, exist_ok=True)
    if checkpoints:
        ck_dir.mkdir()
    env = run.make_env()
    model = PPO(POLICY, env, seed=run.seed, verbose=0,
                tensorboard_log=str(log_dir) if tensorboard else None, **PPO_KWARGS)
    reward = env.unwrapped.params
    assert model.gamma == reward.gamma, "PPO gamma differs from the reward gamma (failure mode 11)"
    for k, v in PPO_KWARGS.items():                     # the settings actually in force
        if k not in ("policy_kwargs", "device", "learning_rate", "clip_range"):
            assert getattr(model, k) == v, f"PPO {k} = {getattr(model, k)!r}, expected {v!r}"
    assert model.learning_rate == PPO_KWARGS["learning_rate"] and model.clip_range(1.0) == PPO_KWARGS["clip_range"]
    assert model.policy_kwargs == {} and str(model.device) == "cpu"
    start, t0 = datetime.datetime.now().isoformat(timespec="seconds"), time.time()
    cb = make_checkpoint_callback(ck_dir, checkpoint_every) if checkpoints else None
    model.learn(total_timesteps=steps, callback=cb, tb_log_name=run.name(), progress_bar=False)
    assert model.num_timesteps == steps, f"trained {model.num_timesteps} steps, not {steps}"
    model.save(model_path)
    if checkpoints:                                       # the final checkpoint is the model at `steps`
        model.save(ck_dir / checkpoint_name(steps))
    seconds = time.time() - t0
    ck = {}
    if checkpoints:
        expected = list(range(checkpoint_every, steps + 1, checkpoint_every))
        found = sorted(int(p.stem.split("_")[1]) for p in ck_dir.glob("step_*.zip"))
        assert found == expected, f"checkpoints {found} != {expected}"
        ck = {checkpoint_name(s): file_fp(ck_dir / checkpoint_name(s)) for s in expected}
    meta = {"run": {**run.__dict__}, "steps": steps, "checkpoint_every": checkpoint_every if checkpoints else None,
            "policy": POLICY, "ppo_kwargs": {k: (repr(v) if not isinstance(v, (int, float, str, bool, type(None))) else v)
                                             for k, v in PPO_KWARGS.items()},
            "reward": {"lam_fair": reward.lam_fair, "lam_smooth": reward.lam_smooth, "c_ruin": reward.c_ruin,
                       "phi": repr(reward.phi), "gamma": reward.gamma, "stop_at_ruin": reward.stop_at_ruin},
            "environment_spec_sha256": file_fp(spec_path), "model_sha256": file_fp(model_path), "checkpoints": ck,
            "episodes": len(env.get_episode_rewards()), "start": start,
            "end": datetime.datetime.now().isoformat(timespec="seconds"), "seconds": round(seconds, 1),
            "machine": platform.node(), "processor": platform.processor() or platform.machine(),
            "torch_threads": torch.get_num_threads(),
            "packages": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                         "stable_baselines3": stable_baselines3.__version__, "gymnasium": gymnasium.__version__}}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return model_path, meta_path, meta


def main():
    ap = argparse.ArgumentParser(description="Train one Phase 3b run (protocol §20).")
    ap.add_argument("--run", type=int, required=True, help="run number 1-12 (runs.py)")
    ap.add_argument("--steps", type=int, required=True, help="training steps (a multiple of 2,048)")
    ap.add_argument("--checkpoints", action="store_true", help="save a checkpoint every 102,400 steps (run 1)")
    a = ap.parse_args()
    run = get_run(a.run)
    print(f"Training {run.name()} ({run.label}, alpha {run.alpha}, variant {run.variant}, lag {run.lag}, "
          f"trend {run.trend}, signals {run.signals}, seed {run.seed}) for {a.steps:,} steps"
          + (" with checkpoints" if a.checkpoints else "") + " ...", flush=True)
    model_path, meta_path, meta = train(a.run, a.steps, a.checkpoints)
    print(f"  done in {meta['seconds'] / 60:.1f} min ({meta['episodes']:,} episodes); torch threads {meta['torch_threads']}")
    print(f"  saved: {model_path.relative_to(REPO_ROOT).as_posix()} and {meta_path.relative_to(REPO_ROOT).as_posix()}"
          + (f" and {len(meta['checkpoints'])} checkpoints" if meta["checkpoints"] else ""))
    print(f"Training {run.name()}: DONE")


if __name__ == "__main__":
    main()
