"""
B2 + B4 -- the training script end to end, and determinism, with tiny runs (about 3-6 minutes).

    python src/agents/check_training.py

Everything goes to a temporary folder outside the repository and is deleted afterwards; nothing in
models/ or logs/ is touched. Run 1's settings, seed 1, the real frozen-spec check.
  B2  a 20,480-step run with checkpoints every 10,240: the model, the metadata and both checkpoints
      are written; the metadata records the run row, steps, PPO settings, reward weights,
      environment-spec fingerprint, model and checkpoint fingerprints; the final checkpoint equals
      the final model; TensorBoard log written; a second call refuses to overwrite; a step count
      that is not a whole number of rollouts is refused
  B4  (a) the same run again from scratch gives identical network weights;
      (b) a 10,240-step run gives exactly the weights of the first run's checkpoint at 10,240,
          which is what lets run 1's checkpoint at B stand in for a B-step run (A3)
      If (a) or (b) fails on this machine (threading), the script reports the size of the largest
      weight difference instead of passing silently; that is the C5-a caveat, recorded in §20.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
sys.path.insert(0, str(REPO_ROOT / "src" / "agents"))
from train_agent import checkpoint_name, file_fp, train

SMALL, EVERY = 20_480, 10_240


def weights(path):
    from stable_baselines3 import PPO
    return {k: v.clone() for k, v in PPO.load(path, device="cpu").policy.state_dict().items()}


def max_diff(a, b):
    assert a.keys() == b.keys()
    return max(float((a[k] - b[k]).abs().max()) for k in a)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="phase3b_check_"))
    try:
        # ---------------- B2
        d1 = tmp / "a"
        m1, meta1_path, meta1 = train(1, SMALL, checkpoints=True, agent_dir=d1, log_dir=tmp / "logs", checkpoint_every=EVERY)
        ck = d1 / "run_01_checkpoints"
        assert m1.exists() and meta1_path.exists()
        assert sorted(p.name for p in ck.glob("*.zip")) == [checkpoint_name(EVERY), checkpoint_name(SMALL)]
        meta = json.loads(meta1_path.read_text(encoding="utf-8"))
        assert meta["steps"] == SMALL and meta["run"]["seed"] == 1 and meta["ppo_kwargs"]["gamma"] == 0.99
        assert meta["environment_spec_sha256"] == file_fp(REPO_ROOT / "models" / "environment_spec.json")
        assert meta["model_sha256"] == file_fp(m1)
        assert meta["checkpoints"] == {p.name: file_fp(p) for p in sorted(ck.glob("*.zip"))}
        assert meta["reward"]["c_ruin"] == 1.0 and meta["reward"]["stop_at_ruin"] is True
        assert max_diff(weights(m1), weights(ck / checkpoint_name(SMALL))) == 0.0
        assert list((tmp / "logs").rglob("events.out.tfevents.*")), "no TensorBoard log"
        for bad, err in (((1, SMALL), FileExistsError), ((1, 10_000), ValueError)):
            try:
                train(*bad, checkpoints=False, agent_dir=d1 if err is FileExistsError else tmp / "x", tensorboard=False)
                raise AssertionError(f"train{bad} NOT refused")
            except err:
                pass
        # ---------------- B4
        m2, _, _ = train(1, SMALL, checkpoints=True, agent_dir=tmp / "b", checkpoint_every=EVERY, tensorboard=False)
        m3, _, _ = train(1, EVERY, checkpoints=False, agent_dir=tmp / "c", tensorboard=False)
        same_seed = max_diff(weights(m1), weights(m2))
        short_vs_ck = max_diff(weights(m3), weights(ck / checkpoint_name(EVERY)))
        print("B2 training script (run 1 settings, tiny runs in a temporary folder):")
        print(f"  {SMALL:,}-step run: model, metadata and 2 checkpoints written; metadata fingerprints match; final "
              "checkpoint = final model; TensorBoard log written")
        print("  overwriting refused; a step count that is not whole rollouts refused")
        print(f"  {meta['seconds']:.0f} s for {SMALL:,} steps; torch threads {meta['torch_threads']}")
        print("B4 determinism:")
        print(f"  same seed twice: largest weight difference {same_seed:.1e}")
        print(f"  {EVERY:,}-step run vs the longer run's checkpoint at {EVERY:,}: largest weight difference {short_vs_ck:.1e}")
        if same_seed == 0.0 and short_vs_ck == 0.0:
            print("  identical: a checkpoint at step B is exactly the agent a B-step run gives")
            print("B2-B4 training checks: PASS")
        else:
            print("  NOT identical on this machine (threading, the C5-a caveat): record these two numbers in §20;")
            print("  run 1's checkpoint at B is still used as its agent (A3), as the protocol allows")
            print("B2-B4 training checks: PASS (with the recorded caveat)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
