"""
Phase 3b F1 -- freeze the trained agents: models/agents_spec.json, checked whenever an agent is loaded.

    python src/agents/freeze_agents.py        (first run: writes the spec; later: verifies it)

The spec records, for each of the 12 runs: the agent file and its SHA-256 (run 1: the checkpoint at
B), the run's metadata file and its fingerprint (line endings normalised), and the run row; plus the
fingerprints of run 1's cap model and all 20 checkpoints, the budget B, the environment-spec
fingerprint and the package versions. agents.load_agent refuses any agent that does not match it,
just as static_premium refuses a changed baseline and check_environment_spec a changed environment.
The spec is never overwritten by this script: a deliberate change means deleting it, re-freezing,
and a dated amendment (§17).
Check: every agent passes the metadata checks first; then a copy of the agents folder with one
changed byte in one model, a missing model and a changed spec entry are each refused.
"""

import datetime
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
sys.path.insert(0, str(REPO_ROOT / "src" / "agents"))
from agents import AGENT_DIR, AGENTS_SPEC, BUDGET, agent_file, check_agent, check_agents_spec
from runs import CAP, CHECKPOINT_EVERY, RUNS


def fp(path, text=False):
    data = Path(path).read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if text else data).hexdigest()


def compute_spec(agent_dir=AGENT_DIR):
    import gymnasium
    import numpy as np
    import stable_baselines3
    import torch
    agent_dir = Path(agent_dir)
    agents = {}
    for run in RUNS.values():
        path, meta = check_agent(run.run, agent_dir)          # metadata, budget, run row, environment
        agents[run.name()] = {"agent": path.relative_to(agent_dir).as_posix(), "agent_sha256": fp(path),
                              "meta": f"{run.name()}_meta.json",
                              "meta_sha256": fp(agent_dir / f"{run.name()}_meta.json", text=True),
                              "run": {k: v for k, v in run.__dict__.items()}}
    ck_dir = agent_dir / "run_01_checkpoints"
    run1 = {"cap_model": "run_01.zip", "cap_model_sha256": fp(agent_dir / "run_01.zip"),
            "checkpoints": {p.name: fp(p) for p in sorted(ck_dir.glob("step_*.zip"))}}
    assert len(run1["checkpoints"]) == CAP // CHECKPOINT_EVERY, "run 1 checkpoints incomplete"
    return {"budget_steps": BUDGET, "agents": agents, "run_01": run1,
            "environment_spec_sha256": fp(REPO_ROOT / "models" / "environment_spec.json", text=True),
            "packages": {"numpy": np.__version__, "torch": torch.__version__,
                         "stable_baselines3": stable_baselines3.__version__, "gymnasium": gymnasium.__version__}}


def self_check(spec):
    tmp = Path(tempfile.mkdtemp(prefix="agents_spec_check_"))
    caught = []
    try:
        copy = tmp / "agents"
        shutil.copytree(AGENT_DIR, copy)
        sp = tmp / "agents_spec.json"
        sp.write_text(json.dumps(spec), encoding="utf-8")
        check_agents_spec(3, copy, sp)                       # an exact copy passes
        target = copy / "run_03.zip"
        good = target.read_bytes()
        b = bytearray(good); b[len(b) // 2] ^= 1
        target.write_bytes(bytes(b))
        try:
            check_agents_spec(3, copy, sp); raise AssertionError("changed model NOT refused")
        except RuntimeError:
            caught.append("changed model")
        target.write_bytes(good)
        target.unlink()
        try:
            check_agents_spec(3, copy, sp); raise AssertionError("missing model NOT refused")
        except (RuntimeError, FileNotFoundError):
            caught.append("missing model")
        shutil.copy(AGENT_DIR / "run_03.zip", target)
        bad = json.loads(json.dumps(spec)); bad["agents"]["run_07"]["agent_sha256"] = "0" * 64
        sp.write_text(json.dumps(bad), encoding="utf-8")
        try:
            check_agents_spec(7, copy, sp); raise AssertionError("changed spec entry NOT refused")
        except RuntimeError:
            caught.append("changed spec entry")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return caught


def main():
    if AGENTS_SPEC.exists():
        spec = json.loads(AGENTS_SPEC.read_text(encoding="utf-8"))
        current = compute_spec()
        diff = [k for k in ("budget_steps", "agents", "run_01", "environment_spec_sha256", "packages") if spec.get(k) != current[k]]
        if diff:
            sys.exit("agents differ from models/agents_spec.json: " + ", ".join(diff))
        action = "verified"
    else:
        spec = {"frozen_on": datetime.date.today().isoformat(),
                "note": "Phase 3b F1: the trained agents every Phase 4 and SHAP result must come from. Do not edit; "
                        "a change needs a dated amendment (docs/environment_protocol.md §17).", **compute_spec()}
        AGENTS_SPEC.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        action = "written and verified"
    for run in RUNS.values():
        check_agents_spec(run.run)
    caught = self_check(spec)
    print("Phase 3b F1 agents spec:")
    print(f"  models/agents_spec.json {action} (frozen on {spec['frozen_on']}; fingerprint {fp(AGENTS_SPEC, text=True)[:12]}...)")
    print(f"  12 agents (run 1 = its checkpoint at B = {spec['budget_steps']:,}), their metadata, run 1's cap model and "
          f"{len(spec['run_01']['checkpoints'])} checkpoints; environment spec {spec['environment_spec_sha256'][:12]}...")
    print("  every agent loads through agents.load_agent with the spec check")
    print("  refused as it should: " + "; ".join(caught))
    print("Phase 3b F1 agents spec: PASS")


if __name__ == "__main__":
    main()
