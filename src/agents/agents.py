"""
Loading the trained Phase 3b agents (protocol §20). The only way later code should get an agent.

    from agents import load_agent
    model, run = load_agent(1)

BUDGET = 716,800 steps (recorded at C3, 6 Nov 2026). Run 1's agent is its checkpoint at B
(models/agents/run_01_checkpoints/step_0716800.zip); runs 2-12 are models/agents/run_XX.zip.
Before loading, the file's SHA-256 is checked against the fingerprint the training script wrote in
run_XX_meta.json, and the metadata must show the frozen environment and the budget. Once the agents
are frozen (Phase 3b F1, models/agents_spec.json), every load is also checked against that spec, and
any difference is refused; Phase 4 and SHAP code should call require_spec=True.
"""

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
sys.path.insert(0, str(REPO_ROOT / "src" / "agents"))
from runs import CAP, get_run

BUDGET = 716_800
AGENT_DIR = REPO_ROOT / "models" / "agents"
AGENTS_SPEC = REPO_ROOT / "models" / "agents_spec.json"


def agent_file(run_id, agent_dir=AGENT_DIR):
    run = get_run(run_id)
    if run_id == 1:
        return Path(agent_dir) / "run_01_checkpoints" / f"step_{BUDGET:07d}.zip"
    return Path(agent_dir) / f"{run.name()}.zip"


def check_agent(run_id, agent_dir=AGENT_DIR, spec_path=None):
    """Checks one agent's file and metadata; returns (path, meta)."""
    run = get_run(run_id)
    meta = json.loads((Path(agent_dir) / f"{run.name()}_meta.json").read_text(encoding="utf-8"))
    path = agent_file(run_id, agent_dir)
    fp = hashlib.sha256(path.read_bytes()).hexdigest()
    if run_id == 1:
        want, steps_ok = meta["checkpoints"].get(path.name), meta["steps"] == CAP
    else:
        want, steps_ok = meta["model_sha256"], meta["steps"] == BUDGET
    if fp != want:
        raise RuntimeError(f"{path.name}: fingerprint differs from {run.name()}_meta.json")
    if not steps_ok:
        raise RuntimeError(f"{run.name()}: trained {meta['steps']:,} steps, not the protocol's budget")
    if meta["run"]["seed"] != run.seed or meta["run"]["variant"] != run.variant or meta["run"]["alpha"] != run.alpha:
        raise RuntimeError(f"{run.name()}: metadata does not match the run table")
    spec = Path(spec_path) if spec_path else REPO_ROOT / "models" / "environment_spec.json"
    raw = spec.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    variants = {hashlib.sha256(v).hexdigest() for v in (raw, lf, lf.replace(b"\n", b"\r\n"))}
    if meta["environment_spec_sha256"] not in variants:           # line endings may differ after a git checkout
        raise RuntimeError(f"{run.name()}: trained on a different environment spec")
    return path, meta


def check_agents_spec(run_id, agent_dir=AGENT_DIR, spec_path=AGENTS_SPEC):
    """Checks one agent against the frozen agents spec (and its metadata); returns its path."""
    run = get_run(run_id)
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    entry = spec["agents"].get(run.name())
    if entry is None or spec.get("budget_steps") != BUDGET:
        raise RuntimeError(f"{run.name()}: not in models/agents_spec.json, or a different budget")
    path, _ = check_agent(run_id, agent_dir)
    meta = Path(agent_dir) / entry["meta"]
    if path.relative_to(Path(agent_dir)).as_posix() != entry["agent"]:
        raise RuntimeError(f"{run.name()}: agent file differs from the spec")
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["agent_sha256"]:
        raise RuntimeError(f"{run.name()}: agent fingerprint differs from models/agents_spec.json")
    if hashlib.sha256(meta.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != entry["meta_sha256"]:
        raise RuntimeError(f"{run.name()}: metadata differs from models/agents_spec.json")
    return path


def load_agent(run_id, agent_dir=AGENT_DIR, require_spec=False, spec_path=AGENTS_SPEC):
    """The agent of one run, checked against its metadata and, once frozen, the agents spec."""
    from stable_baselines3 import PPO
    if Path(spec_path).exists():
        path = check_agents_spec(run_id, agent_dir, spec_path)
    elif require_spec:
        raise RuntimeError("models/agents_spec.json is missing: the agents are not frozen")
    else:
        path, _ = check_agent(run_id, agent_dir)
    return PPO.load(path, device="cpu"), get_run(run_id)
