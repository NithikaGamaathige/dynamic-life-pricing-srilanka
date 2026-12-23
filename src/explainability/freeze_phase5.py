"""
Phase 5 B6 -- the code freeze: models/explainability_spec.json, checked before every sweep, input swap or SHAP
value on a trained agent (docs/explainability_protocol.md §8, rule 1).

    python src/explainability/freeze_phase5.py --test      self-check, writes nothing (seconds)
    python src/explainability/freeze_phase5.py --write     THE FREEZE: writes the spec once
    python src/explainability/freeze_phase5.py --check     verifies the spec

The spec records the SHA-256 fingerprints (line endings normalised for text) of every Phase 5 script listed in
CODE, the prediction note, the state set, the training-type decisions and ranges, the coverage table, the reference
groups, the earlier freezes, and the package versions (shap included). The check also runs the Phase 4 freeze
check, which covers the scenarios, the environment and the agents' spec.
Not fingerprinted: the protocol (step notes are added to it; its rules are fixed by the tag
phase5-protocol-locked and dated amendments), and later scripts that only draw figures from saved tables.

--write refuses unless: no spec exists; no sweep, macro, SHAP, example or J16 result exists; the protocol holds
amendment 1 and the B5 notes; the tag phase5-protocol-locked exists; git shows nothing uncommitted; and
the Phase 4 freeze checks. It records the commit it was written on and never overwrites.
"""

import argparse
import datetime
import hashlib
import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import policy_fn                                                          # sets threads and import paths first

from guard import SPEC
from state_set import REPO_ROOT

if str(REPO_ROOT / "src" / "stress_tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "stress_tests"))

CODE = ["__init__", "policy_fn", "state_set", "training_range", "reference_groups", "guard", "sweeps", "macro_test",
        "macro_blind", "shap_values", "shap_analysis", "examples", "j16_test", "freeze_phase5"]
FILES = ([f"src/explainability/{c}.py" for c in CODE] + ["docs/phase5_prediction_note.md"]
         + [f"results/explainability/p5_{n}.npz" for n in (
             "states_main", "states_run12", "training_states", "reference_main", "reference_training",
             "reference_run12")]
         + [f"results/tables/p5_{n}.csv" for n in (
             "state_counts", "replay_check", "training_range", "coverage", "reference_groups")]
         + ["models/environment_spec.json", "models/agents_spec.json", "models/stress_test_spec.json",
            "results/phase4_manifest.sha256"])
RESULTS = ["results/tables/p5_sweep*", "results/tables/p5_h3*", "results/tables/p5_macro*", "results/tables/p5_shap*",
           "results/tables/p5_examples*", "results/tables/p5_j16*", "results/explainability/p5_sweeps*",
           "results/explainability/shap/*", "results/explainability/macro_blind/*"]
PACKAGES = ["numpy", "scipy", "gymnasium", "stable_baselines3", "torch", "shap"]


def fp(path):
    raw = Path(path).read_bytes()
    return hashlib.sha256(raw if str(path).endswith(".npz") else raw.replace(b"\r\n", b"\n")).hexdigest()


def compute(root=REPO_ROOT):
    root = Path(root)
    missing = [f for f in FILES if not (root / f).exists()]
    if missing:
        raise RuntimeError(f"missing: {', '.join(missing)}")
    return {"files": {f: fp(root / f) for f in FILES},
            "packages": {p: importlib.import_module(p).__version__ for p in PACKAGES}}


def differences(spec, now):
    diff = [f"changed: {f}" for f, h in spec["files"].items() if now["files"].get(f) != h]
    diff += [f"not in the spec: {f}" for f in now["files"] if f not in spec["files"]]
    return diff + [f"package {p} {v} -> {now['packages'].get(p)}" for p, v in spec["packages"].items()
                   if now["packages"].get(p) != v]


def check_phase5_spec(root=REPO_ROOT, spec_path=SPEC, phase4=True):
    if not Path(spec_path).exists():
        raise RuntimeError("models/explainability_spec.json is missing: the Phase 5 code is not frozen")
    diff = differences(json.loads(Path(spec_path).read_text(encoding="utf-8")), compute(root))
    if diff:
        raise RuntimeError("Phase 5 differs from its freeze (models/explainability_spec.json): " + "; ".join(diff))
    if phase4:
        from freeze_stress_tests import check_stress_spec
        check_stress_spec()


def results_present(root=REPO_ROOT):
    return sorted(p.relative_to(root).as_posix() for r in RESULTS for p in Path(root).glob(r))


def protocol_ready(text):
    return [n for n in ("**Amendment 1 (", "**B5, part 1,", "**B5, part 2,") if n not in text]


def git(*args):
    try:
        r = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError(f"git {' '.join(args)} failed ({e}); run this from Git Bash in the repository") from None
    return r.stdout.strip()


def write():
    print("B6: freezing the Phase 5 code")
    if SPEC.exists():
        raise RuntimeError(f"{SPEC.name} already exists: it is never overwritten (a change needs a dated amendment)")
    found = results_present()
    if found:
        raise RuntimeError(f"Phase 5 results already exist, first: {found[0]}")
    missing = protocol_ready((REPO_ROOT / "docs" / "explainability_protocol.md").read_text(encoding="utf-8"))
    if missing:
        raise RuntimeError(f"the protocol does not hold: {', '.join(missing)}")
    if "phase5-protocol-locked" not in git("tag").split():
        raise RuntimeError("the tag phase5-protocol-locked is missing")
    dirty = git("status", "--porcelain")
    if dirty:
        raise RuntimeError(f"git shows uncommitted changes:\n{dirty}")
    print("  no Phase 5 result exists; the protocol holds amendment 1 and the B5 notes; everything is committed")
    from freeze_stress_tests import check_stress_spec
    check_stress_spec()
    print("  the Phase 4 freeze (scenarios, environment, agents' spec, packages) checks")
    spec = {"frozen_on": datetime.date.today().isoformat(), "commit_before_freeze": git("rev-parse", "HEAD"),
            "note": "Phase 5 B6: every sweep, macro test and SHAP value must come from exactly these files. Do not "
                    "edit; a change needs a dated amendment (docs/explainability_protocol.md, section 11).",
            **compute()}
    SPEC.write_bytes((json.dumps(spec, indent=2) + "\n").encode("utf-8"))
    check_phase5_spec(phase4=False)
    print(f"  written: models/{SPEC.name} ({len(spec['files'])} files, {len(spec['packages'])} packages)")
    print("B6 freeze: PASS (commit it and tag phase5-code-frozen before any --go)")


def test():
    now = compute()
    with tempfile.TemporaryDirectory() as tmp:
        root, spec_path = Path(tmp) / "repo", Path(tmp) / "spec.json"
        for f in FILES:
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_bytes((REPO_ROOT / f).read_bytes())
        try:
            check_phase5_spec(root, spec_path, phase4=False)
            raise AssertionError("a missing spec was NOT refused")
        except RuntimeError:
            pass
        spec_path.write_text(json.dumps(now), encoding="utf-8")
        check_phase5_spec(root, spec_path, phase4=False)

        def refused(f, change):
            old = (root / f).read_bytes()
            (root / f).write_bytes(change(old))
            try:
                check_phase5_spec(root, spec_path, phase4=False)
                return False
            except RuntimeError:
                return True
            finally:
                (root / f).write_bytes(old)
        code = "src/explainability/sweeps.py"
        assert refused(code, lambda b: b.replace(b"TOL, RESPONSE, EPS = 0.01", b"TOL, RESPONSE, EPS = 0.02"))
        assert refused("docs/phase5_prediction_note.md", lambda b: b + b"x")
        assert refused("results/explainability/p5_reference_main.npz", lambda b: b[:-1] + bytes([b[-1] ^ 1]))
        crlf = lambda b: b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        assert not refused(code, crlf) and not refused("docs/phase5_prediction_note.md", crlf)
        (root / FILES[-1]).unlink()
        try:
            check_phase5_spec(root, spec_path, phase4=False)
            raise AssertionError("a missing file was NOT refused")
        except RuntimeError:
            pass
        assert not results_present(root)
        (root / "results" / "tables" / "p5_h3_verdict.csv").write_text("x", encoding="utf-8")
        assert results_present(root) == ["results/tables/p5_h3_verdict.csv"]
    assert differences({**now, "packages": {**now["packages"], "shap": "0.1"}}, now) == [
        f"package shap 0.1 -> {now['packages']['shap']}"]
    assert protocol_ready("**Amendment 1 (x) **B5, part 1, y") == ["**B5, part 2,"]
    print("B6 checks (in a temporary folder; nothing is written in the repository):")
    print("  refused: a missing spec or file, a changed line of code, prediction note or reference group, another "
          "package version")
    print("  line endings are ignored; an existing Phase 5 result is noticed")
    print("B6 test: PASS")


def main():
    p = argparse.ArgumentParser(description="Phase 5 B6: code freeze")
    g = p.add_mutually_exclusive_group(required=True)
    for k in ("test", "write", "check"):
        g.add_argument(f"--{k}", action="store_true")
    a = p.parse_args()
    if a.check:
        check_phase5_spec()
        print("B6 check: PASS (code, inputs, earlier freezes and packages match the spec)")
    else:
        test() if a.test else write()


if __name__ == "__main__":
    main()
