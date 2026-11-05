"""
E1 -- scenario files: format, validation, fingerprint and replay (protocol §12, E1-a).

    python src/environment/scenarios.py        (runs the E1 checks)

A scenario is one JSON file in data/scenarios/. Phase 3 holds only three TOY scenarios, for testing;
the five stress scenarios are calibrated in Phase 4, not here (plan E1).

Format (every key required except theta_ins; unknown keys are refused):
    name                     the file's stem
    status                   free text, e.g. "toy (Phase 3 testing only)"
    seed_id                  integer, unique per scenario: evaluation books use the seed tuple
                             (20261105, 2, seed_id, j), so every policy sees the same books
    theta_pop                {calendar year: multiplier}; years not listed are 1.0; theta < 1 allowed
    theta_ins                optional, same form; default = theta_pop (no basis risk)
    trend                    "central", "random", or {"dk": {calendar year: k - k_2018}} for every
                             year of the term; "central" / "random" must match the environment's
                             trend setting (a mismatch is refused, not silently overridden)
    macro                    "generator" (the B4 block bootstrap, independent of everything else,
                             A5-a) or {calendar year: {gdp_growth_pct, ccpi_inflation_pct,
                             tbill_364d_pct, lkr_depreciation_pct}} for every year of the term
    extra_deaths_per_10000   {calendar year: catastrophe deaths per 10,000 policies issued} (E1-a);
                             scaled to the book (N / 10,000) and rounded to whole lives
    notes, sources           free text and a list of strings
Calendar years must lie in 2019-2038 (issue to the end of the longest supported term); years after
a policy's own term do not apply to it. Multipliers must be positive and finite.

Fingerprint: SHA-256 of the file with line endings normalised (the Phase 2 rule), returned with
every load and recorded in every evaluation output.
Guard (§12): the training generator never reads scenarios. The environment refuses a scenario in
training mode (Stage C), and the training-path modules (shocks, macro, mortality, claims) do not
refer to this module or to data/scenarios (checked here).

Protocol: docs/environment_protocol.md §12 and the Stage E notes.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
from macro import NAMES as MACRO_NAMES

SCENARIO_DIR = REPO_ROOT / "data" / "scenarios"
ISSUE_YEAR = 2019
LAST_YEAR = 2038                       # end of the longest supported term (Male 40/20)
REQUIRED = {"name", "status", "seed_id", "theta_pop", "trend", "macro", "extra_deaths_per_10000", "notes", "sources"}
OPTIONAL = {"theta_ins"}
TOY_SEED_IDS = range(900, 1000)        # toy scenarios; Phase 4 scenarios use other ids


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _years(d, what):
    if not isinstance(d, dict):
        raise ValueError(f"{what} must be a mapping of calendar year to value")
    out = {}
    for k, v in d.items():
        try:
            y = int(k)
        except (TypeError, ValueError):
            raise ValueError(f"{what}: year {k!r} is not an integer") from None
        if str(y) != str(k).strip():
            raise ValueError(f"{what}: year {k!r} is not a plain integer")
        if not ISSUE_YEAR <= y <= LAST_YEAR:
            raise ValueError(f"{what}: year {y} outside {ISSUE_YEAR}-{LAST_YEAR}")
        out[y] = v
    return out


def _number(v, what, positive=False, nonneg=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
        raise ValueError(f"{what}: {v!r} is not a finite number")
    if positive and v <= 0:
        raise ValueError(f"{what}: {v!r} must be positive")
    if nonneg and v < 0:
        raise ValueError(f"{what}: {v!r} must not be negative")
    return float(v)


def read_scenario(path):
    """Parse and validate a scenario file (policy-independent). Returns (spec, fingerprint)."""
    path = Path(path)
    spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError("a scenario file must hold one JSON object")
    keys = set(spec)
    if REQUIRED - keys:
        raise ValueError(f"missing keys: {sorted(REQUIRED - keys)}")
    if keys - REQUIRED - OPTIONAL:
        raise ValueError(f"unknown keys: {sorted(keys - REQUIRED - OPTIONAL)}")
    if spec["name"] != path.stem:
        raise ValueError(f"name {spec['name']!r} differs from the file name {path.stem!r}")
    if isinstance(spec["seed_id"], bool) or not isinstance(spec["seed_id"], int) or spec["seed_id"] < 0:
        raise ValueError("seed_id must be a non-negative integer")
    for key in ("theta_pop", "theta_ins"):
        if spec.get(key) is not None:
            spec[key] = {y: _number(v, f"{key} {y}", positive=True) for y, v in _years(spec[key], key).items()}
    spec["extra_deaths_per_10000"] = {y: _number(v, f"extra deaths {y}", nonneg=True)
                                      for y, v in _years(spec["extra_deaths_per_10000"], "extra deaths").items()}
    tr = spec["trend"]
    if isinstance(tr, dict):
        if set(tr) != {"dk"}:
            raise ValueError('trend must be "central", "random" or {"dk": {...}}')
        tr["dk"] = {y: _number(v, f"dk {y}") for y, v in _years(tr["dk"], "dk").items()}
    elif tr not in ("central", "random"):
        raise ValueError('trend must be "central", "random" or {"dk": {...}}')
    mc = spec["macro"]
    if isinstance(mc, dict):
        mc = _years(mc, "macro")
        for y, vec in mc.items():
            if not isinstance(vec, dict) or set(vec) != set(MACRO_NAMES):
                raise ValueError(f"macro {y}: needs exactly {MACRO_NAMES}")
            mc[y] = [_number(vec[k], f"macro {y} {k}") for k in MACRO_NAMES]
        spec["macro"] = mc
    elif mc != "generator":
        raise ValueError('macro must be "generator" or a mapping of calendar year to the four variables')
    if not isinstance(spec["notes"], str) or not isinstance(spec["sources"], list) \
            or not all(isinstance(s, str) for s in spec["sources"]):
        raise ValueError("notes must be text and sources a list of text")
    return spec, fingerprint(path)


def to_env_scenario(spec, env):
    """The scenario as the environment's reset option, for this environment's policy, N and trend."""
    n, N = env.n, env.config.N
    years = ISSUE_YEAR + np.arange(n)

    def path(d, default=1.0):
        return np.array([d.get(int(y), default) for y in years], dtype=float)

    sc = {"theta_pop": path(spec["theta_pop"])}
    if spec.get("theta_ins") is not None:
        sc["theta_ins"] = path(spec["theta_ins"])
    sc["extra_deaths"] = np.round(path(spec["extra_deaths_per_10000"], 0.0) * N / 10_000)
    tr = spec["trend"]
    if isinstance(tr, dict):
        missing = [int(y) for y in years if int(y) not in tr["dk"]]
        if missing:
            raise ValueError(f"trend dk missing for years {missing}")
        sc["dk"] = path(tr["dk"])
    elif tr != env.settings.trend:
        raise ValueError(f"scenario trend {tr!r} but the environment's trend setting is {env.settings.trend!r}")
    if isinstance(spec["macro"], dict):
        missing = [int(y) for y in years if int(y) not in spec["macro"]]
        if missing:
            raise ValueError(f"macro path missing for years {missing}")
        sc["macro"] = np.array([spec["macro"][int(y)] for y in years])
    return sc


def load_scenario(path, env):
    """(environment scenario dict, spec, fingerprint) for one file and one environment."""
    spec, fp = read_scenario(path)
    return to_env_scenario(spec, env), spec, fp


# ---------------------------------------------------------------------------------------------
# E1 checks
# ---------------------------------------------------------------------------------------------

def check_e1():
    import shutil
    import tempfile
    from inputs import EnvConfig
    from insurance_env import SEED_ROOT, TAG_EVAL, EnvSettings, InsurancePricingEnv, _test_params
    res = {}
    files = sorted(SCENARIO_DIR.glob("*.json"))
    assert [f.stem for f in files] == ["toy_catastrophe_improvement", "toy_no_shock", "toy_sustained_shock"], \
        "unexpected scenario files"
    ids = set()
    for f in files:
        spec, fp = read_scenario(f)
        assert spec["seed_id"] in TOY_SEED_IDS and spec["status"].startswith("toy") and spec["seed_id"] not in ids
        ids.add(spec["seed_id"])
        assert fp == fingerprint(f) and len(fp) == 64
    # (1) replay reproduces the file's paths exactly, for both policies and N = 10,000 / 100,000
    for cfg in (EnvConfig(), EnvConfig(x=60, n=10), EnvConfig(N=100_000)):
        env = InsurancePricingEnv(_test_params(stop_at_ruin=False), cfg, EnvSettings(mode="evaluate"))
        for f in files:
            sc, spec, fp = load_scenario(f, env)
            env.reset(options={"book_seed": (SEED_ROOT, TAG_EVAL, spec["seed_id"], 0), "scenario": sc})
            b, years = env._book, ISSUE_YEAR + np.arange(env.n)
            want_pop = [spec["theta_pop"].get(int(y), 1.0) for y in years]
            want_ins = [(spec.get("theta_ins") or spec["theta_pop"]).get(int(y), 1.0) for y in years]
            assert np.array_equal(b["shock"]["theta_pop"], want_pop) and np.array_equal(b["shock"]["theta_ins"], want_ins)
            assert np.array_equal(b["q_true"], np.minimum(np.array(want_ins) * env.inputs["q_basis"], 1.0))
            extra = [round(spec["extra_deaths_per_10000"].get(int(y), 0.0) * cfg.N / 10_000) for y in years]
            assert np.array_equal(b["extra"], extra)
            if isinstance(spec["macro"], dict):
                assert np.array_equal(b["macro"], [spec["macro"][int(y)] for y in years])
            res.setdefault("files", {})[f.stem] = (spec["seed_id"], fp[:12])
    # the catastrophe deaths are added to the binomial deaths of the same book (same seed)
    env = InsurancePricingEnv(_test_params(stop_at_ruin=False), EnvConfig(), EnvSettings(mode="evaluate"))
    sc, spec, _ = load_scenario(SCENARIO_DIR / "toy_catastrophe_improvement.json", env)
    env.reset(options={"book_seed": (SEED_ROOT, TAG_EVAL, 999, 0), "scenario": sc})
    d_with = env._book["deaths"].copy()
    env.reset(options={"book_seed": (SEED_ROOT, TAG_EVAL, 999, 0), "scenario": {**sc, "extra_deaths": np.zeros(20)}})
    assert d_with[0] == env._book["deaths"][0] + sc["extra_deaths"][0] and sc["extra_deaths"][0] > 0
    # (2) guards: training mode refuses a scenario; a trend mismatch is refused
    tr = InsurancePricingEnv(_test_params(), EnvConfig(), EnvSettings(mode="train"))
    sc, spec, _ = load_scenario(SCENARIO_DIR / "toy_sustained_shock.json", env)
    try:
        tr.reset(options={"scenario": sc})
        raise AssertionError("training mode accepted a scenario")
    except ValueError:
        pass
    er = InsurancePricingEnv(_test_params(stop_at_ruin=False), EnvConfig(), EnvSettings(mode="evaluate", trend="random"))
    try:
        load_scenario(SCENARIO_DIR / "toy_sustained_shock.json", er)
        raise AssertionError("trend mismatch NOT refused")
    except ValueError:
        pass
    # the training-path modules never refer to scenarios
    import re
    for mod in ("shocks", "macro", "mortality", "claims"):
        text = (REPO_ROOT / "src" / "environment" / f"{mod}.py").read_text(encoding="utf-8")
        assert not re.search(r"^\s*(import|from)\s+scenarios\b", text, re.M), f"{mod}.py imports the scenario module"
        assert not re.search(r"data.{0,8}scenarios|SCENARIO_DIR|\.json", text), f"{mod}.py refers to scenario files"
    # (3) malformed files are refused; the fingerprint changes with the content but not line endings
    base = json.loads((SCENARIO_DIR / "toy_sustained_shock.json").read_text(encoding="utf-8"))
    bad_cases = {
        "unknown key": {**base, "colour": "red"}, "missing key": {k: v for k, v in base.items() if k != "macro"},
        "year outside": {**base, "theta_pop": {"2018": 1.1}}, "year text": {**base, "theta_pop": {"2021a": 1.1}},
        "negative theta": {**base, "theta_pop": {"2021": -1.0}}, "NaN theta": {**base, "theta_pop": {"2021": float("nan")}},
        "negative deaths": {**base, "extra_deaths_per_10000": {"2021": -2}},
        "bad trend": {**base, "trend": "steep"}, "bad macro": {**base, "macro": {"2019": {"gdp_growth_pct": 1}}},
        "bool seed": {**base, "seed_id": True}, "wrong name": {**base, "name": "other"},
    }
    tmp = Path(tempfile.mkdtemp())
    try:
        for label, content in bad_cases.items():
            p = tmp / "toy_sustained_shock.json"
            p.write_text(json.dumps(content), encoding="utf-8")
            try:
                read_scenario(p)
                raise AssertionError(f"malformed scenario ({label}) NOT refused")
            except ValueError:
                pass
        # a dk replay must cover the whole term; a macro path likewise
        p = tmp / "toy_sustained_shock.json"
        p.write_text(json.dumps({**base, "trend": {"dk": {"2019": -0.7}}}), encoding="utf-8")
        try:
            load_scenario(p, env)
            raise AssertionError("short dk path NOT refused")
        except ValueError:
            pass
        src = SCENARIO_DIR / "toy_sustained_shock.json"
        shutil.copy(src, tmp / "a.json")
        (tmp / "b.json").write_bytes(src.read_bytes().replace(b"\n", b"\r\n"))
        assert fingerprint(tmp / "a.json") == fingerprint(tmp / "b.json") == fingerprint(src)
        (tmp / "c.json").write_bytes(src.read_bytes().replace(b"1.08", b"1.09"))
        assert fingerprint(tmp / "c.json") != fingerprint(src)
    finally:
        shutil.rmtree(tmp)
    res["bad"] = len(bad_cases) + 1
    return res


def main():
    r = check_e1()
    print("E1 scenario files:")
    for name, (sid, fp) in r["files"].items():
        print(f"  {name}: seed_id {sid}, fingerprint {fp}...")
    print("  replay reproduces theta_pop, theta_ins, the book's q, catastrophe deaths and macro paths exactly (Male 40/20, 60/10;")
    print("     N = 10,000 and 100,000); catastrophe deaths are added to the same book's binomial deaths")
    print("  guards: training mode refuses scenarios; trend mismatch refused; training-path modules never refer to scenarios")
    print(f"  {r['bad']} malformed files refused; fingerprint ignores line endings and changes with the content")
    print("E1 scenario files: PASS")


if __name__ == "__main__":
    main()
