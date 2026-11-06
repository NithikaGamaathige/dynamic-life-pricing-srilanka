"""
E2 -- policy interface and evaluation runner (the harness Phase 4 uses for every comparison).

    python src/environment/evaluate.py        (runs the E2 checks, about 1-2 minutes)

One runner for every pricing policy, so every comparison uses identical code, books and metrics.

Policies (each has begin_book(seed_id, j) and act(obs, known) -> action a in [-1, 1]):
  StaticPolicy           a = 0 (m = 1): the frozen Phase 2 baseline
  ConstantPolicy(m)      a = (m - 1) / 0.2 every year (F2 audit)
  RandomPolicy           a ~ Uniform[-1, 1] each year, its own stream per book (F2 audit)
  CredibilityPolicy      the A11-a secondary benchmark, decided at E2 (5 Nov 2026):
                             m_t = clip(1 + Z_t (A/E_t - 1), 0.8, 1.2)
                             A/E_t = sum of the book's deaths / sum of expected deaths, years 0..t-1
                             Z_t   = min(1, sqrt(expected deaths in years 0..t-1 / 1,082))
                         classical limited-fluctuation credibility (full credibility = 1,082 expected
                         deaths: 90% probability of being within 5%); own book only, complement =
                         the basis (m = 1). Expected deaths, not observed deaths, set Z, so Z does not
                         move with the A/E it weights.
  PPOPolicy(model)       model.predict(obs, deterministic=True) (E2-b)
`known` holds what the insurer knows on 1 January of year t: t, the book's deaths and expected
deaths (in-force x basis q) for years 0..t-1. The PPO agent uses only the observation.

evaluate(policy, env, scenario_file, books) runs books j = 0..books-1 with book seeds
(20261105, 2, seed_id, j) (protocol §10), so every policy evaluated on a scenario sees the same
books. A scenario file is required (failure mode 13: without one the environment would draw a
training shock) and the environment must be in evaluation mode. Metrics per book (plan step 4.8):
  insolvent              ruined at any year-end (surplus < 0)
  ruin_year              calendar year of the first ruin (blank if none)
  terminal_surplus       surplus at expiry (= assets: the reserve is 0), LKR m
  min_surplus            lowest year-end surplus over the term, LKR m
  min_surplus_ratio      lowest year-end surplus / (u (1+i)^t): 1 = capital on its no-shock path
  mean_m                 average multiplier charged at the decisions t = 1..n-1
  premium_volatility     RMS year-on-year change in m over the decisions (from m_0 = 1): the
                         quantity the smoothness term penalises
  pv_policyholder_cost   PV at issue of extra premiums paid, sum_t v^t (m_t - 1) IN_t P S, LKR m
                         (negative = a discount)
  pv_shortfall           PV at issue of the deficit at expiry, v^n max(0, -terminal surplus), LKR m
  pv_above_reference     PV at issue of premium charged above the fairness reference m_ref (the fair
                         multiplier plus the recovery allowance, A8-a, amendment 3),
                         sum_t v^t max(0, m_t - m_ref_t) IN_t P S, LKR m: the part of any loading that
                         is a pure margin; pv_policyholder_cost minus it is the part allowed as
                         recovery or justified by a shock (reminder #8; added at F2, 6 Nov 2026)
  total_deaths           the book's deaths (identical across policies: the pairing)
After a ruin the premium is frozen at m = 1 (A6-a); every metric uses the multiplier charged.

Protocol: docs/environment_protocol.md §10-§12, A11-a and the Stage E notes.
"""

import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
from insurance_env import SEED_ROOT, TAG_EVAL
from observation import ACTION_HALF_RANGE
from scenarios import load_scenario

FULL_CREDIBILITY = 1082              # (z_0.95 / 0.05)^2 = (1.645 / 0.05)^2, rounded as in the literature
METRICS = ["insolvent", "ruin_year", "terminal_surplus", "min_surplus", "min_surplus_ratio", "mean_m",
           "premium_volatility", "pv_policyholder_cost", "pv_shortfall", "pv_above_reference", "total_deaths"]


def m_to_action(m):
    return (m - 1.0) / ACTION_HALF_RANGE


class StaticPolicy:
    name = "static"

    def begin_book(self, seed_id, j):
        pass

    def act(self, obs, known):
        return 0.0


class ConstantPolicy:
    def __init__(self, m):
        self.m, self.name = float(m), f"constant_{m:.2f}"

    def begin_book(self, seed_id, j):
        pass

    def act(self, obs, known):
        return m_to_action(self.m)


class RandomPolicy:
    name = "random"

    def begin_book(self, seed_id, j):
        self.rng = np.random.default_rng(np.random.SeedSequence((SEED_ROOT, TAG_EVAL, seed_id, j, 1)))

    def act(self, obs, known):
        return float(self.rng.uniform(-1.0, 1.0))


class CredibilityPolicy:
    name = "credibility"

    def __init__(self, full=FULL_CREDIBILITY):
        self.full = full

    def begin_book(self, seed_id, j):
        pass

    def z_and_m(self, known):
        D, E = float(np.sum(known["deaths"])), float(np.sum(known["expected"]))
        if E <= 0:
            return 0.0, 1.0
        Z = min(1.0, np.sqrt(E / self.full))
        return Z, float(np.clip(1.0 + Z * (D / E - 1.0), 0.8, 1.2))

    def act(self, obs, known):
        return m_to_action(self.z_and_m(known)[1])


class PPOPolicy:
    name = "ppo"

    def __init__(self, model, name="ppo"):
        self.model, self.name = model, name

    def begin_book(self, seed_id, j):
        pass

    def act(self, obs, known):
        action, _ = self.model.predict(obs, deterministic=True)       # E2-b
        return float(np.asarray(action).reshape(-1)[0])


def run_one(policy, env, sc, seed_id, j):
    """One evaluation book. Returns the metrics dict and the year-by-year record."""
    c, d, n = env.config, env.inputs, env.n
    u, i, P, q = d["capital"], c.i, d["P"], d["q_basis"]
    v = 1.0 / (1.0 + i)
    policy.begin_book(seed_id, j)
    obs, info = env.reset(options={"book_seed": (SEED_ROOT, TAG_EVAL, seed_id, j), "scenario": sc})
    IN = [float(c.N)]                                   # in-force at the start of each year
    deaths, expected, m, surplus = [info["deaths"]], [c.N * q[0]], [info["m"]], [info["surplus"]]
    m_ref = [np.nan]                                    # no decision (and no reference) in year 0
    for t in range(1, n):
        known = {"t": t, "deaths": np.array(deaths), "expected": np.array(expected)}
        a = policy.act(obs, known)
        IN.append(info["in_force"])
        obs, _, term, trunc, info = env.step(np.array([a], dtype=np.float32))
        assert info["policy_year"] == t and not trunc
        deaths.append(info["deaths"])
        expected.append(IN[t] * q[t])
        m.append(info["m"])
        surplus.append(info["surplus"])
        m_ref.append(info["reward_components"]["m_ref"])
    assert term, "evaluation book did not run to the end of the term"
    IN, m, surplus, m_ref = np.array(IN), np.array(m), np.array(surplus), np.array(m_ref)
    path = u * (1 + i) ** np.arange(1, n + 1)
    dm = np.diff(m)                                     # changes at the decisions t = 1..n-1
    ry = info["ruin_year"]
    metrics = {"insolvent": bool(info["ruined"]), "ruin_year": "" if ry is None else 2019 + ry,
               "terminal_surplus": float(surplus[-1]), "min_surplus": float(surplus.min()),
               "min_surplus_ratio": float((surplus / path).min()), "mean_m": float(m[1:].mean()),
               "premium_volatility": float(np.sqrt(np.mean(dm ** 2))),
               "pv_policyholder_cost": float(np.sum(v ** np.arange(n) * (m - 1.0) * IN * P)),
               "pv_shortfall": float(v ** n * max(0.0, -surplus[-1])),
               "pv_above_reference": float(np.sum((v ** np.arange(n) * np.maximum(0.0, m - m_ref) * IN * P)[1:])),
               "total_deaths": float(np.sum(deaths))}
    return metrics, {"in_force": IN, "deaths": np.array(deaths), "m": m, "surplus": surplus, "m_ref": m_ref}


def evaluate(policy, env, scenario_file, books=1_000):
    """Run `books` paired evaluation books of one scenario. Returns (rows, meta)."""
    if scenario_file is None:
        raise ValueError("an evaluation needs a scenario file (failure mode 13)")
    if env.settings.mode != "evaluate" or env.params.stop_at_ruin:
        raise ValueError("evaluation needs an environment in evaluation mode (runs to the end of the term)")
    if int(books) < 1:
        raise ValueError("books must be at least 1")
    sc, spec, fp = load_scenario(scenario_file, env)
    meta = {"scenario": spec["name"], "scenario_fingerprint": fp, "seed_id": spec["seed_id"], "policy": policy.name,
            "sex": env.config.sex, "x": env.config.x, "n": env.n, "alpha": env.config.alpha, "N": env.config.N,
            "lag": env.settings.lag, "trend": env.settings.trend, "signals": env.settings.signals}
    rows = []
    for j in range(int(books)):
        metrics, _ = run_one(policy, env, sc, spec["seed_id"], j)
        rows.append({"book": j, **metrics})
    return rows, meta


def write_metrics(rows, meta, path):
    cols = list(meta) + ["book"] + METRICS
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({**meta, **{k: (repr(r[k]) if isinstance(r[k], float) else r[k]) for k in ["book"] + METRICS}})
    return path


# ---------------------------------------------------------------------------------------------
# E2 checks
# ---------------------------------------------------------------------------------------------

def check_e2():
    import warnings
    import life_functions as L
    from bridge_deterministic import expected_deaths
    from inputs import CAPITAL_RUIN_LEVEL, EnvConfig
    from insurance_env import EnvSettings, InsurancePricingEnv, _test_params
    from scenarios import SCENARIO_DIR, read_scenario
    res = {}
    make = lambda cfg=EnvConfig(): InsurancePricingEnv(_test_params(stop_at_ruin=False), cfg, EnvSettings(mode="evaluate"))
    toy = SCENARIO_DIR / "toy_sustained_shock.json"
    none_file = SCENARIO_DIR / "toy_no_shock.json"

    # (1) wiring: every metric equals an independent calculation from the book itself
    for cfg in (EnvConfig(), EnvConfig(x=60, n=10)):
        env = make(cfg)
        sc, spec, _ = load_scenario(toy, env)
        n, u, i, P, V = env.n, env.inputs["capital"], cfg.i, env.inputs["P"], env.inputs["V"]
        deaths_by_policy = {}
        for policy in (StaticPolicy(), CredibilityPolicy(), RandomPolicy(), ConstantPolicy(0.9)):
            for j in range(100):
                met, rec = run_one(policy, env, sc, spec["seed_id"], j)
                b = env._book
                assert np.array_equal(rec["deaths"], b["deaths"]) and np.allclose(rec["in_force"], b["in_force"][:n])
                # surplus path rebuilt by hand from the deaths and the multipliers charged
                A, S = u, []
                for t in range(n):
                    A = (A + b["in_force"][t] * rec["m"][t] * P) * (1 + i) - b["deaths"][t]
                    S.append(A - b["in_force"][t + 1] * V[t + 1])
                S = np.array(S)
                assert np.max(np.abs(S - rec["surplus"])) < 1e-9
                ruined = S < 0
                assert met["insolvent"] == bool(ruined.any())
                assert met["ruin_year"] == ("" if not ruined.any() else 2019 + int(np.argmax(ruined)))
                if ruined.any():                            # after a ruin the premium is m = 1
                    assert np.all(rec["m"][int(np.argmax(ruined)) + 1:] == 1.0)
                vv = (1 + i) ** -np.arange(n)
                assert abs(met["pv_policyholder_cost"] - np.sum(vv * (rec["m"] - 1) * b["in_force"][:n] * P)) < 1e-9
                assert abs(met["terminal_surplus"] - S[-1]) < 1e-9 and abs(met["min_surplus"] - S.min()) < 1e-9
                assert abs(met["pv_shortfall"] - max(0.0, -S[-1]) / (1 + i) ** n) < 1e-9
                # margin above the fairness reference, from the reference recomputed by the reward module
                from reward import reference_multiplier
                above = 0.0
                for t in range(1, n):
                    st_surplus = rec["surplus"][t - 1]
                    mr, _, _ = reference_multiplier(env._fair_q(t), V, P, t, i, b["in_force"][t], st_surplus, u)
                    assert abs(mr - rec["m_ref"][t]) < 1e-12
                    above += max(0.0, rec["m"][t] - mr) * b["in_force"][t] * P / (1 + i) ** t
                assert abs(met["pv_above_reference"] - above) < 1e-9
                if policy.name == "static":                 # m = 1 never exceeds the reference
                    assert met["pv_above_reference"] < 1e-9
                deaths_by_policy.setdefault(j, []).append(met["total_deaths"])
                if policy.name == "credibility":            # the rule, recomputed from the book's own A/E basis
                    for t in range(1, n):
                        if ruined[:t].any():
                            break
                        Dc, Ec = b["deaths"][:t].sum(), b["expected"][:t].sum()
                        Z = min(1.0, np.sqrt(Ec / FULL_CREDIBILITY))
                        assert abs(rec["m"][t] - np.clip(1 + Z * (Dc / Ec - 1), 0.8, 1.2)) < 1e-7
        assert all(len(set(v)) == 1 for v in deaths_by_policy.values()), "policies saw different deaths (pairing)"
    # credibility weights for the headline book on expected deaths
    env = make()
    q, N = env.inputs["q_basis"], env.config.N
    E_cum = np.cumsum(N * L.survival(q)[:-1] * q)                    # expected deaths by year, on the basis
    res["Z"] = {t: min(1.0, np.sqrt(E_cum[t - 1] / FULL_CREDIBILITY)) for t in (1, 5, 10, 19)}
    cp = CredibilityPolicy()
    assert cp.z_and_m({"deaths": np.array([0.0]), "expected": np.array([0.0])}) == (0.0, 1.0)
    assert cp.z_and_m({"deaths": np.array([10.0, 20.0]), "expected": np.array([10.0, 20.0])})[1] == 1.0
    assert cp.z_and_m({"deaths": np.array([3000.0]), "expected": np.array([1500.0])}) == (1.0, 1.2)
    assert cp.z_and_m({"deaths": np.array([0.0]), "expected": np.array([1500.0])}) == (1.0, 0.8)

    # (2) static, no shock, 5,000 books: ruin at the capital level, mean terminal surplus u(1+i)^n
    env = make()
    rows, meta = evaluate(StaticPolicy(), env, none_file, books=5_000)
    ruin = np.mean([r["insolvent"] for r in rows])
    p = CAPITAL_RUIN_LEVEL
    z_r = (ruin - p) / np.sqrt(p * (1 - p) * (1 / len(rows) + 1 / 100_000))
    ts = np.array([r["terminal_surplus"] for r in rows])
    target = env.inputs["capital"] * (1 + env.config.i) ** env.n
    z_t = (ts.mean() - target) / (ts.std(ddof=1) / np.sqrt(len(ts)))
    assert abs(z_r) < 3 and abs(z_t) < 3, f"static no-shock: ruin z {z_r:+.2f}, terminal surplus z {z_t:+.2f}"
    assert all(r["pv_policyholder_cost"] == 0.0 and r["premium_volatility"] == 0.0 and r["mean_m"] == 1.0 for r in rows)
    res["static"] = (ruin, z_r, ts.mean(), target, z_t, meta["scenario_fingerprint"][:12])

    # (3) deterministic: the toy sustained shock read from its file gives the Phase 2 expiry value exactly
    for cfg in (EnvConfig(), EnvConfig(x=60, n=10)):
        env = make(cfg)
        spec, _ = read_scenario(toy)
        with expected_deaths():
            rows, _ = evaluate(StaticPolicy(), env, toy, books=1)
        theta = np.array([spec["theta_pop"].get(2019 + t, 1.0) for t in range(env.n)])
        qs = np.minimum(theta * env.inputs["q_basis"], 1.0)
        want = (env.inputs["capital"] - cfg.N * L.expected_loss(qs, cfg.i, env.inputs["P"])) * (1 + cfg.i) ** env.n
        assert abs(rows[0]["terminal_surplus"] - want) / cfg.N < 1e-12, "toy scenario does not reproduce Phase 2"
        res.setdefault("det", []).append((cfg.x, cfg.n, rows[0]["terminal_surplus"], want))

    # (4) guards and the PPO wrapper
    env = make()
    for bad in ((None, 10), (toy, 0)):
        try:
            evaluate(StaticPolicy(), env, *bad)
            raise AssertionError(f"bad evaluation call NOT refused: {bad}")
        except ValueError:
            pass
    tr = InsurancePricingEnv(_test_params(), EnvConfig(), EnvSettings(mode="train"))
    try:
        evaluate(StaticPolicy(), tr, toy, 10)
        raise AssertionError("training-mode environment NOT refused")
    except ValueError:
        pass

    class Dummy:
        calls = []

        def predict(self, obs, deterministic=False):
            self.calls.append(deterministic)
            return np.array([0.5], dtype=np.float32), None

    dm = Dummy()
    rows, _ = evaluate(PPOPolicy(dm), env, toy, books=3)
    assert dm.calls and all(dm.calls) and all(abs(r["mean_m"] - 1.1) < 1e-6 or r["insolvent"] for r in rows)
    # a policy returning NaN is refused by the environment
    class NaNPolicy(StaticPolicy):
        def act(self, obs, known):
            return float("nan")
    try:
        evaluate(NaNPolicy(), env, toy, books=1)
        raise AssertionError("NaN action NOT refused")
    except ValueError:
        pass
    return res


def main():
    r = check_e2()
    print("E2 policy interface and evaluation runner:")
    print("  wiring: 100 books x 4 policies (static, credibility, random, constant 0.9) x Male 40/20 and 60/10 on the toy")
    print("     sustained shock: surplus path, ruin flag and year, terminal and minimum surplus, PV policyholder cost,")
    print("     PV shortfall and PV above the fairness reference equal a hand calculation; static is never above the")
    print("     reference; m = 1 after ruin; every policy saw the same deaths (pairing)")
    print("  credibility rule (limited fluctuation, 1,082 expected deaths, own book): equals a recomputation from the")
    print("     book's A/E; Z for Male 40/20 at decision t = 1 / 5 / 10 / 19: " +
          " / ".join(f"{z:.3f}" for z in r["Z"].values()))
    ruin, zr, ts, tg, zt, fp = r["static"]
    print(f"  static, toy_no_shock ({fp}...), 5,000 books: ruin {ruin:.2%} (z {zr:+.2f} against 0.5%); mean terminal surplus "
          f"{ts:.2f}m against u(1+i)^n = {tg:.2f}m (z {zt:+.2f}); policyholder cost and premium volatility exactly 0")
    for x, n, got, want in r["det"]:
        print(f"  deterministic toy sustained shock, Male {x}/{n}: terminal surplus {got:.4f}m = Phase 2 value {want:.4f}m")
    print("  guards: no scenario, zero books and a training-mode environment refused; NaN actions refused;")
    print("     the PPO wrapper always calls predict(deterministic=True)")
    print("E2 policy interface and evaluation runner: PASS")


if __name__ == "__main__":
    main()
