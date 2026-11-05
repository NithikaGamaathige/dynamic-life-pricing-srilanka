"""
D7-D8 -- edge cases, invariants and pairing for InsurancePricingEnv (named tests, PASS / FAIL).

    python src/environment/check_environment.py

D7 edge cases and invariants (protocol §2, §3, §6, §9, §10):
  no_look_ahead          changing anything dated year t never changes the observation for the decision
                         in year t, only later ones: the book's shock (theta_ins), the national shock
                         (theta_pop, which reaches the agent t + lag), catastrophe deaths, the trend
                         (dk) and the macro path; lags 1 and 2; the data that should matter does change
  same_seed_identical    same seed and actions -> byte-identical trajectory (observations, rewards,
                         info), in training (seed=...) and in evaluation (book_seed), fresh instances
  action_clipping        a = +-1 -> m = 1.2 / 0.8 exactly; out-of-range actions clipped; a = 0 -> m = 1
  invalid_action         NaN, +-inf and wrong shapes raise ValueError
  ruin_threshold         year-end surplus +1e-9 is not ruin, -1e-9 is; the ruin penalty counts once;
                         training ends at ruin, evaluation continues with m = 1
  episode_end            n - 1 decisions; the last step is terminated (never truncated) with time
                         remaining 0; step before reset or after the end raises RuntimeError
  q_cap                  a scenario with theta large enough that q would exceed 1: q is capped at 1,
                         the whole book dies, the episode runs to the end with finite observations
                         inside the declared space and no numerical warnings
D8 pairing (protocol A10):
  pairing                same seed, different action sequences -> identical deaths and in-force; the
                         difference in terminal assets equals P sum_t (m_t - 1) IN_t (1+i)^(n-t)
                         to < 1e-9 (200 evaluation books per policy; training books up to the end)

Warnings are treated as errors. Book seeds (20261105, 3, 70 + test, j) and (20261105, 3, 80 + case, j).
Protocol: docs/environment_protocol.md and the Stage D notes.
"""

import sys
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
from accounts import BookState
from inputs import EnvConfig
from insurance_env import SEED_ROOT, TAG_CHECK, EnvSettings, InsurancePricingEnv, _test_params

A0 = np.array([0.0], dtype=np.float32)
POLICIES = ((40, 20), (60, 10))


def env_eval(x=40, n=20, **kw):
    return InsurancePricingEnv(_test_params(stop_at_ruin=False), EnvConfig(x=x, n=n),
                               EnvSettings(mode="evaluate", **kw))


def env_train(x=40, n=20, **kw):
    return InsurancePricingEnv(_test_params(), EnvConfig(x=x, n=n), EnvSettings(mode="train", **kw))


def act(a):
    return np.array([a], dtype=np.float32)


def episode(env, reset_kwargs, actions):
    """Run one episode; returns the list of (obs, reward, terminated, truncated, info) and the reset obs."""
    obs, info = env.reset(**reset_kwargs)
    out = [(obs, 0.0, False, False, info)]
    for k in range(env.n - 1):
        res = env.step(act(actions[k]))
        out.append(res)
        if res[2]:
            break
    return out


def decision_obs(env, scenario, book_seed, actions):
    """Observations s_1 .. s_{n-1} (indexed by decision year) for one evaluation book."""
    ep = episode(env, {"options": {"book_seed": book_seed, "scenario": scenario}}, actions)
    return {t: ep[t - 1][0] for t in range(1, env.n)}, env._book


# ------------------------------------------------------------------------------------------- D7
def test_no_look_ahead():
    checked = 0
    for x, n in POLICIES:
        for lag in (1, 2):
            env = env_eval(x, n, lag=lag)
            rng = np.random.default_rng(np.random.SeedSequence((SEED_ROOT, TAG_CHECK, 71, x, lag)))
            actions = rng.uniform(-1, 1, size=n)
            seed = (SEED_ROOT, TAG_CHECK, 71, lag)
            base_sc = {"theta_pop": np.ones(n), "theta_ins": np.ones(n), "extra_deaths": np.zeros(n)}
            env.reset(options={"book_seed": seed, "scenario": base_sc})
            macro0, dk0 = env._book["macro"].copy(), env._book["dk"].copy()
            base_sc.update({"macro": macro0, "dk": dk0})
            base, b0 = decision_obs(env, base_sc, seed, actions)
            for t in range(1, n - 1):
                perturbations = {
                    "theta_ins": dict(theta_ins=np.where(np.arange(n) == t, 1.4, 1.0)),
                    "theta_pop": dict(theta_pop=np.where(np.arange(n) == t, 1.4, 1.0)),
                    "extra_deaths": dict(extra_deaths=np.where(np.arange(n) == t, 5.0, 0.0)),
                    "dk": dict(dk=dk0 + np.where(np.arange(n) == t, 0.5, 0.0)),
                    "macro": dict(macro=macro0 + np.where(np.arange(n)[:, None] == t, 3.0, 0.0)),
                }
                for name, change in perturbations.items():
                    sc = {**base_sc, **change}
                    pert, bk = decision_obs(env, sc, seed, actions)
                    for s in range(1, t + 1):                        # every decision up to year t
                        assert np.array_equal(pert[s], base[s]), f"look-ahead: {name} of year {t} changed s_{s}"
                    if name == "extra_deaths":                       # own deaths of year t reach s_{t+1}
                        assert pert[t + 1][2] != base[t + 1][2]
                    if name == "macro":
                        assert not np.array_equal(pert[t + 1][7:], base[t + 1][7:])
                    if name == "theta_pop":                          # national year t reaches s_{t+lag}
                        assert np.array_equal(bk["deaths"], b0["deaths"]), "theta_pop moved the book's deaths"
                        if t + lag <= n - 1:
                            assert pert[t + lag][5] != base[t + lag][5]
                        if lag == 2:
                            assert np.array_equal(pert[t + 1], base[t + 1]), "national data arrived early"
                    checked += 1
    return f"{checked} perturbations (5 kinds x every year x 2 policies x lags 1, 2): s_t never moves"


def trajectory_bytes(ep):
    out = []
    for obs, r, term, trunc, info in ep:
        comp = info.get("reward_components") or {}
        out.append((obs.tobytes(), repr(r), term, trunc,
                    repr(sorted((k, v) for k, v in info.items() if k not in ("reward_components", "shock"))),
                    repr(sorted(comp.items())), repr(sorted(info["shock"].items())) if isinstance(info["shock"], dict)
                    else repr(info["shock"])))
    return out


def test_same_seed_identical():
    rng = np.random.default_rng(np.random.SeedSequence((SEED_ROOT, TAG_CHECK, 72)))
    for x, n in POLICIES:
        actions = rng.uniform(-1.2, 1.2, size=n)
        for make, kw in ((env_train, {"seed": 17}), (env_eval, {"options": {"book_seed": (SEED_ROOT, TAG_CHECK, 72, 1)}})):
            a = trajectory_bytes(episode(make(x, n), kw, actions))
            b = trajectory_bytes(episode(make(x, n), kw, actions))
            assert a == b, f"{make.__name__} {x}/{n}: same seed gave a different trajectory"
        e = env_train(x, n)
        first = trajectory_bytes(episode(e, {"seed": 17}, actions))
        episode(e, {}, actions)                                       # the next book differs ...
        assert trajectory_bytes(episode(e, {"seed": 17}, actions)) == first   # ... reseeding restores
    return "training and evaluation, fresh instances and reseeding: byte-identical"


def test_action_clipping():
    env = env_eval()
    env.reset(options={"book_seed": (SEED_ROOT, TAG_CHECK, 73, 0), "scenario": {"theta_pop": np.ones(20)}})
    P = env.inputs["P"]
    for a, m in ((1.0, 1.2), (-1.0, 0.8), (0.0, 1.0), (7.5, 1.2), (-3.0, 0.8), (0.5, 1.1)):
        IN = env._book["state"].in_force
        _, _, _, _, info = env.step(act(a))
        assert abs(info["m"] - m) < 1e-15 and 0.8 <= info["m"] <= 1.2
        assert abs(info["premium"] - IN * info["m"] * P) < 1e-12, "premium is not IN * m * P"
    _, _, _, _, info = env.step(np.float32(0.0).reshape(1))
    assert info["m"] == 1.0
    return "a = +-1 -> m = 1.2 / 0.8; out-of-range clipped; a = 0 -> m = 1 exactly"


def test_invalid_action():
    env = env_eval()
    env.reset(options={"book_seed": (SEED_ROOT, TAG_CHECK, 74, 0), "scenario": {"theta_pop": np.ones(20)}})
    for bad in (np.array([np.nan], dtype=np.float32), np.array([np.inf], dtype=np.float32),
                np.array([-np.inf], dtype=np.float32), np.array([0.1, 0.2], dtype=np.float32)):
        try:
            env.step(bad)
            raise AssertionError(f"invalid action {bad} NOT refused")
        except ValueError:
            pass
    _, _, _, _, info = env.step(A0)                       # the book is unharmed by refused actions
    assert info["policy_year"] == 1
    return "NaN, +inf, -inf and wrong shapes raise ValueError; the book is unchanged"


def test_ruin_threshold():
    for mode in ("train", "evaluate"):
        for eps, ruin in ((1e-9, False), (-1e-9, True)):
            env = env_train() if mode == "train" else env_eval()
            kw = {"seed": 3} if mode == "train" else {"options": {"book_seed": (SEED_ROOT, TAG_CHECK, 75, 0),
                                                                  "scenario": {"theta_pop": np.ones(20)}}}
            env.reset(**kw)
            b, d, c = env._book, env.inputs, env.config
            t, IN = b["state"].t, b["state"].in_force
            D = b["deaths"][t]
            target = (IN - D) * d["V"][t + 1] + eps               # year-end assets that leave surplus = eps
            A_t = (target + D) / (1 + c.i) - IN * d["P"]           # (A_t + IN P)(1 + i) - D = target
            b["state"] = BookState(t=t, in_force=IN, assets=A_t)
            _, r, term, _, info = env.step(A0)
            assert abs(info["surplus"] - eps) < 1e-11, f"constructed surplus {info['surplus']} not {eps}"
            assert info["ruined"] == ruin and info["ruin_now"] == ruin
            assert info["reward_components"]["ruin"] == (-1.0 if ruin else 0.0)
            if mode == "train":
                assert term == ruin
            elif ruin:
                assert not term
                _, _, _, _, info = env.step(act(1.0))
                assert info["m"] == 1.0 and info["reward_components"]["ruin"] == 0.0 and info["ruined"]
    return "surplus +1e-9 not ruin, -1e-9 ruin; penalty once; training stops, evaluation continues at m = 1"


def test_episode_end():
    for x, n in POLICIES:
        for env, kw in ((env_train(x, n), {"seed": 8}),
                        (env_eval(x, n), {"options": {"book_seed": (SEED_ROOT, TAG_CHECK, 76, 0),
                                                      "scenario": {"theta_pop": np.ones(n)}}})):
            try:
                env.step(A0)
                raise AssertionError("step before reset NOT refused")
            except RuntimeError:
                pass
            ep = episode(env, kw, np.zeros(n))
            steps = ep[1:]
            assert len(steps) == n - 1, f"{x}/{n}: {len(steps)} decisions"
            assert all(not s[2] and not s[3] for s in steps[:-1])
            assert steps[-1][2] and not steps[-1][3] and steps[-1][0][0] == 0.0
            assert steps[-1][4]["policy_year"] == n - 1 and env._book["state"].t == n
            try:
                env.step(A0)
                raise AssertionError("step after the end NOT refused")
            except RuntimeError:
                pass
    return "n - 1 decisions; last step terminated, never truncated, time remaining 0; step before reset / after end refused"


def test_q_cap():
    for x, n in POLICIES:
        env = env_eval(x, n)
        th = np.ones(n)
        th[3] = 1e6                                            # theta * q far above 1 in policy year 3
        ep = episode(env, {"options": {"book_seed": (SEED_ROOT, TAG_CHECK, 77, 0),
                                       "scenario": {"theta_pop": th}}}, np.zeros(n))
        b = env._book
        assert b["q_true"].max() == 1.0 and b["q_true"][3] == 1.0 and np.all(b["q_true"] <= 1.0)
        assert b["deaths"][3] == b["in_force"][3] and b["in_force"][4] == 0.0
        assert len(ep) == n and ep[-1][2]
        for obs, *_ in ep:
            assert np.all(np.isfinite(obs)) and env.observation_space.contains(obs)
        assert ep[-1][4]["ruined"]
    return "q capped at 1; whole book dies in year 3; episode completes with finite, in-space observations"


# ------------------------------------------------------------------------------------------- D8
def test_pairing():
    worst, books = 0.0, 0
    for case, (x, n) in enumerate(POLICIES):
        rng = np.random.default_rng(np.random.SeedSequence((SEED_ROOT, TAG_CHECK, 89, case)))
        for j in range(200):
            seed = (SEED_ROOT, TAG_CHECK, 80 + case, j)
            sc = {"theta_pop": np.where(np.arange(n) >= rng.integers(0, n), rng.uniform(1.0, 1.5), 1.0)}
            runs = []
            for actions in (np.zeros(n), rng.uniform(-1.3, 1.3, size=n), rng.uniform(-1.3, 1.3, size=n)):
                env = env_eval(x, n)
                ep = episode(env, {"options": {"book_seed": seed, "scenario": sc}}, actions)
                infos = [e[4] for e in ep]
                runs.append({"deaths": np.array([f["deaths"] for f in infos]),
                             "in_force": np.array([f["in_force"] for f in infos]),
                             "m": np.array([f["m"] for f in infos]), "A_n": infos[-1]["assets"],
                             "ruined": infos[-1]["ruined"], "ruin_year": infos[-1]["ruin_year"]})
            env = env_eval(x, n)
            P, i, N = env.inputs["P"], env.config.i, env.config.N
            ref = runs[0]
            IN = np.concatenate([[N], ref["in_force"][:-1]])       # in-force at the start of each year
            for r in runs[1:]:
                assert np.array_equal(r["deaths"], ref["deaths"]) and np.array_equal(r["in_force"], ref["in_force"])
                # after a ruin in evaluation the premium is frozen at m = 1: the formula uses the m charged
                formula = P * np.sum((r["m"] - 1.0) * IN * (1 + i) ** (n - np.arange(n)))
                worst = max(worst, abs((r["A_n"] - ref["A_n"]) - formula))
            books += 1
    assert worst < 1e-9, f"terminal-asset difference differs from the linear formula by {worst:.2e}"
    # training mode: the same seed gives the same deaths for any actions, up to the end of either episode
    for x, n in POLICIES:
        e1, e2 = env_train(x, n), env_train(x, n)
        for run in range(20):
            e1.reset(seed=run), e2.reset(seed=run)
            assert np.array_equal(e1._book["deaths"], e2._book["deaths"])
    return f"{books} evaluation books x 3 policies: identical deaths and in-force; linear formula holds (max error {worst:.1e})"


TESTS = [("D7", "no_look_ahead", test_no_look_ahead), ("D7", "same_seed_identical", test_same_seed_identical),
         ("D7", "action_clipping", test_action_clipping), ("D7", "invalid_action", test_invalid_action),
         ("D7", "ruin_threshold", test_ruin_threshold), ("D7", "episode_end", test_episode_end),
         ("D7", "q_cap", test_q_cap), ("D8", "pairing", test_pairing)]


def main():
    print("D7-D8 edge cases, invariants and pairing (warnings treated as errors):")
    failed = 0
    for step, name, fn in TESTS:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                msg = fn()
            print(f"  {step} {name:<20} PASS  {msg}")
        except Exception as exc:                          # report every test, then fail at the end
            failed += 1
            print(f"  {step} {name:<20} FAIL  {type(exc).__name__}: {exc}")
    if failed:
        raise SystemExit(f"D7-D8: {failed} test(s) FAILED")
    print("D7-D8 edge cases, invariants and pairing: PASS")


if __name__ == "__main__":
    main()
