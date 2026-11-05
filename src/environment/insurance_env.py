"""
Stage C -- InsurancePricingEnv: the Gymnasium environment (protocol §1-§13).

    python src/environment/insurance_env.py        (runs the C1-C5 checks)

One episode = one closed book of N policies issued on 1 January 2019, run to the end of the term.
The class only wires the Stage B modules together; all the actuarial arithmetic lives in them.

  reset()  draws the whole book for one seed (C2): trend path, shock path (with basis risk), macro
           path, own-book deaths and national deaths, each from its own stream; processes policy
           year 0 with m_0 = 1 (A2-a); returns the observation for the first decision (1 Jan 2020).
  step(a)  one policy year (§2): m = 1 + 0.2 a (A3), premium, interest, the pre-drawn deaths,
           booked reserve, surplus, ruin; reward (§8); next observation (§7).

Deaths do not depend on the premium (no lapses), so drawing them at reset is exact and gives every
pricing policy identical deaths for the same seed (A10 pairing).

Seeds (C2 decision, 5 Nov 2026): every book has a tagged seed tuple fed to np.random.SeedSequence:
    training     (20261105, 1, run, episode)   run = the int seed given to reset(seed=...) (SB3 passes
                                               the PPO seed); episode counted by the environment
    evaluation   (20261105, 2, scenario, j)    passed as reset(options={"book_seed": (...)})
    Stage D      (20261105, 3, check, j)       passed the same way
Different tuples give independent streams, so training, evaluation and checks never share a book.

Fairness mortality (amendment 3, 5 Nov 2026): for the decision in year t the fairness reference uses
q_fair = the book's true mortality, except that (1) a shock counts only if it began at or before year
t - 1 (from the decision after its first year, when the first evidence can reach the insurer), with
the rest of its duration known to the simulator; (2) the trend is the realised path to year t - 1,
then its expected path (the central path's yearly steps, i.e. the drift). The shaping uses the true q of year t.

Modes (EnvSettings): "train" ends the episode at ruin (A6-a); "evaluate" runs to the end of the term
with the premium frozen at m = 1 after ruin. Sensitivities: lag = 2 (A2-b), trend = "random" (A4-a),
signals = "own" (A7-a: the national feature is held at 0, i.e. carries no information). In training
the book comes from the generators (B3, B4); a scenario (dict of paths) is accepted only in evaluation.

Protocol: docs/environment_protocol.md.
"""

import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
from accounts import BookState, roll_year, start_state
from claims import apply_catastrophe, book_deaths
from inputs import EnvConfig, load_env_inputs
from macro import draw_training_macro, replay_macro
from mortality import (book_q, national_deaths, national_expected, national_population, q_pop_diagonal,
                       trend_dk)
from observation import ACTION_HALF_RANGE, N_FEATURES, OBS_HIGH, OBS_LOW, build_observation
from reward import RewardParams, step_reward
from shocks import draw_training_shock, replay_shock

SEED_ROOT = 20261105
TAG_TRAIN, TAG_EVAL, TAG_CHECK = 1, 2, 3
STREAMS = ("trend", "shocks", "macro", "own_deaths", "national_deaths")


@dataclass(frozen=True)
class EnvSettings:
    mode: str = "train"           # "train" (stop at ruin) or "evaluate" (run to term, m = 1 after ruin)
    lag: int = 1                  # population signal lag in years (A2-b: 1 main, 2 sensitivity)
    trend: str = "central"        # "central" main, "random" sensitivity (A4-a)
    signals: str = "both"         # "both" main, "own" sensitivity (A7-a)

    def validate(self):
        if self.mode not in ("train", "evaluate"):
            raise ValueError("mode must be 'train' or 'evaluate'")
        if self.lag not in (1, 2):
            raise ValueError("lag must be 1 or 2")
        if self.trend not in ("central", "random"):
            raise ValueError("trend must be 'central' or 'random'")
        if self.signals not in ("both", "own"):
            raise ValueError("signals must be 'both' or 'own'")


class InsurancePricingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, reward_params: RewardParams, config: EnvConfig = EnvConfig(),
                 settings: EnvSettings = EnvSettings()):
        super().__init__()
        settings.validate()
        if settings.mode == "train" and not reward_params.stop_at_ruin:
            raise ValueError("training mode requires reward_params.stop_at_ruin = True")
        if settings.mode == "evaluate" and reward_params.stop_at_ruin:
            raise ValueError("evaluation mode requires reward_params.stop_at_ruin = False")
        self.params, self.config, self.settings = reward_params, config, settings
        self.inputs = load_env_inputs(config)
        self.K = self.inputs["k_model"]
        self.pop = national_population(config.sex)
        self.n = config.n
        self.dk_central = trend_dk(self.K, self.n, "central")
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=OBS_LOW, high=OBS_HIGH, shape=(N_FEATURES,), dtype=np.float32)
        self._run, self._episode = 0, 0
        self._book = None

    # ----------------------------------------------------------------------------------- reset
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if seed is not None:                      # a new training run: restart the episode count
            self._run, self._episode = int(seed), 0
        if "book_seed" in options:
            book_seed = tuple(options["book_seed"])
            if book_seed[0] != SEED_ROOT or book_seed[1] not in (TAG_EVAL, TAG_CHECK):
                raise ValueError("an explicit book_seed must be (20261105, 2 or 3, ...)")
        else:
            book_seed = (SEED_ROOT, TAG_TRAIN, self._run, self._episode)
            self._episode += 1
        scenario = options.get("scenario")
        if scenario is not None and self.settings.mode == "train":
            raise ValueError("scenarios are never used in training (protocol §12 guard)")
        self._book = self._draw_book(book_seed, scenario)
        return self._observation(terminal=False), self._info()

    def _draw_book(self, book_seed, scenario):
        c, d, n = self.config, self.inputs, self.n
        rngs = dict(zip(STREAMS, (np.random.default_rng(s)
                                  for s in np.random.SeedSequence(book_seed).spawn(len(STREAMS)))))
        sc = scenario or {}
        # trend, shocks, macro
        if sc.get("dk") is not None:
            dk = trend_dk(self.K, n, "replay", dk=sc["dk"])
        else:
            dk = trend_dk(self.K, n, self.settings.trend, rng=rngs["trend"])
        # central trend = the frozen basis itself (exact); the k model only when the trend departs from it
        central = sc.get("dk") is None and self.settings.trend == "central"
        shock = (replay_shock(sc["theta_pop"], sc.get("theta_ins")) if sc.get("theta_pop") is not None
                 else draw_training_shock(rngs["shocks"], n))
        macro = (replay_macro(sc["macro"]) if sc.get("macro") is not None
                 else draw_training_macro(rngs["macro"], n))
        extra = np.asarray(sc.get("extra_deaths", np.zeros(n)), dtype=float)
        for name, arr in (("theta_pop", shock["theta_pop"]), ("macro", macro), ("extra_deaths", extra)):
            if len(arr) != n:
                raise ValueError(f"{name} path must cover the {n}-year term")
        # the book's true mortality, the basis expectation, and the pre-drawn deaths
        q_true = self._book_q(dk, shock["theta_ins"], central)
        in_force = np.empty(n + 1)
        deaths = np.empty(n)
        in_force[0] = c.N
        for t in range(n):
            D = book_deaths(rngs["own_deaths"], in_force[t], q_true[t])
            deaths[t] = apply_catastrophe(D, in_force[t], extra[t])
            in_force[t + 1] = in_force[t] - deaths[t]
        expected = in_force[:n] * d["q_basis"]
        # national signal: current age +/- 5, population shock, actual trend; expected on the basis
        nat_ae = np.empty(n)
        for t in range(n):
            E = national_expected(self.K, self.pop, c.x + t, self.dk_central[t])
            nat_ae[t] = national_deaths(rngs["national_deaths"], self.K, self.pop, c.x + t, dk[t],
                                        shock["theta_pop"][t]) / E
        book = {"seed": book_seed, "dk": dk, "central": central, "shock": shock, "macro": macro, "extra": extra,
                "q_true": q_true, "deaths": deaths, "in_force": in_force, "expected": expected,
                "national_ae": nat_ae, "m_prev": 1.0, "ruined": False, "ruin_year": None,
                "done": False, "last": {}}
        # policy year 0 with m_0 = 1 (A2-a), not an agent step
        state, flow = roll_year(start_state(c.N, d["capital"]), 1.0, deaths[0], d["P"], d["V"], c.i)
        if flow["ruin"]:
            if self.settings.mode == "train":
                raise RuntimeError("ruin in policy year 0 of a training book (should be impossible: "
                                   "no year-0 shocks or catastrophes in training)")
            book["ruined"], book["ruin_year"] = True, 0
        book["state"], book["last"] = state, {"year": 0, "m": 1.0, **flow}
        return book

    # ------------------------------------------------------------------------------------ step
    def step(self, action):
        b = self._book
        if b is None or b["done"]:
            raise RuntimeError("step() called before reset() or after the episode ended")
        a = np.asarray(action, dtype=float).reshape(-1)
        if a.shape != (1,) or not np.isfinite(a[0]):
            raise ValueError(f"action must be one finite number, got {action!r}")
        m = 1.0 + ACTION_HALF_RANGE * float(np.clip(a[0], -1.0, 1.0))
        if b["ruined"]:                            # evaluation only: premium frozen after ruin
            m = 1.0
        c, d, st = self.config, self.inputs, b["state"]
        t = st.t
        new_state, flow = roll_year(st, m, b["deaths"][t], d["P"], d["V"], c.i)
        first_ruin = flow["ruin"] and not b["ruined"]
        comp = step_reward(self.params, st, m, b["m_prev"], b["q_true"], d["P"], d["V"], c.i,
                           d["capital"], self.n, d["E0"], ruin_this_year=first_ruin, q_fair=self._fair_q(t))
        if first_ruin:
            b["ruined"], b["ruin_year"] = True, t
        b["state"], b["m_prev"] = new_state, m
        b["last"] = {"year": t, "m": m, **flow, "reward_components": comp}
        terminated = new_state.t == self.n or (self.settings.mode == "train" and b["ruined"])
        b["done"] = terminated
        obs = self._observation(terminal=new_state.t == self.n)
        return obs, float(comp["total"]), bool(terminated), False, self._info()

    # --------------------------------------------------------------------- fairness mortality
    def _fair_q(self, t):
        """q_fair for the decision in policy year t (amendment 3). Entries for years >= t are used."""
        b, c = self._book, self.config
        theta = b["shock"]["theta_ins"]
        theta_ref = np.ones(self.n)
        h = 0
        while h < self.n:                          # each run of consecutive shocked years is one shock
            if theta[h] != 1.0:
                start = h
                while h < self.n and theta[h] != 1.0:
                    h += 1
                if start <= t - 1:                 # began at or before the last completed year
                    theta_ref[start:h] = theta[start:h]
            else:
                h += 1
        if b["central"]:                           # realised = expected = the frozen basis
            return self._book_q(None, theta_ref, True)
        # trend: realised to t - 1, then the expected path (the central path's yearly steps = drift)
        dk_ref = b["dk"].copy()
        dk_ref[t:] = b["dk"][t - 1] + (self.dk_central[t:] - self.dk_central[t - 1])
        return self._book_q(dk_ref, theta_ref, False)

    def _book_q(self, dk, theta_ins, central):
        """Book mortality min(theta * alpha * q_pop, 1): on the frozen basis q (already alpha-scaled by
        insured_q in B1) when the trend is central, otherwise rebuilt from the k model (B2)."""
        if central:
            return np.minimum(np.asarray(theta_ins) * self.inputs["q_basis"], 1.0)
        return book_q(q_pop_diagonal(self.K, self.config.x, dk), self.config.alpha, theta_ins)

    # ----------------------------------------------------------------------- observation, info
    def _observation(self, terminal):
        b, c, d = self._book, self.config, self.inputs
        st = b["state"]
        nat = b["national_ae"] if self.settings.signals == "both" else np.ones(self.n)
        surplus_t = st.assets - st.in_force * d["V"][st.t]
        return build_observation(st.t, self.n, surplus_t, d["capital"], c.i, b["deaths"], b["expected"],
                                 nat, b["m_prev"], b["macro"], lag=self.settings.lag, terminal=terminal)

    def _info(self):
        b = self._book
        st, last = b["state"], b["last"]
        t_done = last["year"]
        return {"book_seed": b["seed"], "policy_year": t_done, "calendar_year": 2019 + t_done,
                "m": last["m"], "premium": last["premium"], "claims": last["claims"],
                "deaths": float(b["deaths"][t_done]), "in_force": st.in_force, "assets": last["assets"],
                "liability": last["liability"], "surplus": last["surplus"], "ruin_now": last["ruin"],
                "ruined": b["ruined"], "ruin_year": b["ruin_year"],
                "theta_pop": float(b["shock"]["theta_pop"][t_done]),
                "theta_ins": float(b["shock"]["theta_ins"][t_done]),
                "shock": b["shock"]["info"], "reward_components": last.get("reward_components")}


def make_env(reward_params, config=EnvConfig(), settings=EnvSettings()):
    """One environment wrapped in Monitor (episode returns and lengths for the learning curves)."""
    from stable_baselines3.common.monitor import Monitor
    return Monitor(InsurancePricingEnv(reward_params, config, settings))


# ---------------------------------------------------------------------------------------------
# C1-C5 checks (with the TEST reward parameters of B7; the real weights are set at F2)
# ---------------------------------------------------------------------------------------------

def _test_params(stop_at_ruin=True):
    from reward import TEST
    return RewardParams(TEST.lam_fair, TEST.lam_smooth, TEST.c_ruin, TEST.phi, TEST.gamma, stop_at_ruin)


def check_stage_c():
    from accounts import roll_year as roll
    res = {}
    env = InsurancePricingEnv(_test_params())

    # C1: spaces
    assert env.action_space.shape == (1,) and env.action_space.dtype == np.float32
    assert env.observation_space.shape == (N_FEATURES,) and env.observation_space.dtype == np.float32

    # C2: reset processes year 0 with m_0 = 1; same seed -> same book; next episode -> new book
    obs0, info0 = env.reset(seed=7)
    b = env._book
    assert b["seed"] == (SEED_ROOT, TAG_TRAIN, 7, 0) and b["state"].t == 1 and info0["m"] == 1.0
    d = env.inputs
    st, _ = roll(start_state(env.config.N, d["capital"]), 1.0, b["deaths"][0], d["P"], d["V"], env.config.i)
    assert st == b["state"], "year 0 not processed with m_0 = 1"
    deaths0 = b["deaths"].copy()
    env.reset()
    assert env._book["seed"] == (SEED_ROOT, TAG_TRAIN, 7, 1)
    obs_r, _ = env.reset(seed=7)
    assert np.array_equal(obs_r, obs0) and np.array_equal(env._book["deaths"], deaths0), "same seed, different book"
    e1 = InsurancePricingEnv(_test_params(), settings=EnvSettings())
    e1.reset(options={"book_seed": (SEED_ROOT, TAG_CHECK, 1, 0)})
    e2 = InsurancePricingEnv(_test_params(), settings=EnvSettings())
    e2.reset(options={"book_seed": (SEED_ROOT, TAG_CHECK, 1, 0)})
    assert np.array_equal(e1._book["deaths"], e2._book["deaths"])
    for bad in ({"book_seed": (SEED_ROOT, TAG_TRAIN, 1, 0)}, {"book_seed": (1, 2, 3)},
                {"scenario": {"theta_pop": np.ones(20)}}):
        try:
            env.reset(options=bad)
            raise AssertionError(f"bad reset options NOT refused: {bad}")
        except ValueError:
            pass

    # C3: a full episode at a = 0 (m = 1) runs 19 decisions, ends with terminated, never truncated
    env.reset(seed=11)
    steps, total, rows = 0, 0.0, []
    while True:
        obs, r, term, trunc, info = env.step(np.array([0.0], dtype=np.float32))
        assert env.observation_space.contains(obs) and not trunc
        steps += 1
        total += r
        rows.append((info["calendar_year"], info["m"], info["deaths"], info["surplus"],
                     info["reward_components"]["fairness"] + 0.0, info["ruined"]))   # + 0.0: no "-0"
        if term:
            break
    assert steps == env.n - 1 and obs[0] == 0.0, "episode length or terminal observation wrong"
    assert all(row[1] == 1.0 and row[4] == 0.0 for row in rows), "static premium charged or overcharged"
    try:
        env.step(np.array([0.0], dtype=np.float32))
        raise AssertionError("step after the end NOT refused")
    except RuntimeError:
        pass
    res["episode"] = rows
    # actions: clipping and NaN
    env.reset(seed=3)
    _, _, _, _, info = env.step(np.array([5.0], dtype=np.float32))
    assert abs(info["m"] - 1.2) < 1e-12
    _, _, _, _, info = env.step(np.array([-5.0], dtype=np.float32))
    assert abs(info["m"] - 0.8) < 1e-12
    try:
        env.step(np.array([np.nan], dtype=np.float32))
        raise AssertionError("NaN action NOT refused")
    except ValueError:
        pass
    # ruin in training ends the episode; in evaluation it continues with m = 1 (A6-a)
    for mode in ("train", "evaluate"):
        e = InsurancePricingEnv(_test_params(stop_at_ruin=(mode == "train")), settings=EnvSettings(mode=mode))
        e.reset(seed=5) if mode == "train" else e.reset(options={"book_seed": (SEED_ROOT, TAG_CHECK, 9, 0)})
        e._book["state"] = BookState(t=1, in_force=e._book["state"].in_force, assets=0.0)  # force a deficit
        _, r, term, _, info = e.step(np.array([1.0], dtype=np.float32))
        assert info["ruined"] and info["reward_components"]["ruin"] == -1.0
        if mode == "train":
            assert term
        else:
            assert not term
            _, _, _, _, info = e.step(np.array([1.0], dtype=np.float32))
            assert info["m"] == 1.0 and info["reward_components"]["ruin"] == 0.0
    # evaluation scenario replay: shock path and catastrophe deaths are used
    ev = InsurancePricingEnv(_test_params(stop_at_ruin=False), settings=EnvSettings(mode="evaluate"))
    theta = np.ones(20); theta[2] = 1.08
    extra = np.zeros(20); extra[0] = 5
    ev.reset(options={"book_seed": (SEED_ROOT, TAG_CHECK, 2, 0),
                      "scenario": {"theta_pop": theta, "extra_deaths": extra}})
    ref = InsurancePricingEnv(_test_params(stop_at_ruin=False), settings=EnvSettings(mode="evaluate"))
    ref.reset(options={"book_seed": (SEED_ROOT, TAG_CHECK, 2, 0),
                       "scenario": {"theta_pop": theta}})
    assert ev._book["deaths"][0] == ref._book["deaths"][0] + 5
    assert ev._book["q_true"][2] / ref._book["q_true"][2] == 1.0
    assert abs(ev._book["q_true"][2] / (env.inputs["q_basis"][2]) - 1.08) < 1e-12
    # fairness timing (amendment 3): a shock counts only from the decision after its first year
    from reward import fair_multiplier
    dd = ev.inputs
    mf = lambda e, t: fair_multiplier(e._fair_q(t), dd["V"], dd["P"], t, e.config.i)
    th = np.ones(20); th[10:15] = 1.3                                   # 2029-2033 shock
    ev.reset(options={"book_seed": (SEED_ROOT, TAG_CHECK, 3, 0), "scenario": {"theta_pop": th}})
    mfs = [mf(ev, t) for t in range(1, 20)]
    assert all(v == 1.0 for v in mfs[:10]), "fair reference sees a shock before its first year is complete"
    assert all(v > 1.0 for v in mfs[10:14]) and all(v == 1.0 for v in mfs[14:])
    th = np.ones(20); th[2] = 1.08                                      # one-year 2021 shock
    ev.reset(options={"book_seed": (SEED_ROOT, TAG_CHECK, 3, 1), "scenario": {"theta_pop": th}})
    assert all(mf(ev, t) == 1.0 for t in range(1, 20)), "a one-year shock should never raise m_f"
    ev.reset(options={"book_seed": (SEED_ROOT, TAG_CHECK, 3, 2), "scenario": {"theta_pop": np.ones(20)}})
    assert all(np.array_equal(ev._fair_q(t), dd["q_basis"]) for t in range(1, 20)), "no shock: q_fair != basis"
    er = InsurancePricingEnv(_test_params(), settings=EnvSettings(trend="random"))
    er.reset(seed=4)
    from mortality import book_q as bq, q_pop_diagonal as qpd
    for t in (1, 8, 15):                                                # realised to t - 1, drift after
        dk_ref = er._book["dk"].copy()
        dk_ref[t:] = er._book["dk"][t - 1] + (er.dk_central[t:] - er.dk_central[t - 1])
        theta_ref = np.ones(20)
        info = er._book["shock"]["info"]
        if info["shock"] and info["start"] <= t - 1:
            theta_ref = er._book["shock"]["theta_ins"]
        assert np.array_equal(er._fair_q(t), bq(qpd(er.K, 40, dk_ref), 0.6, theta_ref))
    res["fair_timing"] = [round(v, 4) for v in mfs]

    # sensitivities: own-only holds the national feature at 0; lag 2 and random trend run
    eo = InsurancePricingEnv(_test_params(), settings=EnvSettings(signals="own"))
    o, _ = eo.reset(seed=1)
    assert o[5] == 0.0
    for s in (EnvSettings(lag=2), EnvSettings(trend="random")):
        InsurancePricingEnv(_test_params(), settings=s).reset(seed=1)

    # C4: Gymnasium and stable-baselines3 environment checkers, warnings treated as failures
    from gymnasium.utils.env_checker import check_env as gym_check
    from stable_baselines3.common.env_checker import check_env as sb3_check
    for cfg in (EnvConfig(), EnvConfig(x=60, n=10)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gym_check(InsurancePricingEnv(_test_params(), cfg), skip_render_check=True)
            sb3_check(InsurancePricingEnv(_test_params(), cfg), warn=True)

    # C5: make_env with Monitor records episode returns and lengths
    menv = make_env(_test_params())
    menv.reset(seed=2)
    menv.action_space.seed(2)                     # reproducible random actions for this check
    done, ep = False, None
    while not done:
        _, _, term, trunc, info = menv.step(menv.action_space.sample())
        done = term or trunc
        ep = info.get("episode")
    assert ep is not None and ep["l"] >= 1
    res["monitor"] = ep
    return res


def main():
    r = check_stage_c()
    print("Stage C: InsurancePricingEnv")
    print("  C1 spaces: action Box(-1, 1, (1,)) -> m = 1 + 0.2 a; observation Box(-10, 10, (11,)), float32")
    print("  C2 reset: year 0 processed with m_0 = 1; training seeds (20261105, 1, run, episode); same seed ->")
    print("     identical book; explicit seeds only with tags 2 (evaluation) or 3 (checks); scenarios refused in training")
    print("  C3 step: static episode (Male 40/20, alpha 0.6, seed 11):")
    print("     year     m  deaths  surplus (LKR m)  fairness  ruined")
    for y, m, dth, s, f, ru in r["episode"]:
        print(f"     {y}  {m:.2f}  {dth:6.0f}  {s:14.2f}  {f:8.4f}  {ru}")
    print("     19 decisions, terminated at the end of the term, never truncated; step after the end refused;")
    print("     actions clipped to [0.8, 1.2]; NaN refused; ruin ends training episodes, evaluation continues at m = 1;")
    print("     scenario shocks and catastrophe deaths replayed; own-only, lag-2 and random-trend settings run")
    print("  fairness reference (amendment 3): shock 2029-33 counts from the 2030 decision; m_f by decision year:")
    print("     " + " ".join(f"{2020 + k}:{v:.3f}" for k, v in enumerate(r["fair_timing"])))
    print("     a one-year 2021 shock never raises m_f (recovery allowance only); no shock: q_fair = basis exactly;")
    print("     random trend: realised to t - 1, expected path after")
    print("  C4 Gymnasium check_env and stable-baselines3 check_env: pass with no warnings (Male 40/20 and 60/10)")
    print(f"  C5 make_env + Monitor: episode return {r['monitor']['r']:+.4f}, length {r['monitor']['l']}")
    print("Stage C: PASS")


if __name__ == "__main__":
    main()