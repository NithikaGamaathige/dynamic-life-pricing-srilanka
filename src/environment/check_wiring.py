"""
C6 -- independent wiring check for InsurancePricingEnv.

    python src/environment/check_wiring.py

Rebuilds complete episodes WITHOUT the environment class: each book is re-drawn from its seed with
the B modules' generators, and every observation, reward, asset and surplus is recomputed step by
step from the protocol formulas (written out here by hand: the year's accounts, the 11 features, the
expected shaping over the FULL binomial support, the fairness reference with amendment 3, smoothness
and ruin). The environment must agree exactly (observations identical; money and rewards to 1e-12).
This catches wrong arguments, wrong years, wrong mortality and wrong order between modules, which the
module checks alone cannot.

Coverage: Male 40/20 (alpha 0.6 and 0.5) and Male 60/10; settings main, lag 2, random trend,
own-book-only; 15 training books each (180 episodes); random actions including out-of-range values;
B7 test reward parameters.

Protocol: docs/environment_protocol.md §2, §7, §8, §10 and amendment 3.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
from inputs import EnvConfig
from insurance_env import SEED_ROOT, TAG_TRAIN, EnvSettings, InsurancePricingEnv, _test_params
from macro import draw_training_macro, standardise
from mortality import national_deaths, national_expected, national_population, q_pop_diagonal, trend_dk
from shocks import draw_training_shock


def reference_episode(env, settings, seed_tuple, actions, params):
    """Independent re-computation of one training episode (no use of the class's internals)."""
    c, d, K, n = env.config, env.inputs, env.K, env.config.n
    r_tr, r_sh, r_ma, r_de, r_na = (np.random.default_rng(s) for s in np.random.SeedSequence(seed_tuple).spawn(5))
    dk = trend_dk(K, n, settings.trend, rng=r_tr)
    sh = draw_training_shock(r_sh, n)
    mac = draw_training_macro(r_ma, n)
    dkc = trend_dk(K, n, "central")
    central = settings.trend == "central"
    base = d["q_basis"] if central else c.alpha * q_pop_diagonal(K, c.x, dk)
    qt = np.minimum(sh["theta_ins"] * base, 1.0)
    IN, D = [c.N], []
    for t in range(n):
        D.append(int(r_de.binomial(int(IN[t]), qt[t])))
        IN.append(IN[t] - D[t])
    E = [IN[t] * d["q_basis"][t] for t in range(n)]
    pop = national_population()
    nat = [national_deaths(r_na, K, pop, c.x + t, dk[t], sh["theta_pop"][t]) /
           national_expected(K, pop, c.x + t, dkc[t]) for t in range(n)]
    P, V, u, i, v = d["P"], d["V"], d["capital"], c.i, 1 / (1 + c.i)
    A = (u + c.N * P) * (1 + i) - D[0]                      # year 0, m = 1
    out, mprev = [], 1.0
    s_info = sh["info"]
    for t in range(1, n):
        S_t = A - IN[t] * V[t]
        w0 = max(0, t - 3)
        natf = (nat[t - settings.lag] - 1) if t - settings.lag >= 0 else 0.0
        if settings.signals == "own":
            natf = 0.0
        obs = np.array([(n - t) / n, S_t / (u * (1 + i) ** t), D[t - 1] / E[t - 1] - 1,
                        sum(D[:t]) / sum(E[:t]) - 1, sum(D[w0:t]) / sum(E[w0:t]) - 1, natf,
                        (mprev - 1) / 0.2, *standardise(mac[t - 1])])
        obs = np.clip(obs, -10, 10).astype(np.float32)
        m = 1 + 0.2 * float(np.clip(np.float32(actions[t - 1]), -1, 1))
        # expected shaping over the full binomial support
        k = np.arange(IN[t] + 1)
        w = binom.pmf(k, IN[t], qt[t])
        S_k = (A + IN[t] * m * P) * (1 + i) - k - (IN[t] - k) * V[t + 1]
        rho_k = S_k / (u * (1 + i) ** (t + 1))
        phi_k = np.where((t + 1 == n) | (S_k < 0), 0.0, params.phi(rho_k))
        shaping = params.gamma * np.sum(w * phi_k) - params.phi(np.array([S_t / (u * (1 + i) ** t)]))[0]
        # fairness mortality (amendment 3): shock only if begun by t - 1; trend realised to t - 1, then drift
        theta_ref = sh["theta_ins"] if (s_info["shock"] and s_info["start"] <= t - 1) else np.ones(n)
        if central:
            qf = np.minimum(theta_ref * d["q_basis"], 1.0)
        else:
            dk_ref = dk.copy()
            dk_ref[t:] = dk[t - 1] + (dkc[t:] - dkc[t - 1])
            qf = np.minimum(theta_ref * c.alpha * q_pop_diagonal(K, c.x, dk_ref), 1.0)
        qq = qf[t:]
        pp = np.concatenate([[1.0], np.cumprod(1 - qq)])[:-1]
        j = np.arange(len(qq))
        A1p, ap = np.sum(v ** (j + 1) * pp * qq), np.sum(v ** j * pp)
        mf = (A1p - V[t]) / (P * ap)
        mref = mf + max(0.0, u * (1 + i) ** t - S_t) / (IN[t] * P * ap)
        fair = -params.lam_fair * max(0.0, m - mref) * IN[t] * P / d["E0"]
        smooth = -params.lam_smooth * (m - mprev) ** 2
        A = (A + IN[t] * m * P) * (1 + i) - D[t]
        S_next = A - IN[t + 1] * V[t + 1]
        ruin = -params.c_ruin * float(S_next < 0)
        out.append({"obs": obs, "reward": shaping + fair + smooth + ruin, "assets": A, "surplus": S_next,
                    "deaths": D[t], "m": m, "m_f": mf})
        mprev = m
        if S_next < 0:
            break
    return out


def check_wiring():
    rng = np.random.default_rng(np.random.SeedSequence((SEED_ROOT, TAG_TRAIN, 999)))
    worst = {"reward": 0.0, "assets": 0.0, "surplus": 0.0, "m_f": 0.0}
    episodes = shocked = steps = 0
    params = _test_params()
    for cfg in (EnvConfig(), EnvConfig(alpha=0.5), EnvConfig(x=60, n=10)):
        for settings in (EnvSettings(), EnvSettings(lag=2), EnvSettings(trend="random"), EnvSettings(signals="own")):
            env = InsurancePricingEnv(params, cfg, settings)
            for run in range(15):
                actions = rng.uniform(-1.3, 1.3, size=cfg.n)
                ref = reference_episode(env, settings, (SEED_ROOT, TAG_TRAIN, run, 0), actions, params)
                obs, _ = env.reset(seed=run)
                shocked += bool(env._book["shock"]["info"]["shock"])
                for k, r in enumerate(ref):
                    assert np.array_equal(obs, r["obs"]), f"observation differs: {cfg}, {settings}, run {run}, step {k}"
                    obs, rew, term, trunc, info = env.step(np.array([actions[k]], dtype=np.float32))
                    assert info["deaths"] == r["deaths"] and abs(info["m"] - r["m"]) < 1e-15
                    for key, val in (("reward", rew), ("assets", info["assets"]), ("surplus", info["surplus"]),
                                     ("m_f", info["reward_components"]["m_f"])):
                        worst[key] = max(worst[key], abs(val - r[key]))
                    steps += 1
                assert term, "reference and environment disagree on when the episode ends"
                episodes += 1
    for key, val in worst.items():
        assert val < 1e-12, f"{key} differs from the independent calculation by {val:.2e}"
    return episodes, shocked, steps, worst


def main():
    episodes, shocked, steps, worst = check_wiring()
    print("C6 independent wiring check:")
    print(f"  {episodes} episodes ({shocked} with a shock), {steps:,} steps; 3 configurations x 4 settings "
          "(main, lag 2, random trend, own-only); random actions incl. out-of-range")
    print("  every observation identical to the hand calculation; max differences: " +
          ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    print("C6 independent wiring check: PASS")


if __name__ == "__main__":
    main()