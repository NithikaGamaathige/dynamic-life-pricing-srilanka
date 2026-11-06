"""
F2 -- reward audit with fixed policies (protocol A8-g step 2). No PPO.

    python src/environment/reward_audit.py        (about 10-20 minutes; progress is printed)

Why the audit can be done once for every set of weights. Per book, with unit weights, the
environment's reward components give the discounted sums (gamma = 0.99, k = decision index):
    O = sum_k gamma^k O_k              overcharge (share of E0)
    M = sum_k gamma^k (m_k - m_{k-1})^2  smoothness
    R = gamma^tau 1{ruin}              ruin, tau = decision index of the ruin year
    H = sum_k gamma^k shaping_k        shaping (expected over this year's deaths, A8-f)
so the return under any weights is  -lam_fair O - lam_smooth M - C_ruin R + H. The book (deaths,
shocks) does not depend on the premium, and in training the episode ends at ruin, which depends on
the policy but not on the weights. Hence one run per policy gives the score under every weight.
Potential-based shaping: H telescopes in expectation to -Phi(rho_1), and rho_1 (after year 0,
m_0 = 1) is the same for every policy on the same book, so the shaping cannot change which policy
scores higher, whatever Phi is (Ng, Harada & Russell 1999). The audit confirms this numerically and
measures what the expected shaping (A8-f) buys: the SD of H against the realised version
H_real = sum_k gamma^k (gamma Phi(rho_{k+1}) - Phi(rho_k)) = -Phi(rho_1) pathwise.

Policies: constant m = 0.8, 0.9, 1.0, 1.05, 1.1, 1.2; random (a ~ U[-1, 1]); the credibility rule
(E2). Books: the training generator (50% no shock, A4-b), training mode (stop at ruin), Male
40/20, alpha 0.6, central trend; 10,000 books per policy, the same books for every policy;
book seeds (20261105, 3, 95, j). Also: the expected cost of the generator's shocks to the static
insurer (the reference for the agent's implicit loading, protocol §4 "required report").
Writes results/tables/reward_audit_components.csv (per policy: means and SEs of O, M, R, H, H_real,
ruin rate, mean m) and results/tables/reward_audit_generator_cost.csv.
Protocol: docs/environment_protocol.md §8 (A8-g) and the Stage F notes.
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "baseline"))
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
import life_functions as L
from evaluate import CredibilityPolicy, m_to_action
from inputs import EnvConfig
from insurance_env import SEED_ROOT, TAG_CHECK, EnvSettings, InsurancePricingEnv
from reward import RewardParams, surplus_ratio
from shocks import draw_training_shock

TABLES = REPO_ROOT / "results" / "tables"
BOOKS = 10_000
CHECK = 95
GAMMA = 0.99
Z_CAPITAL = norm.ppf(0.995)                       # 2.576: the capital is a 99.5% quantile


def phi_audit(rho):
    """Potential used in the audit (in units of the ruin penalty): minus an approximate probability
    of eventual ruin given the surplus ratio, N(-2.576 rho): 0.5% on the no-shock path (rho = 1),
    50% at rho = 0. Only the variance of H depends on it, never the ranking."""
    return -norm.cdf(-Z_CAPITAL * np.asarray(rho, dtype=float))


UNIT = RewardParams(lam_fair=1.0, lam_smooth=1.0, c_ruin=1.0, phi=phi_audit, gamma=GAMMA, stop_at_ruin=True)


class Const:
    def __init__(self, m):
        self.name, self.m = f"constant {m:.2f}", m

    def act(self, known, j):
        return m_to_action(self.m)


class Rand:
    name = "random"

    def act(self, known, j):
        return float(self.rng.uniform(-1, 1))


class Cred:
    name = "credibility"

    def __init__(self):
        self.rule = CredibilityPolicy()

    def act(self, known, j):
        return self.rule.act(None, known)


def run_policy(policy, env, books=BOOKS):
    c, d, n = env.config, env.inputs, env.n
    q, u, i = d["q_basis"], d["capital"], c.i
    out = {k: np.zeros(books) for k in ("O", "M", "R", "H", "H_real", "ruin", "mean_m", "rho1")}
    for j in range(books):
        if isinstance(policy, Rand):
            policy.rng = np.random.default_rng(np.random.SeedSequence((SEED_ROOT, TAG_CHECK, CHECK, j, 1)))
        obs, info = env.reset(options={"book_seed": (SEED_ROOT, TAG_CHECK, CHECK, j)})
        IN, deaths, expected, ms = [float(c.N)], [info["deaths"]], [c.N * q[0]], []
        rho = surplus_ratio(info["surplus"], u, i, 1)
        out["rho1"][j] = rho
        for t in range(1, n):
            k = t - 1
            a = policy.act({"t": t, "deaths": np.array(deaths), "expected": np.array(expected)}, j)
            IN.append(info["in_force"])
            obs, r, term, trunc, info = env.step(np.array([a], dtype=np.float32))
            comp = info["reward_components"]
            g = GAMMA ** k
            out["O"][j] += g * -comp["fairness"]
            out["M"][j] += g * -comp["smoothness"]
            out["R"][j] += g * -comp["ruin"]
            out["H"][j] += g * comp["shaping"]
            rho_next = surplus_ratio(info["surplus"], u, i, t + 1)
            phi_next = 0.0 if (t + 1 == n or info["surplus"] < 0) else float(phi_audit(rho_next))
            out["H_real"][j] += g * (GAMMA * phi_next - float(phi_audit(rho)))
            rho = rho_next
            ms.append(info["m"])
            deaths.append(info["deaths"])
            expected.append(IN[t] * q[t])
            if term:
                break
        out["ruin"][j] = float(info["ruined"])
        out["mean_m"][j] = float(np.mean(ms))
    return out


def generator_cost(env, draws=200_000):
    """Expected PV loss of the static insurer over the training generator's shocks, share of E0
    (exact valuation of each drawn shock path; no deaths simulated)."""
    c, d = env.config, env.inputs
    rng = np.random.default_rng(np.random.SeedSequence((SEED_ROOT, TAG_CHECK, 96)))
    L0 = np.empty(draws)
    for j in range(draws):
        sh = draw_training_shock(rng, c.n)
        qs = np.minimum(sh["theta_ins"] * d["q_basis"], 1.0)
        L0[j] = c.N * L.expected_loss(qs, c.i, d["P"])
    return float(L0.mean() / d["E0"]), float(L0.std(ddof=1) / np.sqrt(draws) / d["E0"]), float(L0.mean())


def main():
    env = InsurancePricingEnv(UNIT, EnvConfig(), EnvSettings(mode="train"))
    policies = [Const(m) for m in (0.8, 0.9, 1.0, 1.05, 1.1, 1.2)] + [Rand(), Cred()]
    rows = []
    print(f"F2 reward audit: {BOOKS:,} training-generator books per policy (Male 40/20, alpha 0.6, stop at ruin)")
    res = {}
    for p in policies:
        t0 = time.time()
        res[p.name] = run_policy(p, env)
        print(f"    {p.name}: {time.time() - t0:.0f} s", flush=True)
    rho1 = res["constant 1.00"]["rho1"]
    for name, o in res.items():
        assert np.array_equal(o["rho1"], rho1), "policies saw different books"
        row = {"policy": name, "books": BOOKS}
        for k in ("O", "M", "R", "H", "H_real", "ruin", "mean_m"):
            row[k] = float(o[k].mean())
            row[k + "_se"] = float(o[k].std(ddof=1) / np.sqrt(BOOKS))
        row["H_sd"], row["H_real_sd"] = float(o["H"].std(ddof=1)), float(o["H_real"].std(ddof=1))
        rows.append(row)
    target = float(-phi_audit(rho1).mean() * -1)          # E[-Phi(rho_1)] is the telescoped shaping
    cost, cost_se, cost_lkr = generator_cost(env)
    with open(TABLES / "reward_audit_components.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    with open(TABLES / "reward_audit_generator_cost.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["x", "n", "alpha", "draws", "expected_static_loss_share_E0", "se", "expected_static_loss_LKR_m"])
        w.writerow([40, 20, 0.6, 200_000, repr(cost), repr(cost_se), repr(cost_lkr)])
    print("  policy          O (overcharge)    M (smooth)        R (ruin)          ruin    mean m   "
          "H exp. (SD)       H real. (SD)")
    for r in rows:
        print(f"  {r['policy']:<15} {r['O']:.4f} ({r['O_se']:.4f})  {r['M']:.5f} ({r['M_se']:.5f})  "
              f"{r['R']:.4f} ({r['R_se']:.4f})  {r['ruin']:6.2%}  {r['mean_m']:.4f}   "
              f"{r['H']:+.4f} ({r['H_sd']:.4f})  {r['H_real']:+.4f} ({r['H_real_sd']:.4f})")
    print(f"  telescoped shaping -E[Phi(rho_1)] = {-target:+.4f} for every policy")
    print(f"  generator: expected static loss {cost:.4%} of E0 (SE {cost_se:.4%}) = LKR {cost_lkr:.2f}m")


if __name__ == "__main__":
    main()
