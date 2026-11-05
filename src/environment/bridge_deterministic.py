"""
D1-D2 -- deterministic bridge: the environment with m = 1 and expected deaths reproduces Phase 2.

    python src/environment/bridge_deterministic.py

Deterministic mode: inside `expected_deaths()` the environment's binomial draw is replaced by its
mean, D_t = IN_t * q_t (fractional), and catastrophe deaths are added unrounded. Nothing else in
the environment changes: reset() still processes year 0 with m_0 = 1, step() runs the accounts,
reward and observation exactly as in training, and the static policy is a = 0 (m = 1) every year.

D1 (no shock; Male 40/20 and 60/10; alpha 0.5, 0.6, 0.7): every year's in-force, deaths, premium,
   claims, fund (assets - u(1+i)^t) and aggregate reserve equal Phase 2 D4
   (results/tables/expected_cashflows.csv); the surplus is u(1+i)^t; every decision observes a
   surplus ratio of 1 and A/E of 0; the fair multiplier is exactly 1 and no fairness penalty is ever
   charged.
D2 (shocked, theta 1.08 and 1.48, full-term and 2021-only windows of Phase 2 E1): the shortfall
   u(1+i)^t - Surplus_t, the in-force and the booked reserve equal Phase 2 E4
   (results/tables/shortfall_path.csv; Male 40/20, alpha 0.5-0.7, theta 1.0 / 1.08 / 1.48), and the
   present value at issue of the expiry shortfall equals N * L(theta) of Phase 2 E1
   (results/tables/static_failure_L_theta.csv) for both policies and all three alphas.
Tolerance: 1e-12 per policy issued, in units of the sum assured (the B6 and E4 standard); the
L(theta) comparison is relative, 1e-12 (the E4 standard).

Phase 2 tables are read, never rewritten. Book seeds (20261105, 3, check, j), check = 1 (D1) or 2 (D2).
Protocol: docs/environment_protocol.md §2, §6, §10 and the Stage D notes.
"""

import csv
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "baseline"))
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
import insurance_env as ENV
import static_failure_check as E1
from inputs import EnvConfig
from insurance_env import SEED_ROOT, TAG_CHECK, EnvSettings, InsurancePricingEnv, _test_params

TABLES = REPO_ROOT / "results" / "tables"
LKR_PER_UNIT = 1e6                      # S = 1 in code = LKR 1m
TOL = 1e-12                             # per policy issued, in units of S
ALPHAS = (0.5, 0.6, 0.7)
POLICIES = ((40, 20), (60, 10))
THETAS = (E1.THETA_EVIDENCE, E1.THETA_STRESS)
STATIC = np.array([0.0], dtype=np.float32)         # a = 0 -> m = 1


@contextmanager
def expected_deaths():
    """Deterministic mode: the binomial draw replaced by its mean (everything else unchanged)."""
    saved = ENV.book_deaths, ENV.apply_catastrophe

    def mean_deaths(rng, in_force, q):
        if not (0.0 <= q <= 1.0):
            raise ValueError(f"death probability {q} outside [0, 1]")
        return in_force * q

    ENV.book_deaths = mean_deaths
    ENV.apply_catastrophe = lambda deaths, in_force, extra: min(deaths + float(extra), in_force)
    try:
        yield
    finally:
        ENV.book_deaths, ENV.apply_catastrophe = saved


def read_csv(name):
    with open(TABLES / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def theta_path(n, window, theta):
    """The Phase 2 E1 shock as a theta path by policy year (window_mask from Phase 2 itself)."""
    return np.where(E1.window_mask(n, window), theta, 1.0)


def run_static(env, book_seed, theta):
    """One deterministic book at m = 1 with the given theta path (always explicit: without a scenario
    the environment would draw a training shock). Returns per-year arrays (policy years 0..n-1) and
    the decision-time observations and reward components (decisions 1..n-1)."""
    n = env.n
    with expected_deaths():
        obs, info = env.reset(options={"book_seed": book_seed, "scenario": {"theta_pop": theta}})
        infos, observations, comps = [info], [obs], []
        for _ in range(1, n):
            obs, _, term, trunc, info = env.step(STATIC)
            infos.append(info)
            comps.append(info["reward_components"])
            if not term:
                observations.append(obs)
    assert term and not trunc and len(infos) == n
    c, u, i = env.config, env.inputs["capital"], env.config.i
    out = {k: np.array([f[k] for f in infos]) for k in ("premium", "claims", "deaths", "assets", "liability",
                                                         "surplus", "m")}
    out["in_force_start"] = np.concatenate([[c.N], [f["in_force"] for f in infos[:-1]]])
    out["in_force_end"] = np.array([f["in_force"] for f in infos])
    out["path"] = u * (1 + i) ** np.arange(1, n + 1)          # u(1+i)^(t+1): capital on its no-shock path
    out["observations"], out["components"] = observations, comps
    return out


def check_d1():
    rows = [r for r in read_csv("expected_cashflows.csv")
            if r["grid"] == "central" and r["sex"] == "Male" and r["basis"] == "adopted"]
    worst, cases = 0.0, 0
    for x, n in POLICIES:
        for alpha in ALPHAS:
            env = InsurancePricingEnv(_test_params(stop_at_ruin=False), EnvConfig(x=x, n=n, alpha=alpha),
                                      EnvSettings(mode="evaluate"))
            r = run_static(env, (SEED_ROOT, TAG_CHECK, 1, cases), np.ones(n))
            ref = sorted((row for row in rows if float(row["alpha"]) == alpha and int(row["x"]) == x
                          and int(row["n"]) == n), key=lambda row: int(row["policy_year"]))
            assert len(ref) == n, f"{x}/{n} alpha {alpha}: {len(ref)} Phase 2 rows"
            col = lambda k: np.array([float(row[k]) for row in ref])
            N = env.config.N
            pairs = (("in-force", r["in_force_start"], col("in_force_start")),
                     ("deaths", r["deaths"], col("expected_deaths")),
                     ("premiums", r["premium"], col("premiums_LKR") / LKR_PER_UNIT),
                     ("claims", r["claims"], col("claims_LKR") / LKR_PER_UNIT),
                     ("fund", r["assets"] - r["path"], col("fund_end_LKR") / LKR_PER_UNIT),
                     ("reserve", r["liability"], col("reserve_end_LKR") / LKR_PER_UNIT),
                     ("surplus", r["surplus"], r["path"]))
            for name, got, want in pairs:
                gap = float(np.max(np.abs(got - want))) / N
                assert gap < TOL, f"D1 {x}/{n} alpha {alpha}: {name} differs from Phase 2 by {gap:.2e} per policy"
                worst = max(worst, gap)
            assert np.all(r["m"] == 1.0)
            for o in r["observations"]:                       # on-track book, as the agent sees it
                assert abs(o[1] - 1.0) < 1e-6 and np.all(np.abs(o[2:5]) < 1e-6), "on-track book misread"
            for comp in r["components"]:
                assert abs(comp["m_f"] - 1.0) < 1e-12 and comp["fairness"] == 0.0
            cases += 1
    return cases, worst


def check_d2():
    sp = [r for r in read_csv("shortfall_path.csv") if r["sex"] == "Male" and r["basis"] == "adopted"]
    Lt = [r for r in read_csv("static_failure_L_theta.csv") if r["sex"] == "Male" and r["basis"] == "adopted"]
    worst, worst_L, paths, headline, j = 0.0, 0.0, 0, None, 0
    for x, n in POLICIES:
        for alpha in ALPHAS:
            env = InsurancePricingEnv(_test_params(stop_at_ruin=False), EnvConfig(x=x, n=n, alpha=alpha),
                                      EnvSettings(mode="evaluate"))
            N, u, i = env.config.N, env.inputs["capital"], env.config.i
            v = 1 / (1 + i)
            for window in E1.WINDOWS:
                for theta in (1.0,) + THETAS:
                    r = run_static(env, (SEED_ROOT, TAG_CHECK, 2, j), theta_path(n, window, theta))
                    j += 1
                    # shortfall at each 1 January t = 0..n: u(1+i)^t - Surplus_t (0 at issue)
                    SF = np.concatenate([[0.0], r["path"] - r["surplus"]])
                    IN = np.concatenate([[N], r["in_force_end"]])
                    R = np.concatenate([[0.0], r["liability"]])
                    if (x, n) == (40, 20):                     # Phase 2 E4 covers the headline policy
                        ref = sorted((row for row in sp if float(row["alpha"]) == alpha and row["window"] == window
                                      and float(row["theta"]) == theta), key=lambda row: int(row["t"]))
                        assert len(ref) == n + 1
                        col = lambda k: np.array([float(row[k]) for row in ref])
                        for name, got, want in (("shortfall", SF, col("shortfall_LKR") / LKR_PER_UNIT),
                                                ("in-force", IN, col("in_force_shocked")),
                                                ("reserve", R, col("required_reserve_LKR") / LKR_PER_UNIT)):
                            gap = float(np.max(np.abs(got - want))) / N
                            assert gap < TOL, (f"D2 {x}/{n} alpha {alpha} {window} theta {theta}: {name} differs "
                                               f"from Phase 2 E4 by {gap:.2e} per policy")
                            worst = max(worst, gap)
                        paths += 1
                        if alpha == 0.6 and window == "full_term" and theta == E1.THETA_EVIDENCE:
                            headline = SF[2032 - 2019]
                    if theta == 1.0:
                        assert np.max(np.abs(SF)) / N < TOL, "no shock must mean no shortfall"
                        continue
                    # PV at issue of the expiry shortfall = N * L(theta) (Phase 2 E1)
                    e1 = [row for row in Lt if float(row["alpha"]) == alpha and int(row["x"]) == x
                          and int(row["n"]) == n and row["window"] == window and float(row["theta"]) == theta]
                    assert len(e1) == 1
                    rel = abs(v ** n * SF[n] / (N * float(e1[0]["L"])) - 1)
                    assert rel < 1e-12, f"D2 {x}/{n} alpha {alpha} {window} theta {theta}: PV at expiry off by {rel:.1e}"
                    worst_L = max(worst_L, rel)
    return paths, worst, worst_L, headline, j


def main():
    print("D1-D2 deterministic bridge (m = 1, expected deaths, central trend):")
    cases, w1 = check_d1()
    print(f"  D1 no shock, {cases} configurations (Male 40/20 and 60/10 x alpha 0.5/0.6/0.7): in-force, deaths, "
          f"premiums, claims, fund and reserve equal Phase 2 D4 every year (max gap {w1:.1e} per policy);")
    print("     surplus = u(1+i)^t; every decision observes surplus ratio 1 and A/E 0; m_f = 1, no fairness penalty")
    paths, w2, wL, head, total = check_d2()
    print(f"  D2 shocked, {total} books (2 policies x 3 alphas x 2 windows x theta 1.00/1.08/1.48): {paths} headline paths "
          f"equal Phase 2 E4 at every 1 January (shortfall, in-force, reserve; max gap {w2:.1e} per policy);")
    print(f"     PV at issue of the expiry shortfall = N L(theta) of Phase 2 E1 on every shocked book "
          f"(max rel. diff {wL:.1e})")
    print(f"     headline (Male 40/20, alpha 0.6, sustained theta 1.08): shortfall on 1 Jan 2032 LKR {head:.2f}m "
          f"(Phase 2 E4: 36.95m)")
    print("D1-D2 deterministic bridge: PASS")


if __name__ == "__main__":
    main()
