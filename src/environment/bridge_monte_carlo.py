"""
D3-D4 -- Monte Carlo bridge: the environment's binomial books reproduce Phase 2 F1-F3.

    python src/environment/bridge_monte_carlo.py        (about 15-30 minutes; progress is printed)

Every book is run through the environment in evaluation mode with the static policy (a = 0, m = 1
every year, year 0 in reset), 20,000 books per case, central trend, N = 10,000, an explicit theta
scenario (without one the environment would draw a training shock). From the step `info` of each
book: the PV at issue of the book's loss, sum_t v^(t+1) claims_t - sum_t v^t premium_t, total deaths,
and ruin (surplus < 0 at any year-end, the F3 definition).

D3 no shock, Male 40/20 and 60/10, alpha 0.5 / 0.6 / 0.7 (6 cases):
   mean PV loss within 3 SE of 0;  SD within 2% of the exact SD (Phase 2 F1, portfolio_noise.csv);
   mean deaths within 3 SE of the exact N(1 - npx);
   ruin frequency consistent with 0.5%, the level the capital was set at (F3 for alpha 0.6, B1a
   otherwise): |z| < 3 with z = (ruin - 0.005) / sqrt(0.005 * 0.995 * (1/books + 1/capital runs)),
   the second term because the capital is itself a 99.5% quantile estimated from 100,000 runs.
D4 the eight shocked F2 cases (Male 40/20 and 60/10, alpha 0.6, theta 1.08 / 1.48, full-term and
   2021-only windows): the F2 rule, mean within 3 SE of the exact mean and SD within 2% of the exact
   SD (results/tables/monte_carlo_check.csv). The two no-shock F2 cases are D3's alpha 0.6 cases,
   checked against F2 as well. Ruin under each shock is recorded, not tested (no Phase 2 reference).

Book seeds (20261105, 3, check, j): check = 30 + case (D3), 40 + case (D4), j = 0..19,999.
Writes results/tables/env_bridge_monte_carlo.csv (14 rows). Phase 2 tables are read, never rewritten.
Protocol: docs/environment_protocol.md §0, §6, §10 and the Stage D notes.
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "baseline"))
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
import life_functions as L
import static_failure_check as E1
from inputs import CAPITAL_RUIN_LEVEL, EnvConfig
from insurance_env import SEED_ROOT, TAG_CHECK, EnvSettings, InsurancePricingEnv, _test_params

TABLES = REPO_ROOT / "results" / "tables"
OUT_PATH = TABLES / "env_bridge_monte_carlo.csv"
BOOKS = 20_000
Z_MAX, SD_TOL = 3.0, 0.02
ALPHAS = (0.5, 0.6, 0.7)
POLICIES = ((40, 20), (60, 10))
COLUMNS = ["step", "case", "x", "n", "alpha", "window", "theta", "books", "seed_check",
           "mean_exact_LKR_m", "mean_sim_LKR_m", "se_mean_LKR_m", "z_mean",
           "sd_exact_LKR_m", "sd_sim_LKR_m", "sd_ratio_minus_1",
           "deaths_exact", "deaths_sim", "z_deaths", "ruin_target", "ruin_sim", "ruin_se", "z_ruin"]


def read_csv(name):
    with open(TABLES / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def theta_path(n, window, theta):
    return np.ones(n) if window == "none" else np.where(E1.window_mask(n, window), theta, 1.0)


def make_eval_env(x, n, alpha, settings=None):
    return InsurancePricingEnv(_test_params(stop_at_ruin=False), EnvConfig(x=x, n=n, alpha=alpha),
                               settings or EnvSettings(mode="evaluate"))


def run_book(env, book_seed, theta, actions=None):
    """One book through the environment. actions: None (static, a = 0) or an array of a_t for the
    decisions t = 1..n-1. Returns PV loss (LKR m), total deaths, ruined, ruin year, terminal assets,
    and per policy year: the in-force at the start of the year, the deaths and the multiplier charged."""
    i, n = env.config.i, env.n
    v = 1 / (1 + i)
    _, info = env.reset(options={"book_seed": book_seed, "scenario": {"theta_pop": theta}})
    pv = v * info["claims"] - info["premium"]
    deaths, IN, m = [info["deaths"]], [float(env.config.N)], [info["m"]]
    for t in range(1, n):
        IN.append(info["in_force"])
        a = 0.0 if actions is None else actions[t - 1]
        _, _, term, trunc, info = env.step(np.array([a], dtype=np.float32))
        assert info["policy_year"] == t and not trunc
        pv += v ** (t + 1) * info["claims"] - v ** t * info["premium"]
        deaths.append(info["deaths"])
        m.append(info["m"])
    assert term, "evaluation episode did not end at the end of the term"
    return (pv, sum(deaths), info["ruined"], info["ruin_year"], info["assets"], np.array(IN), np.array(deaths),
            np.array(m))


def simulate(env, check, theta, books=BOOKS, label=""):
    t0 = time.time()
    pv, dth, ruin = np.empty(books), np.empty(books), np.zeros(books, dtype=bool)
    for j in range(books):
        pv[j], dth[j], ruin[j], *_ = run_book(env, (SEED_ROOT, TAG_CHECK, check, j), theta)
    print(f"    {label}: {books:,} books in {time.time() - t0:.0f} s", flush=True)
    return pv, dth, ruin


def capital_runs(alpha, x, n):
    """Number of runs behind the starting capital's 99.5% quantile (F3 or B1a)."""
    name = "capital_no_shock.csv" if alpha == 0.6 else "capital_by_alpha.csv"
    rows = [r for r in read_csv(name) if r["sex"] == "Male" and float(r["alpha"]) == alpha and int(r["x"]) == x
            and int(r["n"]) == n and int(r["N"]) == 10_000 and float(r["ruin_level"]) == CAPITAL_RUIN_LEVEL]
    assert len(rows) == 1, f"capital row for alpha {alpha} {x}/{n} not found in {name}"
    return int(rows[0]["runs"])


def summarise(step, case, x, n, alpha, window, theta, check, pv, dth, ruin, mean_exact, sd_exact,
              deaths_exact=None, ruin_target=None, runs_cap=None):
    B = len(pv)
    m, sd = float(pv.mean()), float(pv.std(ddof=1))
    se = sd / np.sqrt(B)
    row = {"step": step, "case": case, "x": x, "n": n, "alpha": alpha, "window": window, "theta": theta,
           "books": B, "seed_check": check, "mean_exact_LKR_m": mean_exact, "mean_sim_LKR_m": m,
           "se_mean_LKR_m": se, "z_mean": (m - mean_exact) / se, "sd_exact_LKR_m": sd_exact, "sd_sim_LKR_m": sd,
           "sd_ratio_minus_1": sd / sd_exact - 1, "deaths_exact": "", "deaths_sim": float(dth.mean()),
           "z_deaths": "", "ruin_target": "", "ruin_sim": float(ruin.mean()),
           "ruin_se": float(np.sqrt(ruin.mean() * (1 - ruin.mean()) / B)), "z_ruin": ""}
    if deaths_exact is not None:
        row["deaths_exact"] = deaths_exact
        row["z_deaths"] = (dth.mean() - deaths_exact) / (dth.std(ddof=1) / np.sqrt(B))
    if ruin_target is not None:
        p = ruin_target
        row["ruin_target"] = p
        row["z_ruin"] = (ruin.mean() - p) / np.sqrt(p * (1 - p) * (1 / B + 1 / runs_cap))
    return row


def check_d3():
    noise = read_csv("portfolio_noise.csv")
    rows, case = [], 0
    for x, n in POLICIES:
        for alpha in ALPHAS:
            env = make_eval_env(x, n, alpha)
            q = env.inputs["q_basis"]
            sd_exact = [float(r["portfolio_sd_LKR_m_at_1m_each"]) for r in noise if r["sex"] == "Male"
                        and float(r["alpha"]) == alpha and int(r["x"]) == x and int(r["n"]) == n
                        and int(r["N"]) == env.config.N and r["basis"] == "adopted"]
            assert len(sd_exact) == 1
            check = 30 + case
            pv, dth, ruin = simulate(env, check, np.ones(n), label=f"D3 Male {x}/{n} alpha {alpha} no shock")
            rows.append(summarise("D3", case, x, n, alpha, "none", 1.0, check, pv, dth, ruin, 0.0, sd_exact[0],
                                  deaths_exact=env.config.N * (1 - L.survival(q)[-1]),
                                  ruin_target=CAPITAL_RUIN_LEVEL, runs_cap=capital_runs(alpha, x, n)))
            case += 1
    for r in rows:
        tag = f"D3 Male {r['x']}/{r['n']} alpha {r['alpha']}"
        assert abs(r["z_mean"]) < Z_MAX, f"{tag}: mean PV loss {r['z_mean']:+.2f} SE from 0"
        assert abs(r["sd_ratio_minus_1"]) < SD_TOL, f"{tag}: SD off by {r['sd_ratio_minus_1']:+.2%}"
        assert abs(r["z_deaths"]) < Z_MAX, f"{tag}: mean deaths {r['z_deaths']:+.2f} SE from exact"
        assert abs(r["z_ruin"]) < Z_MAX, f"{tag}: ruin {r['ruin_sim']:.3%} is {r['z_ruin']:+.2f} SE from 0.5%"
    return rows


def check_d4(d3_rows):
    f2 = read_csv("monte_carlo_check.csv")
    assert len(f2) == 10
    rows, case = [], 0
    for r in f2:
        x, n, window, theta = int(r["x"]), int(r["n"]), r["window"], float(r["theta"])
        assert float(r["alpha"]) == 0.6 and r["sex"] == "Male" and r["basis"] == "adopted"
        if window == "none":                          # = D3's alpha 0.6 case, checked against F2 too
            d3 = next(d for d in d3_rows if (d["x"], d["n"], d["alpha"]) == (x, n, 0.6))
            assert abs(float(r["sd_exact_LKR_m"]) / d3["sd_exact_LKR_m"] - 1) < 1e-12, "F1 and F2 SD disagree"
            assert abs(float(r["mean_exact_LKR_m"])) < 1e-9
            continue
        env = make_eval_env(x, n, 0.6)
        check = 40 + case
        pv, dth, ruin = simulate(env, check, theta_path(n, window, theta),
                                 label=f"D4 Male {x}/{n} {window} theta {theta}")
        rows.append(summarise("D4", case, x, n, 0.6, window, theta, check, pv, dth, ruin,
                              float(r["mean_exact_LKR_m"]), float(r["sd_exact_LKR_m"]),
                              deaths_exact=float(r["mean_deaths_exact"])))
        case += 1
    assert len(rows) == 8
    for r in rows:
        tag = f"D4 Male {r['x']}/{r['n']} {r['window']} theta {r['theta']}"
        assert abs(r["z_mean"]) < Z_MAX, f"{tag}: mean {r['z_mean']:+.2f} SE from the F2 exact mean"
        assert abs(r["sd_ratio_minus_1"]) < SD_TOL, f"{tag}: SD off by {r['sd_ratio_minus_1']:+.2%}"
        assert abs(r["z_deaths"]) < Z_MAX, f"{tag}: mean deaths {r['z_deaths']:+.2f} SE from exact"
    return rows


def write_rows(rows):
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(float(r[c])) if isinstance(r[c], (float, np.floating)) else r[c]) for c in COLUMNS})


def main():
    print(f"D3-D4 Monte Carlo bridge ({BOOKS:,} books per case, static policy, evaluation mode):")
    d3 = check_d3()
    d4 = check_d4(d3)
    z0 = lambda v: round(v, 2) + 0.0
    print("  PV loss at issue, LKR m (10,000 policies x LKR 1m); ruin = surplus < 0 at any year-end")
    print("    step policy alpha window     theta   mean exact  mean sim (SE)      z   SD exact  SD diff   "
          "ruin (SE)       z ruin")
    for r in d3 + d4:
        zr = f"{r['z_ruin']:+6.2f}" if r["z_ruin"] != "" else "     -"
        print(f"    {r['step']}   {r['x']}/{r['n']:<4} {r['alpha']:.1f}  {r['window']:<10} {r['theta']:<5}  "
              f"{z0(r['mean_exact_LKR_m']):+9.2f}  {r['mean_sim_LKR_m']:+8.2f} ({r['se_mean_LKR_m']:.2f})  "
              f"{r['z_mean']:+5.2f}  {r['sd_exact_LKR_m']:8.2f}  {r['sd_ratio_minus_1']:+6.2%}   "
              f"{r['ruin_sim']:6.2%} ({r['ruin_se']:.2%})  {zr}")
    print(f"  D3: mean within {Z_MAX:g} SE of 0, SD within {SD_TOL:.0%} of Phase 2 F1, deaths within {Z_MAX:g} SE, "
          f"ruin consistent with 0.5% (|z| < {Z_MAX:g}) on all 6 cases")
    print(f"  D4: the F2 rule (mean within {Z_MAX:g} SE, SD within {SD_TOL:.0%}) on all 8 shocked cases; "
          "the 2 no-shock F2 cases are D3's alpha 0.6 cases")
    write_rows(d3 + d4)
    print(f"  written: {OUT_PATH.relative_to(REPO_ROOT).as_posix()} ({len(d3) + len(d4)} rows)")
    print("D3-D4 Monte Carlo bridge: PASS")


if __name__ == "__main__":
    main()
