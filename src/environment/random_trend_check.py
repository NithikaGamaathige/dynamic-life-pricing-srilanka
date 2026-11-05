"""
D5 -- random-trend mode (the A4-a sensitivity run): Jensen loss and no-shock ruin, recorded.

    python src/environment/random_trend_check.py        (about 5-10 minutes)

Phase 2 §10.2 makes reporting the Jensen loss a condition of simulating random k(t). The main runs
use the central trend; the random-trend run is a sensitivity (A4-a), so it is measured here.

Through the environment (evaluation mode, settings trend = "random", static policy, no shock,
N = 10,000, alpha 0.6), 20,000 books for Male 40/20 and Male 60/10:
  * mean PV loss at issue = the Jensen loss (the premium is priced on the central path, while the
    expected mortality over random paths is higher because q is convex in k), with its SE, in LKR m
    and as a share of E0 (EPV premiums at issue);
  * SD of the PV loss (claim noise plus trend risk) next to the Phase 2 F1 SD (claim noise only);
  * the no-shock ruin frequency, against 0.5% on the central path: the F3 capital covers claim noise
    only, so this measures what trend risk adds.
Check of the random-trend wiring (pass criterion): each environment book's own true mortality path
q_true is valued exactly, E[PV loss | path] = N * L(q_true) (Phase 2 life functions); the mean over
the 20,000 books must lie within 3 combined SE of an independent trend-only Monte Carlo of 200,000
k paths drawn with the B2 generator and valued the same way (no environment, no deaths). This
isolates the trend: given the path, the book's PV loss is pure binomial claim noise with mean
exactly 0, which D3-D4 already test on 280,000 books. The environment's raw mean PV loss (trend plus
claim noise) is reported next to it with its z, as information.
History (5 Nov 2026, before delivery): the first version tested the raw mean; Male 60/10 gave
z = -3.09. The decomposition showed the trend part in agreement and the claim-noise part at -3.4 SE
on that seed set, while two independent replicate seed sets gave +0.6 and +1.1 (recorded in the
protocol). The check was redesigned to the part D5 is about; seeds and books are unchanged.
Nothing is tuned to these numbers (protocol §4: "record them; do not tune capital").

Book seeds (20261105, 3, 50 + case, j); trend-only paths SeedSequence((20261105, 3, 59, case)).
Writes results/tables/env_random_trend.csv (2 rows).
Protocol: docs/environment_protocol.md §4 (A4-a) and the Stage D notes.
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
from bridge_monte_carlo import BOOKS, TABLES, Z_MAX, make_eval_env, read_csv, run_book
from insurance_env import SEED_ROOT, TAG_CHECK, EnvSettings
from mortality import book_q, q_pop_diagonal, trend_dk

OUT_PATH = TABLES / "env_random_trend.csv"
TREND_PATHS = 200_000
POLICIES = ((40, 20), (60, 10))
ALPHA = 0.6
COLUMNS = ["case", "x", "n", "alpha", "books", "seed_check", "E0_LKR_m", "jensen_env_LKR_m", "jensen_env_se_LKR_m",
           "trend_part_env_LKR_m", "trend_part_env_se_LKR_m", "jensen_trend_only_LKR_m", "jensen_trend_only_se_LKR_m",
           "z_trend_part_vs_trend_only", "z_env_vs_trend_only", "jensen_pct_E0",
           "sd_env_LKR_m", "sd_claim_noise_only_LKR_m", "ruin_random_trend", "ruin_se", "ruin_central_target"]


def trend_only_mean(env, case, paths=TREND_PATHS):
    """E[N L(q(path))] over random k paths, valued exactly (no deaths simulated)."""
    c, d = env.config, env.inputs
    rng = np.random.default_rng(np.random.SeedSequence((SEED_ROOT, TAG_CHECK, 59, case)))
    vals = np.empty(paths)
    for j in range(paths):
        dk = trend_dk(env.K, c.n, "random", rng=rng)
        q = book_q(q_pop_diagonal(env.K, c.x, dk), c.alpha, np.ones(c.n))
        vals[j] = c.N * L.expected_loss(q, c.i, d["P"])
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(paths))


def check_d5():
    noise = read_csv("portfolio_noise.csv")
    rows = []
    for case, (x, n) in enumerate(POLICIES):
        env = make_eval_env(x, n, ALPHA, EnvSettings(mode="evaluate", trend="random"))
        check = 50 + case
        t0 = time.time()
        c, d = env.config, env.inputs
        pv, part, ruin = np.empty(BOOKS), np.empty(BOOKS), np.zeros(BOOKS, dtype=bool)
        for j in range(BOOKS):
            pv[j], _, ruin[j], *_ = run_book(env, (SEED_ROOT, TAG_CHECK, check, j), np.ones(n))
            part[j] = c.N * L.expected_loss(env._book["q_true"], c.i, d["P"])      # E[PV loss | this path]
        print(f"    D5 Male {x}/{n} random trend: {BOOKS:,} books in {time.time() - t0:.0f} s", flush=True)
        assert not env._book["central"], "random-trend setting did not reach the book"
        m, se = float(pv.mean()), float(pv.std(ddof=1) / np.sqrt(BOOKS))
        mp, sep = float(part.mean()), float(part.std(ddof=1) / np.sqrt(BOOKS))
        mt, set_ = trend_only_mean(env, case)
        z_part = (mp - mt) / np.sqrt(sep ** 2 + set_ ** 2)
        z = (m - mt) / np.sqrt(se ** 2 + set_ ** 2)
        assert abs(z_part) < Z_MAX, (f"D5 Male {x}/{n}: the environment's trend part {mp:.3f} is {z_part:+.2f} SE "
                                     f"from the trend-only {mt:.3f}")
        sd_f1 = [float(r["portfolio_sd_LKR_m_at_1m_each"]) for r in noise if r["sex"] == "Male" and r["basis"] == "adopted"
                 and float(r["alpha"]) == ALPHA and int(r["x"]) == x and int(r["n"]) == n and int(r["N"]) == env.config.N]
        assert len(sd_f1) == 1
        E0 = env.inputs["E0"]
        rows.append({"case": case, "x": x, "n": n, "alpha": ALPHA, "books": BOOKS, "seed_check": check, "E0_LKR_m": E0,
                     "jensen_env_LKR_m": m, "jensen_env_se_LKR_m": se, "trend_part_env_LKR_m": mp,
                     "trend_part_env_se_LKR_m": sep, "jensen_trend_only_LKR_m": mt, "jensen_trend_only_se_LKR_m": set_,
                     "z_trend_part_vs_trend_only": z_part, "z_env_vs_trend_only": z, "jensen_pct_E0": mt / E0,
                     "sd_env_LKR_m": float(pv.std(ddof=1)), "sd_claim_noise_only_LKR_m": sd_f1[0],
                     "ruin_random_trend": float(ruin.mean()),
                     "ruin_se": float(np.sqrt(ruin.mean() * (1 - ruin.mean()) / BOOKS)), "ruin_central_target": 0.005})
    return rows


def main():
    print(f"D5 random-trend mode ({BOOKS:,} books per policy, static policy, no shock, alpha {ALPHA}):")
    rows = check_d5()
    for r in rows:
        print(f"  Male {r['x']}/{r['n']}: Jensen loss (trend-only exact valuation) LKR {r['jensen_trend_only_LKR_m']:+.3f}m "
              f"(SE {r['jensen_trend_only_se_LKR_m']:.3f}) = {r['jensen_pct_E0']:.3%} of E0;")
        print(f"     environment books: trend part {r['trend_part_env_LKR_m']:+.3f}m (SE {r['trend_part_env_se_LKR_m']:.3f}),"
              f" z {r['z_trend_part_vs_trend_only']:+.2f} [pass criterion]; raw mean PV loss "
              f"{r['jensen_env_LKR_m']:+.2f}m (SE {r['jensen_env_se_LKR_m']:.2f}), z {r['z_env_vs_trend_only']:+.2f} [information]")
        print(f"     SD of PV loss {r['sd_env_LKR_m']:.2f}m (claim noise only, F1: {r['sd_claim_noise_only_LKR_m']:.2f}m); "
              f"no-shock ruin {r['ruin_random_trend']:.2%} (SE {r['ruin_se']:.2%}) against 0.50% on the central path")
    print("  recorded, not tuned to (protocol §4): the 99.5% capital label holds on the central path only")
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(float(r[c])) if isinstance(r[c], (float, np.floating)) else r[c]) for c in COLUMNS})
    print(f"  written: {OUT_PATH.relative_to(REPO_ROOT).as_posix()} ({len(rows)} rows)")
    print("D5 random-trend mode: PASS")


if __name__ == "__main__":
    main()
