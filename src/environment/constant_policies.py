"""
D6 -- constant and random premium policies against the prediction note.

    python src/environment/constant_policies.py        (about 10-15 minutes; progress is printed)

Policies (decisions t = 1..n-1; year 0 is always m = 1, processed in reset):
    constant m = 0.8, 0.9, 1.0, 1.1, 1.2   (a = -1, -0.5, 0, 0.5, 1)
    random: a_t ~ Uniform[-1, 1] independently each year (m uniform on [0.8, 1.2])
The credibility rule (A11-a) joins this grid at F2, once its standard is fixed at E2.

Worlds (decided 5 Nov 2026): no shock, and the sustained evidence shock theta = 1.08 over the full
term (Phase 2 E1). Male 40/20 and Male 60/10, alpha 0.6, central trend, N = 10,000, evaluation mode
(the book runs to the end of the term; ruin is recorded). 5,000 books per world, and every policy
sees the SAME books (common random numbers, as in Phase 4).

Prediction note (protocol §19, written before any D6 run): with no lapses the deaths do not depend
on the premium, so for a policy charged as intended every year (protocol A10)
    E[A_n(m)] = u(1+i)^n - N L(theta)(1+i)^n + (m - 1) N P sum_{t=1}^{n-1} tpx' (1+i)^(n-t),
tpx' on the world's mortality, L(theta) the Phase 2 E1 loss (0 with no shock). The random policy
has E[m_t] = 1, independent of the deaths, so its mean equals the m = 1 mean.
In evaluation mode the premium is frozen at m = 1 after ruin (A6-a), so the multiplier CHARGED
differs from the one intended after a ruin. By the same linearity, on every book
    A_n(intended) = A_n(charged) + P sum_t (m_t intended - m_t charged) IN_t (1+i)^(n-t)   exactly,
which undoes the freeze without approximation; the freeze effect A_n(charged) - A_n(intended) has
the sign of (1 - m) on every book (0 for m = 1 and for books that are never ruined).
Checks (pass criteria): (1) the mean of A_n(intended) of every policy lies within 3 SE of the table;
(2) the paired mean difference A_n(intended, m) - A_n(1) lies within 3 SE of (m - 1) x lever;
(3) the freeze effect has the sign of (1 - m) on every book, and the multiplier charged equals the
one intended up to the first ruin; (4) ruin is monotone in m on EVERY book (with identical deaths the
surplus at every year-end before a ruin rises with m), hence the ruin rate is monotone. The
judgement predictions of ruin rates in the note are reported next to the results, not tested.

Book seeds (20261105, 3, 60 + case, j); random actions SeedSequence((20261105, 3, 69, case)).
Writes results/tables/env_constant_policies.csv (24 rows).
Protocol: docs/environment_protocol.md §3, §10 (A10) and the D6 prediction note in §19.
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
from bridge_monte_carlo import TABLES, Z_MAX, make_eval_env, run_book, theta_path
from insurance_env import SEED_ROOT, TAG_CHECK
from observation import ACTION_HALF_RANGE

OUT_PATH = TABLES / "env_constant_policies.csv"
BOOKS = 5_000
POLICIES = ((40, 20), (60, 10))
WORLDS = (("none", 1.0), ("full_term", 1.08))
CONSTANTS = (0.8, 0.9, 1.0, 1.1, 1.2)
ALPHA = 0.6
COLUMNS = ["x", "n", "alpha", "world", "theta", "policy", "books", "seed_check", "mean_m",
           "pred_terminal_assets_LKR_m", "sim_terminal_assets_LKR_m", "se_LKR_m", "z",
           "charged_terminal_assets_LKR_m", "freeze_effect_LKR_m",
           "pred_diff_vs_m1_LKR_m", "sim_diff_vs_m1_LKR_m", "se_diff_LKR_m", "z_diff",
           "ruin", "ruin_se", "ruin_year_mean"]


def prediction(env, theta_world):
    """(E[A_n(1)], lever) with E[A_n(m)] = E[A_n(1)] + (m - 1) * lever: the prediction-note formula."""
    c, d = env.config, env.inputs
    n, i, P, N, u = c.n, c.i, d["P"], c.N, d["capital"]
    q = np.minimum(theta_world * d["q_basis"], 1.0)
    p = L.survival(q)
    base = u * (1 + i) ** n - N * L.expected_loss(q, i, P) * (1 + i) ** n
    lever = N * P * sum(p[t] * (1 + i) ** (n - t) for t in range(1, n))
    return base, lever


def policy_actions(rng, books, n):
    acts = {f"constant {m:.1f}": np.full((books, n - 1), (m - 1) / ACTION_HALF_RANGE) for m in CONSTANTS}
    acts["random"] = rng.uniform(-1.0, 1.0, size=(books, n - 1))
    return acts


def run_case(case, x, n, world, theta):
    env = make_eval_env(x, n, ALPHA)
    check = 60 + case
    rng = np.random.default_rng(np.random.SeedSequence((SEED_ROOT, TAG_CHECK, 69, case)))
    acts = policy_actions(rng, BOOKS, n)
    th = theta_path(n, world, theta)
    out = {k: {"A": np.empty(BOOKS), "A_charged": np.empty(BOOKS), "ruin": np.zeros(BOOKS, dtype=bool),
               "ruin_year": np.full(BOOKS, -1), "deaths": [None] * BOOKS} for k in acts}
    P, i = env.inputs["P"], env.config.i
    grow = (1 + i) ** (n - np.arange(n))
    t0 = time.time()
    for j in range(BOOKS):
        for k, a in acts.items():
            _, _, ruined, ry, A_n, IN, D, m_ch = run_book(env, (SEED_ROOT, TAG_CHECK, check, j), th, a[j])
            # the multiplier intended, mapped exactly as the environment maps an action (float32, clip)
            m_int = np.concatenate([[1.0], [1.0 + ACTION_HALF_RANGE * float(np.clip(np.float32(v), -1.0, 1.0))
                                            for v in a[j]]])
            first = n if ry is None else ry + 1                   # years charged before the first ruin
            assert np.array_equal(m_ch[:first], m_int[:first]) and np.all(m_ch[first:] == 1.0)
            A_int = A_n + P * float(np.sum((m_int - m_ch) * IN * grow))
            freeze = A_n - A_int
            m_nom = float(k.split()[1]) if k.startswith("constant") else None
            if m_nom is not None:                                 # sign of (1 - m) on every book
                assert (freeze == 0.0) if (m_nom == 1.0 or ry is None) else (np.sign(freeze) == np.sign(1 - m_nom)
                                                                             or abs(freeze) < 1e-12)
            out[k]["A"][j], out[k]["A_charged"][j], out[k]["ruin"][j] = A_int, A_n, ruined
            out[k]["ruin_year"][j] = -1 if ry is None else ry
            out[k]["deaths"][j] = D
    print(f"    D6 Male {x}/{n} world {world} theta {theta}: {BOOKS:,} books x {len(acts)} policies in "
          f"{time.time() - t0:.0f} s", flush=True)
    base, lever = prediction(env, theta)
    rows = []
    ref = out["constant 1.0"]
    for k, a in acts.items():
        o = out[k]
        assert all(np.array_equal(o["deaths"][j], ref["deaths"][j]) for j in range(BOOKS)), \
            f"{k}: deaths differ from m = 1 on the same book (pairing broken)"
        mean_m = 1.0 + ACTION_HALF_RANGE * float(np.clip(a, -1, 1).mean())
        m_nom = float(k.split()[1]) if k.startswith("constant") else 1.0
        pred, pred_diff = base + (m_nom - 1) * lever, (m_nom - 1) * lever
        diff = o["A"] - ref["A"]
        se = float(o["A"].std(ddof=1) / np.sqrt(BOOKS))
        se_d = float(diff.std(ddof=1) / np.sqrt(BOOKS))
        z_d = 0.0 if se_d == 0 else (diff.mean() - pred_diff) / se_d
        if se_d == 0:                                  # m = 1 against itself
            assert diff.mean() == 0.0 and pred_diff == 0.0
        rows.append({"x": x, "n": n, "alpha": ALPHA, "world": world, "theta": theta, "policy": k, "books": BOOKS,
                     "seed_check": check, "mean_m": mean_m, "pred_terminal_assets_LKR_m": pred,
                     "sim_terminal_assets_LKR_m": float(o["A"].mean()), "se_LKR_m": se,
                     "z": (o["A"].mean() - pred) / se, "charged_terminal_assets_LKR_m": float(o["A_charged"].mean()),
                     "freeze_effect_LKR_m": float((o["A_charged"] - o["A"]).mean()), "pred_diff_vs_m1_LKR_m": pred_diff,
                     "sim_diff_vs_m1_LKR_m": float(diff.mean()), "se_diff_LKR_m": se_d, "z_diff": float(z_d),
                     "ruin": float(o["ruin"].mean()), "ruin_se": float(np.sqrt(o["ruin"].mean() * (1 - o["ruin"].mean())
                                                                               / BOOKS)),
                     "ruin_year_mean": float(o["ruin_year"][o["ruin"]].mean()) if o["ruin"].any() else ""})
    # (3) ruin monotone in m on every single book
    R = np.array([out[f"constant {m:.1f}"]["ruin"] for m in CONSTANTS])        # rows ordered by rising m
    assert np.all(R[1:] <= R[:-1]), "ruin is not monotone in m on some book"
    for r in rows:
        tag = f"D6 Male {x}/{n} {world} {r['policy']}"
        assert abs(r["z"]) < Z_MAX, f"{tag}: mean terminal assets (intended) {r['z']:+.2f} SE from the prediction"
        assert abs(r["z_diff"]) < Z_MAX, f"{tag}: paired difference {r['z_diff']:+.2f} SE from the prediction"
    return rows


def main():
    print(f"D6 constant and random policies ({BOOKS:,} books per world, the same books for every policy):")
    rows, case = [], 0
    for x, n in POLICIES:
        for world, theta in WORLDS:
            rows += run_case(case, x, n, world, theta)
            case += 1
    print("  terminal assets at expiry, LKR m (10,000 policies x LKR 1m): predicted = the note's table; simulated ="
          " the policy as intended")
    print("  (freeze undone exactly); charged = with the premium frozen at m = 1 after ruin (A6-a)")
    print("    policy world      policy        predicted  simulated (SE)      z   diff vs m=1: pred / sim      z"
          "    charged   ruin (SE)")
    for r in rows:
        print(f"    {r['x']}/{r['n']:<4} {r['world']:<10} {r['policy']:<13} "
              f"{r['pred_terminal_assets_LKR_m']:+9.2f}  {r['sim_terminal_assets_LKR_m']:+9.2f} ({r['se_LKR_m']:.2f})  "
              f"{r['z']:+5.2f}   {r['pred_diff_vs_m1_LKR_m']:+8.2f} / {r['sim_diff_vs_m1_LKR_m']:+8.2f}  "
              f"{r['z_diff']:+5.2f}  {r['charged_terminal_assets_LKR_m']:+9.2f}  {r['ruin']:6.2%} ({r['ruin_se']:.2%})")
    print(f"  every mean and every paired difference within {Z_MAX:g} SE of the prediction note; freeze effect of"
          " sign (1 - m) on every book;")
    print("  ruin monotone in m on every book")
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(float(r[c])) if isinstance(r[c], (float, np.floating)) else r[c]) for c in COLUMNS})
    print(f"  written: {OUT_PATH.relative_to(REPO_ROOT).as_posix()} ({len(rows)} rows)")
    print("D6 constant and random policies: PASS")


if __name__ == "__main__":
    main()
