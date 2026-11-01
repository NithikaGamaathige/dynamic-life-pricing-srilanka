"""
Stage D -- net premium reserves of the static insurer.

    python src/baseline/reserves.py

D1  Prospective net premium reserve at policy duration t = 0, 1, ..., n, valued just before
    the premium due at t is paid, on the SAME basis the premium was set on (locked in at issue):
        tV = S * A1(x+t : n-t) - P * a_due(x+t : n-t)
    where A1 and a_due use the remaining cohort rates q_t, ..., q_{n-1} (the policy's own
    diagonal from issue) and P is the FROZEN static premium (models/static_baseline.json).
    Values are reported as they are, including any negative reserve; how negatives are
    treated is decided in D3.

Writes results/tables/reserves.csv: one row per (frozen premium, duration t).
Protocol: docs/static_baseline_protocol.md sections 8, 9.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumptions as A
import life_functions as L
from freeze_baseline import load_static_baseline
from mortality_input import REPO_ROOT

OUT_PATH = REPO_ROOT / "results" / "tables" / "reserves.csv"
COLUMNS = ["grid", "sex", "basis", "alpha", "i", "x", "n", "t", "age", "year", "V", "V_per_1000"]


# ---------------------------------------------------------------- D1: prospective reserve
def prospective_reserve(q, i, P, S=A.SUM_ASSURED):
    """tV for t = 0..n (length n + 1): S * A1 - P * a_due on the remaining rates q[t:].
    tV at t = n is 0 (no cover and no premiums left)."""
    q = np.asarray(q, dtype=float)
    n = len(q)
    V = np.zeros(n + 1)
    for t in range(n):
        V[t] = S * L.term_assurance_apv(q[t:], i) - P * L.annuity_due_apv(q[t:], i)
    return V


def _reserve_by_loop(q, i, P, S=A.SUM_ASSURED):
    """Independent textbook version: for each t, discount the remaining cash flows year by year."""
    v, n = 1.0 / (1.0 + i), len(q)
    V = [0.0] * (n + 1)
    for t in range(n):
        tp, val = 1.0, 0.0
        for j in range(t, n):
            k = j - t
            val += S * v ** (k + 1) * tp * q[j] - P * v ** k * tp
            tp *= 1.0 - q[j]
        V[t] = val
    return np.array(V)


def reserve_paths(record=None):
    """D1 reserve path for every frozen premium, using the frozen P."""
    record = record or load_static_baseline()
    out = []
    for p in record["premiums"]:
        q = L.insured_cohort_q(p["sex"], p["basis"], p["x"], p["n"], p["alpha"])
        out.append((p, q, prospective_reserve(q, p["i"], p["P"])))
    return out


def check_d1(paths):
    """D1 checks: (1) 0V = 0 (equivalence principle with the frozen P) and nV = 0; (2) the vector
    formula equals an independent year-by-year loop; (3) the frozen P equals a fresh premium;
    (4) |tV| < S at every duration."""
    worst0, worst_loop, lowest = 0.0, 0.0, (np.inf, None)
    for p, q, V in paths:
        tag = f"{p['grid']} {p['sex']} {p['basis']} a={p['alpha']} i={p['i']:.0%} {p['x']}/{p['n']}"
        assert len(V) == p["n"] + 1, f"{tag}: reserve path must have n + 1 values"
        assert abs(V[0]) < A.EQUIVALENCE_TOL, f"{tag}: 0V = {V[0]:.1e}, not 0"
        assert V[-1] == 0.0, f"{tag}: nV must be exactly 0"
        gap = np.abs(V - _reserve_by_loop(q, p["i"], p["P"])).max()
        assert gap < 1e-14, f"{tag}: vector and loop reserves differ by {gap:.1e}"
        assert abs(p["P"] / L.net_premium(q, p["i"]) - 1) < 1e-14, f"{tag}: frozen P != fresh premium"
        assert (np.abs(V) < A.SUM_ASSURED).all(), f"{tag}: |tV| must be below the sum assured"
        worst0, worst_loop = max(worst0, abs(V[0])), max(worst_loop, gap)
        t_min = 1 + int(np.argmin(V[1:-1]))          # 0V and nV are 0 by construction
        if V[t_min] < lowest[0]:
            lowest = (V[t_min], f"{p['sex']} {p['basis']} a={p['alpha']} i={p['i']:.0%} {p['x']}/{p['n']} t={t_min}")
    print(f"  {len(paths)} reserve paths (one per frozen premium): 0V = 0 (max |0V| {worst0:.1e}), "
          f"nV = 0, vector = year-by-year loop (max gap {worst_loop:.1e}), frozen P = fresh premium")
    neg = sum(1 for _, _, V in paths if (V < -1e-15).any())
    print(f"  lowest reserve between issue and expiry: {lowest[0] * A.REPORT_PER:+.5f} per {A.REPORT_PER} ({lowest[1]}); "
          f"paths with a negative reserve: {neg}")
    return True


def write_reserves(paths):
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for p, _, V in paths:
            for t, v in enumerate(V):
                w.writerow({"grid": p["grid"], "sex": p["sex"], "basis": p["basis"], "alpha": repr(p["alpha"]),
                            "i": repr(p["i"]), "x": p["x"], "n": p["n"], "t": t, "age": p["x"] + t,
                            "year": A.ISSUE_YEAR + t, "V": repr(float(v)),
                            "V_per_1000": repr(float(v) * A.REPORT_PER / A.SUM_ASSURED)})
    return OUT_PATH


def print_headline(paths):
    print(f"  reserve per {A.REPORT_PER} sum assured -- alpha {A.ALPHA_HEADLINE}, {A.BASIS_HEADLINE}, "
          f"i = {A.INTEREST_CENTRAL:.0%} (peak and its duration):")
    for sex in A.SEXES:
        cells = []
        for x, n in A.POLICY_GRID:
            V = next(V for p, _, V in paths if (p["grid"], p["sex"], p["basis"], p["alpha"], p["x"], p["n"])
                     == ("central", sex, A.BASIS_HEADLINE, A.ALPHA_HEADLINE, x, n))
            t = int(np.argmax(V))
            cells.append(f"{x}/{n} {V[t] * A.REPORT_PER:6.3f} (t={t})")
        print(f"    {sex:6s} " + "   ".join(cells))
    sex, x, n = A.HEADLINE
    V = next(V for p, _, V in paths if (p["grid"], p["sex"], p["basis"], p["alpha"], p["x"], p["n"])
             == ("central", sex, A.BASIS_HEADLINE, A.ALPHA_HEADLINE, x, n))
    print(f"  headline {sex} {x}/{n}: tV per {A.REPORT_PER} at t = 0, 5, 10, 15, 19, 20: "
          + ", ".join(f"{V[t] * A.REPORT_PER:.3f}" for t in (0, 5, 10, 15, 19, 20)))


if __name__ == "__main__":
    print("D1 prospective net premium reserves:")
    paths = reserve_paths()
    check_d1(paths)
    path = write_reserves(paths)
    print_headline(paths)
    print(f"  written: {path.relative_to(REPO_ROOT).as_posix()} ({sum(len(V) for *_, V in paths)} rows)")
    print("D1 prospective net premium reserves: PASS")
