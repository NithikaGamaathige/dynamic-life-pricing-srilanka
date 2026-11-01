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
D2  Two independent checks of every D1 reserve:
      recursion      (tV + P)(1 + i) = q_t * S + p_t * t+1V, run backwards from nV = 0
      retrospective  tV = [P * a_due(x : t) - S * A1(x : t)] / (v^t * tpx)
    Prospective = retrospective holds ONLY because P satisfies the equivalence principle.
D3  Negative reserves. Scan of entry ages 18-60, terms 5-30, both sexes, both bases, all alphas
    and rates. Decision (1 Nov 2026): the environment uses only the grid policies (none has a
    negative reserve); if an affected policy is ever added, its LIABILITY is floored at zero
    (liability_reserve); raw signed reserves are kept for all theory checks.

Writes results/tables/reserves.csv: one row per (frozen premium, duration t), and
results/tables/negative_reserve_scan.csv: one row per scanned policy with a negative reserve.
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


def per_1000(v):
    """Value per 1,000 sum assured, rounded to 3 decimals for display (no '-0.000')."""
    return f"{round(v * A.REPORT_PER / A.SUM_ASSURED, 3) + 0.0:.3f}"


# ---------------------------------------------------------------- D2: recursion and retrospective
def recursive_reserve(q, i, P, S=A.SUM_ASSURED):
    """Backward recursion from nV = 0: tV = v * (q_t * S + p_t * t+1V) - P."""
    q = np.asarray(q, dtype=float)
    v, n = 1.0 / (1.0 + i), len(q)
    V = np.zeros(n + 1)
    for t in range(n - 1, -1, -1):
        V[t] = v * (q[t] * S + (1 - q[t]) * V[t + 1]) - P
    return V


def retrospective_reserve(q, i, P, S=A.SUM_ASSURED):
    """tV = (accumulated premiums - accumulated cost of cover) per survivor:
    [P * a_due(x:t) - S * A1(x:t)] / (v^t * tpx), with a_due(x:t) and A1(x:t) over years 0..t-1."""
    q = np.asarray(q, dtype=float)
    v, n, p = 1.0 / (1.0 + i), len(q), L.survival(q)
    V = np.zeros(n + 1)
    for t in range(1, n + 1):
        k = np.arange(t)
        past_premiums = P * np.sum(v ** k * p[:t])
        past_cover = S * np.sum(v ** (k + 1) * p[:t] * q[:t])
        V[t] = (past_premiums - past_cover) / (v ** t * p[t])
    return V


def check_d2(paths):
    """D2 checks for every reserve path: (1) the backward recursion equals D1; (2) the D1 values
    satisfy (tV + P)(1 + i) = q_t S + p_t t+1V at every t; (3) the retrospective reserve equals
    D1. Then a demonstration: with a premium 1% above the net premium, prospective and
    retrospective no longer agree -- their agreement depends on the equivalence principle."""
    worst = {"recursion": 0.0, "identity": 0.0, "retrospective": 0.0}
    for p, q, V in paths:
        tag = f"{p['grid']} {p['sex']} {p['basis']} a={p['alpha']} i={p['i']:.0%} {p['x']}/{p['n']}"
        P, i = p["P"], p["i"]
        g1 = np.abs(recursive_reserve(q, i, P) - V).max()
        g2 = np.abs((V[:-1] + P) * (1 + i) - (q * A.SUM_ASSURED + (1 - q) * V[1:])).max()
        g3 = np.abs(retrospective_reserve(q, i, P) - V).max()
        assert g1 < 1e-14, f"{tag}: backward recursion differs from D1 by {g1:.1e}"
        assert g2 < 1e-14, f"{tag}: D1 reserves break the recursion by {g2:.1e}"
        assert g3 < 1e-13, f"{tag}: retrospective reserve differs from D1 by {g3:.1e}"
        for key, g in zip(worst, (g1, g2, g3)):
            worst[key] = max(worst[key], g)
    print(f"  {len(paths)} paths: backward recursion = D1 (max {worst['recursion']:.1e}); D1 satisfies "
          f"(tV+P)(1+i) = q S + p t+1V (max {worst['identity']:.1e}); retrospective = D1 "
          f"(max {worst['retrospective']:.1e})")

    sex, x, n = A.HEADLINE
    p, q, V = next(r for r in paths if (r[0]["grid"], r[0]["sex"], r[0]["basis"], r[0]["alpha"], r[0]["x"], r[0]["n"])
                   == ("central", sex, A.BASIS_HEADLINE, A.ALPHA_HEADLINE, x, n))
    P_up = 1.01 * p["P"]
    gap = np.abs(prospective_reserve(q, p["i"], P_up) - retrospective_reserve(q, p["i"], P_up)).max()
    assert gap > 1e-6, "with P not equal to the net premium, prospective and retrospective should differ"
    t = n // 2
    print(f"  demonstration ({sex} {x}/{n}): at 1.01 x P, prospective {per_1000(prospective_reserve(q, p['i'], P_up)[t])}"
          f" vs retrospective {per_1000(retrospective_reserve(q, p['i'], P_up)[t])} per {A.REPORT_PER} at t = {t}"
          f" -- they agree only at the net premium")
    durations = (0, 5, 10, 15, 20)
    for name, W in [("prospective  ", V), ("recursive    ", recursive_reserve(q, p["i"], p["P"])),
                    ("retrospective", retrospective_reserve(q, p["i"], p["P"]))]:
        print(f"    {sex} {x}/{n} {name} at t = 0, 5, 10, 15, 20: " + ", ".join(per_1000(W[t]) for t in durations))
    return True


# ---------------------------------------------------------------- D3: negative reserves
SCAN_AGES = range(18, 61)
SCAN_TERMS = (5, 10, 15, 20, 25, 30)
SCAN_PATH = REPO_ROOT / "results" / "tables" / "negative_reserve_scan.csv"
SCAN_COLUMNS = ["sex", "basis", "alpha", "i", "x", "n", "P_per_1000", "min_V_per_1000", "t_min",
                "negative_durations"]


def liability_reserve(V):
    """Reserve used as the insurer's LIABILITY in later phases: floored at zero (decision D3).
    A negative reserve is an amount the policyholder owes the insurer, which is not counted as
    an asset. Raw signed reserves are kept for every theory check."""
    return np.maximum(np.asarray(V, dtype=float), 0.0)


def scan_negative_reserves():
    """Reserve paths beyond the grid: every entry age 18-60 and term 5-30 (step 5), both sexes,
    both bases, all alphas (incl. 1.0) and all three rates. Returns (rows for policies with a
    negative reserve between issue and expiry, number of policies scanned)."""
    rows, n_scanned = [], 0
    for sex in A.SEXES:
        for basis in A.BASES:
            for a in A.ALPHAS + [A.ALPHA_REFERENCE]:
                for i in [A.INTEREST_CENTRAL] + A.INTEREST_SENSITIVITY:
                    for x in SCAN_AGES:
                        for n in SCAN_TERMS:
                            q = L.insured_cohort_q(sex, basis, x, n, a)
                            P = L.net_premium(q, i)
                            V = prospective_reserve(q, i, P)
                            n_scanned += 1
                            inner = V[1:-1]
                            if (inner < -1e-15).any():
                                t = 1 + int(np.argmin(inner))
                                rows.append({"sex": sex, "basis": basis, "alpha": a, "i": i, "x": x, "n": n,
                                             "P_per_1000": P * A.REPORT_PER / A.SUM_ASSURED,
                                             "min_V_per_1000": V[t] * A.REPORT_PER / A.SUM_ASSURED,
                                             "t_min": t, "negative_durations": int((inner < -1e-15).sum()),
                                             "_q": q, "_P": P, "_V": V})
    return rows, n_scanned


def check_d3(paths, rows, n_scanned):
    """D3 checks: (1) no grid policy has a negative reserve, so the floor rule changes nothing in
    later phases (liability_reserve = raw reserve on every grid path); (2) every affected
    policy enters at age 18-27 with a term of at most 15 years; (3) the affected reserves are
    genuine -- they satisfy the recursion and equal the retrospective reserve like any other;
    (4) liability_reserve floors negatives at zero and leaves positives unchanged."""
    for p, q, V in paths:
        assert np.array_equal(liability_reserve(V[1:-1]), V[1:-1]), \
            f"grid policy {p['sex']} {p['x']}/{p['n']} has a negative reserve -- the floor rule would be active"
    print(f"  grid: none of the {len(paths)} frozen policies has a negative reserve -> the floor rule is inactive")
    for r in rows:
        assert 18 <= r["x"] <= 27 and r["n"] <= 15, f"unexpected negative reserve at {r['sex']} {r['x']}/{r['n']}"
        g1 = np.abs(recursive_reserve(r["_q"], r["i"], r["_P"]) - r["_V"]).max()
        g3 = np.abs(retrospective_reserve(r["_q"], r["i"], r["_P"]) - r["_V"]).max()
        assert g1 < 1e-14 and g3 < 1e-13, f"{r['sex']} {r['x']}/{r['n']}: negative reserve fails D2 checks"
        L_ = liability_reserve(r["_V"])
        assert np.array_equal(L_[r["_V"] >= 0], r["_V"][r["_V"] >= 0]) and (L_[r["_V"] < 0] == 0).all(), \
            "floor rule must set negative reserves to exactly 0 and leave the rest unchanged"
    by_sex = {s: sorted({(r["x"], r["n"]) for r in rows if r["sex"] == s}) for s in A.SEXES}
    for sex, cells in by_sex.items():
        print(f"  {sex}: {len(cells)} (entry age, term) combinations affected -- ages "
              f"{min(x for x, _ in cells)}-{max(x for x, _ in cells)}, terms {sorted({n for _, n in cells})}")
    w = min(rows, key=lambda r: r["min_V_per_1000"])
    print(f"  {len(rows)} of {n_scanned} scanned policies have a negative reserve; worst "
          f"{w['min_V_per_1000']:+.4f} per {A.REPORT_PER} ({w['sex']} {w['basis']} alpha {w['alpha']} "
          f"i {w['i']:.0%} {w['x']}/{w['n']} at t = {w['t_min']}); all pass the D2 checks")
    h = [r for r in rows if (r["sex"], r["basis"], r["alpha"], r["i"]) ==
         ("Male", A.BASIS_HEADLINE, A.ALPHA_HEADLINE, A.INTEREST_CENTRAL)]
    hw = min(h, key=lambda r: r["min_V_per_1000"])
    print(f"  at headline settings the worst is Male {hw['x']}/{hw['n']}: premium {hw['P_per_1000']:.3f} per "
          f"{A.REPORT_PER} a year, reserve negative in {hw['negative_durations']} of {hw['n'] - 1} inner years, "
          f"lowest {hw['min_V_per_1000']:+.4f} (t = {hw['t_min']})")
    return True


def write_scan(rows):
    SCAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SCAN_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SCAN_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(float(r[c])) if isinstance(r[c], float) else r[c]) for c in SCAN_COLUMNS})
    return SCAN_PATH


if __name__ == "__main__":
    print("D1 prospective net premium reserves:")
    paths = reserve_paths()
    check_d1(paths)
    path = write_reserves(paths)
    print_headline(paths)
    print(f"  written: {path.relative_to(REPO_ROOT).as_posix()} ({sum(len(V) for *_, V in paths)} rows)")
    print("D1 prospective net premium reserves: PASS")
    print("D2 recursion and retrospective checks:")
    check_d2(paths)
    print("D2 recursion and retrospective checks: PASS")
    print("D3 negative reserves:")
    rows, n_scanned = scan_negative_reserves()
    check_d3(paths, rows, n_scanned)
    scan_path = write_scan(rows)
    print(f"  written: {scan_path.relative_to(REPO_ROOT).as_posix()} ({len(rows)} rows)")
    print("D3 negative reserves: PASS")
