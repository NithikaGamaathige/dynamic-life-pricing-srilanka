"""
E2 -- check the proven properties of the Static-Failure Proposition on the E1 table.

    python src/baseline/check_static_failure.py

Reads results/tables/static_failure_L_theta.csv (E1) and checks, on every curve
(sex x alpha x policy x window = 80 curves, 101 theta values each):
  E2.0  the file is current: every value equals a fresh E1 calculation exactly;
  E2.1  L(1) = 0 (the equivalence principle, same quantity as B8);
  E2.2  for every theta > 1 BOTH channels are strictly positive: extra death benefits S*dA > 0
        and lost premiums P*|da| > 0 (with dA > 0 and da < 0);
  E2.3  L(theta) is strictly increasing on the grid (every first difference > 0).
Each channel's share of L is reported at theta = 1.08 (evidence) and 1.48 (stress) in
results/tables/static_failure_channels.csv.

Decisions (1 Nov 2026): separate checker (like C2); channel shares saved only at the two labelled
theta values; the curvature of L(theta) -- NOT part of the proposition -- is counted and printed
as a numerical observation, never asserted: concave on the full-term window, an exact straight line
on the one-year 2021 window. E3 measures what this means for the first-order bound.
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumptions as A
import static_failure_check as E
from mortality_input import REPO_ROOT

CHANNELS_PATH = REPO_ROOT / "results" / "tables" / "static_failure_channels.csv"
CHANNEL_COLUMNS = ["sex", "basis", "alpha", "i", "x", "n", "window", "theta", "theta_label", "L_per_1000",
                   "benefit_channel_per_1000", "premium_channel_per_1000", "benefit_share", "premium_share"]
TEXT = ("sex", "basis", "window", "theta_label")
INTS = ("x", "n")


def load_table():
    with open(E.OUT_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for c in E.COLUMNS:
            if c in INTS:
                r[c] = int(r[c])
            elif c not in TEXT:
                r[c] = float(r[c])
    return rows


def curves(rows):
    """Group rows into curves keyed by (sex, alpha, x, n, window), each sorted by theta."""
    out = defaultdict(list)
    for r in rows:
        out[(r["sex"], r["alpha"], r["x"], r["n"], r["window"])].append(r)
    for v in out.values():
        v.sort(key=lambda r: r["theta"])
    return out


def tag(key):
    sex, alpha, x, n, window = key
    return f"{sex} a={alpha} {x}/{n} {window}"


def e2_0_file_is_current(rows):
    fresh = E.compute_rows()
    assert len(rows) == len(fresh), f"expected {len(fresh)} rows, found {len(rows)} -- rerun static_failure_check.py"
    for r, f in zip(rows, fresh):
        for c in E.COLUMNS:
            assert r[c] == f[c], f"{c} differs for {f['sex']} {f['x']}/{f['n']} {f['window']} theta={f['theta']} " \
                                 f"-- the E1 table is stale, rerun src/baseline/static_failure_check.py"
    print(f"  E2.0 file is current: all {len(rows)} rows equal a fresh E1 calculation exactly")


def e2_1_zero_at_one(cv):
    worst = 0.0
    for key, v in cv.items():
        assert v[0]["theta"] == 1.0, f"{tag(key)}: curve must start at theta = 1"
        assert abs(v[0]["L"]) < A.EQUIVALENCE_TOL, f"{tag(key)}: L(1) = {v[0]['L']:.1e}"
        worst = max(worst, abs(v[0]["L"]))
    print(f"  E2.1 L(1) = 0 on all {len(cv)} curves (largest |L(1)| = {worst:.1e} per unit sum assured)")


def e2_2_both_channels_positive(cv):
    smallest = np.inf
    for key, v in cv.items():
        for r in v[1:]:
            assert r["dA"] > 0 and r["benefit_channel"] > 0, f"{tag(key)} theta={r['theta']}: S*dA must be > 0"
            assert r["da"] < 0 and r["premium_channel"] > 0, f"{tag(key)} theta={r['theta']}: P*|da| must be > 0"
            smallest = min(smallest, r["benefit_channel"], r["premium_channel"])
    print(f"  E2.2 both channels > 0 for every theta > 1 on all curves (smallest channel value "
          f"{smallest * A.REPORT_PER:.2e} per 1,000)")


def e2_3_increasing(cv):
    smallest_rel = np.inf
    for key, v in cv.items():
        L = np.array([r["L"] for r in v])
        d = np.diff(L)
        assert (d > 0).all(), f"{tag(key)}: L(theta) is not strictly increasing on the grid"
        smallest_rel = min(smallest_rel, float((d / L[1:]).min()))
    print(f"  E2.3 L(theta) strictly increasing on all curves (every step of 0.01 in theta raises L by at "
          f"least {smallest_rel:.1%} of L)")


def observe_curvature(cv):
    """Observation only (not a property of the proposition), by window: 'concave' = every second
    difference < 0; 'straight line' = every |second difference| below 1e-12 of L(2), i.e. rounding
    noise only. With a one-year window, A1' and a' are linear in theta (q'_k = theta * q_k in one
    year only), so L is exactly a straight line there."""
    for window in E.WINDOWS:
        keys = [k for k in cv if k[4] == window]
        concave = straight = 0
        for k in keys:
            L = np.array([r["L"] for r in cv[k]])
            d2 = np.diff(L, 2)
            concave += bool((d2 < 0).all())
            straight += bool((np.abs(d2) < 1e-12 * L[-1]).all())
        print(f"  observation (not asserted), {window} window: L(theta) concave on {concave} of {len(keys)} "
              f"curves, a straight line on {straight} of {len(keys)} -- examined in E3")


def channel_rows(rows):
    out = []
    for r in rows:
        if r["theta"] not in E.THETA_LABELS:
            continue
        out.append({"sex": r["sex"], "basis": r["basis"], "alpha": r["alpha"], "i": r["i"], "x": r["x"],
                    "n": r["n"], "window": r["window"], "theta": r["theta"], "theta_label": r["theta_label"],
                    "L_per_1000": r["L_per_1000"],
                    "benefit_channel_per_1000": r["benefit_channel"] * A.REPORT_PER / A.SUM_ASSURED,
                    "premium_channel_per_1000": r["premium_channel"] * A.REPORT_PER / A.SUM_ASSURED,
                    "benefit_share": r["benefit_channel"] / r["L"], "premium_share": r["premium_channel"] / r["L"]})
    return out


def write_channels(ch):
    with open(CHANNELS_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CHANNEL_COLUMNS)
        w.writeheader()
        for r in ch:
            w.writerow({c: (repr(float(r[c])) if isinstance(r[c], float) else r[c]) for c in CHANNEL_COLUMNS})
    return CHANNELS_PATH


def print_channels(ch):
    expected = len(A.SEXES) * len(E.E1_ALPHAS) * len(A.POLICY_GRID) * len(E.WINDOWS) * len(E.THETA_LABELS)
    assert len(ch) == expected, f"expected {expected} channel rows, found {len(ch)}"
    assert all(abs(r["benefit_share"] + r["premium_share"] - 1) < 1e-12 for r in ch), "shares must add to 1"
    sex, x, n = A.HEADLINE
    print(f"  channel shares, {sex} {x}/{n}, alpha {A.ALPHA_HEADLINE} (extra benefits / lost premiums):")
    for window in E.WINDOWS:
        cells = []
        for theta in (E.THETA_EVIDENCE, E.THETA_STRESS):
            r = next(r for r in ch if (r["sex"], r["alpha"], r["x"], r["n"], r["window"], r["theta"])
                     == (sex, A.ALPHA_HEADLINE, x, n, window, theta))
            cells.append(f"theta {theta}: {r['benefit_share']:.1%} / {r['premium_share']:.1%}")
        print(f"    {window:<10} {cells[0]}   {cells[1]}")
    lo = min(ch, key=lambda r: r["premium_share"])
    hi = max(ch, key=lambda r: r["premium_share"])
    print(f"  lost-premium share across all {len(ch)} rows: {lo['premium_share']:.2%} ({lo['sex']} {lo['x']}/{lo['n']}, "
          f"{lo['window']}) to {hi['premium_share']:.2%} ({hi['sex']} {hi['x']}/{hi['n']}, {hi['window']}, "
          f"alpha {hi['alpha']}, theta {hi['theta']})")


if __name__ == "__main__":
    print("E2 checks of the Static-Failure Proposition:")
    rows = load_table()
    e2_0_file_is_current(rows)
    cv = curves(rows)
    e2_1_zero_at_one(cv)
    e2_2_both_channels_positive(cv)
    e2_3_increasing(cv)
    observe_curvature(cv)
    ch = channel_rows(rows)
    print_channels(ch)
    path = write_channels(ch)
    print(f"  written: {path.relative_to(REPO_ROOT).as_posix()} ({len(ch)} rows)")
    print("E2 checks of the Static-Failure Proposition: PASS")
