"""
B4 -- macro module: the four macro variables the agent observes (protocol A5).

    python src/environment/macro.py        (runs the B4 checks)

Variables (one vector per calendar year): GDP growth %, CCPI inflation %, 364-day T-bill yield %,
and LKR/USD depreciation % = 100 * (annual-average rate / previous year's - 1) (B4 decision,
4 Nov 2026: the level drifts from 77 to 162 over the data, so it is fed as a rate).
Because depreciation needs the previous year, the training data are the 18 years 2001-2018 of
data/raw/cbsl/cbsl_macro_annual_2000_2023.csv. 2019 onward is never used in training.

Training generator (B4 decision): block bootstrap. Blocks of 3 consecutive real years are drawn
with a uniform random start among the 16 possible blocks (non-circular), the four variables kept
together, and joined until the episode's n years are filled. Every simulated year is therefore an
actual 2001-2018 year. The macro variables affect nothing else in the environment (A5-a).

Replay (scenarios): a given (n x 4) path, e.g. the historical 2019+ values.

Standardisation constants for the observation (B8): mean and SD (ddof = 1) of each variable over
2001-2018, fixed here.

Protocol: docs/environment_protocol.md section 5.
"""

import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MACRO_PATH = REPO_ROOT / "data" / "raw" / "cbsl" / "cbsl_macro_annual_2000_2023.csv"
TRAIN_YEARS = (2001, 2018)
BLOCK = 3
NAMES = ["gdp_growth_pct", "ccpi_inflation_pct", "tbill_364d_pct", "lkr_depreciation_pct"]


def load_macro_table():
    """All years in the CSV as {year: vector of the four variables}; depreciation from the level."""
    rows = {}
    with open(MACRO_PATH, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows[int(r["year"])] = r
    table = {}
    for y in sorted(rows):
        if y - 1 not in rows:
            continue
        r, prev = rows[y], rows[y - 1]
        dep = 100.0 * (float(r["lkr_per_usd"]) / float(prev["lkr_per_usd"]) - 1.0)
        table[y] = np.array([float(r["gdp_growth_pct"]), float(r["ccpi_inflation_pct"]),
                             float(r["tbill_364d_pct"]), dep])
    return table


def training_matrix():
    """The 2001-2018 vectors as an (18 x 4) array, in year order."""
    t = load_macro_table()
    years = list(range(TRAIN_YEARS[0], TRAIN_YEARS[1] + 1))
    return years, np.array([t[y] for y in years])


_YEARS, _X = training_matrix()
MACRO_MEAN = _X.mean(axis=0)
MACRO_SD = _X.std(axis=0, ddof=1)


def draw_training_macro(rng, n):
    """(n x 4) training path by block bootstrap of 2001-2018, block length 3."""
    T = len(_X)
    out = []
    while len(out) < n:
        s = int(rng.integers(0, T - BLOCK + 1))
        out.extend(_X[s:s + BLOCK])
    return np.array(out[:n])


def replay_macro(path):
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != len(NAMES):
        raise ValueError("macro path must be (n x 4)")
    return path.copy()


def standardise(vec):
    return (np.asarray(vec) - MACRO_MEAN) / MACRO_SD


# ---------------------------------------------------------------------------------------------
# B4 checks
# ---------------------------------------------------------------------------------------------

def check_b4():
    years, X = training_matrix()
    assert years[0] == 2001 and years[-1] == 2018 and X.shape == (18, 4)
    table = load_macro_table()
    # depreciation by hand for one year: 2018 vs 2017
    assert abs(table[2018][3] - 100 * (162.464858736778 / 152.446413948767 - 1)) < 1e-9
    # 2022 crisis values exist in the table (for scenarios) but must never be drawn in training
    crisis = table[2022]

    rng = np.random.default_rng(np.random.SeedSequence((20261104, 4)))
    R, n = 50_000, 20
    paths = np.array([draw_training_macro(rng, n) for _ in range(R)])
    assert paths.shape == (R, n, 4)
    # (1) every simulated year is an actual 2001-2018 vector (so no 2019+ value can appear)
    flat = paths.reshape(-1, 4)
    idx = np.full(len(flat), -1)
    for k, row in enumerate(X):                     # which 2001-2018 year each simulated year is
        idx[np.all(flat == row, axis=1)] = k
    assert np.all(idx >= 0), "a simulated year is not a 2001-2018 vector"
    assert not np.any(np.all(flat == crisis, axis=1)), "2022 values drawn in training"
    # (2) blocks of 3: years 0-1-2, 3-4-5, ... are consecutive real years
    idx = idx.reshape(R, n)
    for b0 in range(0, n - 1, BLOCK):
        for j in range(1, min(BLOCK, n - b0)):
            assert np.all(idx[:, b0 + j] == idx[:, b0] + j), "block not made of consecutive years"
    # (3) row frequencies match the exact bootstrap weights (each block start equally likely)
    T, S = len(X), len(X) - BLOCK + 1
    w = np.zeros(T)
    for s in range(S):
        w[s:s + BLOCK] += 1
    w /= w.sum()
    freq = np.bincount(idx[:, :18].ravel(), minlength=T) / idx[:, :18].size
    z = (freq - w) / np.sqrt(w * (1 - w) / (R * 6))      # 6 independent blocks in 18 years
    assert np.max(np.abs(z)) < 4, f"bootstrap row frequencies off: max |z| = {np.max(np.abs(z)):.2f}"
    # (4) standardisation constants
    assert np.allclose(standardise(X).mean(0), 0, atol=1e-12)
    assert np.allclose(standardise(X).std(0, ddof=1), 1, atol=1e-12)
    # (5) replay shape check
    try:
        replay_macro(np.ones((5, 3)))
        raise AssertionError("bad macro path was NOT refused")
    except ValueError:
        pass
    return X, crisis, np.max(np.abs(z))


def main():
    X, crisis, zmax = check_b4()
    print("B4 macro module:")
    print("  training data 2001-2018 (18 years); LKR/USD fed as annual depreciation %")
    for k, name in enumerate(NAMES):
        print(f"    {name:22s} mean {MACRO_MEAN[k]:6.2f}  SD {MACRO_SD[k]:5.2f}  range "
              f"[{X[:, k].min():6.2f}, {X[:, k].max():6.2f}]   (2022: {crisis[k]:6.2f})")
    print("  block bootstrap (block 3, 50,000 paths of 20 years): every year is a real 2001-2018 "
          f"vector; blocks consecutive; row frequencies match exact weights (max |z| {zmax:.2f}); "
          "2022 never drawn")
    print("B4 macro module: PASS")


if __name__ == "__main__":
    main()