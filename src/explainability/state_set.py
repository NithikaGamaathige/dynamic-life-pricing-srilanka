"""
Phase 5 B2 -- the set of decisions to be explained (docs/explainability_protocol.md §4.1).

    python src/explainability/state_set.py --test      checks on made-up books (seconds)
    python src/explainability/state_set.py --build     builds the set from the saved Phase 4 paths (under a minute)

One row = one yearly pricing decision taken before ruin, in books 0-199 of the six main-setting scenarios.
Decision t (1..19) is taken on 1 January of year 2019 + t, on the observation saved by Phase 4. After ruin
the premium is set to 1 by rule and is not the agent's choice, so those decisions are left out.
No agent is loaded or evaluated here.

Output (never overwritten: an existing file must hold the same content)
  results/explainability/p5_states_main.npz     runs 1-5: run, scenario (index), book, t, x (11 inputs), m
  results/explainability/p5_states_run12.npz    run 12, same layout (descriptive only)
  results/tables/p5_state_counts.csv            decisions per run and scenario
Checks before anything is written
  1. every path and per-book file has the fingerprint in run_log.csv, and run_log.csv the one in the
     Phase 4 manifest
  2. the saved inputs are recomputed with the frozen build_observation from the saved deaths, lives,
     surplus, premiums and the scenario's macro path (10 of the 11; the national signal was not saved
     separately), so every input is in the right column and the right year
  3. the number of decisions before ruin equals the count Phase 4 wrote for the same books
  4. runs 1-5 give 113,766 decisions (prediction Q2); run 12's national input is always 0
"""

import argparse
import csv
import gzip
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("baseline", "environment", "agents"):
    if str(REPO_ROOT / "src" / _sub) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / _sub))
from macro import NAMES as MACRO_NAMES                                    # frozen
from observation import FEATURES, build_observation                       # frozen

P4 = REPO_ROOT / "results" / "stress_tests"
OUT_DIR = REPO_ROOT / "results" / "explainability"
COUNTS = REPO_ROOT / "results" / "tables" / "p5_state_counts.csv"
SCENARIOS = ["p4_control", "p4_covid2021", "p4_crisis2022", "p4_easter2019", "p4_combined", "p4_fast_improvement"]
MAIN_RUNS = (1, 2, 3, 4, 5)
SETS = {"main": ("main", MAIN_RUNS), "run12": ("own", (12,))}             # name: (Phase 4 setting, runs)
BOOKS, DECISIONS, N_YEARS = 200, 19, 20
EXPECTED_MAIN = 113_766                                                   # prediction Q2
NATIONAL = FEATURES.index("national_ae")
RECOMPUTED = [k for k in range(len(FEATURES)) if k != NATIONAL]
OBS_TOL = 1e-5                                                            # saved inputs are float32


# ------------------------------------------------------------------------------------------ pure parts
def before_ruin(surplus):
    """(books x 19) bool: decision t = 1..19 is taken before ruin if every earlier year end had surplus >= 0."""
    solvent = np.asarray(surplus) >= 0
    return np.logical_and.accumulate(solvent, axis=1)[:, :DECISIONS]


def recompute_inputs(d, q, u, i, macro):
    """The observations rebuilt from the saved paths. The national input is returned as 0 (not saved)."""
    books = d["m"].shape[0]
    x = np.zeros((books, DECISIONS, len(FEATURES)), dtype=np.float32)
    ones = np.ones(N_YEARS)
    for j in range(books):
        deaths, expected = d["deaths"][j].astype(float), d["in_force"][j] * q
        for t in range(1, N_YEARS):
            x[j, t - 1] = build_observation(t, N_YEARS, d["surplus"][j, t - 1], u, i, deaths, expected, ones,
                                            d["m"][j, t - 1], macro)
    return x


def check_inputs(d, q, u, i, macro, name):
    """Refuses unless the saved inputs equal the recomputed ones for every decision before ruin."""
    keep = before_ruin(d["surplus"])
    gap = np.abs(recompute_inputs(d, q, u, i, macro) - d["obs"])[keep][:, RECOMPUTED].max(axis=0)
    bad = [FEATURES[k] for k, g in zip(RECOMPUTED, gap) if not g <= OBS_TOL]
    if bad:
        raise RuntimeError(f"{name}: saved inputs differ from the recomputed ones: {', '.join(bad)}")
    return float(gap.max())


def rows_of(d, run, scenario):
    """The decisions before ruin of one path file, in book and year order."""
    j, k = np.nonzero(before_ruin(d["surplus"]))
    size = len(j)
    return {"run": np.full(size, run, np.int16), "scenario": np.full(size, scenario, np.int16),
            "book": j.astype(np.int16), "t": (k + 1).astype(np.int16),
            "x": d["obs"][j, k].astype(np.float32), "m": d["m"][j, k + 1].astype(np.float64)}


def save_once(path, arrays):
    """Writes an .npz, or confirms that an existing one holds exactly the same content."""
    path = Path(path)
    if path.exists():
        with np.load(path) as old:
            same = sorted(old.files) == sorted(arrays) and all(
                old[k].dtype == np.asarray(v).dtype and np.array_equal(old[k], v) for k, v in arrays.items())
        if not same:
            raise RuntimeError(f"{path.name} already exists with other content: nothing is overwritten")
        return "already there, identical"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        np.savez_compressed(f, **arrays)
    return "written"


def save_text_once(path, text):
    path = Path(path)
    if path.exists():
        if path.read_bytes().replace(b"\r\n", b"\n") != text.encode("utf-8"):
            raise RuntimeError(f"{path.name} already exists with other content: nothing is overwritten")
        return "already there, identical"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return "written"


# ------------------------------------------------------------------------------------------ Phase 4 files
def sha(path, lf=False):
    raw = Path(path).read_bytes()
    return hashlib.sha256(raw.replace(b"\r\n", b"\n") if lf else raw).hexdigest()


def read_log():
    """run_log.csv, refused unless it has the fingerprint in the Phase 4 manifest."""
    lines = (REPO_ROOT / "results" / "phase4_manifest.sha256").read_text(encoding="utf-8").splitlines()
    want = [s.split()[0] for s in lines if s.strip().endswith("run_log.csv")]
    if want != [sha(P4 / "run_log.csv", lf=True)]:
        raise RuntimeError("run_log.csv does not match results/phase4_manifest.sha256")
    with open(P4 / "run_log.csv", newline="", encoding="utf-8") as f:
        return {(r["setting"], r["scenario"], r["policy"]): r for r in csv.DictReader(f)}


def load_row(log, setting, scenario, policy):
    """(path arrays, per-book rows for books 0-199) of one Phase 4 row, fingerprints checked."""
    r = log[setting, scenario, policy]
    f_paths, f_books = P4 / "paths" / f"{r['name']}.npz", P4 / "books" / f"{r['name']}.csv.gz"
    if sha(f_paths) != r["paths_sha256"] or sha(f_books) != r["books_sha256"]:
        raise RuntimeError(f"{r['name']}: file differs from its fingerprint in run_log.csv")
    with np.load(f_paths) as z:
        d = {k: z[k] for k in z.files}
    with gzip.open(f_books, "rt", newline="", encoding="utf-8") as f:
        books = [b for b in csv.DictReader(f) if int(b["book"]) < BOOKS]
    if d["m"].shape != (BOOKS, N_YEARS) or [int(b["book"]) for b in books] != list(range(BOOKS)):
        raise RuntimeError(f"{r['name']}: not books 0-{BOOKS - 1} over {N_YEARS} years")
    return d, books


def scenario_macro(scenario):
    """The (20 x 4) raw macro path of a scenario file, 2019 to 2038."""
    spec = json.loads((REPO_ROOT / "data" / "stress_scenarios" / f"{scenario}.json").read_text(encoding="utf-8"))
    return np.array([[spec["macro"][str(2019 + y)][k] for k in MACRO_NAMES] for y in range(N_YEARS)], dtype=float)


def load_states(which="main"):
    """The saved set as a dict of arrays. The only way later Phase 5 code should read it."""
    path = OUT_DIR / f"p5_states_{which}.npz"
    if not path.exists():
        raise RuntimeError(f"{path.name} is missing: run state_set.py --build first")
    with np.load(path) as z:
        s = {k: z[k] for k in z.files}
    if [str(v) for v in s["scenario_names"]] != SCENARIOS or [str(v) for v in s["features"]] != FEATURES:
        raise RuntimeError(f"{path.name}: scenarios or inputs are not in the expected order")
    return s


def build():
    from inputs import load_env_inputs
    from runs import get_run
    print("B2 set of decisions (saved Phase 4 paths; no agent is evaluated):")
    log, counts, sets = read_log(), [], {}
    print("  run_log.csv matches the Phase 4 manifest")
    worst = 0.0
    for which, (setting, runs) in SETS.items():
        parts = []
        for run in runs:
            cfg = get_run(run).config()
            inp = load_env_inputs(cfg)
            for s, scenario in enumerate(SCENARIOS):
                d, books = load_row(log, setting, scenario, f"run_{run:02d}")
                worst = max(worst, check_inputs(d, inp["q_basis"], inp["capital"], cfg.i, scenario_macro(scenario),
                                                f"run {run}, {scenario}"))
                rows = rows_of(d, run, s)
                n, n_p4 = len(rows["t"]), sum(int(b["decisions_before_ruin"]) for b in books)
                if n != n_p4:
                    raise RuntimeError(f"run {run}, {scenario}: {n} decisions before ruin, Phase 4 counted {n_p4}")
                parts.append(rows)
                counts.append({"run": run, "scenario": scenario, "books": BOOKS, "decisions": n,
                               "left_out_after_ruin": BOOKS * DECISIONS - n})
        sets[which] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    print(f"  {len(counts)} path files match their fingerprints; saved inputs equal the recomputed ones "
          f"(largest gap {worst:.1e})")
    print("  decisions before ruin equal Phase 4's own count in every row")
    n_main = len(sets["main"]["t"])
    if n_main != EXPECTED_MAIN:
        raise RuntimeError(f"runs 1-5 give {n_main:,} decisions, not {EXPECTED_MAIN:,} (prediction Q2)")
    if np.any(sets["run12"]["x"][:, NATIONAL] != 0):
        raise RuntimeError("run 12 has a national signal that is not 0")
    names = {"scenario_names": np.array(SCENARIOS), "features": np.array(FEATURES)}
    for which, s in sets.items():
        path = OUT_DIR / f"p5_states_{which}.npz"
        print(f"  {path.relative_to(REPO_ROOT).as_posix()}: {len(s['t']):,} decisions, {save_once(path, {**s, **names})}")
    text = "\n".join([",".join(counts[0])] + [",".join(str(v) for v in r.values()) for r in counts]) + "\n"
    print(f"  {COUNTS.relative_to(REPO_ROOT).as_posix()}: {save_text_once(COUNTS, text)}")
    print("    run " + " ".join(f"{s[3:]:>17}" for s in SCENARIOS) + "     total")
    for run in (*MAIN_RUNS, 12):
        v = [r["decisions"] for r in counts if r["run"] == run]
        print(f"    {run:>3} " + " ".join(f"{n:>17,}" for n in v) + f"  {sum(v):>8,}")
    print(f"  runs 1-5: {n_main:,} decisions (Q2 holds); run 12: {len(sets['run12']['t']):,}, national input always 0")
    print("B2 build: PASS")


# ------------------------------------------------------------------------------------------ checks
def refused(fn, *a):
    try:
        fn(*a)
    except RuntimeError:
        return True
    return False


def test():
    rng = np.random.default_rng(np.random.SeedSequence((20261105, 5, 99)))
    # (1) decisions before ruin: against a year-by-year loop, including recovery after ruin
    s = rng.normal(1.0, 1.0, size=(300, N_YEARS))
    s[0], s[1] = 1.0, -1.0                                        # never ruined; ruined in the first year
    want = np.array([[all(b[y] >= 0 for y in range(t)) for t in range(1, N_YEARS)] for b in s])
    assert np.array_equal(before_ruin(s), want) and want[0].all() and not want[1].any()
    # (2) made-up books whose observations come from the frozen builder: accepted
    q, u, i = np.linspace(0.0015, 0.006, N_YEARS), 28.25, 0.09
    macro = rng.normal(5, 3, size=(N_YEARS, 4))
    lives = np.tile(np.linspace(10_000, 9_400, N_YEARS).astype(np.int32), (6, 1))
    d = {"in_force": lives, "deaths": rng.poisson(lives * q).astype(np.int32),
         "m": np.concatenate([np.ones((6, 1)), rng.uniform(0.8, 1.2, (6, DECISIONS))], axis=1),
         "surplus": u * (1 + i) ** np.arange(1, N_YEARS + 1) * rng.uniform(0.2, 1.5, (6, N_YEARS))}
    d["surplus"][2, 7:] = -1.0
    d["obs"] = recompute_inputs(d, q, u, i, macro)
    check_inputs(d, q, u, i, macro, "made-up")
    r = rows_of(d, 3, 1)
    assert len(r["t"]) == 6 * DECISIONS - (DECISIONS - 7) and r["t"][r["book"] == 2].max() == 7
    a = np.nonzero((r["book"] == 4) & (r["t"] == 9))[0][0]
    assert r["m"][a] == d["m"][4, 9] and np.array_equal(r["x"][a], d["obs"][4, 8])
    # (3) planted faults in the observations are refused
    late = {**d, "obs": np.roll(d["obs"], 1, axis=1)}                       # one year out
    swap = {**d, "obs": d["obs"][:, :, [0, 1, 3, 2, 4, 5, 6, 7, 8, 9, 10]]}  # two inputs exchanged
    fx = {**d, "obs": d["obs"][:, :, [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 9]]}    # two macro inputs exchanged
    book = {**d, "obs": d["obs"][::-1]}                                     # books in another order
    for name, f in (("year", late), ("inputs", swap), ("macro", fx), ("books", book)):
        assert refused(check_inputs, f, q, u, i, macro, name), f"planted fault NOT refused: {name}"
    # (4) files are never overwritten with other content
    with tempfile.TemporaryDirectory() as tmp:
        f, g = Path(tmp) / "a.npz", Path(tmp) / "a.csv"
        assert save_once(f, r) == "written" and save_once(f, r) == "already there, identical"
        assert refused(save_once, f, {**r, "m": r["m"] + 1e-12})
        assert save_text_once(g, "a\n1\n") == "written" and save_text_once(g, "a\n1\n").startswith("already")
        assert refused(save_text_once, g, "a\n2\n")
    print("B2 checks (made-up books only):")
    print("  decisions before ruin equal a year-by-year count, also when the surplus later recovers")
    print("  made-up books accepted; each row carries the premium and inputs of its own book and year")
    print("  planted faults refused: observations one year out, two inputs exchanged, two macro inputs exchanged, "
          "books in another order")
    print("  an existing file is never overwritten with other content")
    print("B2 test: PASS")


def main():
    p = argparse.ArgumentParser(description="Phase 5 B2: the set of decisions")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--test", action="store_true")
    g.add_argument("--build", action="store_true")
    a = p.parse_args()
    test() if a.test else build()


if __name__ == "__main__":
    main()
