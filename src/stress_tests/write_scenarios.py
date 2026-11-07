"""
B7/B8 -- write, validate and summarise the Phase 4 scenario files.

    python src/stress_tests/write_scenarios.py        (from the repository root; about 20 seconds)

Builds every Phase 4 scenario from the Stage B decisions (docs/stress_test_protocol.md §5, §8) and
writes it to data/stress_scenarios/ (A6-a: NOT data/scenarios/, which the frozen environment spec
fingerprints). The files are never typed by hand. A file that already exists is left alone if its
content is identical and refused if it differs (a change needs a dated amendment, rule 5).

Common to every file (A4-b, A5-c, A5-d): seed_id 4; years without a listed theta are 1.0; macro =
actual 2019-2023 (frozen macro.load_macro_table, depreciation from the LKR/USD level), then the
2001-2018 means (frozen macro.MACRO_MEAN, so the standardised features are exactly 0).

Scenarios (theta values: B1 table results/tables/p4_theta_pop.csv, rounded to 4 decimals):
  p4_control            theta = 1 throughout                                     (B0)
  p4_easter2019         theta_pop 2019 = B1 value; 15 extra deaths per 10,000 in 2019
                        (Solvency II Art. 143 life-CAT shock)                    (B2-a, B-w)
  p4_covid2021          theta_pop 2021 = B1 value; 2020 = 1 (no dip)             (B3-a, B-w)
  p4_crisis2022         theta_pop 2022, 2023 = B1 DCS all-age ratios to trend     (B4-a, amendment 1)
  p4_combined           Easter 2019 (theta and CAT) + the 2021 B1 level for 2021-2025
                        (5 years = training maximum duration)                      (B5-a)
  p4_fast_improvement   trend dk = k_central - 1.96 sd (frozen adopted forecast), 2019-2038;
                        theta = 1                                                 (B6-a)
  p4_covid2021_beta050, p4_covid2021_beta150
                        COVID with theta_ins - 1 = beta (theta_pop - 1)           (A5-b)
  *_rt                  trend "random" copies for run 11 (control, Easter, COVID, crisis,
                        combined); the fast-improvement file replays its dk path in any setting

Checks (all must pass):
  1. every file passes the frozen scenarios.read_scenario; name = stem; seed_id = 4
  2. replay in the environment (evaluation mode, Male 40/20, alpha 0.6; N = 10,000 and, for the
     A1-b scenarios, N = 100,000): theta_pop, theta_ins, catastrophe deaths, macro, dk and the
     book's true q equal the file exactly
  3. shock runs: the runs of consecutive years with theta_ins != 1 (which the frozen fairness
     reference treats as one shock each) are exactly the declared events
  4. fairness timing: crisis -- at the 2022 decision q_fair = basis, from the 2023 decision the
     2023 value is in the reference (one two-year episode); COVID -- at the 2021 decision q_fair = basis (shock not yet seen), at 2022 the
     reference for 2022 on is the basis again (one-year shock over); combined -- at the 2022
     decision q_fair for 2022-2025 = 1.1163 x basis and 2026 on = basis; fast improvement -- q_fair
     at each decision uses the realised dk to t-1 then the drift (no look-ahead)
  5. the B1 table on disk equals a fresh recomputation by theta_engine (same inputs)
Recorded (B8 summary): standardised macro features beyond the +/-10 clip, and every feature that
lies outside the 2001-2018 training range.

Amendment 1 (7 Nov 2026, before the lock and before any scenario was run): the crisis files use the
DCS ratios instead of the WPP book-age values. The two files written before the amendment are replaced
only if they still hold exactly their pre-amendment content (fingerprints in AMENDED); any other
difference is still refused. The old versions stay in git history.

Outputs: data/stress_scenarios/*.json, results/tables/p4_scenario_summary.csv
Protocol: docs/stress_test_protocol.md §5, §6, §8 and the B7/B8 step notes.
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("baseline", "environment", "stress_tests"):
    sys.path.insert(0, str(REPO_ROOT / "src" / sub))
import mortality as M                                                  # frozen (read only)
from inputs import EnvConfig                                           # frozen
from insurance_env import InsurancePricingEnv, EnvSettings, SEED_ROOT, TAG_EVAL, _test_params
from macro import NAMES, MACRO_MEAN, MACRO_SD, load_macro_table, training_matrix, standardise
from mortality_input import load_k_model                               # frozen
from scenarios import read_scenario, load_scenario                     # frozen
import theta_engine as TE                                              # B1

OUT_DIR = REPO_ROOT / "data" / "stress_scenarios"
SUMMARY_CSV = REPO_ROOT / "results" / "tables" / "p4_scenario_summary.csv"
SEED_ID = 4
YEARS = list(range(2019, 2039))
CAT_PER_10000 = 15                       # Solvency II Art. 143: +0.15 percentage points for one year
PERSIST_YEARS = list(range(2021, 2026))  # B5-a: 5 years = training generator's maximum duration
Z_975 = 1.96                             # B6-a: lower edge of the pointwise 95% prediction interval
BETAS = (0.5, 1.5)                       # A5-b sensitivity
ROUND = 4
STATUS = "Phase 4 stress scenario, calibrated at B7 (7 Nov 2026); frozen at C6"
A1B_N100K = ("p4_control", "p4_covid2021", "p4_combined")

SRC_WPP = "UN World Population Prospects 2024, single-age deaths and population, Sri Lanka (data/raw/un_wpp/)"
SRC_BASIS = "Frozen Lee-Carter basis, adopted, Male (models/lee_carter_basis_male.npz)"
SRC_B1 = "Phase 4 B1 theta engine, results/tables/p4_theta_pop.csv (A5-a book-age rule, m-form)"
SRC_MACRO = ("World Bank Open Data (GDP growth, CPI inflation, LKR/USD) and CBSL Annual Economic Review "
             "(364-day T-bill), data/raw/cbsl/cbsl_macro_annual_2000_2023.csv")
SRC_CAT = "Commission Delegated Regulation (EU) 2015/35 (Solvency II), Article 143, life-catastrophe risk sub-module"
SRC_IRCSL = ("IRCSL RBC Task Force, 'Outcomes of Industry Consultation on proposed RBC refinements by RBC Task "
             "Force' (21 Jul 2025), Section 5: proposed catastrophe charge 1.5 per 1,000 lives insured "
             "(absolute +0.15% annual mortality for 12 months); no catastrophe charge in the 2015 RBC Rules")
SRC_DCS_CRISIS = ("DCS registered deaths 2015-2023, all ages, both sexes (2022-2023 provisional), ratio to the "
                  "2015-2019 linear trend: results/tables/p4_theta_pop.csv column dcs_ratio")
AMENDED = {      # amendment 1: file -> SHA-256 (LF) of its content before the amendment
    "p4_crisis2022": "424638888644f0f729db132694117e36ec29be418a3bced65eab5f9539f5ee1e",
    "p4_crisis2022_rt": "4b07181ab227c1664e2c16306b0013391030fbe24b4fb9757a21342a39e6cec0",
}
SRC_TOLL = "Easter Sunday attacks toll revised to 253 on 25 Apr 2019 (Dawn, 26 Apr 2019); population-rate only"
SRC_DCS = "DCS registered deaths 2015-2023 (cross-check only, results/tables/p4_theta_pop.csv)"


# --------------------------------------------------------------------------------- inputs
def b1_theta():
    """({year: theta_pop}, {year: dcs_ratio}) from the committed B1 table, after checking it equals a
    fresh recomputation (theta_pop exactly; dcs_ratio to 1e-12)."""
    K = load_k_model(TE.SEX, "adopted")
    D, P = TE.read_wpp(TE.DEATHS_CSV), TE.read_wpp(TE.POP_CSV)
    fresh = {r["year"]: r["theta_pop"] for r in (TE.theta_row(K, D, P, y) for y in TE.YEARS)}
    on_disk, dcs = {}, {}
    with open(TE.OUT_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            on_disk[int(r["year"])] = float(r["theta_pop"])
            dcs[int(r["year"])] = float(r["dcs_ratio"])
    assert on_disk == fresh, "results/tables/p4_theta_pop.csv differs from a fresh B1 run: rerun theta_engine.py"
    deaths, _ = TE.dcs_deaths()
    yrs = np.arange(TE.TREND_YEARS[0], TE.TREND_YEARS[1] + 1)
    slope, icept = np.polyfit(yrs, [deaths[y] for y in yrs], 1)
    for y in (2022, 2023):
        assert abs(dcs[y] - deaths[y] / float(slope * y + icept)) < 1e-12, f"dcs_ratio {y} differs from a fresh run"
    return ({y: round(v, ROUND) for y, v in on_disk.items()}, {y: round(v, ROUND) for y, v in dcs.items()})


def macro_path():
    table = load_macro_table()
    out = {}
    for y in YEARS:
        vec = table[y] if y <= 2023 else MACRO_MEAN
        out[str(y)] = {name: float(v) for name, v in zip(NAMES, vec)}
    return out


def fast_dk():
    K = load_k_model("Male", "adopted")
    years = list(K["years"])
    return {str(y): float(K["k_central"][years.index(y)] - K["k_2018"] - Z_975 * K["sd"][years.index(y)])
            for y in YEARS}


# ------------------------------------------------------------------------------ scenarios
def build_specs(th, dcs):
    macro = macro_path()

    def spec(name, theta_pop, notes, sources, extra=None, trend="central", theta_ins=None):
        s = {"name": name, "status": STATUS, "seed_id": SEED_ID,
             "theta_pop": {str(y): v for y, v in sorted(theta_pop.items())}}
        if theta_ins is not None:
            s["theta_ins"] = {str(y): v for y, v in sorted(theta_ins.items())}
        s.update({"trend": trend, "macro": macro,
                  "extra_deaths_per_10000": {str(y): v for y, v in sorted((extra or {}).items())},
                  "notes": notes, "sources": sources})
        return s

    common = ("Male 40/20 book issued 1 Jan 2019 (age 40 + year - 2019). Macro: actual 2019-2023, then "
              "the 2001-2018 means (A5-d). Years not listed have theta = 1 (A5-c, B-w). ")
    S = {}
    S["p4_control"] = spec("p4_control", {}, common + "No-shock control (B0): reference for H1 and for "
                           "the no-shock policyholder cost in H2b.", [SRC_MACRO])
    S["p4_easter2019"] = spec(
        "p4_easter2019", {2019: th[2019]},
        common + f"Easter 2019 (B2-a): {CAT_PER_10000} extra insured deaths per 10,000 policies in 2019, "
        "the Solvency II 1-in-200 life-catastrophe shock (+0.15 percentage points of mortality for one "
        "year), a claims-concentration stress. At the population rate (253 deaths / 21.8 million) the "
        "extra deaths would be about 0.12 per 10,000, which rounds to 0 at N = 10,000. theta_pop 2019 is "
        "the B1 value (own event year). No policy can respond in 2019 (m0 = 1).",
        [SRC_CAT, SRC_TOLL, SRC_B1, SRC_WPP, SRC_BASIS, SRC_MACRO], extra={2019: CAT_PER_10000})
    S["p4_covid2021"] = spec(
        "p4_covid2021", {2021: th[2021]},
        common + "COVID (B3-a): the 2021 B1 value at the book's ages 37-47; 2020 set to 1 (its B1 value "
        f"{th[2020]} is not used), so the 2021 shock is one run in the frozen fairness reference (no "
        "look-ahead) and matches the Phase 2 approved 2021-only window (static protocol 10.7).",
        [SRC_B1, SRC_WPP, SRC_BASIS, SRC_DCS, SRC_MACRO])
    S["p4_crisis2022"] = spec(
        "p4_crisis2022", {2022: dcs[2022], 2023: dcs[2023]},
        common + "2022 economic crisis (B4-a, amendment 1 of 7 Nov 2026): 2022-2023 DCS registered deaths "
        "(all ages, both sexes, provisional) over the 2015-2019 linear trend, applied to the book's ages "
        "(assumes the excess was age-uniform). Replaces the A5-a WPP book-age values "
        f"({th[2022]} / {th[2023]}), because the supervisor judged the DCS excess real and WPP 2024 shows no "
        "2022-2023 excess at any age. One two-year episode in the fairness reference. With the real 2022 "
        "macro crisis; the 2022 LKR depreciation standardises beyond the observation clip (A5-e).",
        [SRC_DCS_CRISIS, SRC_B1, SRC_WPP, SRC_BASIS, SRC_MACRO])
    comb = {2019: th[2019], **{y: th[2021] for y in PERSIST_YEARS}}
    S["p4_combined"] = spec(
        "p4_combined", comb,
        common + f"Combined, adversarial (B5-a): the Easter 2019 stress ({CAT_PER_10000} per 10,000 and the "
        f"2019 B1 value) followed by the 2021 B1 level {th[2021]} persisting for 2021-2025 (5 years, the "
        "training generator's maximum duration), with the real 2022 macro crisis: 'what if the COVID-era "
        "elevation had persisted'. 2020 = 1, so the 2019 and 2021-2025 events are separate runs.",
        [SRC_CAT, SRC_B1, SRC_WPP, SRC_BASIS, SRC_MACRO], extra={2019: CAT_PER_10000})
    S["p4_fast_improvement"] = spec(
        "p4_fast_improvement", {},
        common + "Fast improvement, adversarial (B6-a): trend dk = k_central - 1.96 sd of the frozen "
        "adopted forecast each year from 2019 (the lower edge of the pointwise 95% prediction interval, "
        "drift uncertainty included); theta = 1. Replayed dk, so the fairness reference learns it year by "
        "year (realised to t - 1, then the drift).",
        [SRC_BASIS, SRC_MACRO], trend={"dk": fast_dk()})
    for beta in BETAS:
        name = f"p4_covid2021_beta{int(round(beta * 100)):03d}"
        S[name] = spec(
            name, {2021: th[2021]},
            common + f"COVID with basis risk beta = {beta} (A5-b sensitivity): theta_ins - 1 = beta "
            "(theta_pop - 1) in 2021; the national signal keeps theta_pop.",
            [SRC_B1, SRC_WPP, SRC_BASIS, SRC_MACRO], theta_ins={2021: 1.0 + beta * (th[2021] - 1.0)})
    for base in ("p4_control", "p4_easter2019", "p4_covid2021", "p4_crisis2022", "p4_combined"):
        s = json.loads(json.dumps(S[base]))
        s["name"] = base + "_rt"
        s["trend"] = "random"
        s["notes"] = s["notes"] + " Random-trend copy for run 11 (env A4-a sensitivity); otherwise identical."
        S[s["name"]] = s
    return S


# ------------------------------------------------------------------------------------ write
def write_files(S):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    status = {}
    for name, s in S.items():
        text = json.dumps(s, indent=2, ensure_ascii=False) + "\n"
        path = OUT_DIR / f"{name}.json"
        if path.exists():
            old = path.read_bytes().replace(b"\r\n", b"\n")
            if old != text.encode("utf-8") and hashlib.sha256(old).hexdigest() == AMENDED.get(name):
                path.write_bytes(text.encode("utf-8"))
                status[name] = "amended"
                continue
            if old != text.encode("utf-8"):
                raise RuntimeError(f"{path.name} exists with different content: a change needs a dated "
                                   "amendment (protocol rule 5); nothing was overwritten")
            status[name] = "unchanged"
        else:
            path.write_bytes(text.encode("utf-8"))
            status[name] = "written"
    return status


# ----------------------------------------------------------------------------------- checks
def make_env(trend, N=10_000):
    return InsurancePricingEnv(_test_params(stop_at_ruin=False), EnvConfig(N=N),
                               EnvSettings(mode="evaluate", trend=trend))


def shock_runs(theta):
    runs, h = [], 0
    while h < len(theta):
        if theta[h] != 1.0:
            s = h
            while h < len(theta) and theta[h] != 1.0:
                h += 1
            runs.append((2019 + s, 2019 + h - 1))
        else:
            h += 1
    return runs


DECLARED_RUNS = {"p4_control": [], "p4_easter2019": [(2019, 2019)], "p4_covid2021": [(2021, 2021)],
                 "p4_crisis2022": [(2022, 2023)], "p4_combined": [(2019, 2019), (2021, 2025)],
                 "p4_fast_improvement": [], "p4_covid2021_beta050": [(2021, 2021)],
                 "p4_covid2021_beta150": [(2021, 2021)]}


def check_file(name, s):
    path = OUT_DIR / f"{name}.json"
    spec, fp = read_scenario(path)                                       # check 1
    assert spec["name"] == name and spec["seed_id"] == SEED_ID
    trend_setting = s["trend"] if isinstance(s["trend"], str) else "central"
    sizes = [10_000] + ([100_000] if name.replace("_rt", "") in A1B_N100K and trend_setting == "central" else [])
    for N in sizes:                                                      # check 2
        env = make_env(trend_setting, N)
        sc, _, _ = load_scenario(path, env)
        env.reset(options={"book_seed": (SEED_ROOT, TAG_EVAL, SEED_ID, 0), "scenario": sc})
        b = env._book
        exp_pop = np.array([s["theta_pop"].get(str(y), 1.0) for y in YEARS])
        exp_ins = np.array([s.get("theta_ins", s["theta_pop"]).get(str(y), 1.0) for y in YEARS]) \
            if "theta_ins" in s else exp_pop
        assert np.array_equal(b["shock"]["theta_pop"], exp_pop), f"{name}: theta_pop not replayed"
        assert np.array_equal(b["shock"]["theta_ins"], exp_ins), f"{name}: theta_ins not replayed"
        exp_extra = np.round(np.array([s["extra_deaths_per_10000"].get(str(y), 0) for y in YEARS]) * N / 10_000)
        assert np.array_equal(b["extra"], exp_extra), f"{name}: catastrophe deaths not replayed"
        exp_macro = np.array([[s["macro"][str(y)][k] for k in NAMES] for y in YEARS])
        assert np.array_equal(b["macro"], exp_macro), f"{name}: macro not replayed"
        if isinstance(s["trend"], dict):
            dk = np.array([s["trend"]["dk"][str(y)] for y in YEARS])
            assert np.array_equal(b["dk"], dk), f"{name}: dk not replayed"
            q = M.book_q(M.q_pop_diagonal(env.K, 40, dk), 0.6, exp_ins)
        elif trend_setting == "central":
            q = np.minimum(exp_ins * env.inputs["q_basis"], 1.0)
        else:
            q = None                                                     # random trend: drawn per book
        if q is not None:
            assert np.array_equal(b["q_true"], q), f"{name}: book q differs"
        if trend_setting == "central" and not name.endswith("_rt"):     # check 3 and 4 (main files)
            assert shock_runs(exp_ins) == DECLARED_RUNS[name], f"{name}: shock runs {shock_runs(exp_ins)}"
            fairness_checks(name, env, exp_ins)
    return fp


def fairness_checks(name, env, theta_ins):
    basis = env.inputs["q_basis"]
    t_of = lambda year: year - 2019
    if name == "p4_crisis2022":
        assert np.array_equal(env._fair_q(t_of(2022)), basis), "crisis: 2022 shock seen at the 2022 decision"
        q = env._fair_q(t_of(2023))
        assert np.array_equal(q[t_of(2023)], min(theta_ins[t_of(2023)] * basis[t_of(2023)], 1.0)) and \
            np.array_equal(q[t_of(2024):], basis[t_of(2024):]), "crisis: reference at the 2023 decision"
    if name.startswith("p4_covid2021"):
        assert np.array_equal(env._fair_q(t_of(2021)), basis), f"{name}: 2021 shock seen at the 2021 decision"
        assert np.array_equal(env._fair_q(t_of(2022))[t_of(2022):], basis[t_of(2022):]), \
            f"{name}: reference after the one-year shock is not the basis"
    if name == "p4_combined":
        q = env._fair_q(t_of(2021))
        assert np.array_equal(q[t_of(2021):], basis[t_of(2021):]), "combined: 2021 run seen at the 2021 decision"
        q = env._fair_q(t_of(2022))
        lo, hi = t_of(2022), t_of(2025) + 1
        assert np.array_equal(q[lo:hi], np.minimum(theta_ins[lo:hi] * basis[lo:hi], 1.0)), \
            "combined: 2022-2025 not in the reference at the 2022 decision"
        assert np.array_equal(q[hi:], basis[hi:]), "combined: reference beyond 2025 is not the basis"
    if name == "p4_fast_improvement":
        dk = env._book["dk"]
        for t in range(1, env.n):
            ref = dk.copy()
            ref[t:] = dk[t - 1] + (env.dk_central[t:] - env.dk_central[t - 1])
            want = M.book_q(M.q_pop_diagonal(env.K, 40, ref), 0.6, np.ones(env.n))
            assert np.array_equal(env._fair_q(t), want), f"fast improvement: look-ahead at t = {t}"


# ------------------------------------------------------------------------------------- B8
def summary_rows(S):
    _, X = training_matrix()
    lo, hi = X.min(axis=0), X.max(axis=0)
    rows = []
    for name, s in S.items():
        theta = np.array([s.get("theta_ins", s["theta_pop"]).get(str(y), 1.0) for y in YEARS])
        runs = shock_runs(theta)
        sizes = [float(theta[a - 2019]) for a, _ in runs]
        clipped, outside = [], []
        for y in YEARS[:-1]:                     # macro of year y is seen at the decision in y + 1
            vec = np.array([s["macro"][str(y)][k] for k in NAMES])
            z = standardise(vec)
            for k, nm in enumerate(NAMES):
                if abs(z[k]) > 10:
                    clipped.append(f"{nm} {y} (z {z[k]:.2f}, seen {y + 1})")
                if vec[k] < lo[k] or vec[k] > hi[k]:
                    outside.append(f"{nm} {y}")
        dk = s["trend"]["dk"] if isinstance(s["trend"], dict) else None
        rows.append({
            "scenario": name, "trend": s["trend"] if isinstance(s["trend"], str) else "dk path",
            "shock_runs": "; ".join(f"{a}-{b}" if a != b else f"{a}" for a, b in runs) or "none",
            "theta_ins_first_year": "; ".join(f"{v:.4f}" for v in sizes) or "1",
            "theta_pop_differs": "yes" if "theta_ins" in s else "no",
            "cat_deaths_per_10000": "; ".join(f"{k}: {v}" for k, v in s["extra_deaths_per_10000"].items()) or "0",
            "in_training_size_range": "n/a" if not sizes else ("yes" if all(1.05 <= v <= 1.50 for v in sizes) else "no"),
            "in_training_duration": "n/a" if not runs else ("yes" if all(b - a + 1 <= 5 for a, b in runs) else "no"),
            "theta_below_1": "yes" if any(v < 1 for v in sizes) else "no",
            "catastrophe": "yes" if s["extra_deaths_per_10000"] else "no",
            "dk_replay": "yes" if dk else "no",
            "fast_q_ratio_2019_2028_2038": "",
            "macro_outside_2001_2018": "; ".join(outside),
            "clipped_features": "; ".join(clipped) or "none",
        })
        if dk:
            K = load_k_model("Male", "adopted")
            ages = 40 + np.arange(20)
            ratio = M.q_pop_at(K, ages, np.array([dk[str(y)] for y in YEARS])) / \
                M.q_pop_at(K, ages, K["k_central"][:20] - K["k_2018"])
            rows[-1]["fast_q_ratio_2019_2028_2038"] = f"{ratio[0]:.3f}; {ratio[9]:.3f}; {ratio[19]:.3f}"
    return rows


def write_summary(rows):
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    th, dcs = b1_theta()                                                 # check 5
    S = build_specs(th, dcs)
    status = write_files(S)
    fps = {name: check_file(name, s) for name, s in S.items()}
    rows = summary_rows(S)
    write_summary(rows)

    print("B7 scenario files (data/stress_scenarios/, seed_id 4):")
    for name in S:
        print(f"  {name:28s} {status[name]:9s} sha256 {fps[name][:12]}...")
    print(f"  check 1: all {len(S)} files pass the frozen read_scenario")
    print("  check 2: replay exact (theta_pop, theta_ins, catastrophe deaths, macro, dk, book q); "
          "N = 100,000 also for control, COVID, combined")
    print("  check 3: shock runs equal the declared events")
    print("  check 4: fairness timing (crisis 2023 known from the 2023 decision; COVID one-year shock never "
          "priced ahead; combined 2022-25 known from the 2022 decision; fast improvement realised to t-1)")
    print("  check 5: B1 table on disk equals a fresh recomputation (theta_pop and the DCS ratios)")
    print("B8 summary (results/tables/p4_scenario_summary.csv):")
    for r in rows:
        if r["scenario"].endswith("_rt"):
            continue
        print(f"  {r['scenario']:22s} runs {r['shock_runs']:16s} theta {r['theta_ins_first_year']:15s} "
              f"CAT {r['cat_deaths_per_10000']:9s} train-size {r['in_training_size_range']:3s} "
              f"theta<1 {r['theta_below_1']:3s} dk {r['dk_replay']}")
    print(f"  clipped features (every file): {rows[0]['clipped_features']}")
    print(f"  macro outside 2001-2018 (every file): {rows[0]['macro_outside_2001_2018']}")
    fast = next(r for r in rows if r['scenario'] == 'p4_fast_improvement')
    print(f"  fast improvement: book-age q / basis q in 2019, 2028, 2038 = {fast['fast_q_ratio_2019_2028_2038']}")
    print("B7/B8: PASS")


if __name__ == "__main__":
    main()
