"""
C1 -- deterministic static bridge for every Phase 4 scenario (a check, not a result).

    python src/stress_tests/bridge.py        (from the repository root; about 10 seconds)

The static policy (m = 1) is run through each scenario file with expected deaths (the frozen
bridge_deterministic.expected_deaths mode: the binomial draw replaced by its mean, catastrophe deaths
added unrounded), and every year is compared with an independent hand recursion written here:

    q_t       = min(theta_ins_t * alpha * q_pop(40 + t, dk_t), 1),
                q_pop(x, dk) = 1 - exp(-m_jump(x) exp(b(x) dk))       (from the frozen basis file)
    D_t       = IN_t q_t + extra_t;   IN_{t+1} = IN_t - D_t
    A_{t+1}   = (A_t + IN_t P)(1 + i) - D_t,   A_0 = u
    Surplus   = A_{t+1} - IN_{t+1} V_{t+1}

Because static cash flows are linear in the deaths and do not depend on ruin, the deterministic
terminal surplus is EXACTLY the mean terminal surplus under binomial deaths (central trend): a
deductive prediction for the C5 note. Settings: Male 40/20, alpha 0.5 / 0.6 / 0.7 on the six main
scenario files, alpha 0.6 on the two beta files, and N = 100,000 (alpha 0.6) on control, COVID and
combined. Book seed (20261105, 2, 4, 0); only the scenario path matters in expected-deaths mode.

Checks (all must pass):
  1. the environment's true q equals the hand q (relative 1e-12; the frozen basis surface is stored
     to about 1e-14, so the central-trend gap is of that order)
  2. in-force, assets and surplus equal the hand recursion every year (1e-12 per policy issued)
  3. control: surplus = u (1 + i)^(t+1) every year, PV loss at issue = 0 (Phase 2 D4 restated)
  4. sign of the PV loss at issue (Static-Failure Proposition): > 0 for every scenario with an
     adverse shock, < 0 for fast improvement, 0 for the control
  5. fairness reference along the static path (what m_ref allows, protocol C3), alpha 0.6:
       control      m_f = 1 and m_ref = 1 at every decision
       Easter       m_f = 1 at every decision; m_ref > 1 from 2020 (recovery of the 2019 deficit)
       COVID, beta  m_f = 1 at every decision (a one-year shock never raises it); m_ref = 1 at the
                    2020 and 2021 decisions, > 1 from 2022
       crisis       m_f = 1 except at the 2023 decision (> 1); m_ref > 1 from 2023
       combined     m_f > 1 exactly at the 2022-2025 decisions; m_ref > 1 from 2020
       fast impr.   m_f < 1 at every decision and m_ref = m_f (no deficit)
  6. both output tables hold plain numbers (fixed 7 Nov 2026: the first version wrote numpy's
     'np.float64(...)' text into p4_bridge_reference.csv)
Outputs: results/tables/p4_bridge_static.csv (one row per scenario and setting),
         results/tables/p4_bridge_reference.csv (alpha 0.6, N = 10,000: m_f, m_ref, deficit and
         surplus ratio at every decision along the static path)
Protocol: docs/stress_test_protocol.md Stage C (C1, C3) and the step notes.
"""

import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("baseline", "environment", "agents"):
    sys.path.insert(0, str(REPO_ROOT / "src" / sub))
from bridge_deterministic import expected_deaths                          # frozen (read only)
from insurance_env import EnvSettings, InsurancePricingEnv, SEED_ROOT, TAG_EVAL
from mortality_input import load_k_model                                  # frozen
from runs import get_run                                                  # frozen
from scenarios import load_scenario                                       # frozen

SC_DIR = REPO_ROOT / "data" / "stress_scenarios"
OUT_SUMMARY = REPO_ROOT / "results" / "tables" / "p4_bridge_static.csv"
OUT_REF = REPO_ROOT / "results" / "tables" / "p4_bridge_reference.csv"
MAIN6 = ["p4_control", "p4_easter2019", "p4_covid2021", "p4_crisis2022", "p4_combined", "p4_fast_improvement"]
BETA = ["p4_covid2021_beta050", "p4_covid2021_beta150"]
N100K = ["p4_control", "p4_covid2021", "p4_combined"]
SEED_ID = 4
TOL = 1e-12
STATIC = np.array([0.0], dtype=np.float32)


def settings_list():
    out = [(name, a, 10_000) for a in (0.5, 0.6, 0.7) for name in MAIN6]
    out += [(name, 0.6, 10_000) for name in BETA]
    out += [(name, 0.6, 100_000) for name in N100K]
    return out


def make_env(alpha, N):
    run = get_run({0.5: 6, 0.6: 1, 0.7: 7}[alpha])          # the run whose configuration has this alpha
    cfg = replace(run.config(), N=N)
    return InsurancePricingEnv(run.reward(stop_at_ruin=False), cfg, EnvSettings(mode="evaluate"))


def hand_q(K, alpha, theta, dk):
    years = list(K["years"])
    q = np.empty(20)
    for t in range(20):
        x = 40 + t
        m = K["m_jump"][x] * np.exp(K["b"][x] * dk[t])
        q[t] = min(theta[t] * alpha * (1.0 - np.exp(-m)), 1.0)
    return q


def run_scenario(name, alpha, N):
    env = make_env(alpha, N)
    sc, spec, fp = load_scenario(SC_DIR / f"{name}.json", env)
    d, i, n, u, P, V = env.inputs, env.config.i, env.n, env.inputs["capital"], env.inputs["P"], env.inputs["V"]
    K = load_k_model("Male", "adopted")
    years = list(K["years"])
    infos, comps = [], []
    with expected_deaths():
        _, info = env.reset(options={"book_seed": (SEED_ROOT, TAG_EVAL, SEED_ID, 0), "scenario": sc})
        infos.append(info)
        b = env._book
        theta, extra, q_env = b["shock"]["theta_ins"].copy(), b["extra"].copy(), b["q_true"].copy()
        dk = b["dk"].copy() if not b["central"] else \
            np.array([K["k_central"][years.index(2019 + t)] - K["k_2018"] for t in range(n)])
        for _ in range(1, n):
            _, _, term, _, info = env.step(STATIC)
            infos.append(info)
            comps.append(info["reward_components"])
    assert term
    q = hand_q(K, alpha, theta, dk)
    q_gap = float(np.max(np.abs(q_env / q - 1.0)))
    assert q_gap < 1e-12, f"{name} a{alpha} N{N}: q differs by {q_gap:.1e}"                    # check 1
    IN, A_, Dh, Ah, Sh, INh = float(N), float(u), [], [], [], []
    for t in range(n):
        D = min(IN * q[t] + extra[t], IN)
        A_ = (A_ + IN * P) * (1 + i) - D
        IN -= D
        Dh.append(D), Ah.append(A_), INh.append(IN), Sh.append(A_ - IN * V[t + 1])
    for t, f in enumerate(infos):                                                                 # check 2
        for k, h in (("in_force", INh[t]), ("assets", Ah[t]), ("surplus", Sh[t])):
            assert abs(f[k] - h) / N < TOL, f"{name} a{alpha} N{N} year {t}: {k} {f[k]!r} vs {h!r}"
    v = 1.0 / (1.0 + i)
    IN_start = np.concatenate([[N], INh[:-1]])
    pv_loss = float(np.sum(v ** np.arange(1, n + 1) * np.array(Dh)) - np.sum(v ** np.arange(n) * IN_start * P))
    S = np.array(Sh)
    path = u * (1 + i) ** np.arange(1, n + 1)
    ratio = S / path
    tmin = int(np.argmin(ratio))
    row = {"scenario": name, "alpha": alpha, "N": N, "scenario_fingerprint": fp[:12],
           "capital_lkr_m": u, "E0_lkr_m": d["E0"],
           "terminal_surplus_lkr_m": float(S[-1]), "mean_terminal_surplus_equals": "this value (exact, static is linear)",
           "pv_loss_at_issue_lkr_m": pv_loss, "pv_loss_pct_E0": 100 * pv_loss / d["E0"],
           "min_surplus_ratio": float(ratio[tmin]), "q_gap_relative": q_gap, "min_surplus_ratio_year": 2019 + tmin,
           "deterministic_ruin": bool((S < 0).any()),
           "pv_shortfall_at_expiry_lkr_m": float(v ** n * max(0.0, -S[-1]))}
    ref = [{"scenario": name, "decision_year": 2019 + t, "m_f": c["m_f"], "m_ref": c["m_ref"],
            "deficit_lkr_m": c["deficit"], "surplus_ratio_before": float(Sh[t - 1] / (u * (1 + i) ** t))}
           for t, c in zip(range(1, n), comps)]
    return row, ref


def check_reference(name, ref):
    yr = {r["decision_year"]: r for r in ref}
    one = lambda x: abs(x - 1.0) < TOL
    base = name.replace("_beta050", "").replace("_beta150", "")
    for y, r in yr.items():
        mf, mr = r["m_f"], r["m_ref"]
        if base == "p4_control":
            ok = one(mf) and one(mr)
        elif base == "p4_easter2019":
            ok = one(mf) and mr > 1 + TOL
        elif base == "p4_covid2021":
            ok = one(mf) and (one(mr) if y <= 2021 else mr > 1 + TOL)
        elif base == "p4_crisis2022":
            ok = (mf > 1 + TOL if y == 2023 else one(mf)) and (mr > 1 + TOL if y >= 2023 else one(mr))
        elif base == "p4_combined":
            ok = (mf > 1 + TOL if 2022 <= y <= 2025 else one(mf)) and mr > 1 + TOL
        elif base == "p4_fast_improvement":
            ok = mf < 1 - TOL and abs(mr - mf) < TOL
        else:
            raise ValueError(name)
        assert ok, f"{name} decision {y}: m_f {mf!r}, m_ref {mr!r} not as the fairness rule implies"


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(float(v)) if isinstance(v, float) else v) for k, v in r.items()})   # plain floats, never np.float64(...)


def main():
    rows, refs = [], []
    for name, alpha, N in settings_list():
        row, ref = run_scenario(name, alpha, N)
        rows.append(row)
        if name == "p4_control":                                                                 # check 3
            assert abs(row["pv_loss_at_issue_lkr_m"]) / N < TOL and abs(row["min_surplus_ratio"] - 1) < 1e-12
        sign = row["pv_loss_at_issue_lkr_m"]                                                      # check 4
        if name == "p4_fast_improvement":
            assert sign < 0, f"{name}: PV loss should be negative"
        elif name != "p4_control":
            assert sign > 0, f"{name} a{alpha}: PV loss should be positive"
        if alpha == 0.6 and N == 10_000:
            check_reference(name, ref)                                                            # check 5
            refs += ref
    write(OUT_SUMMARY, rows)
    write(OUT_REF, refs)
    for path in (OUT_SUMMARY, OUT_REF):                     # check 6: every number readable as a number
        text = path.read_text(encoding="utf-8")
        assert "np.float" not in text, f"{path.name}: numpy repr written instead of a number"
    print("C1 deterministic static bridge (expected deaths; = the exact mean under binomial deaths):")
    print(f"  {'scenario':22s} {'alpha':>5} {'N':>7} {'terminal LKR m':>14} {'PV loss %E0':>11} "
          f"{'min ratio':>9} {'year':>5} {'ruin':>5}")
    for r in rows:
        print(f"  {r['scenario']:22s} {r['alpha']:>5} {r['N']:>7,} {r['terminal_surplus_lkr_m']:>14.3f} "
              f"{r['pv_loss_pct_E0']:>11.3f} {r['min_surplus_ratio']:>9.4f} {r['min_surplus_ratio_year']:>5} "
              f"{str(r['deterministic_ruin']):>5}")
    print(f"  check 1: environment q = hand q on all {len(rows)} settings (largest relative gap "
          f"{max(r['q_gap_relative'] for r in rows):.1e})")
    print("  check 2: in-force, assets, surplus = hand recursion every year (1e-12 per policy)")
    print("  check 3: control surplus on the capital path, PV loss 0")
    print("  check 4: PV loss > 0 for every adverse scenario, < 0 for fast improvement")
    print("  check 5: fairness reference along the static path as the rule implies (alpha 0.6)")
    print("  check 6: both tables hold plain numbers (no numpy repr)")
    print(f"  wrote {OUT_SUMMARY.relative_to(REPO_ROOT)} and {OUT_REF.relative_to(REPO_ROOT)}")
    print("C1 bridge: PASS")


if __name__ == "__main__":
    main()
