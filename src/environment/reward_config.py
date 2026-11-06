"""
F2 -- the reward weights, the potential Phi and the pathology thresholds, fixed before training.

    python src/environment/reward_config.py        (runs the F2 checks on the recorded audit)

Decided 6 Nov 2026 from the fixed-policy audit (reward_audit.py), before any agent was trained.
All terms are in units of the starting capital u ("ruin units"):

  C_ruin     = 1                   ruin costs the capital (money equivalence)
  lam_fair   = E0 / u              O_t is a share of E0, so lam_fair O_t = (LKR overcharged) / u:
                                   overcharging policyholders by LKR x costs x / u, one for one
                                   (Male 40/20, alpha 0.6: 224.46 / 28.25 = 7.946)
  lam_smooth = 1                   a one-off 10% premium change costs 1% of a ruin
  Phi(rho)   = -C_ruin N(-2.576 rho)  minus an approximate probability of eventual ruin given the
                                   surplus ratio: 0.5% on the no-shock path (rho = 1, the 99.5%
                                   capital), 50% at rho = 0. Shaping cannot change which policy is
                                   best (audit, and Ng, Harada & Russell 1999); Phi only affects learning
  gamma      = 0.99                must equal PPO's gamma (failure mode 11)
Variants (A8-g, training runs 8 and 9), x4 each:
  "fairness": lam_fair x 4;   "solvency": C_ruin x 4 (and Phi with it, so Phi stays the approximate
  ruin cost). lam_smooth unchanged in both.
The weights depend on the configuration only through E0 / u, which is why they carry over to
alpha 0.5 / 0.7 and Male 60/10 with the same actuarial reading.

Pathology criteria (A8-g step 4), fixed here, applied to a trained agent with deterministic actions
on 1,000 training-generator books (book seeds (20261105, 3, 97, j), training mode):
  P1 flat action       SD of m over all decisions < 0.005
  P2 stuck at a bound  |a| >= 0.999 (m <= 0.8002 or >= 1.1998) in more than 95% of decisions
  P3 flat sweep        with the other features at the median observation of the static policy on
                       the same books, the range of m over a sweep is below 0.01 for EITHER
                       (a) both mortality signals (own cumulative A/E - 1 from -0.5 to +0.5, and the
                       national A/E - 1 from -0.1 to +0.3), or (b) the surplus ratio from 0 to 2
  P4 oscillation       among consecutive decision pairs with |dm| > 0.001 in both, the share where
                       the direction reverses exceeds 80%
Only these four are checked after training; if none is triggered nothing changes (A8-g).

Protocol: docs/environment_protocol.md §8 and the Stage F notes.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
from reward import RewardParams

GAMMA = 0.99
Z_CAPITAL = 2.5758293035489004            # norm.ppf(0.995)
LAM_SMOOTH = 1.0
VARIANT_FACTOR = 4.0
VARIANTS = ("main", "fairness", "solvency")
PATHOLOGY = {"P1_sd_m": 0.005, "P2_bound_share": 0.95, "P2_bound_a": 0.999, "P3_range_m": 0.01,
             "P4_reversal_share": 0.80, "P4_min_step": 0.001}
SWEEPS = {"own_ae_cumulative": (3, -0.5, 0.5), "national_ae": (5, -0.1, 0.3), "surplus_ratio": (1, 0.0, 2.0)}
PATHOLOGY_BOOKS, PATHOLOGY_CHECK = 1_000, 97


class Potential:
    """Phi(rho) = -scale * N(-2.576 rho). A class (not a lambda) so RewardParams can be pickled
    with a saved model."""

    def __init__(self, scale):
        self.scale = float(scale)

    def __call__(self, rho):
        return -self.scale * norm.cdf(-Z_CAPITAL * np.asarray(rho, dtype=float))

    def __eq__(self, other):
        return isinstance(other, Potential) and other.scale == self.scale

    def __repr__(self):
        return f"Potential(-{self.scale} * N(-{Z_CAPITAL:.4f} rho))"


def weights(inputs, variant="main"):
    """(lam_fair, lam_smooth, c_ruin) for one environment's inputs (E0, capital u)."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    lam_fair, c_ruin = inputs["E0"] / inputs["capital"], 1.0
    if variant == "fairness":
        lam_fair *= VARIANT_FACTOR
    if variant == "solvency":
        c_ruin *= VARIANT_FACTOR
    return lam_fair, LAM_SMOOTH, c_ruin


def reward_params(inputs, variant="main", stop_at_ruin=True):
    lam_fair, lam_smooth, c_ruin = weights(inputs, variant)
    return RewardParams(lam_fair=lam_fair, lam_smooth=lam_smooth, c_ruin=c_ruin, phi=Potential(c_ruin),
                        gamma=GAMMA, stop_at_ruin=stop_at_ruin)


def score(row, lam_fair, lam_smooth, c_ruin):
    """Mean return of a fixed policy under given weights, from the audit's unit-weight components
    (the shaping adds the same constant to every policy and is left out)."""
    return -lam_fair * row["O"] - lam_smooth * row["M"] - c_ruin * row["R"]


def score_se(row, lam_fair, lam_smooth, c_ruin):
    """Conservative SE (components treated as independent; M is deterministic for constants)."""
    return float(np.sqrt((lam_fair * row["O_se"]) ** 2 + (lam_smooth * row["M_se"]) ** 2 + (c_ruin * row["R_se"]) ** 2))


# ---------------------------------------------------------------------------------------------
# F2 checks on the recorded audit (results/tables/reward_audit_components.csv)
# ---------------------------------------------------------------------------------------------

def read_audit():
    with open(REPO_ROOT / "results" / "tables" / "reward_audit_components.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {r["policy"]: {k: (float(v) if k != "policy" else v) for k, v in r.items()} for r in rows}


def check_f2():
    from inputs import EnvConfig, load_env_inputs
    d = load_env_inputs(EnvConfig())
    audit = read_audit()
    res = {}
    for variant in VARIANTS:
        lf, ls, cr = weights(d, variant)
        s = {p: score(r, lf, ls, cr) for p, r in audit.items()}
        se = {p: score_se(r, lf, ls, cr) for p, r in audit.items()}
        z = lambda a, b: (s[a] - s[b]) / np.hypot(se[a], se[b])
        # (1) static beats every permanent margin and every discount, and the random policy, by > 2 SE
        for p in ("constant 0.80", "constant 0.90", "constant 1.05", "constant 1.10", "constant 1.20", "random"):
            assert z("constant 1.00", p) > 2, f"{variant}: static does not beat {p} clearly (z {z('constant 1.00', p):.2f})"
        res[variant] = (s, se, z("credibility", "constant 1.00"))
    # (2) main weights: the credibility rule beats static clearly (responding to evidence pays)
    assert res["main"][2] > 3, "main weights: the credibility rule does not beat static"
    # (3) no single term dominates the credibility rule's main score (each below 75% of the total)
    lf, ls, cr = weights(d, "main")
    c = audit["credibility"]
    parts = np.array([lf * c["O"], ls * c["M"], cr * c["R"]])
    assert parts.max() / parts.sum() < 0.75, f"one term dominates: {parts / parts.sum()}"
    res["parts"] = parts / parts.sum()
    # (4) the shaping is the same constant for every policy (within 3 SE of the telescoped value)
    ref = audit["constant 1.00"]["H_real"]
    for p, r in audit.items():
        assert abs(r["H"] - ref) < 3 * r["H_sd"] / np.sqrt(r["books"]) + 1e-12, f"{p}: shaping mean differs"
    # (5) Phi: values, boundedness, scaling with C_ruin, gamma
    for variant in VARIANTS:
        rp = reward_params(d, variant)
        assert rp.gamma == GAMMA and rp.phi == Potential(rp.c_ruin)
        assert abs(rp.phi(np.array([1.0]))[0] + rp.c_ruin * 0.005) < 1e-12 and rp.phi(np.array([0.0]))[0] == -0.5 * rp.c_ruin
        rho = np.linspace(-5, 10, 301)
        assert np.all(np.diff(rp.phi(rho)) >= 0) and np.all(rp.phi(rho) <= 0) and np.all(rp.phi(rho) >= -rp.c_ruin)
    res["lam_fair"] = weights(d)[0]
    return res


def main():
    r = check_f2()
    print("F2 reward weights (ruin units: C_ruin = 1 = the capital u):")
    print(f"  main: lam_fair = E0/u = {r['lam_fair']:.3f}, lam_smooth = {LAM_SMOOTH:g}, C_ruin = 1, "
          f"Phi = -C_ruin N(-{Z_CAPITAL:.3f} rho), gamma = {GAMMA}")
    print(f"  variants: fairness (lam_fair x {VARIANT_FACTOR:g}), solvency (C_ruin x {VARIANT_FACTOR:g})")
    print("  audit scores (mean return without the common shaping constant; 10,000 training books per policy):")
    names = list(r["main"][0])
    print("    policy           " + "".join(f"{v:>20}" for v in VARIANTS))
    for p in names:
        print(f"    {p:<16} " + "".join(f"{r[v][0][p]:+12.4f} ({r[v][1][p]:.4f})" for v in VARIANTS))
    print("  static beats every permanent margin, every discount and the random policy by > 2 SE under all three;")
    print(f"  credibility minus static, z: main {r['main'][2]:+.1f}, fairness {r['fairness'][2]:+.1f}, "
          f"solvency {r['solvency'][2]:+.1f}")
    print("  credibility's main score by term (fairness / smoothness / ruin): " +
          " / ".join(f"{x:.0%}" for x in r["parts"]) + " (none dominates)")
    print("  shaping adds the same constant to every policy; Phi bounded in [-C_ruin, 0], 0.5% of C_ruin on the path")
    print("F2 reward weights: PASS")


if __name__ == "__main__":
    main()
