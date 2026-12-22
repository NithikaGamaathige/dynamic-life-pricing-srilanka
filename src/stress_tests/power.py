"""
C4 -- are 10,000 (main) and 5,000 (sensitivity) books enough? (protocol A4-a)

    python src/stress_tests/power.py        (from the repository root; under 1 minute)

No policy and no scenario is run. Books are drawn as pairs of ruin indicators with assumed ruin rates,
and the frozen paired_stats.paired_proportion_ci gives each interval. The assumed rates are a grid, not
predictions.
  H1    control ruin 0.5% (the designed rate); scenario ruin = control + excess. "nested": every book
        ruined in the control is also ruined in the scenario (same deaths plus the shock's);
        "independent": the two ruins are unrelated (the worst case for precision).
        Rule: 95% interval above 0 and point excess >= 1 percentage point.
  H2b   static ruin s; the policy avoids a share of those ruins and adds none (nested). Condition 1
        with the strictest Holm level, 0.05 / 5 (five scenarios tested).
Output: results/tables/p4_power.csv
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
from paired_stats import paired_proportion_ci                             # frozen

OUT = REPO_ROOT / "results" / "tables" / "p4_power.csv"
REPS, SEED = 1_000, (20261105, 3, 40)                                      # tag 3 = checks
Z_HOLM = float(norm.isf(0.05 / 5 / 2))


def pairs(a, b, c, B):
    x, y = np.zeros(B, dtype=bool), np.zeros(B, dtype=bool)
    x[:a + b] = True
    y[:a] = y[a + b:a + b + c] = True
    return x, y


def draw(rng, p_x, p_y, B, nested):
    """Counts (both, x only, y only) for one study."""
    both = min(p_x, p_y) if nested else p_x * p_y
    return rng.multinomial(B, [both, p_x - both, p_y - both, 1 - p_x - p_y + both])[:3]


def main():
    rng, rows = np.random.default_rng(np.random.SeedSequence(SEED)), []
    for B in (1_000, 5_000, 10_000):
        for link in ("nested", "independent"):
            for excess in (0.002, 0.005, 0.010, 0.015, 0.020):
                res = [paired_proportion_ci(*pairs(*draw(rng, 0.005 + excess, 0.005, B, link == "nested"), B))
                       for _ in range(REPS)]
                rows.append({"test": "H1", "books": B, "pairing": link, "reference_ruin": 0.005,
                             "other_ruin": 0.005 + excess,
                             "half_width_points": 50 * np.mean([r["high"] - r["low"] for r in res]),
                             "share_interval_clear": np.mean([r["low"] > 0 for r in res]),
                             "share_rule_met": np.mean([r["low"] > 0 and r["diff"] >= 0.01 for r in res])})
        for s in (0.005, 0.01, 0.03, 0.10):
            for avoided in (0.25, 0.50, 1.00):
                p = s * (1 - avoided)
                res = [paired_proportion_ci(*pairs(*draw(rng, p, s, B, True), B), z=Z_HOLM) for _ in range(REPS)]
                clear = np.mean([r["high"] < 0 for r in res])
                rows.append({"test": "H2b condition 1", "books": B, "pairing": "nested", "reference_ruin": s,
                             "other_ruin": p, "half_width_points": 50 * np.mean([r["high"] - r["low"] for r in res]),
                             "share_interval_clear": clear, "share_rule_met": clear})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows([{k: (f"{v:.4f}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rows])
    get = lambda t, B, link, o, s=0.005: next(r for r in rows if r["test"] == t and r["books"] == B
        and r["pairing"] == link and abs(r["other_ruin"] - o) < 1e-9 and r["reference_ruin"] == s)
    print(f"C4 precision and power ({REPS:,} simulated studies per case; assumed rates, no policy run):")
    print("  H1, half-width of the 95% interval when the true excess is 1 point (nested / independent):")
    for B in (1_000, 5_000, 10_000):
        n, i = (get("H1", B, k, 0.015)["half_width_points"] for k in ("nested", "independent"))
        print(f"    {B:6,} books: {n:.2f} / {i:.2f} points")
    print("  H1, chance that the rule is met, 10,000 books, by true excess (nested):")
    print("    " + ", ".join(f"{100 * e:.1f} pt {100 * get('H1', 10_000, 'nested', 0.005 + e)['share_rule_met']:.0f}%"
                             for e in (0.002, 0.005, 0.010, 0.015, 0.020)))
    print("  H2b condition 1, strictest Holm level, chance of a clear result (10,000 / 5,000 books):")
    for s in (0.005, 0.01, 0.03):
        print(f"    static ruin {100 * s:.1f}%: " + ", ".join(
            f"{100 * a:.0f}% of ruins avoided " + " / ".join(
                f"{100 * get('H2b condition 1', B, 'nested', s * (1 - a), s)['share_rule_met']:.0f}%" for B in (10_000, 5_000))
            for a in (0.25, 0.50, 1.00)))
    worst = max(get("H1", 10_000, k, 0.015)["half_width_points"] for k in ("nested", "independent"))
    assert worst < 0.5, "10,000 books do not separate a 1-point excess from 0 by a factor of two"
    print(f"  wrote {OUT.relative_to(REPO_ROOT).as_posix()}")
    print("C4 power: PASS")


if __name__ == "__main__":
    main()
