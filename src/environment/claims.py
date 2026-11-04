"""
B5 -- claims module: deaths in the book each policy year.

    python src/environment/claims.py        (runs the B5 checks)

Deaths (Phase 2 F2): D_t ~ Binomial(IN_t, q_book_t), q_book from the mortality module (B2).
Catastrophe claims (protocol E1-a, scenarios only): extra insured deaths added after the binomial
draw, capped so that deaths never exceed the lives in force. The training generator has none.

Check: with the static premium, the simulated PV loss of the whole book matches the exact mean
and SD (Phase 2 F1 method: variance_direct), with and without a sustained shock: the F2 pass rule
(mean within 3 SE, SD within 2%).

Protocol: docs/environment_protocol.md sections 0 and 12.
"""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "baseline"))
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
import life_functions as L
from loss_distribution import variance_direct


def book_deaths(rng, in_force, q):
    """Binomial deaths among in_force lives with probability q (0 <= q <= 1)."""
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"death probability {q} outside [0, 1]")
    return int(rng.binomial(int(in_force), q))


def apply_catastrophe(deaths, in_force, extra):
    """Add scenario catastrophe deaths, never more than the lives in force."""
    if extra < 0:
        raise ValueError("catastrophe deaths cannot be negative")
    return int(min(deaths + int(extra), int(in_force)))


# ---------------------------------------------------------------------------------------------
# B5 checks
# ---------------------------------------------------------------------------------------------

def simulate_pv_loss(rng, q, P, N, i, runs):
    """PV at issue of the book's loss (claims minus premiums), static premium, one value per run."""
    v = 1.0 / (1.0 + i)
    pv = np.zeros(runs)
    for r in range(runs):
        IN, loss = N, 0.0
        for t, qt in enumerate(q):
            loss -= IN * P * v ** t
            D = book_deaths(rng, IN, qt)
            loss += D * v ** (t + 1)
            IN -= D
        pv[r] = loss
    return pv


def check_b5():
    from inputs import EnvConfig, load_env_inputs
    rows = []
    for x, n in ((40, 20), (60, 10)):
        d = load_env_inputs(EnvConfig(x=x, n=n))
        c, P = d["config"], d["P"]
        for theta in (1.0, 1.08):
            q = np.minimum(theta * d["q_basis"], 1.0)
            rng = np.random.default_rng(np.random.SeedSequence((20261104, 5, x, int(theta * 100))))
            runs = 20_000
            pv = simulate_pv_loss(rng, q, P, c.N, c.i, runs)
            mean_exact = c.N * L.expected_loss(q, c.i, P)
            _, var1 = variance_direct(q, c.i, P)
            sd_exact = np.sqrt(c.N * var1)
            z = (pv.mean() - mean_exact) / (pv.std(ddof=1) / np.sqrt(runs))
            sd_gap = pv.std(ddof=1) / sd_exact - 1
            assert abs(z) < 3, f"{x}/{n} theta {theta}: mean off, z = {z:.2f}"
            assert abs(sd_gap) < 0.02, f"{x}/{n} theta {theta}: SD off by {100 * sd_gap:.2f}%"
            rows.append((x, n, theta, mean_exact, pv.mean(), z, sd_exact, sd_gap))

    # input guards and the catastrophe cap
    rng = np.random.default_rng(0)
    for bad in (-0.1, 1.1):
        try:
            book_deaths(rng, 10, bad)
            raise AssertionError("invalid q was NOT refused")
        except ValueError:
            pass
    assert apply_catastrophe(3, 100, 5) == 8
    assert apply_catastrophe(98, 100, 5) == 100
    assert apply_catastrophe(0, 0, 5) == 0
    try:
        apply_catastrophe(1, 10, -1)
        raise AssertionError("negative catastrophe deaths NOT refused")
    except ValueError:
        pass
    return rows


def main():
    rows = check_b5()
    print("B5 claims module (binomial deaths; 20,000 books of 10,000 lives; static premium; alpha 0.6):")
    for x, n, th, me, ms, z, sd, gap in rows:
        print(f"  Male {x}/{n} theta {th:.2f} full term: PV loss exact mean {me:7.2f}m, simulated {ms:7.2f}m "
              f"(z {z:+.2f}); SD exact {sd:6.2f}m, simulated {100 * gap:+.2f}%")
    print("  F2 rule met (|z| < 3, SD within 2%); invalid q refused; catastrophe deaths capped at in-force")
    print("B5 claims module: PASS")


if __name__ == "__main__":
    main()