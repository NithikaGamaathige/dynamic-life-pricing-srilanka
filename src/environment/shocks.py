"""
B3 -- shock module: the training shock generator and scenario replay.

    python src/environment/shocks.py        (runs the B3 checks)

Training generator (protocol A4-b, "explicit mixture"), for a book with term n:
  * with probability 1/2 the book has NO shock: theta_pop_t = theta_ins_t = 1 for all t;
  * otherwise exactly ONE shock:
      start s   ~ uniform on the policy years in which the agent acts, {1, ..., n - 1}
      duration L ~ uniform on {1, ..., 5}, truncated at the end of the term (years s .. min(s+L, n) - 1)
      size theta_pop ~ Uniform[1.05, 1.50], constant over the shock
      basis risk beta ~ Uniform[0.5, 1.5], drawn once per shock (A7-a):
          theta_ins - 1 = beta * (theta_pop - 1)
The generator takes only n and a random generator: no calendar dates, no scenario paths.
It never produces theta < 1 and never produces catastrophe claims (those exist only in scenarios).

Replay (scenarios, Phase 4): a given theta_pop path (theta < 1 allowed, for the fast-improvement
scenario) and an optional theta_ins path (default: equal to theta_pop).

Protocol: docs/environment_protocol.md sections 4 and 7.
"""

import numpy as np

P_NO_SHOCK = 0.5
MAX_DURATION = 5
THETA_RANGE = (1.05, 1.50)
BETA_RANGE = (0.5, 1.5)
FIRST_AGENT_YEAR = 1          # protocol A2-a: the agent acts from policy year 1


def draw_training_shock(rng, n):
    """One training draw. Returns dict with theta_pop (n,), theta_ins (n,) and the shock details."""
    if n < 2:
        raise ValueError("term must be at least 2 years")
    theta_pop = np.ones(n)
    theta_ins = np.ones(n)
    info = {"shock": False, "start": None, "duration": None, "theta": None, "beta": None}
    if rng.random() >= P_NO_SHOCK:
        start = int(rng.integers(FIRST_AGENT_YEAR, n))              # FIRST_AGENT_YEAR .. n-1
        duration = int(rng.integers(1, MAX_DURATION + 1))           # 1 .. 5
        theta = float(rng.uniform(*THETA_RANGE))
        beta = float(rng.uniform(*BETA_RANGE))
        end = min(start + duration, n)
        theta_pop[start:end] = theta
        theta_ins[start:end] = 1.0 + beta * (theta - 1.0)
        info = {"shock": True, "start": start, "duration": duration, "theta": theta, "beta": beta}
    return {"theta_pop": theta_pop, "theta_ins": theta_ins, "info": info}


def replay_shock(theta_pop, theta_ins=None):
    """Scenario replay: the given paths (theta < 1 allowed)."""
    theta_pop = np.asarray(theta_pop, dtype=float).copy()
    theta_ins = theta_pop.copy() if theta_ins is None else np.asarray(theta_ins, dtype=float).copy()
    if theta_pop.shape != theta_ins.shape or theta_pop.ndim != 1:
        raise ValueError("theta_pop and theta_ins must be 1-d paths of equal length")
    if np.any(theta_pop <= 0) or np.any(theta_ins <= 0):
        raise ValueError("shock multipliers must be positive")
    return {"theta_pop": theta_pop, "theta_ins": theta_ins, "info": {"shock": "replay"}}


# ---------------------------------------------------------------------------------------------
# B3 checks
# ---------------------------------------------------------------------------------------------

def check_b3():
    results = {}
    for n in (20, 10):
        rng = np.random.default_rng(np.random.SeedSequence((20261104, 3, n)))
        R = 200_000
        draws = [draw_training_shock(rng, n) for _ in range(R)]
        shocked = [d for d in draws if d["info"]["shock"]]
        share = 1 - len(shocked) / R
        z_share = (share - P_NO_SHOCK) / np.sqrt(P_NO_SHOCK * (1 - P_NO_SHOCK) / R)
        assert abs(z_share) < 4, f"n={n}: no-shock share {share:.4f}, z = {z_share:.2f}"

        M = len(shocked)
        starts = np.array([d["info"]["start"] for d in shocked])
        durs = np.array([d["info"]["duration"] for d in shocked])
        thetas = np.array([d["info"]["theta"] for d in shocked])
        betas = np.array([d["info"]["beta"] for d in shocked])
        # start uniform on 1..n-1; duration uniform on 1..5
        for values, support in ((starts, range(1, n)), (durs, range(1, MAX_DURATION + 1))):
            k = len(support)
            for v in support:
                f = np.mean(values == v)
                z = (f - 1 / k) / np.sqrt((1 / k) * (1 - 1 / k) / M)
                assert abs(z) < 4, f"n={n}: frequency of {v} is {f:.4f}, z = {z:.2f}"
            assert set(np.unique(values)) == set(support), f"n={n}: support wrong"
        # theta and beta uniform on their ranges (mean and range)
        for vals, (lo, hi), name in ((thetas, THETA_RANGE, "theta"), (betas, BETA_RANGE, "beta")):
            assert vals.min() >= lo and vals.max() <= hi, f"{name} outside its range"
            z = (vals.mean() - (lo + hi) / 2) / ((hi - lo) / np.sqrt(12) / np.sqrt(M))
            assert abs(z) < 4, f"n={n}: {name} mean off, z = {z:.2f}"
        # paths: correct window, truncation at the end of the term, basis-risk link, no shock in year 0
        for d in shocked[:20_000]:
            s, L, th, be = (d["info"][k] for k in ("start", "duration", "theta", "beta"))
            expect = np.ones(n)
            expect[s:min(s + L, n)] = th
            assert np.array_equal(d["theta_pop"], expect)
            assert np.allclose(d["theta_ins"] - 1, be * (d["theta_pop"] - 1), atol=1e-15)
            assert d["theta_pop"][0] == 1.0
        for d in draws[:20_000]:
            if not d["info"]["shock"]:
                assert np.all(d["theta_pop"] == 1) and np.all(d["theta_ins"] == 1)
        allpaths = np.array([d["theta_ins"] for d in draws])
        assert allpaths.min() >= 1.0, "training generator produced theta < 1"
        truncated = np.mean(starts + durs > n)
        results[n] = (share, M, thetas.mean(), betas.mean(), truncated, allpaths.max())

    # replay: theta < 1 allowed, theta_ins defaults to theta_pop, bad input refused
    r = replay_shock([1.0, 0.95, 0.95, 1.0])
    assert np.array_equal(r["theta_ins"], r["theta_pop"])
    for bad in (([1.0, 1.1], [1.0]), ([1.0, -1.0], None)):
        try:
            replay_shock(*bad)
            raise AssertionError("bad replay input was NOT refused")
        except ValueError:
            pass
    return results


def main():
    r = check_b3()
    print("B3 shock module (200,000 training draws per term):")
    for n, (share, M, th, be, trunc, mx) in r.items():
        print(f"  n = {n:2d}: no-shock share {share:.4f}; {M:,} shocks; start uniform on 1..{n - 1}; "
              f"duration uniform on 1..5 ({100 * trunc:.1f}% truncated at term end); "
              f"mean theta_pop {th:.4f}; mean beta {be:.4f}; max theta_ins {mx:.3f}")
    print("  paths: shock window exact; theta_ins - 1 = beta (theta_pop - 1); no shock in year 0; "
          "training never gives theta < 1")
    print("  replay: theta < 1 allowed; theta_ins defaults to theta_pop; bad input refused")
    print("B3 shock module: PASS")


if __name__ == "__main__":
    main()