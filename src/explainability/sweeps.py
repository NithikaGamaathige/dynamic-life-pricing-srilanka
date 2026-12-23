"""
Phase 5 stage C -- H3: policy sweeps (docs/explainability_protocol.md §4 and amendment 1).

    python src/explainability/sweeps.py --test       checks on made-up policies (seconds)
    python src/explainability/sweeps.py --go         THE SWEEPS (refused before the B6 freeze)

Each sweep replaces the named inputs of a real decision by grid values and keeps the other inputs. One curve
of the premium multiplier m per decision gives
  W  wrong-way movement: the largest move against the H3 direction between any two points of the curve
  R  range: highest minus lowest m
A decision passes if W <= 0.01 and is responsive if R >= 0.01. Shares are averaged within a scenario, then
over the six scenarios. The verdict rules (§4.4) are in signal_result() and h3_result().

  verdict sweeps   surplus 0..2, national -0.1..0.3 (all decisions); own last-year, cumulative and 3-year A/E
                   -0.5..0.5, one at a time (decisions t >= 4); 21 points
  beside it        own three together; all four mortality inputs together; own A/E sweeps up to +2 (51 points);
                   long-run response (m fed back as last year's multiplier until it settles); tolerances 0.005
                   and 0.02; amendment 1: only the grid points inside the agent's own training range
Runs 1-5 carry the verdict. Run 12 is swept the same way, without the national input, and gets no verdict.

Output (never overwritten with other content); <set> = main or run12
  results/explainability/p5_sweeps_by_state_<set>.npz   W and R of every decision and sweep
                                                        (-1: decision not in that sweep, t < 4)
  results/tables/p5_sweep_shares_<set>.csv              per agent and sweep: pass and responsive shares, averages
  results/tables/p5_sweep_curves_<set>.csv              average curve and 5-95% band per agent and sweep
  results/tables/p5_sweep_by_year_<set>.csv             pass and responsive shares per scenario and year
  results/tables/p5_h3_verdict.csv                      the five signal results and H3 overall
"""

import argparse
import time

import numpy as np

import policy_fn                                                          # sets threads and import paths first
from guard import frozen_policy, require_code_freeze
from observation import ACTION_HALF_RANGE, FEATURES
from state_set import MAIN_RUNS, OUT_DIR, REPO_ROOT, SCENARIOS, load_states, save_once, save_text_once
from training_range import load_training, ranges, table

TABLES = REPO_ROOT / "results" / "tables"
TOL, RESPONSE, EPS = 0.01, 0.01, 1e-9                                     # §4.3
PASS_SHARE, RESPONSIVE_SHARE, MIN_AGENTS = 0.95, 0.50, 4                  # §4.4
OTHER_TOLS = (0.005, 0.02)
SETTLED, MAX_ROUNDS = 1e-6, 200                                           # long-run response
SURPLUS, LAST, CUM, MOV3, NAT, PREV = 1, 2, 3, 4, 5, 6
assert [FEATURES[k] for k in (SURPLUS, LAST, CUM, MOV3, NAT, PREV)] == [
    "surplus_ratio", "own_ae_last", "own_ae_cumulative", "own_ae_moving3", "national_ae", "last_multiplier"]

# name: ({input: (from, to)}, grid points, first decision year t, direction of H3)
VERDICT_SWEEPS = {
    "surplus": ({SURPLUS: (0.0, 2.0)}, 21, 1, -1),
    "own_last": ({LAST: (-0.5, 0.5)}, 21, 4, +1),
    "own_cumulative": ({CUM: (-0.5, 0.5)}, 21, 4, +1),
    "own_3year": ({MOV3: (-0.5, 0.5)}, 21, 4, +1),
    "national": ({NAT: (-0.1, 0.3)}, 21, 1, +1)}
JOINT_SWEEPS = {
    "own_together": ({LAST: (-0.5, 0.5), CUM: (-0.5, 0.5), MOV3: (-0.5, 0.5)}, 21, 1, +1),
    "mortality_together": ({LAST: (-0.5, 0.5), CUM: (-0.5, 0.5), MOV3: (-0.5, 0.5), NAT: (-0.1, 0.3)}, 21, 1, +1)}
EXTENDED_SWEEPS = {
    "own_last_ext": ({LAST: (-0.5, 2.0)}, 51, 4, +1),
    "own_cumulative_ext": ({CUM: (-0.5, 2.0)}, 51, 4, +1),
    "own_3year_ext": ({MOV3: (-0.5, 2.0)}, 51, 4, +1),
    "own_together_ext": ({LAST: (-0.5, 2.0), CUM: (-0.5, 2.0), MOV3: (-0.5, 2.0)}, 51, 1, +1)}
SWEEPS = {**VERDICT_SWEEPS, **JOINT_SWEEPS, **EXTENDED_SWEEPS}
LONG_RUN = [*VERDICT_SWEEPS, *JOINT_SWEEPS]
MORTALITY = [s for s in VERDICT_SWEEPS if s != "surplus"]


# ------------------------------------------------------------------------------------------ curves
def grid(spec):
    """(points x inputs) grid values and the input numbers."""
    cols = list(spec[0])
    return np.column_stack([np.linspace(*spec[0][k], spec[1]) for k in cols]), cols


def curves(f, x, cols, values):
    """(decisions x points) premiums with inputs `cols` replaced. values: (points x inputs), the same for every
    decision, or (decisions x points x inputs)."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 2:
        values = np.broadcast_to(values, (len(x), *values.shape))
    out = np.empty(values.shape[:2])
    for g in range(values.shape[1]):
        y = np.array(x, dtype=np.float32)
        y[:, cols] = values[:, g]
        out[:, g] = f(y)
    return out


def long_run(f, x, cols, values):
    """Premiums when m is fed back as last year's multiplier until it settles. Returns (curves, not settled)."""
    out, open_cases = np.empty((len(x), len(values))), 0
    for g, v in enumerate(np.asarray(values, dtype=np.float32)):
        y = np.array(x, dtype=np.float32)
        y[:, cols] = v
        m = f(y)
        todo = np.arange(len(x))
        for _ in range(MAX_ROUNDS):
            y[todo, PREV] = (m[todo] - 1.0) / ACTION_HALF_RANGE
            new = f(y[todo])
            moved = np.abs(new - m[todo]) >= SETTLED
            m[todo] = new
            todo = todo[moved]
            if not len(todo):
                break
        out[:, g] = m
        open_cases += len(todo)
    return out, open_cases


def measures(m, direction):
    """(W, R) of each curve; direction +1: should not fall, -1: should not rise."""
    s = m * direction
    wrong = (np.maximum.accumulate(s, axis=1) - s).max(axis=1)
    return wrong, m.max(axis=1) - m.min(axis=1)


# ------------------------------------------------------------------------------------------ shares and verdict
def weights(scenario):
    """Equal weight to the six scenarios, equal within a scenario (§4.1). Sums to 1."""
    n = np.bincount(scenario, minlength=len(SCENARIOS))
    if len(n) != len(SCENARIOS) or (n == 0).any():
        raise RuntimeError("a scenario has no decisions")
    return 1.0 / (len(SCENARIOS) * n[scenario])


def passes(w, tol=TOL):
    return w <= tol + EPS


def responds(r):
    return r >= RESPONSE - EPS


def signal_result(pass_shares, responsive_shares):
    """§4.4 for one signal: shares of the five agents, in the same order."""
    ok = np.asarray(pass_shares) >= PASS_SHARE - EPS
    both = ok & (np.asarray(responsive_shares) >= RESPONSIVE_SHARE - EPS)
    if len(ok) != len(MAIN_RUNS):
        raise RuntimeError("the verdict needs exactly the five main agents")
    if both.sum() >= MIN_AGENTS:
        return "supported"
    return "right direction but weak" if ok.sum() >= MIN_AGENTS else "not supported"


def h3_result(results):
    """§4.4 overall, from {signal: result}."""
    no = "not supported"
    if results["surplus"] == no or all(results[s] == no for s in MORTALITY):
        return "not supported"
    if no not in results.values() and results["surplus"] == "supported" and any(
            results[s] == "supported" for s in MORTALITY):
        return "supported"
    return "partly supported"


def weighted_quantile(v, w, q):
    order = np.argsort(v, kind="stable")
    c = np.cumsum(w[order])
    return float(v[order][min(np.searchsorted(c, q * c[-1]), len(v) - 1)])


# ------------------------------------------------------------------------------------------ one agent
def run_agent(f, s, limits, names=tuple(SWEEPS), long_names=tuple(LONG_RUN), say=None):
    """All sweeps of one agent on its own decisions s. limits: (lowest, highest) of its training inputs."""
    shares, curve_rows, by_year, saved = [], [], [], {}
    same = curves(f, s["x"], list(range(len(FEATURES))), s["x"][:, None, :])[:, 0]       # prediction Q6
    if "m" in s and np.abs(same - s["m"]).max() > 1e-6:
        raise RuntimeError("inputs put back at their own values do not give the premium charged (Q6)")
    for name in names:
        spec = SWEEPS[name]
        values, cols = grid(spec)
        k = s["t"] >= spec[2]
        x, w = s["x"][k], weights(s["scenario"][k])
        inside = np.all((values >= limits[0][cols]) & (values <= limits[1][cols]), axis=1)
        kinds = [("one_year", curves(f, x, cols, values), 0)]
        if name in long_names:
            kinds.append(("long_run", *long_run(f, x, cols, values)))
        for kind, m, open_cases in kinds:
            wrong, size = measures(m, spec[3])
            row = {"sweep": name, "kind": kind, "decisions": len(x), "pass_share": float(w @ passes(wrong)),
                   "responsive_share": float(w @ responds(size)), "average_wrong_way": float(w @ wrong),
                   "average_range": float(w @ size),
                   **{f"pass_share_tol_{t}": float(w @ passes(wrong, t)) for t in OTHER_TOLS}}
            wi, ri = measures(m[:, inside], spec[3]) if inside.sum() >= 2 else (None, None)
            row.update({"points": len(values), "points_inside_training": int(inside.sum()),
                        "pass_share_inside": "" if wi is None else float(w @ passes(wi)),
                        "responsive_share_inside": "" if wi is None else float(w @ responds(ri)),
                        "not_settled": open_cases})
            shares.append(row)
            for g, v in enumerate(values):
                curve_rows.append((name, kind, float(v[0]), int(inside[g]), float(w @ m[:, g]),
                                   weighted_quantile(m[:, g], w, 0.05), weighted_quantile(m[:, g], w, 0.95)))
            if kind == "one_year":
                full_w, full_r = np.full(len(k), -1, np.float32), np.full(len(k), -1, np.float32)
                full_w[k], full_r[k] = wrong, size
                saved[f"W_{name}"], saved[f"R_{name}"] = full_w, full_r
                for c, sc in enumerate(SCENARIOS):
                    for t in np.unique(s["t"][k]):
                        q = (s["scenario"][k] == c) & (s["t"][k] == t)
                        if q.any():
                            by_year.append((name, sc, 2019 + int(t), int(q.sum()), float(passes(wrong[q]).mean()),
                                            float(responds(size[q]).mean())))
        if say:
            say(name)
    return shares, curve_rows, by_year, saved


def select(s, run):
    k = s["run"] == run
    return {n: s[n][k] for n in ("run", "scenario", "book", "t", "x", "m")}


def verdict_table(shares):
    """[(signal, result, ...)] from {run: share rows} of the five main agents, and the overall result."""
    results, rows = {}, []
    for name in VERDICT_SWEEPS:
        r = [next(q for q in shares[run] if q["sweep"] == name and q["kind"] == "one_year") for run in MAIN_RUNS]
        p, a = [q["pass_share"] for q in r], [q["responsive_share"] for q in r]
        pi, ai = [q["pass_share_inside"] for q in r], [q["responsive_share_inside"] for q in r]
        results[name] = signal_result(p, a)
        rows.append((name, results[name], sum(v >= PASS_SHARE - EPS for v in p),
                     sum(v >= RESPONSIVE_SHARE - EPS for v in a), min(p), max(p), min(a), max(a),
                     signal_result(pi, ai)))
    overall = h3_result(results)
    inside = h3_result({r[0]: r[8] for r in rows})
    rows.append(("H3", overall, "", "", "", "", "", "", inside))
    return rows, overall


def go():
    require_code_freeze()
    print("Stage C: H3 sweeps (frozen agents, saved Phase 4 decisions)")
    training = load_training()
    for which, runs in (("main", MAIN_RUNS), ("run12", (12,))):
        s_all, shares, curve_rows, year_rows, saved = load_states(which), {}, [], [], []
        names = [n for n in SWEEPS if which == "main" or NAT not in SWEEPS[n][0]]
        for run in runs:
            t0 = time.time()
            s = select(s_all, run)
            limits = ranges(training["x"][training["run"] == run].astype(np.float64))
            long_names = [n for n in names if n in LONG_RUN]
            shares[run], c, y, w = run_agent(frozen_policy(run), s, limits, names, long_names)
            curve_rows += [(run, *r) for r in c]
            year_rows += [(run, *r) for r in y]
            saved.append({**{n: s[n] for n in ("run", "scenario", "book", "t")}, **w})
            print(f"  run {run:>2}: {len(s['t']):,} decisions swept  [{time.time() - t0:.0f} s]", flush=True)
        f = OUT_DIR / f"p5_sweeps_by_state_{which}.npz"
        print(f"  {f.name}: {save_once(f, {n: np.concatenate([p[n] for p in saved]) for n in saved[0]})}")
        rows = [(run, *r.values()) for run in runs for r in shares[run]]
        for stem, head, body in (
                ("p5_sweep_shares", "run," + ",".join(shares[runs[0]][0]), rows),
                ("p5_sweep_curves", "run,sweep,kind,input_value,inside_training,average_m,m_5pct,m_95pct", curve_rows),
                ("p5_sweep_by_year", "run,sweep,scenario,year,decisions,pass_share,responsive_share", year_rows)):
            f = TABLES / f"{stem}_{which}.csv"
            print(f"  {f.name}: {save_text_once(f, table(head, body))}")
        note = "" if which == "main" else "  (descriptive, no verdict)"
        print(f"\n    pass share / responsive share / average range{note}")
        print("    sweep                " + "".join(f"          run {r:<8}" for r in runs))
        for n in names:
            v = [next(q for q in shares[r] if q["sweep"] == n and q["kind"] == "one_year") for r in runs]
            print(f"    {n:<20} " + "  ".join(
                f"{q['pass_share']:6.1%} {q['responsive_share']:6.1%} {q['average_range']:.3f}" for q in v))
        if which == "main":
            v, overall = verdict_table(shares)
            f = TABLES / "p5_h3_verdict.csv"
            head = ("signal,result,agents_passing,agents_responsive,lowest_pass_share,highest_pass_share,"
                    "lowest_responsive_share,highest_responsive_share,result_inside_training_range")
            print(f"\n  {f.name}: {save_text_once(f, table(head, v))}")
            for r in v[:-1]:
                print(f"    {r[0]:<16} {r[1]:<26} {r[2]} of 5 pass, {r[3]} of 5 responsive   "
                      f"(inside the training range: {r[8]})")
            print(f"    H3 overall: {overall.upper()}   (inside the training range: {v[-1][8]})\n")
    print("Stage C: DONE")


# ------------------------------------------------------------------------------------------ checks
def made_up_states(rng, n=1_200):
    x = rng.normal(0, 0.3, size=(n, len(FEATURES))).astype(np.float32)
    x[:, SURPLUS] += 1
    x[:, PREV] = rng.uniform(-1, 1, n)
    return {"run": np.ones(n, int), "scenario": np.arange(n) % len(SCENARIOS), "book": np.arange(n),
            "t": 1 + np.arange(n) // len(SCENARIOS) % 19, "x": x}


def rule(**w):
    """A made-up policy, linear in named inputs and clipped to the bounds; `last_multiplier` allowed."""
    k = [FEATURES.index(n) for n in w]
    c = np.array(list(w.values()))
    return lambda x: np.clip(1.0 + (np.asarray(x, dtype=np.float64)[:, k] - (np.array(k) == SURPLUS)) @ c, 0.8, 1.2)


def test():
    rng = np.random.default_rng(np.random.SeedSequence((20261105, 5, 94)))
    # (1) W and R against every pair of points
    m = rng.uniform(0.8, 1.2, size=(200, 9))
    for d in (1, -1):
        wrong, size = measures(m, d)
        for a in range(200):
            pairs = [d * (m[a, i] - m[a, j]) for i in range(9) for j in range(i + 1, 9)]
            assert np.isclose(wrong[a], max(0.0, *pairs)) and np.isclose(size[a], np.ptp(m[a]))
    up = np.linspace(0.9, 1.1, 21)[None]
    assert measures(up, 1)[0][0] == 0 and np.isclose(measures(up, -1)[0][0], 0.2)
    assert passes(0.01) and passes(0.03 - 0.02) and not passes(0.0101) and responds(0.01) and not responds(0.0099)
    # (2) only the named inputs are replaced, by the right values
    s = made_up_states(rng)
    s["m"] = rule(surplus_ratio=-0.1)(s["x"])
    seen = []
    curves(lambda y: (seen.append(y.copy()), np.ones(len(y)))[1], s["x"], *reversed(grid(SWEEPS["mortality_together"])))
    kept = [0, 1, 6, 7, 8, 9, 10]
    assert len(seen) == 21 and all(np.array_equal(y[:, kept], s["x"][:, kept]) for y in seen)
    assert np.allclose(seen[0][:, 2:6], [-0.5, -0.5, -0.5, -0.1])
    assert np.allclose(seen[20][:, 2:6], [0.5, 0.5, 0.5, 0.3])
    assert np.allclose(seen[5][:, 2:6], [-0.25, -0.25, -0.25, 0.0])
    # (3) made-up policies through the whole calculation
    wide = (np.full(11, -9.0), np.full(11, 9.0))
    good = dict(surplus_ratio=-0.1, own_ae_last=0.05, own_ae_cumulative=0.05, own_ae_moving3=0.05, national_ae=0.1)

    def shares_of(f, limits=wide):
        return run_agent(f, {**s, "m": f(s["x"])}, limits, [*VERDICT_SWEEPS, *JOINT_SWEEPS], [])[0]

    def verdict(policies, limits=wide):
        rows, overall = verdict_table({r: shares_of(p, limits) for r, p in zip(MAIN_RUNS, policies)})
        return {r[0]: r[1] for r in rows}, overall, rows
    ok, wrong_cum = rule(**good), rule(**{**good, "own_ae_cumulative": -0.05})
    v, overall, _ = verdict([ok] * 5)
    assert set(v.values()) == {"supported"} and overall == "supported"
    v, overall, _ = verdict([ok] * 4 + [wrong_cum])
    assert overall == "supported"                                          # 4 of 5 is enough
    v, overall, _ = verdict([ok] * 3 + [wrong_cum] * 2)
    assert v["own_cumulative"] == "not supported" and overall == "partly supported"
    joint = next(q for q in shares_of(wrong_cum) if q["sweep"] == "own_together")
    assert np.isclose(joint["pass_share"], 1.0)                            # the joint sweep alone would hide it
    v, overall, _ = verdict([rule(**{**good, "own_ae_cumulative": -0.009})] * 5)
    assert v["own_cumulative"] == "right direction but weak" and overall == "supported"      # 0.009 is flat
    v, overall, _ = verdict([lambda x: np.ones(len(x))] * 5)
    assert set(v.values()) == {"right direction but weak", "partly supported"} and overall == "partly supported"
    v, overall, _ = verdict([rule(**{**good, "surplus_ratio": 0.1})] * 5)
    assert v["surplus"] == "not supported" and overall == "not supported"
    v, overall, _ = verdict([rule(surplus_ratio=-0.1, own_ae_last=-0.1, own_ae_cumulative=-0.1, own_ae_moving3=-0.1,
                                  national_ae=-0.1)] * 5)
    assert overall == "not supported"
    # (4) the 95% rule, and equal weight to scenarios of unequal size
    def wrong_in(bad):
        return lambda x: np.where(bad(x), rule(national_ae=-0.2)(x), rule(national_ae=0.2)(x))
    mark = s["x"].copy()
    s["x"][:, 0] = rng.permutation(len(mark)) / len(mark)                  # input 1 marks the decisions
    for share, want in ((0.03, True), (0.08, False)):
        r = next(q for q in shares_of(wrong_in(lambda x: x[:, 0] < share)) if q["sweep"] == "national")
        assert (r["pass_share"] >= PASS_SHARE) == want and abs(r["pass_share"] - (1 - share)) < 0.005
    few = {k: q[(s["scenario"] != 0) | (s["book"] % 60 == 0)] for k, q in s.items()}         # scenario 0 has 1/10
    few["x"][:, 0] = few["scenario"] == 0
    f = wrong_in(lambda x: x[:, 0] == 1)
    r = run_agent(f, {**few, "m": f(few["x"])}, wide, ["national"], [])[0][0]
    assert np.isclose(r["pass_share"], 5 / 6)
    # (5) single own A/E sweeps leave out t = 1..3; the others use every decision
    r = {q["sweep"]: q["decisions"] for q in shares_of(ok)}
    assert r["own_last"] == (s["t"] >= 4).sum() and r["surplus"] == r["own_together"] == len(s["t"])
    w = run_agent(ok, {**s, "m": ok(s["x"])}, wide, ["own_last"], [])[3]["W_own_last"]
    assert np.array_equal(w == -1, s["t"] < 4) and not np.isnan(w).any()   # no blanks: a rerun must compare equal
    # (6) amendment 1: a fault only outside the training range fails the verdict but not the inside result
    def edge(x):
        return rule(**good)(x) + np.where(x[:, NAT] < -0.07, 0.05, 0.0)
    v, overall, rows = verdict([edge] * 5, (np.full(11, -9.0) + 8.95 * (np.arange(11) == NAT), wide[1]))
    nat = next(q for q in rows if q[0] == "national")
    assert nat[1] == "not supported" and nat[8] == "supported"
    assert overall == "partly supported" and rows[-1][8] == "supported"
    # (7) long run: m = 1 + 0.5 (m_prev - 1) + 0.05 y settles at 1 + 0.1 y, twice the one-year move
    lr = rule(last_multiplier=0.5 * ACTION_HALF_RANGE, own_ae_last=0.05)
    values, cols = grid(SWEEPS["own_last"])
    m_long, open_cases = long_run(lr, s["x"], cols, values)
    assert open_cases == 0 and np.allclose(m_long, 1 + 0.1 * values[:, 0], atol=5e-6)
    assert np.isclose(measures(curves(lr, s["x"], cols, values), 1)[1].mean(), 0.05)
    flip = lambda x: np.where(x[:, PREV] > 0, 0.9, 1.1)                    # never settles
    assert long_run(flip, s["x"][:50], cols, values)[1] == 50 * 21
    # (8) Q6: a premium that is not the policy's own is refused
    try:
        run_agent(ok, {**s, "m": ok(s["x"]) + 1e-5}, wide, ["national"], [])
        raise AssertionError("a wrong charged premium was NOT refused")
    except RuntimeError:
        pass
    # (9) all combinations of signal results give one overall result, by the §4.4 wording
    from itertools import product
    kinds = ("supported", "right direction but weak", "not supported")
    for c in product(kinds, repeat=5):
        r = dict(zip(VERDICT_SWEEPS, c))
        no_mort = c[1:].count("not supported")
        want = "not supported" if c[0] == "not supported" or no_mort == 4 else (
            "supported" if c[0] == "supported" and no_mort == 0 and "supported" in c[1:] else "partly supported")
        assert h3_result(r) == want
    v = rng.normal(size=5_001)
    assert np.isclose(weighted_quantile(v, np.ones(5_001), 0.95), np.quantile(v, 0.95), atol=0.01)
    print("Stage C checks (made-up policies only; no trained agent is loaded):")
    print("  wrong-way movement and range equal a check of every pair of points; limits 0.01 inclusive as written")
    print("  only the named inputs are replaced, with the grid values of §4.2; t = 1..3 left out where §4.2 says")
    print("  a policy with the right directions is supported; 4 of 5 agents are enough, 3 are not")
    print("  a planted wrong direction in cumulative A/E is found, although the joint sweep would hide it")
    print("  a flat policy is not 'supported'; a wrong surplus direction, or four wrong mortality signals, fail H3")
    print("  3% wrong decisions pass, 8% fail; scenarios count equally whatever their size")
    print("  amendment 1: a fault outside the training range fails the verdict and is shown as such")
    print("  long run: settles at the value worked out by hand; a policy that never settles is counted")
    print("  all 243 combinations of signal results give the overall result of §4.4")
    print("Stage C test: PASS")


def main():
    p = argparse.ArgumentParser(description="Phase 5 stage C: H3 sweeps")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--test", action="store_true")
    g.add_argument("--go", action="store_true")
    test() if p.parse_args().test else go()


if __name__ == "__main__":
    main()
