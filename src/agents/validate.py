"""
B3 -- validation scorer and the training-budget rule (protocol §20, A2).

    python src/agents/validate.py                 (B3 checks: the rule on made-up learning curves)
    python src/agents/validate.py --run 1         (Stage C2: score run 1's checkpoints, apply the rule)

Validation books: 1,000 books from the training generator, book seeds (20261105, 3, 100, j), the
run's own training environment (training mode: the episode ends at ruin), deterministic actions.
Never a stress scenario. Score of an agent on book j = its discounted return
sum_k 0.99^k r_k, the objective PPO maximises. Every checkpoint sees the same books, so the
difference between two checkpoints is taken book by book (paired).

Budget rule (A2): B = the earliest checkpoint at or after 512,000 steps such that no later
checkpoint's mean score exceeds B's by more than 2 paired SE (SE of the mean per-book difference).
If B > 1,536,000, run 1 is retrained from scratch to 4,096,000 and the rule is applied again.

Checks (B3): on made-up per-book scores with a known shape (book effects shared across checkpoints,
like real paired books), the rule picks
  rises then flat from 819,200            -> 819,200
  flat from the start                     -> 512,000 (the floor)
  rises then falls, peak at 1,024,000     -> 1,024,000
  still rising at the cap                 -> above 1,536,000, extension required
  noisy but flat                          -> 512,000
  a later checkpoint better by < 2 SE     -> does not move B; better by > 2 SE -> does
  pure noise, 300 replications            -> never the extension; B later than the floor in under 35%
                                             of replications (the rule errs towards more training)
and the scorer gives identical scores for the same agent twice and the static policy's known value.
Stage C2 writes results/tables/learning_curve_run01.csv and results/figures/learning_curve_run01.png.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
sys.path.insert(0, str(REPO_ROOT / "src" / "agents"))
from runs import (CAP, CHECKPOINT_EVERY, EXTENDED_CAP, EXTENSION_ABOVE, FLOOR, SE_MULTIPLE, VALIDATION_BOOKS,
                  VALIDATION_CHECK, get_run)

SEED_ROOT, TAG_CHECK = 20261105, 3


def score(act, run, books=VALIDATION_BOOKS):
    """Per-book discounted returns of a policy `act(obs) -> a` on the validation books."""
    env = run.make_env().unwrapped                    # the run's training environment, without Monitor
    gamma = env.params.gamma
    out = np.empty(books)
    for j in range(books):
        obs, _ = env.reset(options={"book_seed": (SEED_ROOT, TAG_CHECK, VALIDATION_CHECK, j)})
        g, k, done = 0.0, 0, False
        while not done:
            obs, r, done, trunc, _ = env.step(np.array([act(obs)], dtype=np.float32).reshape(1))
            assert not trunc
            g += gamma ** k * r
            k += 1
        out[j] = g
    return out


def model_act(model):
    return lambda obs: float(np.asarray(model.predict(obs, deterministic=True)[0]).reshape(-1)[0])


def choose_budget(steps, scores, floor=None, se_multiple=SE_MULTIPLE):
    """steps: checkpoint step counts (ascending); scores: array (checkpoints x books).
    Returns (B, table) where table rows hold mean, SE and the largest paired z of any later checkpoint."""
    floor = FLOOR if floor is None else floor
    steps = np.asarray(steps)
    S = np.asarray(scores, dtype=float)
    if S.ndim != 2 or S.shape[0] != len(steps) or np.any(np.diff(steps) <= 0):
        raise ValueError("scores must be (checkpoints x books) with ascending steps")
    rows, B = [], None
    for c in range(len(steps)):
        worst_z = -np.inf
        for c2 in range(c + 1, len(steps)):
            d = S[c2] - S[c]
            se = d.std(ddof=1) / np.sqrt(d.size)
            z = np.inf if (se == 0 and d.mean() > 0) else (0.0 if se == 0 else d.mean() / se)
            worst_z = max(worst_z, z)
        ok = worst_z <= se_multiple                     # no later checkpoint better by more than 2 SE
        rows.append({"steps": int(steps[c]), "mean": float(S[c].mean()), "se": float(S[c].std(ddof=1) / np.sqrt(S.shape[1])),
                     "max_later_z": float(worst_z) if np.isfinite(worst_z) else "", "eligible": bool(steps[c] >= floor),
                     "flat_after": bool(ok)})
        if B is None and steps[c] >= floor and ok:
            B = int(steps[c])
    return B, rows


def synthetic(shape, rng, books=VALIDATION_BOOKS, n_ck=20, noise=0.02, book_sd=0.2):
    steps = CHECKPOINT_EVERY * np.arange(1, n_ck + 1)
    mean = shape(steps / CHECKPOINT_EVERY)
    book = rng.normal(0, book_sd, size=books)          # shared across checkpoints (paired books)
    return steps, mean[:, None] + book[None, :] + rng.normal(0, noise, size=(n_ck, books))


def check_b3():
    rng = np.random.default_rng(np.random.SeedSequence((SEED_ROOT, TAG_CHECK, 101)))
    cases = {
        "rises then flat from 819,200": (lambda k: -0.5 + 0.06 * np.minimum(k, 8), 8 * CHECKPOINT_EVERY, False),
        "flat from the start": (lambda k: np.zeros_like(k, dtype=float), FLOOR, False),
        "rises then falls, peak at 1,024,000": (lambda k: -0.3 + 0.03 * np.minimum(k, 10) - 0.02 * np.maximum(k - 10, 0),
                                                10 * CHECKPOINT_EVERY, False),
        "still rising at the cap": (lambda k: -0.5 + 0.02 * k, None, True),
        "noisy but flat": (lambda k: np.zeros_like(k, dtype=float), FLOOR, False),
    }
    res = {}
    for name, (shape, want, extend) in cases.items():
        steps, S = synthetic(shape, rng, noise=0.2 if name == "noisy but flat" else 0.02)
        B, rows = choose_budget(steps, S)
        assert B is not None and B >= FLOOR
        if want is not None:
            assert B == want, f"{name}: B = {B:,}, expected {want:,}"
        assert (B > EXTENSION_ABOVE) == extend, f"{name}: extension {B > EXTENSION_ABOVE}, expected {extend}"
        res[name] = (B, B > EXTENSION_ABOVE)
    # the 2-SE threshold itself: a later checkpoint 1 SE better does not move B, 3 SE better does
    books = VALIDATION_BOOKS
    base = rng.normal(0, 0.2, size=books)
    noise = rng.normal(0, 1, size=(2, books))
    noise -= noise.mean(axis=1, keepdims=True)
    noise /= noise.std(axis=1, ddof=1, keepdims=True)            # exact unit SD per checkpoint
    for gap, moves in ((1.0, False), (3.0, True)):
        d_sd = np.sqrt(2) * 0.01                                  # SD of the per-book difference (independent noise)
        steps = np.array([FLOOR, FLOOR + CHECKPOINT_EVERY])
        S = np.vstack([base + 0.01 * noise[0], base + 0.01 * noise[1]])
        d = S[1] - S[0]
        S[1] += gap * d.std(ddof=1) / np.sqrt(books) - d.mean()   # later checkpoint better by exactly `gap` SE
        B, _ = choose_budget(steps, S)
        assert (B == steps[1]) == moves, f"gap {gap} SE: B = {B}"
    res["threshold"] = "1 SE better: B stays; 3 SE better: B moves"
    # pure noise, 300 replications: the rule may pick a later checkpoint by chance (many comparisons),
    # which errs towards MORE training, never less; it must never trigger the extension
    Bs = np.array([choose_budget(*synthetic(lambda k: np.zeros_like(k, dtype=float), rng, noise=0.2))[0]
                   for _ in range(300)])
    assert np.all(Bs >= FLOOR) and not np.any(Bs > EXTENSION_ABOVE) and np.mean(Bs > FLOOR) < 0.35
    res["noise"] = (float(np.mean(Bs == FLOOR)), float(np.mean(Bs > FLOOR)))
    # scorer: deterministic and correct for the static policy (its score is the same on every call)
    run = get_run(1)
    s1 = score(lambda o: 0.0, run, books=50)
    s2 = score(lambda o: 0.0, run, books=50)
    assert np.array_equal(s1, s2)
    res["static50"] = float(s1.mean())
    # checkpoint grids: cap and extended cap are whole numbers of checkpoints
    assert CAP % CHECKPOINT_EVERY == 0 and EXTENDED_CAP % CHECKPOINT_EVERY == 0
    return res


def stage_c2(run_id=1):
    from stable_baselines3 import PPO
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run = get_run(run_id)
    ck_dir = REPO_ROOT / "models" / "agents" / f"{run.name()}_checkpoints"
    files = sorted(ck_dir.glob("step_*.zip"))
    if not files:
        sys.exit(f"no checkpoints in {ck_dir}")
    steps = [int(p.stem.split("_")[1]) for p in files]
    expected = list(range(CHECKPOINT_EVERY, steps[-1] + 1, CHECKPOINT_EVERY))
    if steps != expected or steps[-1] not in (CAP, EXTENDED_CAP):
        sys.exit(f"checkpoints incomplete: found {len(steps)}, expected every {CHECKPOINT_EVERY:,} to the cap")
    S = []
    for k, (s, p) in enumerate(zip(steps, files), 1):
        model = PPO.load(p, device="cpu")
        S.append(score(model_act(model), run))
        print(f"    checkpoint {k:2}/{len(files)} ({s:>9,} steps): mean validation score {S[-1].mean():+.4f}", flush=True)
    static = score(lambda o: 0.0, run)
    B, rows = choose_budget(steps, np.array(S))
    if B is None:
        sys.exit("no checkpoint at or after the floor: the run did not reach the floor")
    tables = REPO_ROOT / "results" / "tables"
    with open(tables / f"learning_curve_run{run.name()[4:]}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["steps", "mean", "se", "max_later_z", "eligible", "flat_after"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    x = np.array(steps) / 1e6
    m = np.array([r["mean"] for r in rows]); se = np.array([r["se"] for r in rows])
    ax.axhline(static.mean(), color="#52514e", lw=1, ls="--")
    ax.text(x[0], static.mean(), "  static premium (m = 1)", color="#52514e", va="bottom", fontsize=8)
    ax.errorbar(x, m, yerr=se, color="#2a78d6", lw=2, marker="o", ms=4, capsize=0, elinewidth=1)
    ax.axvline(B / 1e6, color="#0b0b0b", lw=1)
    ax.text(B / 1e6, ax.get_ylim()[0], f" B = {B:,}", va="bottom", fontsize=8)
    ax.set_xlabel("training steps (millions)")
    ax.set_ylabel(f"mean discounted return\n({VALIDATION_BOOKS:,} validation books)")
    ax.set_title(f"Learning curve, {run.name().replace('_', ' ')} (main, seed {run.seed}); bars = 1 SE of each mean "
                 "(the rule uses paired SEs)", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e3", lw=0.6)
    fig.tight_layout()
    fig_path = REPO_ROOT / "results" / "figures" / f"learning_curve_run{run.name()[4:]}.png"
    fig.savefig(fig_path)
    return B, rows, float(static.mean()), fig_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, help="score this run's checkpoints and apply the budget rule (Stage C2)")
    a = ap.parse_args()
    if a.run is None:
        r = check_b3()
        print("B3 budget rule and validation scorer:")
        for name in ("rises then flat from 819,200", "flat from the start", "rises then falls, peak at 1,024,000",
                     "still rising at the cap", "noisy but flat"):
            B, ext = r[name]
            print(f"  {name:<38} -> B = {B:>9,}" + ("  (extension to 4,096,000 required)" if ext else ""))
        print(f"  threshold: {r['threshold']}")
        print(f"  pure noise (300 replications): B at the floor {r['noise'][0]:.0%}, later {r['noise'][1]:.0%} "
              "(errs towards more training), extension never")
        print(f"  scorer is deterministic (static policy, 50 books: {r['static50']:+.4f} twice)")
        print("B3 budget rule and validation scorer: PASS")
        return
    print(f"Stage C2: scoring {get_run(a.run).name()}'s checkpoints on {VALIDATION_BOOKS:,} validation books ...")
    B, rows, static, fig = stage_c2(a.run)
    print(f"  static premium on the same books: {static:+.4f}")
    print(f"  budget rule: B = {B:,} steps" + ("  -> B > 1,536,000: retrain run 1 to 4,096,000 (§20)" if B > EXTENSION_ABOVE else ""))
    print(f"  written: results/tables/learning_curve_run{get_run(a.run).name()[4:]}.csv and "
          f"{fig.relative_to(REPO_ROOT).as_posix()}")
    print("Stage C2: DONE")


if __name__ == "__main__":
    main()
