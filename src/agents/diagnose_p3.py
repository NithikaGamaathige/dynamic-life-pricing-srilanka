"""
Stage E2 -- diagnosis of the P3 trigger (runs 5 and 12, 6 Nov 2026). NO change, NO retraining.

    python src/agents/diagnose_p3.py        (about 15-25 minutes; progress is printed)

P3 flagged that the agents' premium barely moves when the mortality signals move. A8-g requires the
cause to be found before anything changes. Two explanations are tested here:
  (1) "surplus pricing": the agents price on the surplus ratio, which the recovery allowance makes
      free to act on, so the mortality signals add little for them; nothing is broken;
  (2) a defect, or a test that misses how the agent uses mortality evidence.
All 12 agents (agents.load_agent, deterministic actions), training-type books only (no stress
scenario). Four diagnostics:
  A  sweeps of EVERY mortality input, not only the cumulative A/E used by P3: last-year own A/E,
     cumulative own A/E, moving own A/E, all three together, the national A/E, and all four
     together; same ranges as P3 (own -0.5..+0.5, national -0.1..+0.3); surplus ratio 0..2 for scale
  B  the same sweeps in 9 states (decision years 3, 10, 17 x surplus ratio 0.5, 1.0, 1.5), not only
     at the median observation: the largest premium range found in any state
  C  which inputs explain the premium the agent actually charges: least-squares fit of m on the 11
     observation features over every decision of 1,000 training-generator books (evaluation mode,
     the run's settings, book seeds (20261105, 3, 102, j)); the premium change for a one-SD change of
     each input, and R^2
  D  event study on the same books: the average premium by years since a shock began (sustained
     shocks, 3 years or longer), for the agent, the credibility rule and the fair multiplier m_f
     that the fairness reference allows, with the average surplus ratio
Also the inputs themselves: SD and range of the national and own A/E features over those books
(a signal that never varies could not be learned).
Writes results/tables/p3_diagnosis_sweeps.csv, p3_diagnosis_fit.csv, p3_diagnosis_event_study.csv,
p3_diagnosis_inputs.csv and results/figures/p3_diagnosis_event_study.png.
What would point to a defect: a mortality input that never varies in the books; an agent whose
premium responds to nothing; or an event study where the premium does not rise after a sustained
shock although the surplus falls and the credibility rule rises.
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
sys.path.insert(0, str(REPO_ROOT / "src" / "agents"))
from agents import load_agent
from runs import RUNS

TABLES, FIGURES = REPO_ROOT / "results" / "tables", REPO_ROOT / "results" / "figures"
BOOKS, CHECK = 1_000, 102
SEED_ROOT, TAG_CHECK = 20261105, 3
OWN = (2, 3, 4)                                   # last-year, cumulative, moving own A/E - 1
NAT = 5
FEATURES = ["time_remaining", "surplus_ratio", "own_ae_last_year", "own_ae_cumulative", "own_ae_moving",
            "national_ae", "m_previous", "gdp_growth", "ccpi_inflation", "tbill", "lkr_depreciation"]
SWEEPS = {"own last year": (OWN[:1], -0.5, 0.5), "own cumulative": (OWN[1:2], -0.5, 0.5),
          "own moving": (OWN[2:], -0.5, 0.5), "own all three": (OWN, -0.5, 0.5),
          "national": ((NAT,), -0.1, 0.3), "all mortality": (OWN + (NAT,), None, None),
          "surplus ratio": ((1,), 0.0, 2.0)}
EVENT_K = range(-2, 8)


def m_of(model, obs):
    a, _ = model.predict(np.asarray(obs, dtype=np.float32), deterministic=True)
    return 1.0 + 0.2 * np.clip(np.asarray(a, dtype=np.float32).reshape(-1), -1, 1)


def sweep_range(model, base, idx, lo, hi):
    grid = np.linspace(0, 1, 21)
    O = np.repeat(base[None, :], len(grid), axis=0).astype(np.float32)
    for k in idx:
        a, b = ((-0.5, 0.5) if k in OWN else (-0.1, 0.3)) if lo is None else (lo, hi)
        O[:, k] = a + (b - a) * grid
    m = m_of(model, O)
    return float(m.max() - m.min())


def collect_books(model, run):
    """Evaluation-mode books from the training generator (no scenario), the run's lag and signals,
    central or random trend as trained. Returns decision records and per-book event data."""
    from inputs import load_env_inputs
    from insurance_env import EnvSettings, InsurancePricingEnv
    from evaluate import CredibilityPolicy
    from reward_config import reward_params
    cfg = run.config()
    env = InsurancePricingEnv(reward_params(load_env_inputs(cfg), run.variant, stop_at_ruin=False), cfg,
                              EnvSettings(mode="evaluate", lag=run.lag, trend=run.trend, signals=run.signals))
    q = env.inputs["q_basis"]
    cred = CredibilityPolicy()
    obs_all, m_all, events = [], [], []
    for j in range(BOOKS):
        seed = (SEED_ROOT, TAG_CHECK, CHECK, j)
        rec = {}
        for who in ("agent", "credibility"):
            obs, info = env.reset(options={"book_seed": seed})
            deaths, expected, IN = [info["deaths"]], [cfg.N * q[0]], [float(cfg.N)]
            ms, mf, rho = [], [], []
            for t in range(1, env.n):
                if who == "agent":
                    m = float(m_of(model, obs[None, :])[0])
                    obs_all.append(obs.copy())
                    a = (m - 1.0) / 0.2
                else:
                    a = cred.act(None, {"deaths": np.array(deaths), "expected": np.array(expected)})
                rho.append(float(obs[1]))
                IN.append(info["in_force"])
                obs, _, _, _, info = env.step(np.array([a], dtype=np.float32))
                ms.append(info["m"])
                mf.append(info["reward_components"]["m_f"])
                deaths.append(info["deaths"])
                expected.append(IN[t] * q[t])
                if who == "agent":
                    m_all.append(info["m"])
            rec[who] = (np.array(ms), np.array(mf), np.array(rho))
        events.append({"shock": env._book["shock"]["info"], **{w: rec[w] for w in rec}})
    return np.array(obs_all), np.array(m_all), events


def event_study(events):
    """Mean m (agent, credibility), m_f and surplus ratio by years since the shock began, over
    sustained shocks (duration >= 3) starting at decision year 3..12 (so k = -2..7 exist)."""
    rows = {k: {"agent": [], "credibility": [], "m_f": [], "rho": []} for k in EVENT_K}
    used = 0
    for e in events:
        s = e["shock"]
        if not s["shock"] or s["duration"] < 3 or not 3 <= s["start"] <= 12:
            continue
        used += 1
        ma, mf, rho = e["agent"]
        mc = e["credibility"][0]
        for k in EVENT_K:
            t = s["start"] + k                       # decision year (1..19 -> index t - 1)
            if 1 <= t <= len(ma):
                rows[k]["agent"].append(ma[t - 1]); rows[k]["credibility"].append(mc[t - 1])
                rows[k]["m_f"].append(mf[t - 1]); rows[k]["rho"].append(rho[t - 1])
    return {k: {n: float(np.mean(v)) for n, v in d.items()} for k, d in rows.items()}, used


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def main():
    print("P3 diagnosis (no change, no retraining; training-type books only):")
    sweeps, fits, evs, inputs = [], [], [], []
    for run in RUNS.values():
        t0 = time.time()
        model, _ = load_agent(run.run)
        obs, m, events = collect_books(model, run)
        base = np.median(obs, axis=0)
        # A: sweeps at the median observation; B: largest range over 9 states
        row = {"run": run.run, "label": run.label}
        for name, (idx, lo, hi) in SWEEPS.items():
            row[f"median: {name}"] = sweep_range(model, base, idx, lo, hi)
            best = 0.0
            for t in (3, 10, 17):
                for rho in (0.5, 1.0, 1.5):
                    b = base.copy(); b[0] = (20 - t) / 20; b[1] = rho; b[6] = 0.0
                    best = max(best, sweep_range(model, b, idx, lo, hi))
            row[f"max over states: {name}"] = best
        sweeps.append(row)
        # C: which inputs explain the premium charged
        X = np.column_stack([np.ones(len(obs)), obs])
        sd = obs.std(axis=0)
        coef, *_ = np.linalg.lstsq(X, m, rcond=None)
        resid = m - X @ coef
        fit = {"run": run.run, "label": run.label, "R2": float(1 - resid.var() / m.var()) if m.var() > 0 else 0.0}
        for k, f in enumerate(FEATURES):
            fit[f"1sd_{f}"] = float(coef[k + 1] * sd[k])
        fits.append(fit)
        inputs.append({"run": run.run, "national_sd": float(obs[:, NAT].std()), "national_min": float(obs[:, NAT].min()),
                       "national_max": float(obs[:, NAT].max()), "own_cum_sd": float(obs[:, 3].std()),
                       "own_last_sd": float(obs[:, 2].std()), "surplus_sd": float(obs[:, 1].std())})
        # D: event study
        es, used = event_study(events)
        for k, v in es.items():
            evs.append({"run": run.run, "label": run.label, "years_since_start": k, "books": used,
                        "mean_m_agent": v["agent"], "mean_m_credibility": v["credibility"], "mean_m_f": v["m_f"],
                        "mean_surplus_ratio": v["rho"]})
        key = max((n for n in SWEEPS if n != "surplus ratio"), key=lambda n: row[f"max over states: {n}"])
        print(f"  {run.name()} ({run.label:<22}) largest mortality response {row[f'max over states: {key}']:.3f} "
              f"({key}); surplus {row['max over states: surplus ratio']:.3f}; fit R2 {fit['R2']:.2f}; "
              f"{used} sustained shocks  [{time.time() - t0:.0f} s]", flush=True)
    write_csv(TABLES / "p3_diagnosis_sweeps.csv", sweeps)
    write_csv(TABLES / "p3_diagnosis_fit.csv", fits)
    write_csv(TABLES / "p3_diagnosis_event_study.csv", evs)
    write_csv(TABLES / "p3_diagnosis_inputs.csv", inputs)

    print("\n  A/B  premium range over each sweep (median state / largest over 9 states); P3 threshold 0.010")
    names = list(SWEEPS)
    print("    run  " + "  ".join(f"{n[:14]:>14}" for n in names))
    for r in sweeps:
        print(f"    {r['run']:>3}  " + "  ".join(f"{r[f'median: {n}']:.3f}/{r[f'max over states: {n}']:.3f}".rjust(14) for n in names))
    print("\n  C    premium change for a one-SD change of each input (fit over every decision), and R2")
    show = ["surplus_ratio", "own_ae_last_year", "own_ae_cumulative", "own_ae_moving", "national_ae", "time_remaining", "m_previous"]
    print("    run    R2  " + "  ".join(f"{s[:13]:>13}" for s in show))
    for f in fits:
        print(f"    {f['run']:>3}  {f['R2']:.2f}  " + "  ".join(f"{f['1sd_' + s]:+13.4f}" for s in show))
    print("\n  inputs over the books: SD of national A/E, own cumulative A/E, surplus ratio")
    for i in inputs:
        print(f"    run {i['run']:>2}: national {i['national_sd']:.3f} (range {i['national_min']:+.2f} to {i['national_max']:+.2f}), "
              f"own cumulative {i['own_cum_sd']:.3f}, surplus {i['surplus_sd']:.3f}")
    print("\n  D    event study, sustained shocks: mean m by years since the shock began (k = 0 is the first shock year)")
    print("    k:          " + " ".join(f"{k:>6}" for k in EVENT_K))
    for rid in RUNS:
        sub = [e for e in evs if e["run"] == rid]
        print(f"    run {rid:>2} agent " + " ".join(f"{e['mean_m_agent']:6.3f}" for e in sub))
    sub = [e for e in evs if e["run"] == 1]
    print("    credibility  " + " ".join(f"{e['mean_m_credibility']:6.3f}" for e in sub) + "   (run 1's books)")
    print("    fair m_f     " + " ".join(f"{e['mean_m_f']:6.3f}" for e in sub) + "   (what fairness allows, run 1's books)")
    print("    surplus rho  " + " ".join(f"{e['mean_surplus_ratio']:6.3f}" for e in sub) + "   (under run 1's agent)")
    plot(evs)
    print("\n  written: results/tables/p3_diagnosis_sweeps.csv, p3_diagnosis_fit.csv, p3_diagnosis_event_study.csv,")
    print("           p3_diagnosis_inputs.csv and results/figures/p3_diagnosis_event_study.png")
    print("P3 diagnosis: DONE (nothing changed; paste this output to Claude)")


def plot(evs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    ks = list(EVENT_K)
    for ax, ids, title in ((axes[0], range(1, 6), "main runs 1-5"), (axes[1], (5, 12), "runs 5 and 12 (P3 triggered)")):
        for rid, c in zip(ids, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]):
            sub = [e for e in evs if e["run"] == rid]
            ax.plot(ks, [e["mean_m_agent"] for e in sub], color=c, lw=1.8, marker="o", ms=3, label=f"run {rid} agent")
        base = [e for e in evs if e["run"] == ids[0]]
        ax.plot(ks, [e["mean_m_credibility"] for e in base], color="#52514e", lw=1.2, ls="--", label="credibility rule")
        ax.plot(ks, [e["mean_m_f"] for e in base], color="#0b0b0b", lw=1.0, ls=":", label="fair multiplier m_f")
        ax.axvline(0, color="#c3c2b7", lw=0.8)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("decision year minus shock start year", fontsize=8)
        ax.grid(axis="y", color="#e6e6e3", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel("mean premium multiplier m", fontsize=8)
    fig.suptitle("Premium after a sustained shock (training-generator books; diagnostic, not a result)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "p3_diagnosis_event_study.png")


if __name__ == "__main__":
    main()
