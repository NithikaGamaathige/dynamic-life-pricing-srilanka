"""
Stage E -- after training: the pathology check (the only thing allowed to trigger a change) and
training diagnostics (reported, not results). Protocol §20, A8-g.

    python src/agents/after_training.py        (about 15-25 minutes; progress is printed)

For each of the 12 agents (loaded through agents.load_agent, fingerprints checked; deterministic
actions; the run's own environment settings):
  E1 pathology check, P1-P4 (reward_config.PATHOLOGY), on the 1,000 pathology books
     (book seeds (20261105, 3, 97, j), training generator, training mode), the sweeps around the
     static policy's median observation under the run's settings
       -> results/tables/pathology_report.csv
  E3 diagnostics
     * validation score: mean discounted return on the 1,000 validation books (book seeds
       (20261105, 3, 100, j)), next to the static policy's on the same books
     * no-shock behaviour (#8, #11): the agent on the toy no-shock scenario (1,000 books, central
       trend, evaluation harness, paired with the static policy): mean multiplier, policyholder
       cost and the part above the fairness reference (pv_above_reference) as shares of E0,
       against the 1.86% yardstick; insolvency against static's
     * the spread of the five main seeds on the validation score
       -> results/tables/training_diagnostics.csv
     * training curves of all 12 runs from the TensorBoard logs (rollout/ep_rew_mean), if the logs
       are present on this machine
       -> results/figures/training_curves_all_runs.png and results/tables/training_curves_all_runs.csv
No stress scenario is run. If any pathology criterion is triggered, the script says so and stops
short of anything else: the protocol's next step is to find the cause first (A8-g).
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
LOG_DIR = REPO_ROOT / "logs" / "agents"
NO_SHOCK_BOOKS = 1_000
YARDSTICK = 0.0186                       # generator's expected static loss, share of E0 (F2)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def no_shock_behaviour(model, run):
    """Agent and static on the toy no-shock scenario, central trend, the run's lag and signals."""
    from evaluate import PPOPolicy, StaticPolicy, evaluate
    from inputs import load_env_inputs
    from insurance_env import EnvSettings, InsurancePricingEnv
    from paired_stats import paired_mean_ci, paired_proportion_ci
    from reward_config import reward_params
    from scenarios import SCENARIO_DIR
    cfg = run.config()
    env = InsurancePricingEnv(reward_params(load_env_inputs(cfg), run.variant, stop_at_ruin=False), cfg,
                              EnvSettings(mode="evaluate", lag=run.lag, trend="central", signals=run.signals))
    E0 = env.inputs["E0"]
    f = SCENARIO_DIR / "toy_no_shock.json"
    agent, _ = evaluate(PPOPolicy(model, run.name()), env, f, NO_SHOCK_BOOKS)
    static, _ = evaluate(StaticPolicy(), env, f, NO_SHOCK_BOOKS)
    get = lambda rows, k: np.array([r[k] for r in rows], dtype=float)
    cost = paired_mean_ci(get(agent, "pv_policyholder_cost") / E0, get(static, "pv_policyholder_cost") / E0)
    ruin = paired_proportion_ci(get(agent, "insolvent").astype(int), get(static, "insolvent").astype(int))
    return {"noshock_mean_m": float(get(agent, "mean_m").mean()),
            "noshock_cost_share_E0": cost["diff"], "noshock_cost_low": cost["low"], "noshock_cost_high": cost["high"],
            "noshock_above_ref_share_E0": float(get(agent, "pv_above_reference").mean() / E0),
            "noshock_ruin_agent": ruin["p_x"], "noshock_ruin_static": ruin["p_y"],
            "noshock_ruin_diff_low": ruin["low"], "noshock_ruin_diff_high": ruin["high"]}


def training_curves():
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return None
    rows = []
    for run in RUNS.values():
        dirs = [d for d in LOG_DIR.glob(f"{run.name()}_*") if d.name.rsplit("_", 1)[-1].isdigit()]
        if not dirs:
            return None
        latest = max(dirs, key=lambda d: int(d.name.rsplit("_", 1)[-1]))   # the completed (last) training of the run
        ea = EventAccumulator(str(latest))
        ea.Reload()
        if "rollout/ep_rew_mean" not in ea.Tags().get("scalars", []):
            return None
        for e in ea.Scalars("rollout/ep_rew_mean"):
            rows.append({"run": run.run, "steps": e.step, "ep_rew_mean": float(e.value)})
    return rows


def plot_curves(rows, budget):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [("main runs 1-5", range(1, 6)), ("alpha 0.5 / 0.7", (6, 7)), ("reward variants", (8, 9)),
              ("sensitivities", (10, 11, 12))]
    colours = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), dpi=150)       # own scales: the variants' rewards differ in size
    for ax, (title, ids) in zip(axes.flat, groups):
        for c, rid in zip(colours, ids):
            pts = [(r["steps"], r["ep_rew_mean"]) for r in rows if r["run"] == rid and r["steps"] <= budget]
            if pts:
                x, y = zip(*pts)
                ax.plot(np.array(x) / 1e6, y, color=c, lw=1.5, label=f"run {rid}: {RUNS[rid].label}")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        ax.grid(axis="y", color="#e6e6e3", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("training steps (millions)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("training episode return\n(rollout/ep_rew_mean)", fontsize=8)
    fig.suptitle(f"Training curves to the budget B = {budget:,} (exploration on; not validation scores)", fontsize=10)
    fig.tight_layout()
    path = FIGURES / "training_curves_all_runs.png"
    fig.savefig(path)
    return path


def main():
    from agents import BUDGET
    from evaluate import PPOPolicy
    from pathology import pathology_report
    from validate import model_act, score
    print("Stage E: pathology check and training diagnostics (no stress scenario is run)")
    patho, diag, val = [], [], {}
    for run in RUNS.values():
        t0 = time.time()
        model, _ = load_agent(run.run)
        rep, _ = pathology_report(PPOPolicy(model, run.name()), config=run.config(), settings=run.settings())
        rg = rep["P3_ranges"]
        patho.append({"run": run.run, "label": run.label, "P1_sd_m": rep["P1_sd_m"], "P2_bound_share": rep["P2_bound_share"],
                      "P3_range_own_ae": rg["own_ae_cumulative"], "P3_range_national_ae": rg["national_ae"],
                      "P3_range_surplus": rg["surplus_ratio"], "P4_reversal_share": rep["P4_reversal_share"],
                      "triggered": " ".join(rep["triggered"]) or "none"})
        s_agent = score(model_act(model), run)
        s_static = score(lambda o: 0.0, run)
        d = s_agent - s_static
        val[run.run] = s_agent.mean()
        row = {"run": run.run, "label": run.label, "validation_score": float(s_agent.mean()),
               "validation_static": float(s_static.mean()), "validation_diff": float(d.mean()),
               "validation_diff_se": float(d.std(ddof=1) / np.sqrt(d.size))}
        row.update(no_shock_behaviour(model, run))
        diag.append(row)
        print(f"  {run.name()} ({run.label:<22}) pathology: {patho[-1]['triggered']:<5}  validation {row['validation_score']:+.4f} "
              f"(static {row['validation_static']:+.4f})  no-shock mean m {row['noshock_mean_m']:.4f}, cost "
              f"{row['noshock_cost_share_E0']:+.2%} of E0  [{time.time() - t0:.0f} s]", flush=True)
    write_csv(TABLES / "pathology_report.csv", patho)
    main_scores = np.array([val[k] for k in range(1, 6)])
    for r in diag:
        r["main_seed_mean"] = float(main_scores.mean())
        r["main_seed_sd"] = float(main_scores.std(ddof=1))
    write_csv(TABLES / "training_diagnostics.csv", diag)
    print("  written: results/tables/pathology_report.csv and results/tables/training_diagnostics.csv")
    print("  pathology criteria (P1 sd(m) < 0.005; P2 > 95% at a bound; P3 flat sweep < 0.01; P4 > 80% reversals):")
    print("    run  P1 sd(m)  P2 bound  P3 own / national / surplus   P4 reversals  triggered")
    for p in patho:
        print(f"    {p['run']:>3}  {p['P1_sd_m']:.4f}    {p['P2_bound_share']:6.1%}   {p['P3_range_own_ae']:.3f} / "
              f"{p['P3_range_national_ae']:.3f} / {p['P3_range_surplus']:.3f}        {p['P4_reversal_share']:6.1%}      "
              f"{p['triggered']}")
    print(f"  main seeds 1-5, validation score: mean {main_scores.mean():+.4f}, SD {main_scores.std(ddof=1):.4f} "
          "(the yardstick for reading the single-seed runs)")
    print(f"  no-shock loading yardstick: the generator's shocks cost the static insurer {YARDSTICK:.2%} of E0 (F2)")
    curves = training_curves()
    if curves:
        write_csv(TABLES / "training_curves_all_runs.csv", curves)
        fig = plot_curves(curves, BUDGET)
        print(f"  written: results/tables/training_curves_all_runs.csv and {fig.relative_to(REPO_ROOT).as_posix()}")
    else:
        print("  training curves: TensorBoard logs not found here (logs/agents); skipped")
    flagged = [p for p in patho if p["triggered"] != "none"]
    if flagged:
        print("  PATHOLOGY TRIGGERED for: " + ", ".join(f"run {p['run']} ({p['triggered']})" for p in flagged))
        print("Stage E: STOP -- find the cause before any change (A8-g); tell Claude")
        sys.exit(1)
    print("  no pathology triggered: nothing changes (A8-g)")
    print("Stage E: PASS")


if __name__ == "__main__":
    main()
