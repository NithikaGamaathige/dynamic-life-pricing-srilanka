"""
WPP - DCS cross-validation of Sri Lankan mortality (qx).

Compares UN WPP 2024 abridged qx (primary fitting source) against the DCS
abridged life tables (independent national source) BEFORE any modelling.

Handles the structural difference that DCS tables terminate at 85+ while WPP
runs to 100+:
  * qx is compared only on the common CLOSED age groups (0-80).
  * DCS e0 is read from the published `ex` column (age-0 row).
  * WPP e0 is computed from the FULL 22-group WPP table.

Gate criteria:
  1. qx mean relative difference at working ages (20-60) < QX_TOL_PCT
  2. |e0_wpp - e0_dcs| < E0_TOL_YEARS

Run from the repository root:
    python src/mortality/cross_validation.py
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------- CONFIG
WPP_PATH = Path("data/raw/un_wpp/qx_abridged_sri_lanka_2000_2021.csv")
DCS_PATH = Path("data/raw/dcs/dcs_abridged_life_tables.csv")
FIG_DIR  = Path("results/figures")
TAB_DIR  = Path("results/tables")

WORKING_AGE_LO, WORKING_AGE_HI = 20, 60
QX_TOL_PCT   = 5.0
E0_TOL_YEARS = 1.0

A0, A1_4, A_OPEN, RADIX = 0.14, 1.40, 2.0, 100_000.0


# ----------------------------------------------------------------- LIFE TABLE
def life_expectancy_at_birth(age_start, qx):
    age_start = list(age_start); qx = list(qx); k = len(qx)
    n = [age_start[i + 1] - age_start[i] for i in range(k - 1)] + [None]
    lx = [RADIX]
    for q in qx:
        lx.append(lx[-1] * (1.0 - q))
    dx = [lx[i] - lx[i + 1] for i in range(k)]
    Lx = []
    for i in range(k):
        if i == 0:              ax = A0
        elif age_start[i] == 1: ax = A1_4
        elif n[i] is None:      ax = None
        else:                   ax = n[i] / 2.0
        Lx.append(n[i] * lx[i + 1] + ax * dx[i] if n[i] is not None else lx[i] * A_OPEN)
    Tx = np.cumsum(Lx[::-1])[::-1]
    return Tx[0] / lx[0]


# ----------------------------------------------------------------- LOAD
def load_wpp():
    df = pd.read_csv(WPP_PATH, encoding="utf-8-sig")
    df = df[["Time", "Sex", "AgeStart", "Age", "Value"]].copy()
    df.columns = ["year", "sex", "age_start", "age_label", "qx_wpp"]
    df["year"] = df["year"].astype(int); df["age_start"] = df["age_start"].astype(int)
    return df


def load_dcs():
    if not DCS_PATH.exists():
        raise FileNotFoundError(f"DCS file not found at {DCS_PATH}.")
    df = pd.read_csv(DCS_PATH)
    need = {"period", "year_mid", "sex", "age_start", "qx"}
    if need - set(df.columns):
        raise ValueError(f"DCS file missing columns: {need - set(df.columns)}")
    if "ex" not in df.columns:
        df["ex"] = np.nan
    df["year_mid"] = df["year_mid"].astype(int)
    df["age_start"] = df["age_start"].astype(int)
    df["qx"] = pd.to_numeric(df["qx"], errors="coerce")
    df["ex"] = pd.to_numeric(df["ex"], errors="coerce")
    return df


# ----------------------------------------------------------------- COMPARE
def compare(wpp, dcs):
    rows, gate = [], []
    FIG_DIR.mkdir(parents=True, exist_ok=True); TAB_DIR.mkdir(parents=True, exist_ok=True)

    for (period, sex), g in dcs.groupby(["period", "sex"]):
        year = int(g["year_mid"].iloc[0])
        w_full = wpp[(wpp.year == year) & (wpp.sex == sex)].sort_values("age_start")
        if w_full.empty:
            continue

        # qx comparison on common CLOSED groups (drop open / blank rows)
        m = g.merge(w_full[["age_start", "qx_wpp"]], on="age_start", how="inner")
        m = m[(m["qx"].notna()) & (m["qx"] < 1.0)].sort_values("age_start")
        if m.empty:
            continue
        m["rel_diff_pct"] = (m["qx_wpp"] - m["qx"]).abs() / m["qx"] * 100.0
        band = m[(m.age_start >= WORKING_AGE_LO) & (m.age_start <= WORKING_AGE_HI)]
        qx_mean, qx_max = band["rel_diff_pct"].mean(), band["rel_diff_pct"].max()

        # e0: WPP computed from full table; DCS from published ex (age 0)
        e0_wpp = life_expectancy_at_birth(w_full.age_start, w_full.qx_wpp)
        ex0 = g.loc[g.age_start == 0, "ex"].dropna()
        if len(ex0):
            e0_dcs, e0_src = float(ex0.iloc[0]), "published"
        else:
            gg = g[g.qx.notna()].sort_values("age_start")
            e0_dcs, e0_src = life_expectancy_at_birth(gg.age_start, gg.qx), "computed*"
        de0 = abs(e0_wpp - e0_dcs)

        gate.append({"period": period, "sex": sex, "wpp_year": year,
                     "qx_mean_%": round(qx_mean, 2), "qx_max_%": round(qx_max, 2),
                     "e0_wpp": round(e0_wpp, 1), f"e0_dcs({e0_src})": round(e0_dcs, 1),
                     "abs_de0": round(de0, 2),
                     "qx_pass": qx_mean < QX_TOL_PCT, "e0_pass": de0 < E0_TOL_YEARS,
                     "overall": qx_mean < QX_TOL_PCT and de0 < E0_TOL_YEARS})
        m["period"], m["sex_grp"] = period, sex; rows.append(m)

        plt.figure(figsize=(7, 4.5))
        plt.semilogy(m.age_start, m.qx_wpp, "o-", label="WPP 2024")
        plt.semilogy(m.age_start, m.qx, "s--", label=f"DCS {period}")
        plt.axvspan(WORKING_AGE_LO, WORKING_AGE_HI, alpha=0.08, color="green")
        plt.xlabel("Age"); plt.ylabel("qx (log)"); plt.title(f"WPP vs DCS qx — {sex}, {period}")
        plt.legend(); plt.grid(True, which="both", alpha=0.3); plt.tight_layout()
        plt.savefig(FIG_DIR / f"wpp_dcs_qx_{sex.replace(' ', '')}_{period}.png", dpi=130); plt.close()

    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), pd.DataFrame(gate)


def main():
    wpp, dcs = load_wpp(), load_dcs()
    detail, summary = compare(wpp, dcs)
    if summary.empty:
        print("No comparable cells. Check sex labels, year_mid, and that qx 0-80 are filled.")
        return
    detail.to_csv(TAB_DIR / "wpp_dcs_qx_detail.csv", index=False)
    summary.to_csv(TAB_DIR / "wpp_dcs_summary.csv", index=False)
    pd.set_option("display.width", 130)
    print("\n===============  CROSS-VALIDATION SUMMARY  ===============")
    print(summary.to_string(index=False))
    print(f"\nCriteria: qx mean rel-diff (ages {WORKING_AGE_LO}-{WORKING_AGE_HI}) < {QX_TOL_PCT}%  |  |de0| < {E0_TOL_YEARS} yr")
    print("(* = e0_dcs computed from qx because ex was not supplied)")
    print("Overall:", "CONSISTENT" if summary["overall"].all() else "DISCREPANCY — investigate")
    print("Report as 'cross-checked', not 'verified', until reviewed with supervisor.")


if __name__ == "__main__":
    main()
