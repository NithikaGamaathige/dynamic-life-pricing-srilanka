"""
Exhibit B - Speed: the 2021 shock was compressed into ~one quarter (Sri Lanka).

Basis: CONFIRMED COVID-19 deaths (OWID, mirroring Ministry of Health reports).
Confirmed deaths are a LOWER BOUND on the true all-cause change - never mix this
series with the all-cause DCS series in Exhibit A.

Note on resolution: OWID now stores this series at WEEKLY resolution (a whole
week's deaths land on one date). So we work in weeks/months, NOT days. For any
"per day" statement use the WHO-Epidemiology Unit sitrep (216 deaths on 30 Aug).

Run from the repository root:
    python src/motivation/exhibit_b_speed.py

Inputs
    data/raw/owid/new_deaths.csv                     (OWID, unmodified)
    data/raw/epid_unit/sitrep_peak_anchor.csv        (keyed from the 30 Sep sitrep)
Outputs
    results/motivation/exhibit_b_weekly.csv
    results/motivation/exhibit_b_monthly.csv
    results/motivation/exhibit_b_annual.csv
    results/motivation/exhibit_b_monthly.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OWID_PATH   = "data/raw/owid/new_deaths.csv"
ANCHOR_PATH = "data/raw/epid_unit/sitrep_peak_anchor.csv"
OUT_DIR     = "results/motivation"
COUNTRY     = "Sri Lanka"
TOL         = 10          # tolerance (deaths) for the sitrep cross-check


def load_daily():
    df = pd.read_csv(OWID_PATH, usecols=["date", COUNTRY], parse_dates=["date"])
    df = df.rename(columns={COUNTRY: "deaths"}).sort_values("date")
    df["deaths"] = df["deaths"].fillna(0)
    return df


def cross_check(weekly, anchor_path):
    """Compare OWID weekly sums to 7-day increments of the sitrep cumulative column.
    Only the clean 7-day windows are compared (the sitrep's first span, 21-29 Aug,
    is 9 days, so it is reported but not asserted)."""
    if not os.path.exists(anchor_path):
        print("  (no sitrep anchor file found - skipping cross-check)")
        return
    a = pd.read_csv(anchor_path, parse_dates=["week_end_date"]).sort_values("week_end_date")
    a["increment"] = a["cumulative_deaths"].diff()
    a["gap_days"] = a["week_end_date"].diff().dt.days
    wk = weekly.set_index("week_end")["deaths"]
    print("  sitrep vs OWID weekly (clean 7-day windows):")
    ok = True
    for _, r in a.dropna().iterrows():
        d = r["week_end_date"]
        if r["gap_days"] != 7:
            print(f"    {d.date()}  sitrep {int(r['increment']):>5} (span {int(r['gap_days'])}d, not asserted)")
            continue
        owid_val = wk.get(pd.Timestamp(d), np.nan)
        match = abs(owid_val - r["increment"]) <= TOL if not np.isnan(owid_val) else False
        ok = ok and match
        flag = "PASS" if match else "CHECK"
        print(f"    {d.date()}  sitrep {int(r['increment']):>5}  OWID {owid_val:>6.0f}  [{flag}]")
    print(f"  cross-check verdict: {'PASS' if ok else 'REVIEW - vintages may differ'}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_daily()

    d21 = df[(df.date >= "2021-01-01") & (df.date <= "2021-12-31")].copy()
    total_2021 = int(d21.deaths.sum())
    total_2020 = int(df[(df.date >= "2020-01-01") & (df.date <= "2020-12-31")].deaths.sum())

    # --- Weekly: the OWID value is stamped on the week-ending date (Sunday) ---
    weekly = (d21.assign(week_end=d21.date)
                 .groupby("week_end", as_index=False)["deaths"].sum())
    weekly = weekly[weekly.deaths > 0].reset_index(drop=True)
    peak = weekly.loc[weekly.deaths.idxmax()]

    # --- Monthly ---
    d21["month"] = d21.date.dt.to_period("M").astype(str)
    monthly = d21.groupby("month", as_index=False)["deaths"].sum()

    aug_oct = d21[(d21.date >= "2021-08-01") & (d21.date <= "2021-10-31")].deaths.sum()
    share = aug_oct / total_2021

    # --- Save tables ---
    weekly.to_csv(os.path.join(OUT_DIR, "exhibit_b_weekly.csv"), index=False)
    monthly.to_csv(os.path.join(OUT_DIR, "exhibit_b_monthly.csv"), index=False)
    pd.DataFrame({"year": [2020, 2021],
                  "confirmed_covid_deaths": [total_2020, total_2021]}
                 ).to_csv(os.path.join(OUT_DIR, "exhibit_b_annual.csv"), index=False)

    # --- Plot monthly bars ---
    order = [f"2021-{m:02d}" for m in range(1, 13)]
    mon = monthly.set_index("month").reindex(order).fillna(0)
    labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, mon["deaths"], color="tab:red", alpha=0.8)
    ax.set_ylabel("Confirmed COVID deaths"); ax.set_xlabel("Month (2021)")
    ax.set_title("Sri Lanka monthly confirmed COVID-19 deaths, 2021 (OWID / MoH)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "exhibit_b_monthly.png"), dpi=150)

    # --- Report ---
    print("=== Exhibit B - speed (confirmed COVID, a floor) ===")
    print(f"2020 confirmed COVID deaths : {total_2020:,}   (near-zero -> Exhibit C)")
    print(f"2021 confirmed COVID deaths : {total_2021:,}")
    print(f"peak week ending {peak.week_end.date()} : {int(peak.deaths):,} deaths")
    print(f"Aug-Oct 2021 share of year  : {share*100:.1f}%")
    print("\nMonthly 2021:")
    print(mon["deaths"].astype(int).to_string())
    print("\nSitrep cross-check:")
    cross_check(weekly, ANCHOR_PATH)
    print(f"\nwrote {OUT_DIR}/exhibit_b_weekly.csv, exhibit_b_monthly.csv, "
          f"exhibit_b_annual.csv, exhibit_b_monthly.png")


if __name__ == "__main__":
    main()
