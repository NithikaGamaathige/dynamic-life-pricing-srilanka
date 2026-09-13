"""
Exhibit A - Magnitude: all-cause mortality broke trend in 2021 (Sri Lanka).

Basis: ALL-CAUSE registered deaths (DCS) over DCS mid-year population.
This is the honest, model-free magnitude of the within-cycle shock.

Run from the repository root:
    python src/motivation/exhibit_a_magnitude.py

Inputs
    data/processed/motivation_annual_2015_2021.csv   (you built this from the DCS files)
Outputs
    results/motivation/exhibit_a_cdr.csv             (year, deaths, pop, CDR, fitted trend)
    results/motivation/exhibit_a_cdr.png             (CDR line with 2021 break marked)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # no display needed; write PNG straight to disk
import matplotlib.pyplot as plt

IN_CSV   = "data/processed/motivation_annual_2015_2021.csv"
IN_XLSX  = "data/processed/motivation_annual_2015_2021.xlsx"
OUT_DIR  = "results/motivation"
FIT_YEARS = list(range(2015, 2020))   # 2015-2019: the pre-pandemic trend window


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    if os.path.exists(IN_CSV):
        df = pd.read_csv(IN_CSV)
    elif os.path.exists(IN_XLSX):
        df = pd.read_excel(IN_XLSX)          # needs openpyxl
    else:
        raise FileNotFoundError(f"Put your built file at {IN_CSV} or {IN_XLSX}")
    df = df.sort_values("year").reset_index(drop=True)
        # Force the numeric columns to numbers (some xlsx files load them as text)
        # Force numeric columns to numbers, stripping any comma separators (e.g. "132,011")
    for col in ["year", "deaths", "midyear_pop_000"]:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(",", "", regex=False)
        )

    # --- Crude death rate.  Population is in THOUSANDS, so deaths / pop_000
    #     already gives deaths per 1,000 (the thousands cancel). ---
    df["cdr"] = df["deaths"] / df["midyear_pop_000"]

    # --- Fit a straight line to the 2015-2019 CDR and extend it across all years.
    #     This is what a naive "continue the trend" expectation would have predicted. ---
    fit = df[df["year"].isin(FIT_YEARS)]
    slope, intercept = np.polyfit(fit["year"], fit["cdr"], 1)
    df["cdr_trend_fit"] = slope * df["year"] + intercept

    # --- Headline numbers ---
    cdr = df.set_index("year")["cdr"]
    fitv = df.set_index("year")["cdr_trend_fit"]
    pop = df.set_index("year")["midyear_pop_000"]

    theta_trend = cdr[2021] / fitv[2021]          # actual vs trend-projected
    theta_2019  = cdr[2021] / cdr[2019]           # actual vs pre-pandemic year
    yoy         = cdr[2021] / cdr[2020] - 1        # 2020 -> 2021 jump
    exp_deaths_2021 = fitv[2021] * pop[2021]       # trend-expected all-cause deaths
    excess_2021     = df.set_index("year")["deaths"][2021] - exp_deaths_2021

    # --- Save the table ---
    out_csv = os.path.join(OUT_DIR, "exhibit_a_cdr.csv")
    df[["year", "deaths", "midyear_pop_000", "cdr", "cdr_trend_fit"]].to_csv(out_csv, index=False)

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["year"], df["cdr"], "o-", color="tab:blue", label="Crude death rate (all-cause)")
    ax.plot(df["year"], df["cdr_trend_fit"], "--", color="grey", label="2015-2019 trend, extended")
    ax.plot(2021, cdr[2021], "D", color="tab:red", markersize=11, label="2021 (shock year)")
    ax.annotate(f"+{yoy*100:.1f}% vs 2020",
                xy=(2021, cdr[2021]), xytext=(2018.4, cdr[2021] + 0.15),
                fontsize=9, color="tab:red")
    ax.set_xlabel("Year"); ax.set_ylabel("Deaths per 1,000")
    ax.set_title("Sri Lanka crude death rate: 2021 breaks the pre-pandemic trend")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, "exhibit_a_cdr.png")
    fig.savefig(out_png, dpi=150)

    # --- Report ---
    print("=== Exhibit A - magnitude (all-cause) ===")
    print(df[["year", "deaths", "midyear_pop_000", "cdr", "cdr_trend_fit"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nCDR 2019={cdr[2019]:.3f}  2020={cdr[2020]:.3f}  2021={cdr[2021]:.3f}")
    print(f"2020->2021 jump          : +{yoy*100:.1f}%")
    print(f"2021 vs 2019             : +{(cdr[2021]/cdr[2019]-1)*100:.1f}%")
    print(f"trend-projected CDR 2021 : {fitv[2021]:.3f}")
    print(f"theta (vs trend)         : {theta_trend:.3f}")
    print(f"theta (vs 2019)          : {theta_2019:.3f}")
    print(f"trend-expected deaths 2021: {exp_deaths_2021:,.0f}")
    print(f"all-cause excess over trend: {excess_2021:,.0f}")
    print(f"\nwrote {out_csv}\nwrote {out_png}")


if __name__ == "__main__":
    main()
