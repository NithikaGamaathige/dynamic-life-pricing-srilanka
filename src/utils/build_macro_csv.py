"""Assemble the CBSL macro dataset (2000-2023) for the RL environment.

Three series come from World Bank Open Data files (Sri Lankan national
accounts / CBSL origin); the 364-day Treasury-bill yield is transcribed
from the CBSL Annual Economic Review 2023, Special Statistical Appendix,
Monetary Sector table (364-day primary-market yield, end-year).

Run from repo root (venv active):  python src/utils/build_macro_csv.py
"""
import pandas as pd

def wb_series(path, colname):
    df = pd.read_csv(path, skiprows=4)
    row = df[df["Country Code"] == "LKA"]
    years = [str(y) for y in range(2000, 2024)]
    s = row[years].T.reset_index()
    s.columns = ["year", colname]
    s["year"] = s["year"].astype(int)
    return s

# 364-day T-bill yield, end-year, % p.a. (CBSL AER 2023, Special Statistical Appendix)
TBILL_364D = {
    2000: 18.22, 2001: 13.74, 2002: 9.91, 2003: 7.24, 2004: 7.65, 2005: 10.37,
    2006: 12.96, 2007: 19.96, 2008: 19.12, 2009: 9.33, 2010: 7.55, 2011: 9.31,
    2012: 11.69, 2013: 8.29, 2014: 6.01, 2015: 7.30, 2016: 10.17, 2017: 8.90,
    2018: 11.20, 2019: 8.45, 2020: 5.05, 2021: 8.24, 2022: 29.27, 2023: 12.93,
}

macro = pd.DataFrame({"year": range(2000, 2024)})
macro = macro.merge(wb_series("data/raw/cbsl/worldbank_gdp_growth_LKA.csv",   "gdp_growth_pct"),     on="year", how="left")
macro = macro.merge(wb_series("data/raw/cbsl/worldbank_inflation_LKA.csv",    "ccpi_inflation_pct"), on="year", how="left")
macro = macro.merge(wb_series("data/raw/cbsl/worldbank_exchangerate_LKA.csv", "lkr_per_usd"),        on="year", how="left")
macro["tbill_364d_pct"] = macro["year"].map(TBILL_364D)

macro = macro[["year", "gdp_growth_pct", "ccpi_inflation_pct", "tbill_364d_pct", "lkr_per_usd"]]
out = "data/raw/cbsl/cbsl_macro_annual_2000_2023.csv"
macro.to_csv(out, index=False)
print("Wrote", out, "\n")
print(macro.round(2).to_string(index=False))
