import pandas as pd
df = pd.read_csv("data/raw/cbsl/worldbank_gdp_growth_LKA.csv", skiprows=4)
row = df[df["Country Code"] == "LKA"]
years = [str(y) for y in range(2000, 2024)]
gdp = row[years].T.reset_index()
gdp.columns = ["year", "gdp_growth_pct"]
gdp["year"] = gdp["year"].astype(int)
print(gdp.to_string(index=False))
