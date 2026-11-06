"""
B1 -- the shared calibration engine for the historical stress scenarios (Phase 4).

    python src/stress_tests/theta_engine.py        (from the repository root; about 10 seconds)

Rule (protocol A5-a, m-form fixed at B1 on 6 Nov 2026). For calendar year y the book (Male 40/20,
issued 1 Jan 2019) is aged a = 40 + (y - 2019). Over the national band a - 5 .. a + 5 (the same
11 single ages as the agent's national signal, env protocol §7 / B2):

    theta_pop(y) = sum_band D_WPP(x, y)  /  sum_band P_WPP(x, y) * m_central(x, y)

    D_WPP, P_WPP   WPP 2024 male deaths and mid-year population (data/raw/un_wpp/)
    m_central      the frozen basis central rate, m_jump(x) * exp(b(x) (k_central(y) - k_2018)),
                   recovered from the frozen mortality.q_pop_at as -log(1 - q) (not re-coded)

Observed deaths over mid-year population is a central rate m, and the basis jump-off is defined
the same way (m = deaths / population in 2018), so theta_pop(2018) = 1 exactly. The q-form
deaths / (P * q) is also reported (column theta_q_form): it is about 0.15% higher at these ages,
because m / q ~ 1 + m / 2. The environment applies theta to q; the difference from applying it to m
is about (theta - 1) m / 2, below 0.02% here.

DCS cross-check (reported, not used): all-age, both-sex registered deaths (counts) against a
linear trend fitted on 2015-2019 (the Exhibit A window; Exhibit A itself used the crude death rate).
2015-2021 from results/motivation/exhibit_a_cdr.csv; 2022-2023 from the DCS 2019-2025 workbook
(provisional, marked * by DCS).

Outputs:
    results/tables/p4_theta_pop.csv
    results/figures/p4_theta_pop.png

Checks (all must pass):
    1. jump-off: theta_pop(2018) = 1 to 1e-12 (and the q-form is above 1, as m / q > 1)
    2. same expected deaths as the environment: with 2018 exposures, sum P * q_central equals the
       frozen mortality.national_expected for every band 2019-2023, and gives 4,046 for 2019
    3. a hand calculation for 2021 (explicit loop over ages) equals the engine's value
    4. the DCS workbook's 2019-2021 deaths equal the Exhibit A table (same vintage)
Reported, not a criterion: direction against Exhibit A (2020 below trend, 2021 above).

Protocol: docs/stress_test_protocol.md §5 (A5-a) and the B1 step note.
"""

import csv
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "baseline"))
sys.path.insert(0, str(REPO_ROOT / "src" / "environment"))
import mortality as M                                   # frozen environment module (read only)
from mortality_input import load_k_model                # frozen Phase 2 loader (read only)

SEX = "Male"
ENTRY_AGE, ISSUE_YEAR = 40, 2019
YEARS = list(range(2018, 2024))                         # 2018 = jump-off check; 2019-2023 = data
WPP_DIR = REPO_ROOT / "data" / "raw" / "un_wpp"
DEATHS_CSV = WPP_DIR / "deaths_single_age_sri_lanka_2000_2023.csv"
POP_CSV = WPP_DIR / "population_single_age_sri_lanka_2000_2023.csv"
EXHIBIT_A = REPO_ROOT / "results" / "motivation" / "exhibit_a_cdr.csv"
DCS_XLSX = REPO_ROOT / "data" / "raw" / "dcs" / "NumberofBirthsDeathsMarriagesDistrict2019-2025.xlsx"
OUT_CSV = REPO_ROOT / "results" / "tables" / "p4_theta_pop.csv"
OUT_PNG = REPO_ROOT / "results" / "figures" / "p4_theta_pop.png"
TREND_YEARS = (2015, 2019)


# ------------------------------------------------------------------------------------- data
def read_wpp(path, sex=SEX):
    """{(year, age): value} for one sex, single ages 0-99 (100 = open interval, not needed)."""
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["Sex"] == sex and int(r["AgeStart"]) < 100:
                out[(int(r["Time"]), int(r["AgeStart"]))] = float(r["Value"])
    return out


def book_age(year):
    return ENTRY_AGE + (year - ISSUE_YEAR)


def dk_central(K, year):
    """k_central(year) - k_2018 on the frozen adopted path (0 in the jump-off year)."""
    if year == 2018:
        return 0.0
    return float(K["k_central"][list(K["years"]).index(year)] - K["k_2018"])


# ----------------------------------------------------------------------------------- engine
def theta_row(K, D, P, year):
    age = book_age(year)
    band = M.national_band(age)
    dk = dk_central(K, year)
    q = M.q_pop_at(K, band, dk)                 # frozen basis q
    m = -np.log1p(-q)                           # back to the central rate m
    deaths = np.array([D[(year, x)] for x in band])
    pop = np.array([P[(year, x)] for x in band])
    exp_m = float(np.sum(pop * m))
    exp_q = float(np.sum(pop * q))
    return {"year": year, "book_age": age, "band": f"{band[0]}-{band[-1]}",
            "deaths_wpp": float(deaths.sum()), "population_wpp": float(pop.sum()),
            "expected_deaths_m": exp_m, "theta_pop": float(deaths.sum()) / exp_m,
            "theta_q_form": float(deaths.sum()) / exp_q}


def dcs_deaths():
    """All-age registered deaths: 2015-2021 from Exhibit A, 2022-2023 from the DCS workbook."""
    out = {}
    with open(EXHIBIT_A, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[int(r["year"])] = float(r["deaths"])
    book = read_dcs_workbook()
    for y in (2022, 2023):
        out[y] = book[y]
    return out, book


def read_dcs_workbook():
    """{year: deaths} for the ' Sri lanka' row of every sheet (year header row, then labels)."""
    import openpyxl
    wb = openpyxl.load_workbook(DCS_XLSX, read_only=True, data_only=True)
    out = {}
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(values_only=True))
        hdr = next(i for i, r in enumerate(rows) if r and str(r[0]).strip() == "Districts")
        years, labels = rows[hdr], rows[hdr + 1]
        total = next(r for r in rows if r and isinstance(r[0], str) and r[0].strip().lower() == "sri lanka")
        current = None
        for j in range(1, len(years)):
            if years[j] is not None:
                current = int(str(years[j]).replace("*", "").strip())
            if labels[j] is not None and str(labels[j]).strip().startswith("Deaths"):
                out[current] = float(total[j])
    wb.close()
    return out


# ----------------------------------------------------------------------------------- checks
def check_jump_off(row18):
    assert abs(row18["theta_pop"] - 1.0) < 1e-12, f"theta_pop(2018) = {row18['theta_pop']!r}, not 1"
    assert row18["theta_q_form"] > 1.0, "q-form should exceed 1 in 2018 (m / q > 1)"


def check_env_expected(K, P):
    """Sum P_2018 * q_central over the band = frozen national_expected, every year 2019-2023."""
    pop18 = M.national_population(SEX, 2018)
    worst = 0.0
    for y in range(2019, 2024):
        band = M.national_band(book_age(y))
        mine = float(np.sum(np.array([P[(2018, x)] for x in band]) * M.q_pop_at(K, band, dk_central(K, y))))
        env = M.national_expected(K, pop18, book_age(y), dk_central(K, y))
        worst = max(worst, abs(mine - env) / env)
    assert worst < 1e-12, f"expected deaths differ from the environment by {worst:.2e} (relative)"
    e19 = M.national_expected(K, pop18, book_age(2019), dk_central(K, 2019))
    assert round(e19) == 4046, f"2019 expected national deaths {e19:.1f}, environment B2 note says 4,046"
    return worst, e19


def check_hand_2021(K, D, P, engine_value):
    """Explicit loop, written out without arrays."""
    year, num, den = 2021, 0.0, 0.0
    dk = dk_central(K, year)
    for x in range(book_age(year) - 5, book_age(year) + 6):
        m = K["m_jump"][x] * math.exp(K["b"][x] * dk)      # the basis formula, by hand
        num += D[(year, x)]
        den += P[(year, x)] * m
    hand = num / den
    assert abs(hand - engine_value) < 1e-12, f"hand {hand!r} vs engine {engine_value!r}"
    return hand


def check_dcs_vintage(book):
    exhibit = {}
    with open(EXHIBIT_A, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            exhibit[int(r["year"])] = float(r["deaths"])
    for y in (2019, 2020, 2021):
        assert book[y] == exhibit[y], f"DCS workbook {y}: {book[y]} vs Exhibit A {exhibit[y]}"


# ------------------------------------------------------------------------------------ output
def write_csv(rows):
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    cols = ["year", "book_age", "band", "deaths_wpp", "population_wpp", "expected_deaths_m",
            "theta_pop", "theta_q_form", "dcs_deaths", "dcs_trend", "dcs_ratio"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] if isinstance(r[c], str) else repr(r[c]) for c in cols])


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    yrs = [r["year"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.axhline(1.0, color="0.6", lw=1)
    ax.plot(yrs, [r["theta_pop"] for r in rows], "o-", color="#3D3896",
            label="WPP male, book age ± 5, vs central basis (θ_pop, A5-a)")
    ax.plot(yrs, [r["dcs_ratio"] for r in rows], "s--", color="#B26A00",
            label="DCS registered deaths, all ages, vs 2015–19 trend (cross-check)")
    for r in rows:
        ax.annotate(f"{r['theta_pop']:.3f}", (r["year"], r["theta_pop"]), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=8, color="#3D3896")
    ax.set_xticks(yrs)
    ax.set_xticklabels([f"{r['year']}\nage {r['book_age']}" for r in rows], fontsize=8)
    ax.set_ylabel("Multiplier against the basis / trend")
    ax.set_title("Phase 4 B1: population shock by calendar year at the book's ages", fontsize=10)
    ax.set_ylim(0.80, 1.17)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150, metadata={"Software": None})
    plt.close(fig)


def main():
    K = load_k_model(SEX, "adopted")
    D, P = read_wpp(DEATHS_CSV), read_wpp(POP_CSV)
    rows = [theta_row(K, D, P, y) for y in YEARS]

    deaths, book = dcs_deaths()
    slope, icept = np.polyfit(np.arange(TREND_YEARS[0], TREND_YEARS[1] + 1),
                              [deaths[y] for y in range(TREND_YEARS[0], TREND_YEARS[1] + 1)], 1)
    for r in rows:
        trend = float(slope * r["year"] + icept)
        r["dcs_deaths"], r["dcs_trend"], r["dcs_ratio"] = deaths[r["year"]], trend, deaths[r["year"]] / trend

    check_jump_off(rows[0])
    gap, e19 = check_env_expected(K, P)
    hand = check_hand_2021(K, D, P, rows[YEARS.index(2021)]["theta_pop"])
    check_dcs_vintage(book)

    write_csv(rows)
    plot(rows)

    print("B1 theta engine (m-form, WPP male, book age +/- 5, central adopted basis):")
    print(f"  {'year':>4} {'age':>3} {'band':>6} {'deaths':>8} {'expected':>9} {'theta_pop':>9} "
          f"{'q-form':>7} {'DCS ratio':>9}")
    for r in rows:
        print(f"  {r['year']:>4} {r['book_age']:>3} {r['band']:>6} {r['deaths_wpp']:>8,.0f} "
              f"{r['expected_deaths_m']:>9,.1f} {r['theta_pop']:>9.4f} {r['theta_q_form']:>7.4f} "
              f"{r['dcs_ratio']:>9.4f}")
    print(f"  check 1: theta_pop(2018) = 1 to 1e-12 (q-form {rows[0]['theta_q_form']:.5f}, the m/q effect)")
    print(f"  check 2: expected deaths with 2018 exposures = frozen national_expected (max gap {gap:.1e}); "
          f"2019 = {e19:,.0f}")
    print(f"  check 3: hand calculation 2021 = {hand:.10f} (equals the engine)")
    print("  check 4: DCS workbook 2019-2021 deaths equal the Exhibit A table")
    r20, r21 = rows[YEARS.index(2020)], rows[YEARS.index(2021)]
    print(f"  reported: direction vs Exhibit A -- 2020 DCS ratio {r20['dcs_ratio']:.3f} (below trend: "
          f"{r20['dcs_ratio'] < 1}), 2021 {r21['dcs_ratio']:.3f} (above: {r21['dcs_ratio'] > 1})")
    print(f"  wrote {OUT_CSV.relative_to(REPO_ROOT)} and {OUT_PNG.relative_to(REPO_ROOT)}")
    print("B1 theta engine: PASS")


if __name__ == "__main__":
    main()
