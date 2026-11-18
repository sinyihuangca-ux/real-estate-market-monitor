"""STEP 1: Clean and compare Vancouver home values (2025 -> 2026).

Reads:  data/property-tax-report 2025.csv  and  data/property-tax-report 2026.csv
        (any file in data/ whose name contains "property-tax-report" and the year)
Writes: data/vancouver_homes_clean.csv
        outputs/step1_neighbourhood_change.png
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")  # save charts as images instead of opening windows
import matplotlib.pyplot as plt
import pandas as pd

DATA = "data"
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

# Our own approximate labels: the City only gives a code number
NAMES = {
    1: "West Point Grey", 2: "Kitsilano", 3: "Dunbar", 4: "Arbutus",
    5: "Kerrisdale", 7: "Fairview / South Granville", 8: "Shaughnessy",
    9: "Cambie / Queen Elizabeth", 10: "Marpole (Granville St)", 11: "Oakridge",
    12: "Marpole", 13: "Mount Pleasant", 14: "Grandview-Woodland",
    15: "Kensington-Cedar Cottage", 16: "Sunset", 17: "Victoria-Fraserview",
    18: "Marpole (south)", 19: "Kensington-Cedar Cottage (south)",
    20: "Hastings-Sunrise", 21: "Renfrew (north)", 22: "Renfrew Heights",
    23: "Renfrew-Collingwood", 24: "Killarney", 27: "West End",
}


def find_file(year):
    """Find the property tax file for a year inside data/."""
    matches = [f for f in glob.glob(f"{DATA}/*.csv") if "property-tax-report" in f and str(year) in f]
    if not matches:
        raise FileNotFoundError(f"No property-tax-report file for {year} in {DATA}/")
    return matches[0]


def read_city_csv(path):
    """The City's download uses ';' between columns. Some copies use ','. Handle both."""
    with open(path, encoding="utf-8-sig") as f:
        sep = ";" if ";" in f.readline() else ","
    return pd.read_csv(path, sep=sep, encoding="utf-8-sig", low_memory=False)


def keep_residential_land(df):
    """Same filter as the download: LAND + Residential (safe to repeat)."""
    return df[(df["LEGAL_TYPE"] == "LAND") & (df["ZONING_CLASSIFICATION"] == "Residential")]


def main():
    # 1. Load
    df25 = keep_residential_land(read_city_csv(find_file(2025)))
    df26 = keep_residential_land(read_city_csv(find_file(2026)))
    print(f"2025 rows: {len(df25):,} | 2026 rows: {len(df26):,}")

    # 2. Match the same property in both years (FOLIO = unique property ID)
    cols = ["FOLIO", "STREET_NAME", "PROPERTY_POSTAL_CODE", "ZONING_DISTRICT",
            "YEAR_BUILT", "NEIGHBOURHOOD_CODE",
            "CURRENT_LAND_VALUE", "CURRENT_IMPROVEMENT_VALUE",
            "PREVIOUS_LAND_VALUE", "PREVIOUS_IMPROVEMENT_VALUE"]
    homes = df25[cols].merge(df26[cols], on="FOLIO", suffixes=("_2025", "_2026"))
    print(f"Matched in both years: {len(homes):,}")

    # 3. Total value = land + building, and % change
    homes["value_2024"] = homes["PREVIOUS_LAND_VALUE_2025"] + homes["PREVIOUS_IMPROVEMENT_VALUE_2025"]
    homes["value_2025"] = homes["CURRENT_LAND_VALUE_2025"] + homes["CURRENT_IMPROVEMENT_VALUE_2025"]
    homes["value_2026"] = homes["CURRENT_LAND_VALUE_2026"] + homes["CURRENT_IMPROVEMENT_VALUE_2026"]
    homes["pct_change"] = (homes["value_2026"] / homes["value_2025"] - 1) * 100

    # 4. Clean: no blank or $0 values, no extreme changes (new builds / demolitions)
    before = len(homes)
    homes = homes.dropna(subset=["value_2025", "value_2026"])
    homes = homes[(homes["value_2025"] > 0) & (homes["value_2026"] > 0)]
    homes = homes[homes["pct_change"].between(-50, 50)]
    print(f"Removed: {before - len(homes):,} rows | Clean homes: {len(homes):,}")
    print(f"Typical (median) change: {homes['pct_change'].median():.1f}%")

    # 5. Neighbourhood names
    homes["neighbourhood"] = homes["NEIGHBOURHOOD_CODE_2026"].map(NAMES).fillna("Other")

    # 6. Neighbourhood summary (areas with 50+ homes)
    summary = (homes.groupby("neighbourhood")
               .agg(homes=("FOLIO", "count"), median_change_pct=("pct_change", "median"))
               .query("homes >= 50")
               .sort_values("median_change_pct")
               .round(1))
    print("\n" + summary.to_string())

    # 7. Chart
    colors = ["#C2560E" if v < 0 else "#0F7B6C" for v in summary["median_change_pct"]]
    plt.figure(figsize=(9, 6))
    plt.barh(summary.index, summary["median_change_pct"], color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title("Typical home value change, 2025 → 2026")
    plt.xlabel("% change")
    plt.tight_layout()
    plt.savefig(f"{OUT}/step1_neighbourhood_change.png", dpi=150)
    plt.close()

    # 8. Save
    homes.to_csv(f"{DATA}/vancouver_homes_clean.csv", index=False)
    print(f"\nSaved {DATA}/vancouver_homes_clean.csv and {OUT}/step1_neighbourhood_change.png")


if __name__ == "__main__":
    main()
