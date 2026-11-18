import pandas as pd


def analyze_property_tax_baseline():
    """Use the clean Step 1 data to compare neighbourhood value changes (2025 to 2026)."""
    print("Loading clean Vancouver homes data (from Step 1)...")

    try:
        homes = pd.read_csv("data/vancouver_homes_clean.csv")
    except FileNotFoundError as e:
        print(f"Missing file: {e}. Please put vancouver_homes_clean.csv in the 'data/' folder.")
        return

    # The clean file is already filtered (LAND + Residential), matched by FOLIO,
    # and cleaned (no $0 values, no extreme changes). So no filtering or merging needed.

    # Land-only change (same idea as the old code)
    homes["LAND_PCT_CHANGE"] = (
        (homes["CURRENT_LAND_VALUE_2026"] - homes["CURRENT_LAND_VALUE_2025"])
        / homes["CURRENT_LAND_VALUE_2025"]
    ) * 100

    # Aggregate by neighbourhood (with names instead of codes)
    summary = (
        homes.groupby("neighbourhood")
        .agg(
            homes=("FOLIO", "count"),
            median_total_change=("pct_change", "median"),
            median_land_change=("LAND_PCT_CHANGE", "median"),
        )
        .query("homes >= 50")          # skip tiny areas
        .round(1)
        .reset_index()
        .sort_values(by="median_total_change", ascending=False)
    )

    print("\n=== Neighbourhood Value Changes (2025 to 2026) ===")
    print(summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    analyze_property_tax_baseline()