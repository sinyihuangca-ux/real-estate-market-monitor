import pandas as pd 
 
 
def analyze_property_tax_baseline(): 
    """Load City of Vancouver property tax reports and compute regional land value shifts.""" 
    print("Loading City of Vancouver Open Data (2025 & 2026)...") 
 
    try: 
        df_2025 = pd.read_csv("data/property-tax-report 2025.csv", low_memory=False) 
        df_2026 = pd.read_csv("data/property-tax-report 2026.csv", low_memory=False) 
    except FileNotFoundError as e: 
        print(f"Missing CSV files: {e}. Please place them in the 'data/' directory.") 
        return
 
    # Filter for Residential Land properties 
    cond_25 = (df_2025["LEGAL_TYPE"] == "LAND") & ( 
        df_2025["ZONING_CLASSIFICATION"] == "Residential" 
    ) 
    cond_26 = (df_2026["LEGAL_TYPE"] == "LAND") & ( 
        df_2026["ZONING_CLASSIFICATION"] == "Residential" 
    ) 
 
    df_25_res = df_2025[cond_25][ 
        ["PID", "NEIGHBOURHOOD_CODE", "CURRENT_LAND_VALUE"] 
    ].rename(columns={"CURRENT_LAND_VALUE": "VALUE_2025"}) 
    df_26_res = df_2026[cond_26][ 
        ["PID", "NEIGHBOURHOOD_CODE", "CURRENT_LAND_VALUE"] 
    ].rename(columns={"CURRENT_LAND_VALUE": "VALUE_2026"}) 
 
    # Merge datasets on PID and Neighbourhood 
    merged = pd.merge( 
        df_25_res, df_26_res, on=["PID", "NEIGHBOURHOOD_CODE"] 
    ).dropna() 
    merged["PCT_CHANGE"] = ( 
        (merged["VALUE_2026"] - merged["VALUE_2025"]) / merged["VALUE_2025"] 
    ) * 100

     
 
    # Aggregate by neighbourhood 
    summary = ( 
        merged.groupby("NEIGHBOURHOOD_CODE")["PCT_CHANGE"] 
        .agg(["count", "mean", "median"]) 
        .reset_index() 
    ) 
    summary = summary.sort_values(by="median", ascending=False) 
 
    print("\n=== Top Neighbourhood Land Value Valuation Shifts (2025 to 2026) ===") 
    print(summary.head(10).to_string(index=False)) 
 
 
    if __name__ == "__main__": 
        analyze_property_tax_baseline()