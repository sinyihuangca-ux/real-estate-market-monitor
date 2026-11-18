"""STEP 3: Predict how much a home's value changed (2025 -> 2026).

Reads:  data/vancouver_homes_clean.csv  (from step1_clean_data.py)
Writes: data/model_results.csv
        outputs/step3_groups.png, outputs/step3_model_vs_guess.png, outputs/step3_importance.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

DATA = "data"
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

FEATURES = ["value_millions", "land_share", "age", "last_year_change", "zone", "neighbourhood"]


def build_features(homes):
    """Clues (features) the model uses for each home."""
    homes = homes[homes["value_2024"] > 0].copy()
    homes["value_millions"] = homes["value_2025"] / 1_000_000
    homes["land_share"] = homes["CURRENT_LAND_VALUE_2025"] / homes["value_2025"] * 100
    homes["age"] = 2025 - homes["YEAR_BUILT_2025"]
    homes["last_year_change"] = (homes["value_2025"] / homes["value_2024"] - 1) * 100
    homes["zone"] = homes["ZONING_DISTRICT_2025"]
    homes["neighbourhood"] = homes["NEIGHBOURHOOD_CODE_2025"].astype(str)
    homes = homes.dropna(subset=["age"])
    homes = homes[homes["last_year_change"].between(-50, 50)]
    return homes


def main():
    homes = build_features(pd.read_csv(f"{DATA}/vancouver_homes_clean.csv"))
    print(f"Homes ready for the model: {len(homes):,}")

    # 1. Look before we model: groups by price and age
    homes["price_group"] = pd.qcut(homes["value_millions"], 4,
                                   labels=["Cheapest 25%", "Lower-mid", "Upper-mid", "Priciest 25%"])
    homes["age_group"] = pd.cut(homes["age"], [-1, 10, 30, 60, 200],
                                labels=["0–10 yrs", "11–30 yrs", "31–60 yrs", "60+ yrs"])
    homes["land_group"] = pd.qcut(homes["land_share"], 4,
                                  labels=["Low land %", "Mid-low", "Mid-high", "High land %"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, col, title in zip(axes, ["price_group", "age_group", "land_group"],
                              ["By price", "By building age", "By land share"]):
        m = homes.groupby(col, observed=True)["pct_change"].median()
        ax.bar(m.index.astype(str), m.values, color="#C2560E")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)
        ax.axhline(0, color="black", linewidth=0.8)
    axes[0].set_ylabel("Median % change")
    plt.tight_layout()
    plt.savefig(f"{OUT}/step3_groups.png", dpi=150)
    plt.close()

    # 2. Split: 80% train / 20% test
    X = pd.get_dummies(homes[FEATURES], columns=["zone", "neighbourhood"])
    y = homes["pct_change"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Baseline: guess the typical change for every home
    baseline_mae = mean_absolute_error(y_test, np.full(len(y_test), y_train.median()))
    print(f"Baseline MAE (simple guess {y_train.median():.1f}%): {baseline_mae:.2f}")

    # 4. Random Forest
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    model_mae = mean_absolute_error(y_test, model.predict(X_test))
    print(f"Random Forest MAE: {model_mae:.2f}  ({(1 - model_mae / baseline_mae) * 100:.0f}% better)")

    plt.figure(figsize=(6, 4))
    plt.bar(["Simple guess", "Random Forest"], [baseline_mae, model_mae], color=["#B8C4C8", "#0F4C5C"])
    for i, v in enumerate([baseline_mae, model_mae]):
        plt.text(i, v + 0.05, f"{v:.2f}", ha="center")
    plt.ylabel("MAE (% points off) – lower is better")
    plt.title("How far off is each prediction?")
    plt.tight_layout()
    plt.savefig(f"{OUT}/step3_model_vs_guess.png", dpi=150)
    plt.close()

    # 5. Feature importance (zone and neighbourhood columns added up)
    imp = pd.Series(model.feature_importances_, index=X.columns)
    group = imp.index.to_series().str.replace(r"^(zone|neighbourhood)_.*", r"\1", regex=True)
    imp = imp.groupby(group).sum().sort_values()
    print("\nFeature importance:\n" + imp.sort_values(ascending=False).round(3).to_string())
    plt.figure(figsize=(7, 4))
    plt.barh(imp.index, imp.values, color="#0F4C5C")
    plt.title("What the model relied on most")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"{OUT}/step3_importance.png", dpi=150)
    plt.close()

    # 6. Save results for the agent
    pg, ag = homes["price_group"], homes["age_group"]
    results = pd.DataFrame({
        "item": ["homes_analyzed", "median_change_pct", "baseline_mae", "model_mae",
                 "priciest_25pct_change", "cheapest_25pct_change",
                 "oldest_homes_change", "newest_homes_change"],
        "value": [len(homes), homes["pct_change"].median(), baseline_mae, model_mae,
                  homes.loc[pg == "Priciest 25%", "pct_change"].median(),
                  homes.loc[pg == "Cheapest 25%", "pct_change"].median(),
                  homes.loc[ag == "60+ yrs", "pct_change"].median(),
                  homes.loc[ag == "0–10 yrs", "pct_change"].median()],
    })
    results["value"] = results["value"].round(2)
    results.to_csv(f"{DATA}/model_results.csv", index=False)
    print(f"\n{results.to_string(index=False)}\n\nSaved {DATA}/model_results.csv and charts in {OUT}/")


if __name__ == "__main__":
    main()
