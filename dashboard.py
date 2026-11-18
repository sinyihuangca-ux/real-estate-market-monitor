import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

DATA = "data"

# ---------- Page setup ----------
st.set_page_config(
    page_title="Vancouver Housing AI Agent",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Why Did Vancouver Home Values Change? (2025 → 2026)")
st.markdown(
    "Built from **City of Vancouver property data**, the **Bank of Canada Valet API**, "
    "**Google News headlines**, a **Random Forest model** and a **Gemini AI agent**. "
    "Values are BC Assessment values for July 1, 2024 vs July 1, 2025."
)


# ---------- Load our real data (Steps 1–3) ----------
@st.cache_data
def load_data():
    homes = pd.read_csv(f"{DATA}/vancouver_homes_clean.csv")
    homes["value_millions"] = homes["value_2025"] / 1_000_000
    homes["land_share"] = homes["CURRENT_LAND_VALUE_2025"] / homes["value_2025"] * 100
    homes["age"] = 2025 - homes["YEAR_BUILT_2025"]
    homes["zone"] = homes["ZONING_DISTRICT_2025"]
    homes = homes.dropna(subset=["age"])

    rates = pd.read_csv(f"{DATA}/interest_rates.csv", parse_dates=["date"]).sort_values("date")
    news = pd.read_csv(f"{DATA}/news_headlines.csv", parse_dates=["date"])
    monthly = pd.read_csv(f"{DATA}/monthly_summary.csv")
    monthly = monthly[monthly["headlines"] > 0]   # drop the empty last month

    report = None
    if os.path.exists(f"{DATA}/agent_report.csv"):
        report = pd.read_csv(f"{DATA}/agent_report.csv").iloc[0]
    return homes, rates, news, monthly, report


homes, rates, news, monthly, report = load_data()


# ---------- Train the prediction model (Step 3 idea) ----------
FEATURES = ["value_millions", "land_share", "age", "zone", "neighbourhood"]


@st.cache_resource
def train_model(homes):
    X = pd.get_dummies(homes[FEATURES], columns=["zone", "neighbourhood"])
    y = homes["pct_change"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    model_mae = mean_absolute_error(y_test, model.predict(X_test))
    baseline_mae = mean_absolute_error(y_test, np.full(len(y_test), y_train.median()))
    return model, X.columns, model_mae, baseline_mae


model, model_columns, model_mae, baseline_mae = train_model(homes)


# ---------- Sidebar: estimate one home's change ----------
st.sidebar.header("🏠 Estimate a Home's Value Change")
st.sidebar.caption("Pick a home's details. The model estimates its 2025 → 2026 change.")

areas = sorted(homes["neighbourhood"].unique())
pick_area = st.sidebar.selectbox("Neighbourhood", areas, index=areas.index("Kitsilano") if "Kitsilano" in areas else 0)
area_homes = homes[homes["neighbourhood"] == pick_area]
pick_value = st.sidebar.slider("2025 value ($ millions)", 0.5, 10.0, float(round(area_homes["value_millions"].median(), 1)), 0.1)
pick_age = st.sidebar.slider("Building age (years)", 0, 120, int(area_homes["age"].median()))
pick_land = st.sidebar.slider("Land share of value (%)", 10, 100, int(area_homes["land_share"].median()))
pick_zone = area_homes["zone"].mode().iloc[0]   # most common zone in that area

one_home = pd.DataFrame([{
    "value_millions": pick_value, "land_share": pick_land, "age": pick_age,
    "zone": pick_zone, "neighbourhood": pick_area,
}])
one_home = pd.get_dummies(one_home, columns=["zone", "neighbourhood"]).reindex(columns=model_columns, fill_value=0)
est_change = model.predict(one_home)[0]
est_2026 = pick_value * (1 + est_change / 100)

st.sidebar.metric("Estimated change", f"{est_change:+.1f}%")
st.sidebar.metric("Estimated 2026 value", f"${est_2026:,.2f}M", f"{(est_2026 - pick_value) * 1000:+,.0f}K")
st.sidebar.caption(f"Typical error: about ±{model_mae:.1f} % points. Zone used: {pick_zone}.")


# ---------- Top KPI cards ----------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Homes analyzed", f"{len(homes):,}", "City of Vancouver")
col2.metric("Typical value change", f"{homes['pct_change'].median():.1f}%", "2025 → 2026")
col3.metric(
    "BoC policy rate",
    f"{rates['rate'].iloc[-1]:.2f}%",
    f"{rates['rate'].iloc[-1] - rates['rate'].iloc[0]:+.2f} pts in the year",
)
col4.metric(
    "Model error (MAE)",
    f"{model_mae:.2f} pts",
    f"{(1 - model_mae / baseline_mae) * 100:.0f}% better than a simple guess",
)

st.divider()

# ---------- Chart 1: neighbourhoods ----------
st.subheader("📉 Which neighbourhoods changed the most?")
by_area = (
    homes.groupby("neighbourhood")
    .agg(homes=("FOLIO", "count"), median_change=("pct_change", "median"))
    .query("homes >= 50")
    .sort_values("median_change")
    .reset_index()
)
fig1 = go.Figure(go.Bar(
    x=by_area["median_change"], y=by_area["neighbourhood"], orientation="h",
    marker_color=["#C2560E" if v < 0 else "#0F7B6C" for v in by_area["median_change"]],
    customdata=by_area["homes"],
    hovertemplate="%{y}: %{x:.1f}%<br>%{customdata} homes<extra></extra>",
))
fig1.update_layout(height=520, xaxis_title="Median % change", margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig1, width="stretch")
st.caption("Neighbourhood names are approximate labels based on each code's main postal codes and streets.")

# ---------- Chart 2: news vs interest rate ----------
st.subheader("📰 Real estate news vs interest rate (Jul 2024 – Jun 2025)")
fig2 = go.Figure()
fig2.add_trace(go.Bar(x=monthly["month"], y=monthly["headlines"], name="Headlines", marker_color="#F2B48C"))
fig2.add_trace(go.Scatter(
    x=monthly["month"], y=monthly["rate_end_of_month"], name="BoC rate (%)",
    yaxis="y2", line=dict(color="#0F4C5C", width=3), mode="lines+markers",
))
fig2.update_layout(
    height=420,
    yaxis=dict(title="Headlines"),
    yaxis2=dict(title="Rate (%)", overlaying="y", side="right"),
    legend=dict(orientation="h", y=1.1),
    margin=dict(l=10, r=10, t=10, b=10),
)
st.plotly_chart(fig2, width="stretch")
st.caption("The rate fell from 4.75% to 2.75%, yet home values still dropped. That's the puzzle the agent explains below.")

# ---------- Chart 3: price group & age ----------
st.subheader("🏷️ Did expensive or older homes drop more?")
c1, c2 = st.columns(2)
price_groups = pd.qcut(homes["value_millions"], 4, labels=["Cheapest 25%", "Lower-mid", "Upper-mid", "Priciest 25%"])
age_groups = pd.cut(homes["age"], [-1, 10, 30, 60, 200], labels=["0–10 yrs", "11–30 yrs", "31–60 yrs", "60+ yrs"])
for col, groups, title in [(c1, price_groups, "By price"), (c2, age_groups, "By building age")]:
    m = homes.groupby(groups, observed=True)["pct_change"].median()
    f = go.Figure(go.Bar(x=m.index.astype(str), y=m.values, marker_color="#C2560E",
                         hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
    f.update_layout(title=title, height=340, yaxis_title="Median % change", margin=dict(l=10, r=10, t=40, b=10))
    col.plotly_chart(f, width="stretch")

st.divider()

# ---------- Bottom: AI agent report & headlines ----------
col_left, col_right = st.columns([1.3, 1])

with col_left:
    st.subheader("🤖 AI Agent Report")
    if report is None:
        st.warning("No agent report yet. Run agent.py first to create data/agent_report.csv.")
    else:
        st.markdown("**Main reasons:**")
        for reason in str(report["Main_Reasons"]).split(" | "):
            st.markdown(f"- {reason}")
        st.markdown(f"**Why prices fell even though rates were cut:** {report['Rate_Puzzle']}")
        st.markdown(f"**Market story:** {report['News_Summary']}")
        st.markdown(f"**Neighbourhoods:** {report['Neighbourhood_Insight']}")
        st.caption("The news may help explain the change. It does not prove the cause.")

with col_right:
    st.subheader("📱 Realtor Social Media Draft")
    if report is not None:
        st.info(report["Social_Post_Draft"])
    st.download_button(
        label="Download neighbourhood results (CSV)",
        data=by_area.to_csv(index=False).encode("utf-8"),
        file_name="vancouver_neighbourhood_changes.csv",
        mime="text/csv",
    )

st.subheader("🔎 Browse the news headlines")
topics = ["All", "interest_rate", "policy", "supply", "prices", "other"]
pick_topic = st.selectbox("Topic", topics)
shown = news if pick_topic == "All" else news[news["topic"].str.contains(pick_topic, na=False)]
st.dataframe(
    shown.sort_values("date")[["date", "source", "topic", "title"]],
    width="stretch", hide_index=True, height=320,
)
st.caption(f"{len(shown)} headlines shown, from Google News RSS.")