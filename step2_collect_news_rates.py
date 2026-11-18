"""STEP 2: Collect news headlines and interest rates (the API part).

Time window: July 1, 2024 -> July 1, 2025
(the year between the 2025 and 2026 BC Assessment valuation dates)

Reads:  the internet (Bank of Canada Valet API + Google News RSS)
Writes: data/interest_rates.csv, data/news_headlines.csv, data/monthly_summary.csv
        outputs/step2_rate.png, outputs/step2_news_vs_rate.png
"""
import os
import time
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests

DATA = "data"
OUT = "outputs"
START, END = "2024-07-01", "2025-07-01"
os.makedirs(DATA, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

SEARCHES = [
    "Vancouver housing market",
    "Vancouver real estate prices",
    "BC housing policy",
    "Bank of Canada interest rate housing",
]

TOPICS = {
    "interest_rate": ["rate", "bank of canada", "mortgage", "boc"],
    "policy": ["tax", "rule", "policy", "government", "zoning", "ban", "bylaw", "foreign"],
    "supply": ["construction", "build", "housing starts", "condo", "presale", "development", "listings"],
    "prices": ["price", "prices", "drop", "fall", "decline", "rise", "benchmark", "sales"],
}


def get_rates():
    """Bank of Canada Valet API, series V39079 = policy (overnight) rate."""
    url = f"https://www.bankofcanada.ca/valet/observations/V39079/json?start_date={START}&end_date={END}"
    data = requests.get(url, timeout=30).json()
    rates = pd.DataFrame({
        "date": [obs["d"] for obs in data["observations"]],
        "rate": [float(obs["V39079"]["v"]) for obs in data["observations"]],
    })
    rates["date"] = pd.to_datetime(rates["date"])
    return rates


def get_news(search, after, before):
    """Google News RSS search for one month."""
    params = {"q": f"{search} after:{after} before:{before}", "hl": "en-CA", "gl": "CA", "ceid": "CA:en"}
    try:
        r = requests.get("https://news.google.com/rss/search", params=params, timeout=30,
                         headers={"User-Agent": "Mozilla/5.0 (student project)"})
        root = ET.fromstring(r.content)
    except Exception as e:
        print(f"  problem with '{search}' {after}: {e}")
        return []
    return [{
        "search": search,
        "title": item.findtext("title"),
        "link": item.findtext("link"),
        "published": item.findtext("pubDate"),
        "source": item.findtext("source"),
    } for item in root.iter("item")]


def collect_all_news():
    months = pd.date_range(START, END, freq="MS")
    rows = []
    for i in range(len(months) - 1):
        after, before = months[i].strftime("%Y-%m-%d"), months[i + 1].strftime("%Y-%m-%d")
        for s in SEARCHES:
            rows += get_news(s, after, before)
            time.sleep(1)  # be polite: wait 1 second between requests
        print(f"  {months[i]:%b %Y} -> total so far: {len(rows)}")
    return pd.DataFrame(rows)


def tag(title):
    t = title.lower()
    found = [name for name, words in TOPICS.items() if any(w in t for w in words)]
    return ", ".join(found) if found else "other"


def main():
    # 1. Interest rates (API)
    print("Getting Bank of Canada rates...")
    rates = get_rates()
    print(f"  {len(rates)} records | {rates['rate'].iloc[0]}% -> {rates['rate'].iloc[-1]}%")

    # 2. News (RSS), month by month
    print("Collecting news (about 1-2 minutes)...")
    news = collect_all_news()

    # 3. Clean news
    news["date"] = pd.to_datetime(news["published"], errors="coerce", utc=True).dt.tz_localize(None)
    news = news.dropna(subset=["date", "title"]).drop_duplicates(subset="title")
    news = news[(news["date"] >= START) & (news["date"] < END)].sort_values("date").reset_index(drop=True)
    news["topic"] = news["title"].apply(tag)
    print(f"Clean headlines: {len(news)}")

    # 4. Join news + rates by month (time-series join)
    news["month"] = news["date"].dt.to_period("M")
    rates["month"] = rates["date"].dt.to_period("M")
    monthly = pd.DataFrame({
        "rate_end_of_month": rates.groupby("month")["rate"].last(),
        "headlines": news.groupby("month").size(),
        "rate_headlines": news[news["topic"].str.contains("interest_rate")].groupby("month").size(),
        "policy_headlines": news[news["topic"].str.contains("policy")].groupby("month").size(),
    })
    monthly["rate_end_of_month"] = monthly["rate_end_of_month"].ffill()
    monthly = monthly.fillna(0)
    print("\n" + monthly.to_string())

    # 5. Charts
    plt.figure(figsize=(9, 4))
    plt.step(rates["date"], rates["rate"], where="post", color="#0F4C5C", linewidth=2)
    plt.title("Bank of Canada interest rate, Jul 2024 – Jul 2025")
    plt.ylabel("Rate (%)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/step2_rate.png", dpi=150)
    plt.close()

    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    x = monthly.index.astype(str)
    ax1.bar(x, monthly["headlines"], color="#F2B48C")
    ax1.set_ylabel("Number of headlines")
    ax1.tick_params(axis="x", rotation=45)
    ax2 = ax1.twinx()
    ax2.plot(x, monthly["rate_end_of_month"], color="#0F4C5C", marker="o", linewidth=2)
    ax2.set_ylabel("Interest rate (%)")
    plt.title("Real estate news vs interest rate, by month")
    fig.tight_layout()
    plt.savefig(f"{OUT}/step2_news_vs_rate.png", dpi=150)
    plt.close()

    # 6. Save
    news.drop(columns="month").to_csv(f"{DATA}/news_headlines.csv", index=False)
    rates.drop(columns="month").to_csv(f"{DATA}/interest_rates.csv", index=False)
    monthly.to_csv(f"{DATA}/monthly_summary.csv")
    print(f"\nSaved news_headlines.csv, interest_rates.csv, monthly_summary.csv in {DATA}/")


if __name__ == "__main__":
    main()
