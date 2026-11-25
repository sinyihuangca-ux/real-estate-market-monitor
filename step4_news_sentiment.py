"""STEP 4: Score the news mood with VADER sentiment analysis (NLP, no API key needed).

VADER reads each headline and gives a "compound" score from -1 (very negative) to +1 (very positive).

Reads:  data/news_headlines.csv, data/monthly_summary.csv  (from step2_collect_news_rates.py)
Writes: data/news_sentiment.csv      (every headline + its score)
        data/monthly_sentiment.csv   (mood by month, joined with the interest rate)
        outputs/step4_sentiment.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

DATA = "data"
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)


def clean_title(title):
    """Google News adds ' - Source name' at the end. Remove it so VADER only reads the headline."""
    return title.rsplit(" - ", 1)[0] if " - " in title else title


def label(score):
    """Standard VADER cut-offs."""
    if score >= 0.05:
        return "positive"
    if score <= -0.05:
        return "negative"
    return "neutral"


def main():
    news = pd.read_csv(f"{DATA}/news_headlines.csv", parse_dates=["date"])
    analyzer = SentimentIntensityAnalyzer()

    # 1. Score every headline
    news["headline"] = news["title"].apply(clean_title)
    news["sentiment"] = news["headline"].apply(lambda t: analyzer.polarity_scores(t)["compound"])
    news["mood"] = news["sentiment"].apply(label)
    print(f"Headlines scored: {len(news)}")
    print(news["mood"].value_counts().to_string())
    print(f"Average sentiment: {news['sentiment'].mean():.3f}")

    # 2. Mood by topic (a headline can have more than one topic)
    by_topic = (news.assign(topic=news["topic"].str.split(", ")).explode("topic")
                .groupby("topic")["sentiment"].agg(["count", "mean"]).round(3)
                .sort_values("mean"))
    print("\nSentiment by topic:\n" + by_topic.to_string())

    # 3. Mood by month, joined with the interest rate (time-series join)
    news["month"] = news["date"].dt.strftime("%Y-%m")
    monthly = news.groupby("month").agg(
        headlines=("sentiment", "size"),
        avg_sentiment=("sentiment", "mean"),
        pct_negative=("mood", lambda m: (m == "negative").mean() * 100),
        pct_positive=("mood", lambda m: (m == "positive").mean() * 100),
    ).round(3)
    rates = pd.read_csv(f"{DATA}/monthly_summary.csv")[["month", "rate_end_of_month"]]
    monthly = monthly.reset_index().merge(rates, on="month", how="left")
    print("\n" + monthly.to_string(index=False))

    # 4. Most negative and most positive headlines
    cols = ["date", "headline", "sentiment"]
    print("\nMost negative:\n" + news.nsmallest(5, "sentiment")[cols].to_string(index=False))
    print("\nMost positive:\n" + news.nlargest(5, "sentiment")[cols].to_string(index=False))

    # 5. Chart: news mood vs interest rate
    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    x = monthly["month"]
    colors = ["#C2560E" if v < 0 else "#0F7B6C" for v in monthly["avg_sentiment"]]
    ax1.bar(x, monthly["avg_sentiment"], color=colors)
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_ylabel("Average sentiment (-1 to +1)")
    ax1.tick_params(axis="x", rotation=45)
    ax2 = ax1.twinx()
    ax2.plot(x, monthly["rate_end_of_month"], color="#0F4C5C", marker="o", linewidth=2)
    ax2.set_ylabel("Interest rate (%)")
    plt.title("News mood (VADER) vs interest rate, by month")
    fig.tight_layout()
    plt.savefig(f"{OUT}/step4_sentiment.png", dpi=150)
    plt.close()

    # 6. Save
    news.drop(columns="month").to_csv(f"{DATA}/news_sentiment.csv", index=False)
    monthly.to_csv(f"{DATA}/monthly_sentiment.csv", index=False)
    print(f"\nSaved {DATA}/news_sentiment.csv, {DATA}/monthly_sentiment.csv, {OUT}/step4_sentiment.png")


if __name__ == "__main__":
    main()
