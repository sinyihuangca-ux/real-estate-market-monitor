import json
import os

import pandas as pd
from google import genai
from google.genai import types

# ---------- Settings ----------
DATA = "data"
MODEL_NAME = "gemini-2.5-flash"   # if Google says this model is not found, try a newer "flash" model name
START, END = "2024-07-01", "2025-07-01"


def get_api_key():
    """Read the Gemini key from Colab Secrets, or from an environment variable."""
    try:
        from google.colab import userdata
        return userdata.get("GEMINI_API_KEY")
    except Exception:
        return os.environ.get("GEMINI_API_KEY")


client = genai.Client(api_key=get_api_key())


def load_price_change():
    """Step 1 data: how much home values changed, overall and by neighbourhood."""
    homes = pd.read_csv(f"{DATA}/vancouver_homes_clean.csv")
    by_area = (
        homes.groupby("neighbourhood")
        .agg(homes=("FOLIO", "count"), median_change=("pct_change", "median"))
        .query("homes >= 50")
        .round(1)
        .sort_values("median_change")
    )
    overall = round(homes["pct_change"].median(), 1)
    return overall, by_area


def load_rates():
    """Step 2 data: Bank of Canada rate at the start and end of the year."""
    rates = pd.read_csv(f"{DATA}/interest_rates.csv").sort_values("date")
    start_rate = rates["rate"].iloc[0]
    end_rate = rates["rate"].iloc[-1]
    return start_rate, end_rate


def load_news():
    """Step 2 data: the news headlines, grouped by month, as text for the AI."""
    news = pd.read_csv(f"{DATA}/news_headlines.csv", parse_dates=["date"])
    news = news[(news["date"] >= START) & (news["date"] < END)]
    news["month"] = news["date"].dt.strftime("%Y-%m")
    lines = []
    for month, group in news.groupby("month"):
        lines.append(f"\n{month}:")
        lines += [f"- {t}" for t in group["title"]]
    return "\n".join(lines), len(news)


def load_model_results():
    """Step 3 data: what the prediction model found."""
    res = pd.read_csv(f"{DATA}/model_results.csv")
    return dict(zip(res["item"], res["value"]))


def analyze_with_llm(overall, by_area, start_rate, end_rate, headlines, model_results):
    """Ask Gemini to explain the price change using the news."""
    prompt = f"""
You are a real estate market analyst for the City of Vancouver.

FACTS (from our data analysis):
- Typical home value change (BC Assessment, July 2024 -> July 2025): {overall}%
- Change by neighbourhood (median %):
{by_area.to_string()}
- Bank of Canada policy rate: {start_rate}% -> {end_rate}%
- Prediction model results: {model_results}

NEWS HEADLINES from the same period (July 2024 - June 2025):
{headlines}

TASK: Using ONLY the facts and headlines above, explain why home values changed.
Do not claim the news proves the cause; say it "may help explain" the change.

Return ONLY a JSON object with these exact keys:
{{
  "main_reasons": ["<reason 1>", "<reason 2>", "<reason 3>"],
  "rate_puzzle": "<2-3 sentences: why prices fell even though interest rates were cut>",
  "news_summary": "<about 100-word summary of the market story>",
  "neighbourhood_insight": "<1-2 sentences about which areas dropped most and a possible reason>",
  "social_post": "<short Instagram caption for a Vancouver realtor, with hashtags>"
}}
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(response.text)


def run_agent():
    """Run the full agent: load our data, ask the AI, save the report."""
    print("Loading our data from Steps 1-3...")
    overall, by_area = load_price_change()
    start_rate, end_rate = load_rates()
    headlines, n_news = load_news()
    model_results = load_model_results()
    print(f"  {len(by_area)} neighbourhoods | {n_news} headlines | rate {start_rate}% -> {end_rate}%")

    print("Asking Gemini to explain the price change...")
    ai = analyze_with_llm(overall, by_area, start_rate, end_rate, headlines, model_results)

    report = {
        "Period": f"{START} to {END}",
        "Median_Value_Change_%": overall,
        "Rate_Start_%": start_rate,
        "Rate_End_%": end_rate,
        "Headlines_Used": n_news,
        "Main_Reasons": " | ".join(ai["main_reasons"]),
        "Rate_Puzzle": ai["rate_puzzle"],
        "News_Summary": ai["news_summary"],
        "Neighbourhood_Insight": ai["neighbourhood_insight"],
        "Social_Post_Draft": ai["social_post"],
    }
    pd.DataFrame([report]).to_csv(f"{DATA}/agent_report.csv", index=False)

    print("\n===== AGENT REPORT =====")
    for key, value in report.items():
        print(f"\n{key}:\n{value}")
    print(f"\nSaved to {DATA}/agent_report.csv")
    return report


if __name__ == "__main__":
    run_agent()