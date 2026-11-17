import datetime 
import json 
import os 
import xml.etree.ElementTree as ET 
import google.generativeai as genai 
import pandas as pd 
import requests 
 
# Configure Gemini API Key (Ensure GEMINI_API_KEY is set in your environment variables) 
genai.configure(api_key=os.environ.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY")) 
model = genai.GenerativeModel("gemini-2.5-flash") 
 
 
def fetch_boc_rate(): 
    """Fetch the latest overnight policy rate from the Bank of Canada Valet API.""" 
    url = "https://www.bankofcanada.ca/valet/observations/V39079/json?recent=2" 
    try: 
        resp = requests.get(url, timeout=10).json() 
        obs = resp.get("observations", []) 
        if len(obs) >= 2: 
            prev_rate = float(obs[-2]["V39079"]["v"]) 
            curr_rate = float(obs[-1]["V39079"]["v"]) 
            rate_changed = 1 if curr_rate != prev_rate else 0 
            return curr_rate, rate_changed 
    except Exception as e: 
        print(f"Error fetching BoC rate: {e}") 
    return 3.50, 0  # Fallback default rate 
 
 
def fetch_real_estate_news(): 
    """Fetch recent Greater Vancouver real estate and rate news from Google News RSS.""" 
    rss_url = "https://news.google.com/rss/search?q=Vancouver+real+estate+OR+Bank+of+Canada+interest+rate&hl=en-CA&gl=CA&ceid=CA:en" 
    try: 
        resp = requests.get(rss_url, timeout=10) 
        root = ET.fromstring(resp.content) 
        headlines = [] 
        for item in root.findall(".//item")[:5]: 
            title = item.find("title").text 
            headlines.append(title) 
        return "\n".join(headlines) 
    except Exception as e: 
        print(f"Error fetching RSS news: {e}") 
        return "No major news headlines fetched." 
 
 
def analyze_with_llm(rate, rate_changed, headlines): 
    """Use Gemini LLM to extract structured market insights and generate social posts.""" 
    prompt = f""" 
    Analyze today's Greater Vancouver real estate context: 
    - Current BoC Policy Rate: {rate}% (Changed today: {rate_changed}) 
    - Top News Headlines: 
    {headlines} 
 
    Return ONLY a valid JSON object with these exact keys: 
    {{ 
        "rate_news_flag": <1 if headlines mention rate hike/cut/BoC announcement, else 0>, 
        "news_summary": "<Concise 80-word summary of market sentiment in English>", 
        "social_post": "<Engaging Instagram/Facebook caption for a Vancouver realtor with professional hashtags>" 
    }} 
    """ 
    response = model.generate_content(prompt) 
    clean_text = response.text.replace("```json", "").replace("```", "").strip() 
    return json.loads(clean_text) 
 
 
def run_daily_pipeline(): 
    """Run the daily agent pipeline to log market conditions.""" 
    today = datetime.date.today().strftime("%Y-%m-%d") 
    print(f"[{today}] Running Daily Agentic Pipeline...") 
 
    rate, rate_changed = fetch_boc_rate() 
    headlines = fetch_real_estate_news() 
    ai_output = analyze_with_llm(rate, rate_changed, headlines) 
 
    new_row = { 
        "Date": today, 
        "Policy_Rate": rate, 
        "Rate_News_Flag": max(rate_changed, ai_output["rate_news_flag"]), 
        "New_Listings": None,  # Placeholder for MLS / Redfin integration 
        "Median_Price": None,  # Placeholder for MLS / Redfin integration 
        "Avg_DOM": None, 
        "News_Summary": ai_output["news_summary"], 
        "Social_Post_Draft": ai_output["social_post"], 
    } 
 
    df_new = pd.DataFrame([new_row]) 
    file_path = "data/market_monitor_log.csv" 
 
    if os.path.exists(file_path): 
        df_new.to_csv(file_path, mode="a", header=False, index=False) 
    else: 
        df_new.to_csv(file_path, mode="w", header=True, index=False)
 
    print(f"[{today}] Successfully logged daily market data!") 
 
 
if __name__ == "__main__": 
    run_daily_pipeline()