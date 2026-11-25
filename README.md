# 🏙️ Why Did Vancouver Home Values Change? — News & Data Market Monitor

> **CSIS 4260 Term Project**: A data pipeline, prediction model, news sentiment analysis and interactive dashboard that explains how City of Vancouver residential property values changed from **2025 to 2026**, using real estate news and Bank of Canada interest rates.

---

## 📖 Project Overview

BC Assessment values every property once a year, as of **July 1**. So:

| Assessment year | Value as of |
|---|---|
| 2025 | July 1, 2024 |
| 2026 | July 1, 2025 |

This project compares the **same homes** in both years, collects the **news and interest rates from July 2024 to July 2025** (the year in between), predicts each home's value change with a **Random Forest** model, and scores the **mood of the news** with **VADER sentiment analysis** (NLP) to help explain the change. No API key is needed anywhere.

### The puzzle 🤔
The Bank of Canada **cut** its policy rate from **4.75% to 2.75%**, which usually pushes prices **up**, yet the typical home value **fell 5.6%**. The project uses the news to help explain why.

### Key results
| Finding | Result |
|---|---|
| Homes analyzed | **14,337** (matched in both years, cleaned) |
| Typical (median) value change | **−5.6%** |
| Biggest neighbourhood drop | **Marpole, −9.8%** |
| Priciest 25% of homes | **−6.7%** (dropped the most) |
| Homes 60+ years old | **−5.9%** (vs −4.6% for homes 0–10 years old) |
| Model error (MAE) | **1.81 points**, vs 3.11 for a simple guess (**42% better**) |
| News headlines collected | **447** (Jul 2024 – Jun 2025) |

---

## 🗂️ Data Sources

| Dataset | Source | How it was collected |
|---|---|---|
| Property values 2025 & 2026 | [City of Vancouver Open Data – Property Tax Report](https://opendata.vancouver.ca/explore/dataset/property-tax-report/) | CSV download, filtered to `LEGAL_TYPE = LAND` and `ZONING_CLASSIFICATION = Residential` |
| Interest rates | Bank of Canada **Valet API** (series `V39079`, policy rate) | API |
| Real estate news | **Google News RSS** feeds, searched month by month | RSS feed (web data collection) |
| News mood | **VADER** sentiment analysis (`vaderSentiment` Python library) | Runs locally, no key |

---

## 🔄 How the Project Works (Step by Step)

```text
step1_clean_data.py          →  vancouver_homes_clean.csv
step2_collect_news_rates.py  →  news_headlines.csv, interest_rates.csv, monthly_summary.csv
step3_predict_model.py       →  model_results.csv
step4_news_sentiment.py      →  news_sentiment.csv, monthly_sentiment.csv
baseline_analysis.py         →  neighbourhood table (printed)
dashboard.py                 →  interactive web app
```
Charts from Steps 1–4 are saved as images in the `outputs/` folder.

### Step 1 — Clean and compare (`step1_clean_data.py`)
1. Loads the 2025 and 2026 property tax files from `data/` (works with `;` or `,` separators) and keeps `LAND` + `Residential`
2. Matches the same property in both years using **FOLIO** (the unique property ID)
3. Calculates **total value = land value + building value**
4. Calculates **% change = (2026 value ÷ 2025 value − 1) × 100**
5. Cleans the data: removes $0 or blank values, and extreme changes over **±50%** (usually new buildings or demolitions, not the market)
6. Adds approximate **neighbourhood names** (the City only gives a code number; names are based on each code's main postal codes and streets)
7. Saves **`vancouver_homes_clean.csv`**

### Step 2 — Collect news and interest rates (`step2_collect_news_rates.py`)
1. Gets the Bank of Canada policy rate from the **Valet API** (Jul 2024 – Jul 2025)
2. Collects headlines from **Google News RSS**, month by month, for 4 searches:
   *Vancouver housing market*, *Vancouver real estate prices*, *BC housing policy*, *Bank of Canada interest rate housing*
3. Removes duplicate headlines and keeps only those inside the time window
4. Tags each headline by keyword topic: `interest_rate`, `policy`, `supply`, `prices`, `other`
5. **Joins news and rates by month** (time-series join)
6. Saves **`news_headlines.csv`**, **`interest_rates.csv`**, **`monthly_summary.csv`**

### Step 3 — Predict the value change (`step3_predict_model.py`)
1. Builds features for each home:

   | Feature | Meaning |
   |---|---|
   | `value_millions` | 2025 value |
   | `land_share` | % of the value that is land |
   | `age` | Building age |
   | `last_year_change` | % change from 2024 to 2025 |
   | `zone` | Zoning district |
   | `neighbourhood` | Neighbourhood code |
2. Splits the data **80% train / 20% test**
3. Compares a **simple guess** (the median change for every home) with a **Random Forest Regressor** (200 trees)
4. Shows **feature importance**: the top clues were last year's change, land share and price
5. Saves **`model_results.csv`**

### Step 4 — News sentiment (`step4_news_sentiment.py`)
1. Loads the 447 headlines from Step 2 and removes the " - Source name" that Google News adds to each title
2. Scores every headline with **VADER**: a **compound** score from **−1 (very negative)** to **+1 (very positive)**
3. Labels each headline: **positive** (≥ 0.05), **negative** (≤ −0.05) or **neutral** (in between)
4. Averages the mood **by topic** and **by month**, and joins the monthly mood with the interest rate (time-series join)
5. Saves **`news_sentiment.csv`** and **`monthly_sentiment.csv`**

Results: 207 neutral, 132 positive, 108 negative headlines; average score +0.006 (close to neutral). Housing topics were slightly negative (policy −0.043, prices −0.039, interest rate −0.033). **June 2025**, the month before the July 1 valuation date, was the most negative (−0.122, 41% of headlines negative).

### Step 5 — Baseline table (`baseline_analysis.py`)
Prints a neighbourhood table from the clean data: number of homes, **median total value change** and **median land-only change**.

### Step 6 — Dashboard (`dashboard.py`, Streamlit)
An interactive web app that shows all the results in one place (see *How to Navigate the Dashboard* below).

---

## 📂 Repository Structure

```text
real-estate-market-monitor/
│
├── data/
│   ├── property-tax-report 2025.csv  # City of Vancouver raw data (input for Step 1)
│   ├── property-tax-report 2026.csv  # City of Vancouver raw data (input for Step 1)
│   ├── vancouver_homes_clean.csv     # Step 1: cleaned & matched homes (2025 vs 2026)
│   ├── news_headlines.csv            # Step 2: 447 tagged news headlines
│   ├── interest_rates.csv            # Step 2: Bank of Canada policy rate
│   ├── monthly_summary.csv           # Step 2: news + rates joined by month
│   ├── model_results.csv             # Step 3: model performance & key findings
│   ├── news_sentiment.csv            # Step 4: every headline + VADER score
│   └── monthly_sentiment.csv         # Step 4: news mood by month + interest rate
│
├── outputs/                          # Charts saved by Steps 1–4 (.png)
│
├── step1_clean_data.py               # Step 1: clean & match homes
├── step2_collect_news_rates.py       # Step 2: Bank of Canada API + Google News RSS
├── step3_predict_model.py            # Step 3: Random Forest prediction model
├── step4_news_sentiment.py           # Step 4: VADER sentiment analysis of the news
├── baseline_analysis.py              # Neighbourhood value change table
├── dashboard.py                      # Interactive Streamlit & Plotly dashboard
├── requirements.txt                  # Python packages
└── README.md                         # This guide
```

---

## 🚀 Getting Started

### Prerequisites
* **Python 3.9 or higher** ([Download Python](https://www.python.org/downloads/))
* **Git** (optional, for cloning)

### Step 1: Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/real-estate-market-monitor.git
cd real-estate-market-monitor
```

### Step 2: Create and activate a virtual environment
```bash
python -m venv venv
```
* **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate
  ```
  *(If PowerShell blocks it, run `Set-ExecutionPolicy RemoteSigned -Scope Process` first.)*
* **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

### Step 3: Install the packages
```bash
pip install -r requirements.txt
```

### Step 4: Build the data (Steps 1–4)
The finished CSV files are already in `data/`, so you can **skip this** unless you want to rebuild them.
```bash
python step1_clean_data.py
python step2_collect_news_rates.py   # needs internet, about 1–2 minutes
python step3_predict_model.py
python step4_news_sentiment.py
```
⚠️ Re-running Step 2 downloads the news again, and the headlines may differ slightly from the saved version.

### Step 5: Run the baseline table
```bash
python baseline_analysis.py
```

### Step 6: Launch the dashboard
```bash
streamlit run dashboard.py
```
Your browser opens at **http://localhost:8501**.

---

## 🖥️ How to Navigate the Dashboard

1. **Top summary cards**: homes analyzed, typical value change, Bank of Canada rate (and its change over the year), and model error vs a simple guess.
2. **Neighbourhood chart**: median value change by neighbourhood (areas with at least 50 homes). Hover to see the number of homes.
3. **News vs interest rate chart**: bars show headlines per month; the line shows the policy rate.
4. **Price & age charts**: did expensive or older homes drop more?
5. **Left sidebar, "Estimate a Home's Value Change"**: choose a neighbourhood, 2025 value, building age and land share, and the Random Forest model estimates the home's 2025 → 2026 change and new value.
6. **News mood (VADER)**: average headline score, share of negative headlines, the most negative month, a monthly mood vs interest rate chart, mood by topic, the most negative headlines, and a button to download the neighbourhood results as CSV.
7. **Headline browser**: filter the 447 headlines by topic and by mood.

---

## ⚠️ Limitations

* **Values update once a year**, so the project **explains** the change with news context. It cannot prove that a specific news event caused it.
* **Assessed values are not sale prices.** They are BC Assessment's estimates of market value.
* **Neighbourhood names are approximate.** The City provides only a code number.
* **The data covers the City of Vancouver only**, filtered to residential land (`LEGAL_TYPE = LAND`). In apartment areas like the West End, one row can be a whole building.
* **News topics use simple keyword tags.**
* **VADER is a general-purpose sentiment tool**, not built for real estate, so some scores are off (e.g. "Foreclosed rental project" scores positive). Results are read as an overall mood, not headline by headline.

---

## 🔧 Troubleshooting

* **`FileNotFoundError: data/...csv`**: make sure all the CSV files are inside the `data/` folder (or run Steps 1–4 to create them).
* **`No property-tax-report file for 2025`**: put the City of Vancouver files in `data/` with `property-tax-report` and the year in the file name.
* **`streamlit` not recognized**: activate `(venv)` first, or run `python -m streamlit run dashboard.py`.
* **`No module named vaderSentiment`**: run `pip install -r requirements.txt` again.
* **Blank screen in the browser**: press `Ctrl + Shift + R` to hard-refresh.
