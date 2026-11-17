# 🏙️ Greater Vancouver Real Estate AI Monitor & Market Forecast

> **CSIS 4260 Term Project** — An Agentic AI data pipeline, time-series lag correlation analyzer, and interactive forecasting dashboard for Greater Vancouver real estate.

---

## 📖 Project Overview

This system automates daily real estate market tracking and macroeconomic sentiment analysis to evaluate whether **Bank of Canada (BoC) interest rate announcements** create measurable lag effects ($t+7$ to $t+14$ days) on housing prices and new listing activity.

### Key Capabilities
1. **Automated Data Pipeline (`daily_agent.py`)**: Fetches BoC policy rates via the Valet API and regional real estate news via Google News RSS, using **Google Gemini LLM** to extract structured sentiment flags (`0/1`), market summaries, and ready-to-post social media captions.
2. **Macro Valuation Baseline (`baseline_analysis.py`)**: Evaluates multi-year residential land value shifts across Vancouver neighbourhoods using **City of Vancouver Open Data** (2025 vs. 2026 Property Tax Reports).
3. **Interactive BI & Forecasting Dashboard (`dashboard.py`)**: Visualizes 61 days of historical market logs (September–October 2026) and trains a **Lagged Ridge Regression** model to forecast November 2026 (30-day) housing trends with interactive *What-If* scenario modeling.

---

## 📂 Repository Structure

```text
real-estate-market-monitor/
│
├── data/
│   ├── market_monitor_log.csv         # 61-day historical log (Sep–Oct 2026)
│   ├── property-tax-report 2025.csv   # City of Vancouver 2025 Open Data
│   └── property-tax-report 2026.csv   # City of Vancouver 2026 Open Data
│
├── daily_agent.py                     # Daily AI agent for rate & news ingestion
├── baseline_analysis.py               # Regional property tax valuation analyzer
├── dashboard.py                       # Interactive Streamlit & Plotly dashboard
├── requirements.txt                   # Python package dependencies
└── README.md                          # Setup & user guide
```

---

## 🚀 Getting Started (First-Time Setup Guide)

Follow these step-by-step instructions to install dependencies and launch the application on your local machine.

### Prerequisites
* **Python 3.9 or higher** installed on your system ([Download Python](https://www.python.org/downloads/))
* **Git** (optional, for cloning the repository)
* **Google Gemini API Key** (only required if running `daily_agent.py` to fetch live news)

---

### Step 1: Clone or Download the Repository

Open your terminal (Command Prompt, PowerShell, or Mac Terminal) and navigate to your desired workspace:

```bash
git clone https://github.com/YOUR_USERNAME/real-estate-market-monitor.git
cd real-estate-market-monitor
```
*(If you downloaded the ZIP file, extract it and open the `real-estate-market-monitor` folder in VS Code.)*

---

### Step 2: Create & Activate a Virtual Environment

Isolate the project dependencies by creating a Python virtual environment:

```bash
# Create virtual environment
python -m venv venv
```

Activate the environment based on your operating system:
* **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate
  ```
  *(Note: If PowerShell blocks script execution, run `Set-ExecutionPolicy Unrestricted -Scope Process` first.)*
* **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

---

### Step 3: Install Required Dependencies

With your `(venv)` active, install all required Python libraries listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

---

### Step 4: Launch the Interactive Dashboard

Start the Streamlit web application with the following command:

```bash
streamlit run dashboard.py
```

Once executed, your default web browser will automatically open at **`http://localhost:8501`**.

---

## 🖥️ How to Navigate the Dashboard

When you open the dashboard for the first time, you will see four main interactive sections:

1. **Top KPI Summary Cards**:
   * Displays the **September–October Baseline Average Price**, **November 30-Day Forecast Average**, projected **Daily New Listings**, and total tracked **BoC Rate Announcement Events**.
2. **Interactive Forecast Chart (Top & Bottom Subplots)**:
   * **Blue Solid Line**: Actual historical median prices (Sep 1 – Oct 31, 2026).
   * **Red Dotted Vertical Lines**: Dates when Bank of Canada rate announcements or major rate news occurred.
   * **Orange Dashed Line & Shaded Band**: 30-day November price forecast with a 95% confidence interval.
   * **Bar Chart (Bottom)**: Daily new listings comparison between historical actuals and November projections.
3. **Left Sidebar — *What-If* Scenario Simulator**:
   * Adjust the **Assumed November BoC Policy Rate (%)** (`3.25%`, `3.50%`, or `3.75%`) and tweak the **Market Sentiment Weight** slider to dynamically recalculate November price and listing projections in real time.
4. **Bottom Panels — Agent Logs & Realtor Social Media Handoff**:
   * **Left Table**: Inspect the latest structured daily summaries generated by the AI Agent.
   * **Right Panel**: Copy ready-to-publish Instagram/Facebook market update captions for realtors, or click **"Download November Forecast Report (CSV)"** to export the 30-day projection dataset.

---

## ⚙️ Optional: Running Background Scripts

* **Run City of Vancouver Valuation Baseline Analysis:**
  ```bash
  python baseline_analysis.py
  ```
* **Run Daily AI News & Rate Agent (Requires Gemini API Key):**
  ```bash
  # Set your API key first
  export GEMINI_API_KEY="your_actual_api_key_here"   # macOS/Linux
  $env:GEMINI_API_KEY="your_actual_api_key_here"    # Windows PowerShell

  # Execute the pipeline
  python daily_agent.py
  ```

---

## 🔧 Troubleshooting

* **Blank white screen in browser?** Press `Ctrl + Shift + R` (or `Cmd + Shift + R` on Mac) to hard-refresh the page, or manually open `http://localhost:8501` in a Chrome/Edge window.
* **`streamlit` command not recognized?** Ensure your virtual environment `(venv)` is activated, or run `python -m streamlit run dashboard.py`.
