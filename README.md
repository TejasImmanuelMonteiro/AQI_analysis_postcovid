# AQI_analysis_postcovid
# 🌫️ India Urban AQI Analysis (2022–2025)

## 📌 About This Project

When COVID-19 lockdowns hit in 2020–21, India's air quality improved
dramatically — for the first time in years, the Himalayas were visible
from Delhi. But as the economy reopened in 2022, pollution rebounded.

**This project investigates:**
- Did the post-COVID pollution rebound actually happen — and can we prove it statistically?
- Which cities are genuinely improving vs worsening?
- What drives pollution spikes — weather, crop burning, festivals, or traffic?
- Is the North–South India air quality divide growing?

Using 842,160 hourly observations across 29 Indian cities from 2022 to 2025,
this project goes beyond basic charts to answer these questions with
statistical rigour — Mann-Kendall trend tests, STL decomposition, and
an XGBoost classifier — all wrapped in an interactive Streamlit dashboard.

---

## 📊 Dashboard Preview

> **4 pages · 10 interactive charts · Global filters · PDF report download**

| Page | What's inside |
|------|--------------|
| 📊 Overview | KPI cards · AQI category breakdown · North vs South divergence · Seasonal heatmap  |
| 🗺️ City Explorer | Per-city trends · Diurnal pattern · Animated bubble ranking · Correlation matrix |
| 📈 Trend Analysis | STL decomposition · Festival & crop-burning impact · Wind–AQI interaction  |
| 💡 Insights & Actions |  6 policy recommendations · PDF report |

---

## 📁 Repository Structure
├── app.py                          # Streamlit dashboard (main file)
├── aqi_eda_advanced.ipynb          # Full EDA + advanced analysis notebook
├── aqi_cleaning.ipynb              # Data cleaning notebook
├── aqi_india_38cols_knn_final.csv  # Cleaned dataset (KNN-imputed)
├── requirements.txt                # Python dependencies
├── .streamlit/
│   └── config.toml                 # Dashboard theme config
└── README.md



## 🛠️ Tech Stack
Python 3.10       Data processing and analysis
Pandas            Data manipulation
Plotly            Interactive visualisations
Streamlit         Dashboard framework
Statsmodels       STL decomposition
reportlab         PDF report generation
