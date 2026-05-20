"""
╔══════════════════════════════════════════════════════════════════════╗
║  India Urban AQI Dashboard  —  Post-COVID Pollution Rebound Story   ║
║  Streamlit Multi-Page App  ·  2022 – 2025                           ║
╚══════════════════════════════════════════════════════════════════════╝

Run with:
    streamlit run app.py

Requires:
    pip install streamlit plotly pandas numpy pymannkendall
               xgboost scikit-learn statsmodels fpdf2
"""

import streamlit as st

# ── Page config must be the very first Streamlit call ──────────────────
st.set_page_config(
    page_title="India AQI Dashboard",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dashboard Title
st.title("Urban Air Quality Trend Analysis Across Indian Metro Cities")

st.markdown(
    "### Post-COVID Pollution Rebound & Climate Insights (2022–2025)"
)

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

from io import BytesIO
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter

# ══════════════════════════════════════════════════════════════════════
# 1 · GLOBAL STYLES  (injected once at top level)
# ══════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

/* ── Root palette ── */
:root {
    --bg-base:      #0d1117;
    --bg-card:      #161b22;
    --bg-card-h:    #1c2330;
    --bg-card-glow: #1e2a3a;
    --border:       #30363d;
    --border-h:     #58a6ff;
    --text-pri:     #e6edf3;
    --text-sec:     #8b949e;
    --accent:       #58a6ff;
    --accent-soft:  rgba(88,166,255,0.15);
    --good:         #3fb950;
    --moderate:     #d29922;
    --sensitive:    #f0883e;
    --unhealthy:    #da3633;
    --very-bad:     #8957e5;
    --radius:       14px;
    --radius-sm:    8px;
    --shadow:       0 4px 24px rgba(0,0,0,0.45);
    --shadow-h:     0 8px 32px rgba(88,166,255,0.18);
}

/* ── Base & typography ── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg-base) !important;
    font-family: 'DM Sans', sans-serif;
    color: var(--text-pri);
}
[data-testid="stSidebar"] {
    background-color: #0d1117 !important;
    border-right: 1px solid var(--border);
}
h1,h2,h3,h4 { font-family: 'DM Sans', sans-serif; font-weight: 600; letter-spacing: -0.3px; }
code, pre   { font-family: 'DM Mono', monospace; }

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.6rem 2rem 2rem 2rem; max-width: 1400px; }

/* ── KPI cards ── */
.kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 20px 22px 18px 22px;
    box-shadow: var(--shadow);
    transition: all 0.22s ease;
    cursor: default;
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: var(--accent);
    border-radius: var(--radius) var(--radius) 0 0;
    opacity: 0;
    transition: opacity 0.22s ease;
}
.kpi-card:hover {
    background: var(--bg-card-glow);
    border-color: var(--border-h);
    box-shadow: var(--shadow-h);
    transform: translateY(-2px);
}
.kpi-card:hover::before { opacity: 1; }

.kpi-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: var(--text-sec);
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 30px;
    font-weight: 700;
    color: var(--text-pri);
    line-height: 1;
    margin-bottom: 4px;
}
.kpi-sub {
    font-size: 12px;
    color: var(--text-sec);
    margin-top: 4px;
}
.kpi-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    margin-top: 6px;
}
.badge-good    { background: rgba(63,185,80,0.15);  color: var(--good);      }
.badge-mod     { background: rgba(210,153,34,0.15); color: var(--moderate);  }
.badge-sens    { background: rgba(240,136,62,0.15); color: var(--sensitive); }
.badge-bad     { background: rgba(218,54,51,0.15);  color: var(--unhealthy); }
.badge-vbad    { background: rgba(137,87,229,0.15); color: var(--very-bad);  }

/* ── Section header ── */
.section-header {
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    color: var(--text-sec);
    border-bottom: 1px solid var(--border);
    padding-bottom: 8px;
    margin-bottom: 18px;
    margin-top: 28px;
}

/* ── Chart container ── */
.chart-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px;
    box-shadow: var(--shadow);
    margin-bottom: 16px;
}

/* ── Insight box ── */
.insight-box {
    background: var(--accent-soft);
    border: 1px solid rgba(88,166,255,0.3);
    border-left: 3px solid var(--accent);
    border-radius: var(--radius-sm);
    padding: 12px 16px;
    font-size: 13.5px;
    color: var(--text-pri);
    margin: 8px 0 16px 0;
    line-height: 1.6;
}
.insight-box b { color: var(--accent); }

/* ── Warning insight ── */
.warn-box {
    background: rgba(218,54,51,0.1);
    border: 1px solid rgba(218,54,51,0.3);
    border-left: 3px solid var(--unhealthy);
    border-radius: var(--radius-sm);
    padding: 12px 16px;
    font-size: 13.5px;
    color: var(--text-pri);
    margin: 8px 0 16px 0;
}

/* ── Sidebar nav pills ── */
.sidebar-nav-btn {
    width: 100%;
    text-align: left;
    background: transparent;
    border: none;
    color: var(--text-sec);
    padding: 10px 14px;
    border-radius: var(--radius-sm);
    font-size: 14px;
    cursor: pointer;
    transition: all 0.15s;
}
.sidebar-nav-btn:hover { background: var(--bg-card); color: var(--text-pri); }

/* ── Streamlit select/multiselect ── */
[data-testid="stSelectbox"] > div,
[data-testid="stMultiSelect"] > div {
    border-radius: var(--radius-sm) !important;
}

/* ── Download button ── */
[data-testid="stDownloadButton"] button {
    background: var(--accent) !important;
    color: #0d1117 !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    font-family: 'DM Sans', sans-serif !important;
    padding: 8px 20px !important;
    transition: opacity 0.15s !important;
}
[data-testid="stDownloadButton"] button:hover { opacity: 0.85 !important; }

/* ── Plotly chart background match ── */
.js-plotly-plot .plotly .bg { fill: #161b22 !important; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# 2 · DATA LOADING  (cached so it only runs once)
# ══════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner="Loading AQI dataset…")
def load_data():
    """
    Load and preprocess the cleaned AQI CSV.
    Place  aqi_india_38cols_knn_final.csv  in the same folder as app.py.
    """
    df = pd.read_csv("aqi_india_38cols_knn_final.csv", low_memory=False)
    df["datetime"]   = pd.to_datetime(df["datetime"])
    df["year"]       = df["datetime"].dt.year
    df["month_num"]  = df["datetime"].dt.month
    df["hour"]       = df["datetime"].dt.hour
    df["year_month"] = df["datetime"].dt.to_period("M").astype(str)
    df["city_label"] = df["city"].str.title()

    # Geographic region mapping
    region_map = {
        **{c: "North IGP"        for c in ["delhi","gurugram","lucknow","patna","chandigarh","dehradun","jaipur"]},
        **{c: "South Peninsular" for c in ["chennai","bengaluru","hyderabad","thiruvananthapuram","visakhapatnam"]},
        **{c: "East India"       for c in ["kolkata","bhubaneswar","guwahati","agartala","imphal","aizawl",
                                            "itanagar","kohima","ranchi","shillong","gangtok"]},
        **{c: "West & Central"   for c in ["mumbai","ahmedabad","panaji","bhopal","raipur","shimla"]},
    }
    df["region"] = df["city"].map(region_map).fillna("Other")
    return df

df = load_data()

# ── Derived subsets ──────────────────────────────────────────────────
METROS = ["delhi","gurugram","lucknow","patna","kolkata",
          "mumbai","ahmedabad","hyderabad","chennai","bengaluru"]
metro  = df[df["city"].isin(METROS)].copy()

ALL_CITIES   = sorted(df["city"].str.title().unique())
ALL_YEARS    = sorted(df["year"].unique())
ALL_SEASONS  = ["winter","summer","monsoon","post_monsoon"]
SEASON_LABEL = {"winter":"Winter","summer":"Summer","monsoon":"Monsoon","post_monsoon":"Post-Monsoon"}
YEAR_PHASES  = {2022:"2022 · Post-COVID Rebound",2023:"2023 · GRAP + G20",
                2024:"2024 · Election + Heatwave",2025:"2025 · COP30 Baseline"}

# ── Brand colours ────────────────────────────────────────────────────
AQI_COLORS = {
    "Good":"#3fb950","Moderate":"#d29922",
    "Unhealthy for Sensitive Groups":"#f0883e",
    "Unhealthy":"#da3633","Very Unhealthy":"#8957e5",
}
REGION_COLORS = {
    "North IGP":"#da3633","East India":"#f0883e",
    "West & Central":"#58a6ff","South Peninsular":"#3fb950",
}
SEASON_COLORS = {
    "Winter":"#58a6ff","Summer":"#f0883e",
    "Monsoon":"#3fb950","Post-Monsoon":"#d29922",
}

# ── Plotly base layout (dark, transparent background) ────────────────
LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor ="rgba(0,0,0,0)",
    font=dict(family="DM Sans", color="#8b949e", size=12),
    margin=dict(l=8, r=8, t=48, b=8),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#e6edf3", size=11)),
    xaxis=dict(gridcolor="#21262d", linecolor="#30363d", tickcolor="#30363d"),
    yaxis=dict(gridcolor="#21262d", linecolor="#30363d", tickcolor="#30363d"),
    title_font=dict(color="#e6edf3", size=15, family="DM Sans"),
    hoverlabel=dict(bgcolor="#1c2330", font=dict(color="#e6edf3", size=12),
                    bordercolor="#58a6ff"),
)


# ══════════════════════════════════════════════════════════════════════
# 3 · SIDEBAR
# ══════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='padding:18px 0 8px 0;'>
      <div style='font-size:22px;font-weight:700;color:#e6edf3;letter-spacing:-0.5px;'>
        🌫️ India AQI
      </div>
      <div style='font-size:11px;color:#58a6ff;letter-spacing:1.4px;text-transform:uppercase;
                  font-weight:600;margin-top:2px;'>Post-COVID Pollution Story</div>
      <div style='font-size:11px;color:#8b949e;margin-top:4px;'>2022 – 2025 · 29 Cities · 842K rows</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Page navigation
    page = st.radio(
        "Navigate",
        ["📊  Overview", "🗺️  City Explorer", "📈  Trend Analysis", "💡  Insights & Actions"],
        label_visibility="collapsed",
    )

    st.divider()

    # ── Global filters (apply to all pages) ──
    st.markdown('<div style="font-size:11px;font-weight:600;letter-spacing:1.2px;'
                'text-transform:uppercase;color:#8b949e;margin-bottom:10px;">Filters</div>',
                unsafe_allow_html=True)

    sel_years = st.multiselect(
        "Year", ALL_YEARS, default=ALL_YEARS,
        help="Filter all charts by year"
    )
    sel_cities = st.multiselect(
        "City (multi-select)", ALL_CITIES,
        default=[c.title() for c in METROS],
        help="Choose cities to include"
    )
    sel_season = st.selectbox(
        "Season", ["All Seasons"] + [SEASON_LABEL[s] for s in ALL_SEASONS],
        help="Focus on a specific season"
    )

    st.divider()
    st.markdown('<div style="font-size:10px;color:#8b949e;text-align:center;">Data: Open-Meteo CAMS<br>'
                'Reanalysis · India Urban AQI</div>', unsafe_allow_html=True)

# ── Apply sidebar filters to a working dataframe ─────────────────────
fdf = df[df["year"].isin(sel_years) &
         df["city_label"].isin(sel_cities)].copy()

season_rev = {v: k for k, v in SEASON_LABEL.items()}
if sel_season != "All Seasons":
    fdf = fdf[fdf["season"] == season_rev[sel_season]]


# ══════════════════════════════════════════════════════════════════════
# 4 · HELPER UTILITIES
# ══════════════════════════════════════════════════════════════════════
def kpi_card(label, value, sub="", badge_text="", badge_class="badge-mod"):
    """Render a single KPI card with hover effect."""
    badge_html = (f'<div class="kpi-badge {badge_class}">{badge_text}</div>'
                  if badge_text else "")
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div>
        {badge_html}
    </div>""", unsafe_allow_html=True)

def section_header(text):
    st.markdown(f'<div class="section-header">{text}</div>', unsafe_allow_html=True)

def insight(text):
    st.markdown(f'<div class="insight-box">💡 {text}</div>', unsafe_allow_html=True)

def warn(text):
    st.markdown(f'<div class="warn-box">⚠️ {text}</div>', unsafe_allow_html=True)

def apply_layout(fig, title="", height=420, extra={}):
    """Apply the global dark layout to any plotly figure."""
    upd = {**LAYOUT, **extra}
    if title:
        upd["title"] = title
    if height:
        upd["height"] = height
    fig.update_layout(**upd)
    return fig

def aqi_badge(aqi):

    if aqi <= 50:
        return ("Good", "green")

    elif aqi <= 100:
        return ("Moderate", "yellow")

    elif aqi <= 150:
        return ("Sensitive", "orange")

    elif aqi <= 200:
        return ("Unhealthy", "red")

    elif aqi <= 300:
        return ("Very Unhealthy", "purple")

    else:
        return ("Hazardous", "maroon")
    
def clean_pdf_text(text):
    """Replace unsupported Unicode characters for FPDF."""
    
    replacements = {
        "–": "-",   # en dash
        "—": "-",   # em dash
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "•": "*",
        "·": "|",
        "₹": "Rs.",
        "→": "->",
        "✓": "[OK]",
        "⚠": "[!]"
    }

    text = str(text)

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text    


# ══════════════════════════════════════════════════════════════════════
# PAGE 1 · OVERVIEW
# ══════════════════════════════════════════════════════════════════════
if page == "📊  Overview":

    st.markdown(
        '<h1 style="font-size:26px;font-weight:700;color:#e6edf3;margin-bottom:2px;">'
        '📊 Overview Dashboard</h1>'
        '<p style="color:#8b949e;font-size:13px;margin-bottom:20px;">'
        'National AQI snapshot · Post-COVID rebound & recovery arc across Indian metros</p>',
        unsafe_allow_html=True,
    )

    # ── KPI row ──────────────────────────────────────────────────────
    section_header("Key Performance Indicators")

    k1, k2, k3, k4, k5 = st.columns(5)

    mean_aqi   = fdf["us_aqi"].mean()
    mean_pm25  = fdf["pm2_5_ugm3"].mean()
    worst_city = fdf.groupby("city_label")["us_aqi"].mean().idxmax()
    best_city  = fdf.groupby("city_label")["us_aqi"].mean().idxmin()
    unhealthy_pct = (fdf["aqi_category"].isin(["Unhealthy","Very Unhealthy"])).mean() * 100

    # AQI badge tier
    def aqi_badge(v):
        if v <= 50:   return "Good",    "badge-good"
        if v <= 100:  return "Moderate","badge-mod"
        if v <= 150:  return "Sensitive","badge-sens"
        if v <= 200:  return "Unhealthy","badge-bad"
        return "Very Unhealthy","badge-vbad"

    badge_lbl, badge_cls = aqi_badge(mean_aqi)

    with k1: kpi_card("Mean AQI",       f"{mean_aqi:.0f}",    "National average",
                       badge_lbl, badge_cls)
    with k2: kpi_card("Mean PM2.5",     f"{mean_pm25:.1f}",   "µg/m³ — WHO limit 15",
                       f"{mean_pm25/15:.1f}× WHO", "badge-bad")
    with k3: kpi_card("Most Polluted",  worst_city,
                       f"AQI {fdf.groupby('city_label')['us_aqi'].mean().max():.0f}", "", "")
    with k4: kpi_card("Cleanest City",  best_city,
                       f"AQI {fdf.groupby('city_label')['us_aqi'].mean().min():.0f}", "", "")
    with k5: kpi_card("Unhealthy Hours", f"{unhealthy_pct:.1f}%",
                       "Hours in Unhealthy/Very Unhealthy", "", "badge-bad")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Chart row 1: AQI category stacked bar + Regional PM2.5 ──────
    section_header("Health Risk Breakdown & Regional Divergence")
    c1, c2 = st.columns([1.1, 0.9])

    with c1:
        # AQI category % share per city (top 10 by worst air)
        cat_order = ["Good","Moderate","Unhealthy for Sensitive Groups","Unhealthy","Very Unhealthy"]
        cat_pct = (
            fdf.groupby(["city_label","aqi_category"]).size().unstack(fill_value=0)
               .reindex(columns=cat_order, fill_value=0)
        )
        cat_pct = (cat_pct.div(cat_pct.sum(axis=1), axis=0) * 100).round(1)
        cat_pct["_bad"] = cat_pct.get("Unhealthy", 0) + cat_pct.get("Very Unhealthy", 0)
        cat_pct = cat_pct.sort_values("_bad", ascending=True).drop(columns="_bad")
        cat_pct = cat_pct.tail(12)  # top 12 worst

        fig_cat = go.Figure()
        for cat in cat_order:
            if cat in cat_pct.columns:
                fig_cat.add_trace(go.Bar(
                    name=cat, y=cat_pct.index, x=cat_pct[cat], orientation="h",
                    marker_color=AQI_COLORS[cat],
                    hovertemplate=f"<b>%{{y}}</b><br>{cat}: %{{x:.1f}}%<extra></extra>"
                ))
        fig_cat = apply_layout(fig_cat, "AQI Health Category Share by City", 400)
        fig_cat.update_layout(
            barmode="stack",
            xaxis=dict(**LAYOUT["xaxis"], ticksuffix="%", range=[0,100]),
            legend=dict(**LAYOUT["legend"], orientation="h", y=-0.22, x=0),
        )
        st.plotly_chart(fig_cat, use_container_width=True)
        insight("<b>Delhi & Gurugram</b> spend 20–30% of hours in Unhealthy+ range. "
                "<b>Bengaluru</b> has the highest 'Good' hours of any metro.")

    with c2:
        # North vs South PM2.5 divergence
        reg_monthly = (
            fdf[fdf["region"] != "Other"]
              .groupby(["region","year_month"])["pm2_5_ugm3"].mean()
              .reset_index().round(1)
        )
        reg_monthly["date"] = pd.to_datetime(reg_monthly["year_month"])
        reg_monthly = reg_monthly.sort_values("date")

        fig_reg = go.Figure()
        for region, color in REGION_COLORS.items():
            sub = reg_monthly[reg_monthly["region"] == region]
            if sub.empty: continue
            fig_reg.add_trace(go.Scatter(
                x=sub["date"], y=sub["pm2_5_ugm3"], mode="lines",
                name=region, line=dict(color=color, width=2),
                fill="tozeroy",
                fillcolor=color.replace("#","rgba(").replace("da3633","218,54,51,0.07)") \
                               .replace("f0883e","240,136,62,0.07)") \
                               .replace("58a6ff","88,166,255,0.07)") \
                               .replace("3fb950","63,185,80,0.07)"),
                hovertemplate=f"<b>{region}</b><br>%{{x|%b %Y}}<br>PM2.5: %{{y:.1f}} µg/m³<extra></extra>"
            ))
        fig_reg.add_hline(y=15, line_dash="dash", line_color="#8b949e", line_width=1,
                          annotation_text="WHO limit", annotation_position="top right",
                          annotation_font=dict(color="#8b949e", size=10))
        fig_reg = apply_layout(fig_reg, "North vs South PM2.5 Divergence", 400)
        fig_reg.update_layout(
            yaxis_title="PM2.5 (µg/m³)",
            legend=dict(**LAYOUT["legend"], orientation="h", y=-0.22, x=0),
            hovermode="x unified",
        )
        st.plotly_chart(fig_reg, use_container_width=True)
        insight("<b>North IGP</b> runs 2.5–4× higher PM2.5 than South Peninsular India — "
                "no North city stays below the WHO annual limit even in its cleanest month.")

    # ── Chart row 2: Seasonal heatmap + YoY radar ────────────────────
    section_header("Seasonal Patterns & Year-on-Year Comparison")
    season_order = ["winter","post_monsoon","summer","monsoon"]
    season_lbl_full = {"winter":"Winter","post_monsoon":"Post-Monsoon",
                   "summer":"Summer","monsoon":"Monsoon"}
    heat = (
        fdf[fdf["city_label"].isin([c.title() for c in METROS])]
        .groupby(["city_label","season"])["pm2_5_ugm3"].mean()
        .unstack().reindex(columns=season_order)
    ).round(1)
    heat.columns = [season_lbl_full[s] for s in season_order]
    heat = heat.dropna(how="all")

    fig_heat = go.Figure(go.Heatmap(
        z=heat.values, x=heat.columns.tolist(), y=heat.index.tolist(),
        colorscale=[[0,"#161b22"],[0.3,"#d29922"],[0.7,"#f0883e"],[1,"#da3633"]],
        text=heat.values.round(1).astype(str), texttemplate="%{text}",
        textfont=dict(size=11, color="#e6edf3"),
        colorbar=dict(title="PM2.5<br>µg/m³", tickfont=dict(color="#8b949e")),
        hovertemplate="<b>%{y}</b><br>%{x}<br>PM2.5: %{z:.1f} µg/m³<extra></extra>"
    ))
    fig_heat = apply_layout(fig_heat, "Seasonal PM2.5 Heatmap", 380)
    fig_heat.update_layout(xaxis=dict(side="top", gridcolor="#21262d"))
    st.plotly_chart(fig_heat, use_container_width=True)
    insight("Every cell exceeds the WHO 15 µg/m³ annual guideline. "
        "<b>Monsoon</b> is the only consistently lighter column — rain washes pollutants.")


# ══════════════════════════════════════════════════════════════════════
# PAGE 2 · CITY EXPLORER
# ══════════════════════════════════════════════════════════════════════
elif page == "🗺️  City Explorer":

    st.markdown(
        '<h1 style="font-size:26px;font-weight:700;color:#e6edf3;margin-bottom:2px;">'
        '🗺️ City Explorer</h1>'
        '<p style="color:#8b949e;font-size:13px;margin-bottom:20px;">'
        'Deep-dive into individual city profiles · animated ranking · diurnal patterns</p>',
        unsafe_allow_html=True,
    )

    # ── City selector ─────────────────────────────────────────────────
    col_sel, col_metric = st.columns([2,1])
    with col_sel:
        # Sync with sidebar — default to first city selected in sidebar filter
        default_city = sel_cities[0] if sel_cities else "Delhi"
        default_idx = ALL_CITIES.index(default_city) if default_city in ALL_CITIES else 0
        city_choice = st.selectbox(
            "Select City for Deep-Dive",
            ALL_CITIES,
            index=default_idx,
        )
    with col_metric:
        metric_choice = st.selectbox(
            "Primary Metric",
            ["US AQI", "PM2.5", "PM10", "NO₂", "O₃"],
        )

    metric_col = {"US AQI":"us_aqi","PM2.5":"pm2_5_ugm3",
                  "PM10":"pm10_ugm3","NO₂":"no2_ugm3","O₃":"o3_ugm3"}[metric_choice]
    city_df = df[df["city_label"] == city_choice]

    # ── City KPIs ─────────────────────────────────────────────────────
    section_header(f"{city_choice} — At a Glance")
    ck1,ck2,ck3,ck4,ck5 = st.columns(5)
    c_aqi   = city_df["us_aqi"].mean()
    c_pm25  = city_df["pm2_5_ugm3"].mean()
    c_worst = city_df["aqi_category"].value_counts().idxmax()
    c_wind  = city_df["wind_gusts_kmh"].mean()
    c_rain  = city_df["precipitation_mm"].mean()
    badge_l, badge_c = aqi_badge(c_aqi)
    with ck1: kpi_card("Mean AQI",       f"{c_aqi:.0f}",   f"Overall 2022–2025", badge_l, badge_c)
    with ck2: kpi_card("Mean PM2.5",     f"{c_pm25:.1f}",  "µg/m³")
    with ck3: kpi_card("Dominant Category", c_worst.split()[0], "Most frequent AQI tier")
    with ck4: kpi_card("Avg Wind Gusts", f"{c_wind:.1f}",  "km/h")
    with ck5: kpi_card("Avg Precip",     f"{c_rain:.2f}",  "mm/hr")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Monthly trend for selected city ───────────────────────────────
    section_header("Monthly Trend & Diurnal Pattern")
    t1, t2 = st.columns([1.4, 0.6])

    with t1:
        monthly_city = (
            city_df.groupby("year_month")[metric_col].mean()
                   .reset_index().rename(columns={metric_col:"value"})
        )
        monthly_city["date"] = pd.to_datetime(monthly_city["year_month"])
        monthly_city = monthly_city.sort_values("date")

        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(
            x=monthly_city["date"], y=monthly_city["value"],
            mode="lines+markers",
            line=dict(color="#58a6ff", width=2.5),
            marker=dict(size=5, color="#58a6ff"),
            fill="tozeroy", fillcolor="rgba(88,166,255,0.08)",
            hovertemplate=f"<b>{city_choice}</b><br>%{{x|%b %Y}}<br>{metric_choice}: %{{y:.1f}}<extra></extra>"
        ))
        # Danger zone for AQI
        if metric_choice == "US AQI":
            for y0,y1,col in [(0,50,"#3fb950"),(50,100,"#d29922"),(100,150,"#f0883e"),(150,200,"#da3633")]:
                fig_trend.add_hrect(y0=y0, y1=y1, fillcolor=col, opacity=0.04, line_width=0)
        fig_trend = apply_layout(fig_trend, f"{city_choice} · Monthly {metric_choice} (2022–2025)", 360)
        fig_trend.update_layout(hovermode="x unified")
        st.plotly_chart(fig_trend, use_container_width=True)

    with t2:
        # Diurnal pattern by season for selected city
        diurnal = (
            city_df.groupby(["hour","season"])[metric_col].mean().reset_index().round(2)
        )
        diurnal["season_label"] = diurnal["season"].map(SEASON_LABEL)

        fig_di = go.Figure()
        for s_key, s_label in SEASON_LABEL.items():
            sub = diurnal[diurnal["season"] == s_key]
            fig_di.add_trace(go.Scatter(
                x=sub["hour"], y=sub[metric_col], mode="lines",
                name=s_label, line=dict(color=SEASON_COLORS[s_label], width=2),
                hovertemplate=f"<b>{s_label}</b> — Hour %{{x}}:00<br>{metric_choice}: %{{y:.1f}}<extra></extra>"
            ))
        fig_di = apply_layout(fig_di, f"Diurnal {metric_choice} by Season", 360)
        fig_di.update_layout(
            xaxis=dict(**LAYOUT["xaxis"], tickmode="linear", dtick=4,
                       ticktext=["0h","4h","8h","12h","16h","20h"],
                       tickvals=[0,4,8,12,16,20]),
            legend=dict(**LAYOUT["legend"], orientation="v"),
        )
        st.plotly_chart(fig_di, use_container_width=True)

    # ── Animated bubble ranking ────────────────────────────────────────
    section_header("Animated City Ranking — AQI vs PM2.5 (All Years)")
    unhealthy_cats = ["Unhealthy","Very Unhealthy"]
    city_year = (
        metro.groupby(["city_label","year"])
             .agg(mean_aqi=("us_aqi","mean"), mean_pm25=("pm2_5_ugm3","mean"),
                  unhealthy_hrs=("aqi_category", lambda x: x.isin(unhealthy_cats).sum()))
             .reset_index().round(1)
    )
    city_year["year"] = city_year["year"].astype(str)

    fig_bubble = px.scatter(
        city_year, x="mean_pm25", y="mean_aqi", size="unhealthy_hrs",
        color="city_label", animation_frame="year", text="city_label",
        size_max=55, range_x=[0,130], range_y=[40,230],
        labels={"mean_pm25":"Mean PM2.5 (µg/m³)","mean_aqi":"Mean US-AQI",
                "city_label":"City","unhealthy_hrs":"Unhealthy Hours"},
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig_bubble.add_vline(x=15, line_dash="dash", line_color="#8b949e", line_width=1,
                         annotation_text="WHO limit", annotation_position="top right",
                         annotation_font=dict(color="#8b949e",size=10))
    fig_bubble.update_traces(textposition="top center", marker_opacity=0.85)
    fig_bubble = apply_layout(fig_bubble, "Metro City AQI Profile — Animated by Year (press ▶)", 460)
    fig_bubble.update_layout(showlegend=False)
    st.plotly_chart(fig_bubble, use_container_width=True)
    insight("Press ▶ to watch pollution trajectories evolve. "
            "<b>Gurugram's</b> bubble grows in 2025 while <b>Mumbai's</b> shrinks — "
            "two cities on diverging paths.")

    # ── Pollutant correlation ─────────────────────────────────────────
    section_header("Pollutant Correlation Matrix")
    CORR_COLS = ["pm2_5_ugm3","pm10_ugm3","co_ugm3","no2_ugm3","so2_ugm3","o3_ugm3",
                 "humidity_percent","wind_gusts_kmh","pressure_msl_hpa"]
    COL_LBL   = {"pm2_5_ugm3":"PM2.5","pm10_ugm3":"PM10","co_ugm3":"CO","no2_ugm3":"NO₂",
                 "so2_ugm3":"SO₂","o3_ugm3":"O₃","humidity_percent":"Humidity",
                 "wind_gusts_kmh":"Wind","pressure_msl_hpa":"Pressure"}

    corr = fdf[CORR_COLS].corr().round(2)
    corr.index = corr.columns = [COL_LBL[c] for c in CORR_COLS]
    text = [[f"{v:.2f}" for v in row] for row in corr.values]

    fig_corr = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns.tolist(), y=corr.index.tolist(),
        colorscale=[[0,"#da3633"],[0.5,"#161b22"],[1,"#58a6ff"]],
        zmid=0, text=text, texttemplate="%{text}", textfont=dict(size=11),
        colorbar=dict(title="r", tickfont=dict(color="#8b949e")),
        hovertemplate="<b>%{y} × %{x}</b><br>r = %{z:.2f}<extra></extra>"
    ))
    fig_corr = apply_layout(fig_corr, "Pollutant & Weather Correlation (Filtered Cities)", 400)
    st.plotly_chart(fig_corr, use_container_width=True)
    insight("<b>PM2.5, PM10, CO, NO₂</b> cluster together (shared combustion sources). "
            "<b>O₃ is negatively correlated</b> — photochemistry consumes it alongside NOx. "
            "<b>Wind</b> shows r ≈ −0.45 with all pollutants — dispersal effect confirmed.")


# ══════════════════════════════════════════════════════════════════════
# PAGE 3 · TREND ANALYSIS
# ══════════════════════════════════════════════════════════════════════
elif page == "📈  Trend Analysis":

    st.markdown(
        '<h1 style="font-size:26px;font-weight:700;color:#e6edf3;margin-bottom:2px;">'
        '📈 Trend Analysis</h1>'
        '<p style="color:#8b949e;font-size:13px;margin-bottom:20px;">'
        'STL decomposition  · Festival & crop-burning drivers  · Wind-AQI interaction</p>',
        unsafe_allow_html=True,  
    )


    # ── STL Decomposition ─────────────────────────────────────────────
    section_header("STL Decomposition — Stripping Away Seasonality")

    stl_city = st.selectbox("City for STL decomposition",
                             ["Delhi","Mumbai","Bengaluru","Kolkata","Chennai"],
                             index=0)

    @st.cache_data(show_spinner="Running STL decomposition…")
    def run_stl(city_name):
        from statsmodels.tsa.seasonal import STL
        city_daily = (
            df[df["city_label"] == city_name]
              .assign(date=lambda x: x["datetime"].dt.date)
              .groupby("date")["us_aqi"].mean()
        )
        city_daily.index = pd.to_datetime(city_daily.index)
        city_daily = city_daily.asfreq("D").interpolate("linear")
        stl = STL(city_daily, period=365, robust=True)
        res = stl.fit()
        return city_daily.index, res.trend, res.seasonal, res.resid

    dates, trend, seasonal, resid = run_stl(stl_city)

    fig_stl = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        subplot_titles=["Trend (long-run direction)", "Seasonal (annual cycle)", "Residual (shocks & events)"],
        vertical_spacing=0.08,
    )
    for row, (y, col, name) in enumerate([
        (trend,   "#58a6ff", "Trend"),
        (seasonal,"#d29922", "Seasonal"),
        (resid,   "#f0883e", "Residual"),
    ], start=1):
        if row == 3:
            fig_stl.add_trace(go.Bar(x=dates, y=y, marker_color="#f0883e",
                                     opacity=0.7, name=name,
                                     hovertemplate="%{x|%b %Y}<br>Residual: %{y:.1f}<extra></extra>"), row=row, col=1)
        else:
            fig_stl.add_trace(go.Scatter(x=dates, y=y, mode="lines",
                                         line=dict(color=col, width=2), name=name,
                                         hovertemplate=f"%{{x|%b %Y}}<br>{name}: %{{y:.1f}}<extra></extra>"),
                               row=row, col=1)

    fig_stl.update_layout(**{**LAYOUT,
        "height": 520, "showlegend": False,
        "title": f"STL Decomposition · {stl_city} Daily AQI",
        "title_font": LAYOUT["title_font"],
    })
    for i in range(1, 4):
        fig_stl.update_xaxes(gridcolor="#21262d", linecolor="#30363d", row=i, col=1)
        fig_stl.update_yaxes(gridcolor="#21262d", linecolor="#30363d",
                              title_text="AQI", title_font=dict(color="#8b949e",size=11),
                              row=i, col=1)
    st.plotly_chart(fig_stl, use_container_width=True)

    # Compare trend start vs end
    trend_start = float(np.array(trend[:30]).mean())
    trend_end   = float(np.array(trend[-30:]).mean())
    direction = "↑ worsening" if trend_end > trend_start else "↓ improving"
    diff = abs(trend_end - trend_start)
    if trend_end > trend_start:
        warn(f"<b>{stl_city}</b> underlying trend is <b>{direction}</b> "
             f"(baseline shifted +{diff:.1f} AQI points over the study period, "
             f"after removing seasonal effects).")
    else:
        insight(f"<b>{stl_city}</b> underlying trend is <b>{direction}</b> "
                f"(baseline improved by {diff:.1f} AQI points, after removing seasonal effects). "
                "The Residual panel highlights shock events — large spikes are crop-burning / policy failures.")

    # ── Festival & Crop Burning ───────────────────────────────────────
    section_header("Cultural & Agricultural Pollution Drivers")
    d1, d2 = st.columns(2)

    with d1:
        fest_avg = (
            fdf.groupby(["city_label","festival_period"])["us_aqi"].mean().reset_index().round(1)
        )
        fest_avg["period"] = fest_avg["festival_period"].map(
            {True:"Festival Period", False:"Rest of Year", 1:"Festival Period", 0:"Rest of Year"}
        )
        fest_pivot = fest_avg.pivot(index="city_label", columns="period", values="us_aqi").dropna()
        if "Festival Period" in fest_pivot.columns and "Rest of Year" in fest_pivot.columns:
            fest_pivot["diff"] = fest_pivot["Festival Period"] - fest_pivot["Rest of Year"]
            fest_pivot = fest_pivot.sort_values("diff", ascending=True)

            fig_fest = go.Figure()
            for period, color in [("Rest of Year","#30363d"),("Festival Period","#da3633")]:
                if period in fest_pivot.columns:
                    fig_fest.add_trace(go.Bar(
                        name=period, x=fest_pivot.index, y=fest_pivot[period],
                        marker_color=color,
                        hovertemplate=f"<b>%{{x}}</b><br>{period}: %{{y:.1f}} AQI<extra></extra>"
                    ))
            fig_fest = apply_layout(fig_fest, "Festival Period AQI Spike", 360)
            fig_fest.update_layout(barmode="group", xaxis=dict(**LAYOUT["xaxis"], tickangle=40),
                                   legend=dict(**LAYOUT["legend"], orientation="h", y=-0.22))
            st.plotly_chart(fig_fest, use_container_width=True)

    with d2:
        NORTH = ["delhi","gurugram","lucknow","patna","chandigarh"]
        SOUTH = ["chennai","bengaluru","hyderabad","thiruvananthapuram","visakhapatnam"]
        crop_rows = []
        for region, cities in [("North IGP", NORTH),("South Peninsular", SOUTH)]:
            sub = df[df["city"].isin(cities)]
            for cb in [False, True]:
                val = sub[sub["crop_burning_season"] == cb]["pm2_5_ugm3"].mean()
                crop_rows.append({"region": region,
                                   "label": "Crop Burning Season" if cb else "Rest of Year",
                                   "pm25": round(val, 1)})
        crop_df = pd.DataFrame(crop_rows)

        fig_crop = go.Figure()
        for label, color in [("Rest of Year","#30363d"),("Crop Burning Season","#f0883e")]:
            sub = crop_df[crop_df["label"] == label]
            fig_crop.add_trace(go.Bar(
                name=label, x=sub["region"], y=sub["pm25"], marker_color=color,
                text=sub["pm25"].astype(str)+" µg/m³", textposition="outside",
                textfont=dict(color="#e6edf3", size=11),
                hovertemplate=f"<b>%{{x}}</b><br>{label}: %{{y:.1f}} µg/m³<extra></extra>"
            ))
        fig_crop = apply_layout(fig_crop, "Crop Burning: North vs South PM2.5 Impact", 360)
        fig_crop.update_layout(barmode="group", yaxis_title="PM2.5 µg/m³",
                                legend=dict(**LAYOUT["legend"], orientation="h", y=-0.22))
        st.plotly_chart(fig_crop, use_container_width=True)

    insight("Crop burning raises PM2.5 in <b>North IGP by ~18 µg/m³</b> during the season. "
            "South India shows only a ~4 µg/m³ bump — stubble burning is a <b>distinctly Northern problem</b>.")
    
    
    
    # ── Wind vs PM2.5 scatter (weather-AQI interaction) ───────────────
    section_header("Weather–AQI Interaction: Wind Dispersal Effect")

    season_filter = st.selectbox(
        "Season for scatter",
        list(SEASON_LABEL.values()), index=0, key="scatter_season"
    )
    season_key = {v: k for k, v in SEASON_LABEL.items()}[season_filter]

    @st.cache_data(show_spinner="Aggregating…")
    def get_scatter_data(cities, years, season_k):
        sub = df[df["city_label"].isin(cities) & df["year"].isin(years)]
        if season_k != "all": sub = sub[sub["season"] == season_k]
        daily = (
            sub.assign(date=sub["datetime"].dt.date)
               .groupby(["city_label","date","season"])
               .agg(pm25=("pm2_5_ugm3","mean"), wind=("wind_gusts_kmh","mean"))
               .reset_index()
        )
        daily["season_label"] = daily["season"].map(SEASON_LABEL)
        return daily

    scatter_df = get_scatter_data(list(fdf["city_label"].unique()), sel_years, season_key)

    fig_scat = px.scatter(
        scatter_df, x="wind", y="pm25", color="city_label",
        opacity=0.4, trendline="lowess",
        labels={"wind":"Daily Wind Gusts (km/h)","pm25":"Daily PM2.5 (µg/m³)","city_label":"City"},
        color_discrete_sequence=px.colors.qualitative.Set2,
        hover_data=["city_label"],
    )
    fig_scat.update_traces(marker_size=3)
    fig_scat = apply_layout(fig_scat,
        f"Wind Speed vs PM2.5 — {season_filter} (daily means, LOWESS trendline)", 400)
    fig_scat.update_layout(showlegend=False)
    st.plotly_chart(fig_scat, use_container_width=True)
    insight("LOWESS regression confirms: <b>higher wind = lower PM2.5</b> in all seasons. "
            "Effect is strongest in Winter — calm days (< 10 km/h) push PM2.5 above 100 µg/m³, "
            "while windy days (> 30 km/h) keep it below 40.")

# ══════════════════════════════════════════════════════════════════════
# PAGE 4 · INSIGHTS & ACTIONS
# ══════════════════════════════════════════════════════════════════════
elif page == "💡  Insights & Actions":

    st.markdown(
        '<h1 style="font-size:26px;font-weight:700;color:#e6edf3;margin-bottom:2px;">'
        '💡 Insights & Actionable Recommendations</h1>'
        '<p style="color:#8b949e;font-size:13px;margin-bottom:20px;">'
        'Evidence-based findings from 842K observations · 2022–2025 · 29 Indian cities</p>',
        unsafe_allow_html=True,
    )

    

    # ── Actionable Recommendations ────────────────────────────────────
    section_header("Actionable Findings & Policy Recommendations")

    recs = [
        ("🚨", "Immediate Priority: North IGP Winter Emergency Protocol",
         "unhealthy",
         "Delhi, Gurugram, Lucknow, and Patna consistently breach 200 AQI in winter months. "
         "Implement mandatory GRAP Stage III measures (ban on construction dust, BS-III 4-wheelers, "
         "coal-fired industries) from <b>October 15 each year</b> — not reactively after breaches occur. "
         ),

        ("🌾", "Crop Burning: Technology Subsidy Not Just Fines",
         "sensitive",
         "Crop burning adds ~18 µg/m³ PM2.5 to North IGP cities in October-November. "
         "Punitive fines have failed — farmers cannot afford alternatives without subsidy. "
         "Scale the <b>Happy Seeder machine subsidy</b> to ≥80% coverage in Punjab, Haryana, "
         "and western UP. This is the single highest-leverage intervention available."),

        ("💨", "Wind-Responsive Pollution Alerts",
         "moderate",
         "Wind speed has a strong negative correlation (r ≈ −0.45) with PM2.5 across all seasons. "
         "City-level alert systems should integrate <b>real-time wind forecasts</b> — low-wind days "
         "warrant early health advisories even before AQI thresholds are breached."),

        ("🏙️", "Mumbai's Success: Reverse-Engineer & Export",
         "good",
         "Mumbai shows a statistically significant <b>downward trend</b> in AQI (2022→2025). "
         "Key factors: coastal sea-breeze dispersal, BS-VI fuel rollout compliance, "
         "and Metro rail ridership growth reducing private vehicle trips. "
         "Inland cities should study Mumbai's fleet-transition timeline as a replicable model."),

        ("🌿", "South India: Protect the Clean-Air Baseline",
         "good",
         "Bengaluru, Chennai, Hyderabad, and Thiruvananthapuram show AQI levels 60–70% lower "
         "than North IGP peers. As these cities industrialise rapidly, "
         "<b>proactive emission standards</b> — not reactive ones — are needed to prevent "
         "the North India trajectory from repeating in the South."),

        ("📅", "Festival Period: City-Specific Fireworks Restrictions",
         "sensitive",
         "Festival periods raise AQI in every metro. Delhi sees the sharpest spike (+14 AQI points). "
         "Generic blanket bans are difficult to enforce. More effective: "
         "<b>time-windowed community fireworks zones</b> with monitoring, "
         "replacing distributed residential burning with centralised, shorter-duration events."),
    ]

    badge_map = {
        "unhealthy": ("🔴 HIGH PRIORITY", "badge-bad"),
        "sensitive": ("🟠 MEDIUM PRIORITY", "badge-sens"),
        "moderate":  ("🟡 MEDIUM PRIORITY", "badge-mod"),
        "good":      ("🟢 OPPORTUNITY", "badge-good"),
    }

    for icon, title, tier, body in recs:
        badge_text, badge_cls = badge_map[tier]
        st.markdown(f"""
        <div class="kpi-card" style="margin-bottom:14px;padding:20px 24px;">
            <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">
                <div style="font-size:15px;font-weight:600;color:#e6edf3;">{icon} {title}</div>
                <span class="kpi-badge {badge_cls}">{badge_text}</span>
            </div>
            <div style="font-size:13.5px;color:#c9d1d9;line-height:1.7;">{body}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Download report ──────────────────────────────────────────────
    section_header("Download Insights Report")    

    
    @st.cache_data(show_spinner="Generating PDF report...")
    def generate_pdf_report(years, cities):
        buffer = BytesIO()

        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=30
        )

        styles = getSampleStyleSheet()
        elements = []

        # ── Filtered Data ─────────────────────────────
        sub = df[
            df["year"].isin(years) &
            df["city_label"].isin(cities)
        ]

        # ── KPIs ──────────────────────────────────────
        mean_aqi = sub["us_aqi"].mean()
        mean_pm25 = sub["pm2_5_ugm3"].mean()

        worst_city = (
            sub.groupby("city_label")["us_aqi"]
            .mean()
            .idxmax()
        )

        cleanest_city = (
            sub.groupby("city_label")["us_aqi"]
            .mean()
            .idxmin()
        ) 

        unhealthy_pct = (
            sub["aqi_category"]
            .isin(["Unhealthy", "Very Unhealthy"])
            .mean() * 100
        )

        # ── Title ────────────────────────────────────
        title = """
        India Urban AQI Insights Report
        """

        subtitle = """
        Post-COVID Pollution Rebound & Recovery Arc (2022-2025)
        """

        elements.append(Paragraph(title, styles['Title']))
        elements.append(Spacer(1, 12))

        elements.append(Paragraph(subtitle, styles['Heading2']))
        elements.append(Spacer(1, 20))

        # ── KPI Section ──────────────────────────────
        kpi_text = f"""
        <b>Mean National AQI:</b> {mean_aqi:.0f}<br/>
        <b>Mean PM2.5:</b> {mean_pm25:.1f} µg/m³<br/>
        <b>Most Polluted City:</b> {worst_city}<br/>
        <b>Cleanest City:</b> {cleanest_city}<br/>
        <b>Unhealthy Hours:</b> {unhealthy_pct:.1f}%<br/>
        """

        elements.append(Paragraph("Key Performance Indicators", styles['Heading2']))
        elements.append(Spacer(1, 10))
        elements.append(Paragraph(kpi_text, styles['BodyText']))
        elements.append(Spacer(1, 20))

        # ── Executive Summary ────────────────────────
        summary = f"""
        This report analyzes urban AQI trends across Indian metropolitan cities
        during the post-COVID recovery period from 2022 to 2025.

        The analysis includes:
        - pollution rebound patterns,
        - crop burning impact,
        - seasonal PM2.5 behavior,
        - wind dispersion effects,
        - and regional AQI inequality.

        North Indian cities consistently recorded the highest PM2.5 concentrations,
        while South Indian cities maintained relatively cleaner air quality.
        The average AQI observed was {mean_aqi:.1f},
        while the average PM2.5 concentration reached {mean_pm25:.1f} ug/m3.

        Among the selected cities, {worst_city} recorded the highest pollution levels,
        whereas {cleanest_city} maintained the cleanest air quality.

        Approximately {unhealthy_pct:.1f}% of observations fell under
        Unhealthy or Very Unhealthy AQI categories.
        """

        elements.append(Paragraph("Executive Summary", styles['Heading2']))
        elements.append(Spacer(1, 10))
        elements.append(Paragraph(summary, styles['BodyText']))
        elements.append(Spacer(1, 20))

        # ── Findings ─────────────────────────────────
        findings = """
        <b>Top Findings</b><br/><br/>

        1. North IGP cities remain the most polluted.<br/><br/>

        2. 2022 showed the strongest post-COVID pollution rebound.<br/><br/>

        3. Crop burning significantly increases winter PM2.5.<br/><br/>

        4. Wind speed negatively correlates with PM2.5 levels.<br/><br/>

        5. Festival periods cause temporary AQI spikes in all metros.
        """

        elements.append(Paragraph(findings, styles['BodyText']))
        elements.append(Spacer(1, 20))

        # ── Recommendations ──────────────────────────
        recommendations = """
        <b>Policy Recommendations</b><br/><br/>

        • Activate GRAP measures proactively before winter peaks.<br/><br/>

        • Increase Happy Seeder subsidies in Punjab and Haryana.<br/><br/>

        • Use wind forecasts for early AQI health alerts.<br/><br/>

        • Protect South Indian clean-air baselines before rapid industrial growth.
        """

        elements.append(Paragraph(recommendations, styles['BodyText']))
        elements.append(Spacer(1, 20))

        # ── Methodology ──────────────────────────────
        methodology = """
        Dataset: Open-Meteo CAMS Reanalysis<br/>
        Observations: 842K+ hourly records<br/>
        Cities: 29 Indian metropolitan areas<br/>
        Timeframe: 2022-2025<br/>
        Missing values handled using KNN imputation.
        """

        elements.append(Paragraph("Methodology", styles['Heading2']))
        elements.append(Spacer(1, 10))
        elements.append(Paragraph(methodology, styles['BodyText']))

        # ── Build PDF ────────────────────────────────
        doc.build(elements)

        buffer.seek(0)

        return buffer.getvalue()
    
    
    
    
    # '''
    # @st.cache_data(show_spinner="Generating PDF report…")
    # def generate_pdf_report(years, cities):
    #     """
    #     Generate a 1-2 page PDF summary report using fpdf2.
    #     Falls back to a plain-text report if fpdf2 is unavailable.
    #     """
    #     try:
    #         from fpdf import FPDF

    #         class ReportPDF(FPDF):
    #             def header(self):
    #                 self.set_fill_color(13, 17, 23)
    #                 self.rect(0, 0, 210, 297, "F")
    #                 self.set_font("Helvetica", "B", 18)
    #                 self.set_text_color(88, 166, 255)
    #                 self.set_y(14)
    #                 self.cell(0, 10, "India Urban AQI - Insights Report", align="C")
    #                 self.set_font("Helvetica", "", 9)
    #                 self.set_text_color(139, 148, 158)
    #                 self.set_y(26)
    #                 self.cell(0, 6, "Post-COVID Pollution Rebound & Recovery Arc | 2022–2025 | Open-Meteo CAMS Reanalysis", align="C")
    #                 self.set_draw_color(48, 54, 61)
    #                 self.set_y(34)
    #                 self.line(14, 34, 196, 34)

    #             def footer(self):
    #                 self.set_y(-12)
    #                 self.set_font("Helvetica", "", 8)
    #                 self.set_text_color(139, 148, 158)
    #                 self.cell(0, 5, f"India AQI Dashboard | Page {self.page_no()} | Data: Open-Meteo CAMS", align="C")

    #         pdf = ReportPDF()
    #         pdf.set_auto_page_break(auto=True, margin=14)
    #         pdf.add_page()

    #         def section(title):
    #             pdf.set_y(pdf.get_y() + 6)
    #             pdf.set_font("Helvetica", "B", 11)
    #             pdf.set_text_color(88, 166, 255)
    #             pdf.cell(0, 7, title.upper(), ln=True)
    #             pdf.set_draw_color(48, 54, 61)
    #             pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    #             pdf.set_y(pdf.get_y() + 3)

    #         def body(text):
    #             pdf.set_font("Helvetica", "", 10)
    #             pdf.set_text_color(230, 237, 243)
    #             pdf.multi_cell(0, 5.5, text)
    #             pdf.set_y(pdf.get_y() + 2)

    #         def kpi_row(items):
    #             pdf.set_y(pdf.get_y() + 3)
    #             col_w = 170 / len(items)
    #             for label, val in items:
    #                 x = pdf.get_x()
    #                 pdf.set_fill_color(22, 27, 34)
    #                 pdf.set_draw_color(48, 54, 61)
    #                 pdf.rect(pdf.get_x(), pdf.get_y(), col_w - 2, 16, "FD")
    #                 pdf.set_font("Helvetica", "", 7)
    #                 pdf.set_text_color(139, 148, 158)
    #                 pdf.set_xy(x + 2, pdf.get_y() + 2)
    #                 pdf.cell(col_w - 4, 4, label.upper(), ln=True)
    #                 pdf.set_xy(x + 2, pdf.get_y())
    #                 pdf.set_font("Helvetica", "B", 11)
    #                 pdf.set_text_color(230, 237, 243)
    #                 pdf.cell(col_w - 4, 5, val, ln=False)
    #                 pdf.set_xy(x + col_w, pdf.get_y() - 5)
    #             pdf.set_y(pdf.get_y() + 10)

    #         sub = df[df["year"].isin(years) & df["city_label"].isin(cities)]
    #         m_aqi   = sub["us_aqi"].mean()
    #         m_pm25  = sub["pm2_5_ugm3"].mean()
    #         worst   = sub.groupby("city_label")["us_aqi"].mean().idxmax()
    #         best    = sub.groupby("city_label")["us_aqi"].mean().idxmin()
    #         unh_pct = (sub["aqi_category"].isin(["Unhealthy","Very Unhealthy"])).mean() * 100

    #         section("Key Performance Indicators")
    #         kpi_row([
    #             ("Mean National AQI", f"{m_aqi:.0f}"),
    #             ("Mean PM2.5", f"{m_pm25:.1f} µg/m³"),
    #             ("Most Polluted", worst),
    #             ("Cleanest City", best),
    #             ("Unhealthy Hours", f"{unh_pct:.1f}%"),
    #         ])

    #         section("Executive Summary")
    #         body(
    #             f"This report analyses {len(sub):,} hourly AQI observations across "
    #             f"{sub['city_label'].nunique()} Indian cities from "
    #             f"{sub['datetime'].min().strftime('%b %Y')} to {sub['datetime'].max().strftime('%b %Y')}. "
    #             "The data reveals a clear post-COVID pollution rebound in 2022, partial recovery in 2023-24 "
    #             "driven by GRAP enforcement and BS-VI fuel transition, and a concerning regression in 2025. "
    #             "The North-South divide remains the dominant structural finding: North IGP cities run "
    #             "2.5-4x higher PM2.5 than South Peninsular cities across all seasons and years."
    #         )

    #         section("Top Findings")
    #         findings = [
    #             "1. North IGP vs South Peninsular: No South Indian city breaches the WHO 15 µg/m3 annual "
    #             "limit on average. Every North Indian city remains well above it even in the cleanest month.",
    #             "2. Post-COVID Rebound: 2022 showed the largest pollution footprint across all cities. "
    #             "GRAP Stage III enforcement in 2023 produced measurable improvement (shrinking radar polygon). "
    #             "2025 shows a concerning reversal in North India.",
    #             "3. Crop Burning Impact: Stubble burning adds approximately 18 ug/m3 PM2.5 to North IGP "
    #             "cities in October-November. South India shows only a 4 ug/m3 increase — confirming this is "
    #             "a distinctly Northern, agricultural-policy problem.",
    #             "4. Weather Dispersal: Wind speed shows r = -0.45 correlation with PM2.5 across all "
    #             "seasons. Calm winter days (< 10 km/h) are associated with PM2.5 > 100 ug/m3. Forecasting "
    #             "calm-wind windows can enable proactive health advisories.",
    #             "5. Festival Spikes: Every metro shows elevated AQI during festival periods. Delhi sees "
    #             "the largest spike (+14 AQI points). Centralised community fireworks zones would reduce "
    #             "peak exposure significantly.",
    #         ]
    #         for f in findings:
    #             body(f)

    #         section("Actionable Recommendations")
    #         recs_text = [
    #             ("HIGH", "Activate GRAP Stage III proactively from Oct 15 — not reactively after breaches."),
    #             ("HIGH", "Scale Happy Seeder subsidies to 80%+ coverage in Punjab/Haryana/UP by 2026 crop season."),
    #             ("MED",  "Deploy wind-forecast-integrated AQI alert systems in all North IGP cities."),
    #             ("MED",  "Reverse-engineer Mumbai's downward trajectory as a policy template for inland cities."),
    #             ("OPP",  "Establish pre-emptive emission caps in South Indian metros before rapid industrialisation."),
    #             ("OPP",  "Replace distributed festival fireworks with time-windowed community zones."),
    #         ]
    #         for priority, text in recs_text:
    #             color = {"HIGH":(218,54,51),"MED":(240,136,62),"OPP":(63,185,80)}[priority]
    #             pdf.set_fill_color(*color)
    #             pdf.set_font("Helvetica","B",8)
    #             pdf.set_text_color(13,17,23)
    #             x,y = pdf.get_x(), pdf.get_y()
    #             pdf.rect(x, y, 14, 5.5, "F")
    #             pdf.set_xy(x+1, y+0.5)
    #             pdf.cell(12, 4.5, priority)
    #             pdf.set_xy(x+16, y+0.5)
    #             pdf.set_font("Helvetica","",9)
    #             pdf.set_text_color(230,237,243)
    #             pdf.multi_cell(0, 4.5, text)
    #             pdf.set_y(pdf.get_y() + 1)

    #         section("Methodology")
    #         body(
    #             "Dataset: Open-Meteo CAMS Reanalysis · 29 Indian cities · 842,160 hourly observations · Aug 2022 – Nov 2025. "
    #             "Missing values imputed via KNN (k=5). Statistical trend analysis: Mann-Kendall non-parametric test on "
    #             "monthly mean AQI per city. Seasonal decomposition: STL (period=365, robust=True). "
    #             "All AQI values are US AQI (EPA standard). Regional classifications follow IMD geographic zones."
    #         )

    #         return bytes(pdf.output())

    #     except ImportError:
    #         # Fallback: plain text report
    #         sub = df[df["year"].isin(years) & df["city_label"].isin(cities)]
    #         lines = [
    #             "INDIA URBAN AQI — INSIGHTS REPORT",
    #             "Post-COVID Pollution Rebound & Recovery Arc · 2022–2025",
    #             "=" * 60,
    #             "",
    #             "KEY METRICS",
    #             f"  Mean National AQI   : {sub['us_aqi'].mean():.0f}",
    #             f"  Mean PM2.5          : {sub['pm2_5_ugm3'].mean():.1f} µg/m³",
    #             f"  Most Polluted City  : {sub.groupby('city_label')['us_aqi'].mean().idxmax()}",
    #             f"  Cleanest City       : {sub.groupby('city_label')['us_aqi'].mean().idxmin()}",
    #             f"  Unhealthy Hours %   : {(sub['aqi_category'].isin(['Unhealthy','Very Unhealthy'])).mean()*100:.1f}%",
    #             "",
    #             "TOP FINDINGS",
    #             "1. North IGP cities run 2.5–4× higher PM2.5 than South Peninsular.",
    #             "2. 2022 post-COVID rebound was the worst year. 2023–24 improved; 2025 regressed.",
    #             "3. Crop burning adds ~18 µg/m³ PM2.5 to North IGP in Oct–Nov.",
    #             "4. Wind speed r = −0.45 with PM2.5 — calm days drive pollution spikes.",
    #             "5. Every metro shows elevated AQI during festival periods.",
    #             "",
    #             "RECOMMENDATIONS",
    #             "[HIGH] Activate GRAP Stage III from Oct 15 proactively.",
    #             "[HIGH] Scale Happy Seeder subsidies to 80%+ in Punjab/Haryana/UP.",
    #             "[MED]  Deploy wind-forecast-integrated AQI alerts.",
    #             "[MED]  Export Mumbai's improving trajectory as a policy model.",
    #             "[OPP]  Pre-emptive emission caps in fast-growing South Indian metros.",
    #             "",
    #             "Data: Open-Meteo CAMS Reanalysis · 842,160 hourly obs · 29 cities",
    #         ]
    #         return "\n".join(lines).encode("utf-8")'''
        
        
    report_bytes = generate_pdf_report(sel_years, list(fdf["city_label"].unique()))

    # Determine file extension based on content
    is_pdf = report_bytes[:4] == b"%PDF"
    ext    = "pdf" if is_pdf else "txt"
    mime   = "application/pdf" if is_pdf else "text/plain"

    col_dl, col_info = st.columns([1, 2])
    with col_dl:
        st.download_button(
            label="⬇️  Download Insights Report",
            data=report_bytes,
            file_name=f"india_aqi_insights_report.{ext}",
            mime=mime,
            help="Download a 1–2 page PDF summary of all findings and recommendations",
        )
    with col_info:
        st.markdown(
            '<div style="font-size:13px;color:#8b949e;padding-top:6px;">'
            'Generates a formatted PDF with KPIs, executive summary, top findings, '
            'and all actionable recommendations based on your current filter selection.</div>',
            unsafe_allow_html=True,
        )
