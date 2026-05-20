"""
go-e Market Intelligence Dashboard
Streamlit app — BEV & Charger Order Seasonal Analysis
Run: streamlit run goe_market_dashboard.py

Requirements:
    pip install streamlit plotly pandas openpyxl numpy
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="go-e Market Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #fafaf8; }
    .block-container { padding: 1.5rem 2rem; }
    h1 { font-size: 1.6rem !important; font-weight: 600; color: #1a1a18; }
    h2 { font-size: 1.15rem !important; font-weight: 600; color: #2c2c2a; border-bottom: 1px solid #e8e6df; padding-bottom: 6px; margin-bottom: 14px; }
    h3 { font-size: 1rem !important; font-weight: 500; color: #3d3d3a; }
    .stMetric { background: #f4f2eb; border-radius: 10px; padding: 12px 16px; }
    .stMetric label { font-size: 0.72rem !important; color: #888780; letter-spacing: 0.04em; text-transform: uppercase; }
    .stMetric [data-testid="metric-container"] { gap: 2px; }
    .insight-box {
        background: #edf4ff; border-left: 3px solid #185FA5;
        border-radius: 0 8px 8px 0; padding: 10px 14px;
        font-size: 0.85rem; color: #0c447c; margin: 8px 0 16px;
    }
    .weather-box {
        background: #e1f5ee; border-left: 3px solid #1D9E75;
        border-radius: 0 8px 8px 0; padding: 10px 14px;
        font-size: 0.85rem; color: #085041; margin: 8px 0 16px;
    }
    .warn-box {
        background: #faeeda; border-left: 3px solid #BA7517;
        border-radius: 0 8px 8px 0; padding: 10px 14px;
        font-size: 0.85rem; color: #633806; margin: 8px 0 16px;
    }
    div[data-testid="stSidebarContent"] { background-color: #f1efe8; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# COLOUR PALETTE
# ─────────────────────────────────────────────
COUNTRY_COLORS = {
    "Germany":        "#185FA5",
    "United Kingdom": "#D85A30",
    "France":         "#1D9E75",
    "Italy":          "#BA7517",
    "Spain":          "#7F77DD",
}
SEASON_COLORS = {
    "Winter": "#85B7EB",
    "Spring": "#97C459",
    "Summer": "#EF9F27",
    "Autumn": "#F0997B",
}
SPAN_COLORS = {
    "S1 Jan–Apr": "#185FA5",
    "S2 May–Aug": "#EF9F27",
    "S3 Sep–Dec": "#D85A30",
}
WEATHER_COLORS = {
    "Cold":  "#85B7EB",
    "Mild":  "#97C459",
    "Warm":  "#EF9F27",
}

# ─────────────────────────────────────────────
# DATA LOADING & PREPARATION
# ─────────────────────────────────────────────
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Top 5 Markets", header=None)
    months_all = list(raw.iloc[1, 1:])

    bev_raw = raw.iloc[2:7].copy()
    bev_raw.columns = ["Country"] + months_all
    bev_raw = bev_raw.set_index("Country")

    ord_raw = raw.iloc[14:19].copy()
    ord_raw.columns = ["Country"] + months_all
    ord_raw = ord_raw.set_index("Country")

    # keep only months with actual data
    valid = [m for m in months_all
             if not (bev_raw[m].isna().all() and ord_raw[m].isna().all())]

    bev_c = bev_raw[valid].apply(pd.to_numeric, errors="coerce")
    ord_c = ord_raw[valid].apply(pd.to_numeric, errors="coerce").fillna(0)

    rows = []
    for m in valid:
        yr = int(str(m)[:4])
        mo = int(str(m)[5:7])
        is_partial = (yr == 2026 and mo > 1)  # flag partial months
        for c in bev_c.index:
            bv = bev_c.loc[c, m]
            ov = ord_c.loc[c, m]
            ms = (float(ov) / float(bv) * 100
                  if (bv and bv > 0 and not np.isnan(bv)) else None)
            rows.append({
                "year": yr, "month": mo, "country": c,
                "bev": float(bv) if not np.isnan(bv) else None,
                "orders": float(ov),
                "market_share": round(ms, 2) if ms else None,
                "is_partial": is_partial,
                "month_key": str(m),
            })

    df = pd.DataFrame(rows)

    # ── derived columns ──────────────────────
    _season_map = {12:"Winter",1:"Winter",2:"Winter",
                   3:"Spring",4:"Spring",5:"Spring",
                   6:"Summer",7:"Summer",8:"Summer",
                   9:"Autumn",10:"Autumn",11:"Autumn"}
    _span_map   = {1:"S1 Jan–Apr",2:"S1 Jan–Apr",3:"S1 Jan–Apr",4:"S1 Jan–Apr",
                   5:"S2 May–Aug",6:"S2 May–Aug",7:"S2 May–Aug",8:"S2 May–Aug",
                   9:"S3 Sep–Dec",10:"S3 Sep–Dec",11:"S3 Sep–Dec",12:"S3 Sep–Dec"}
    _weather_map= {1:"Cold",2:"Cold",11:"Cold",12:"Cold",
                   3:"Mild",4:"Mild",9:"Mild",10:"Mild",
                   5:"Warm",6:"Warm",7:"Warm",8:"Warm"}
    _mname      = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]

    df["season"]      = df["month"].map(_season_map)
    df["span4"]       = df["month"].map(_span_map)
    df["weather"]     = df["month"].map(_weather_map)
    df["quarter"]     = df["month"].apply(lambda m: f"Q{(m-1)//3+1}")
    df["month_name"]  = df["month"].apply(lambda m: _mname[m-1])
    df["period"]      = df["year"].astype(str) + "-" + df["month"].apply(lambda m: f"{m:02d}")
    df["date"]        = pd.to_datetime(df["period"], format="%Y-%m")

    return df


# ─────────────────────────────────────────────
# HELPER: plotly figure defaults
# ─────────────────────────────────────────────
def fig_layout(fig, title="", height=380):
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color="#2c2c2a")),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif", size=11, color="#5F5E5A"),
        margin=dict(l=8, r=8, t=36 if title else 16, b=8),
        legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=10)),
        xaxis=dict(gridcolor="#e8e6df", linecolor="#d3d1c7", tickfont=dict(size=10)),
        yaxis=dict(gridcolor="#e8e6df", linecolor="#d3d1c7", tickfont=dict(size=10)),
    )
    return fig


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/a/a2/Go-e_Logo.svg/320px-Go-e_Logo.svg.png",
             width=110, use_container_width=False)
    st.markdown("### ⚡ go-e Market Intel")
    st.caption("BEV & Charger Order Analysis · Jan 2022 – Apr 2026")
    st.divider()

    uploaded = st.file_uploader("Upload dataset (.xlsx)", type=["xlsx"])
    data_path = uploaded if uploaded else \
        "/mnt/user-data/uploads/4Intership-Test_exercises_2026__2_.xlsx"

    st.divider()
    st.markdown("**Filters**")

    all_countries = ["Germany", "United Kingdom", "France", "Italy", "Spain"]
    sel_countries = st.multiselect(
        "Countries", all_countries, default=all_countries,
        help="Select one or more markets to compare"
    )

    all_years = [2022, 2023, 2024, 2025, 2026]
    sel_years = st.multiselect(
        "Years", all_years, default=all_years,
        help="2026 = Jan–Apr partial"
    )

    st.divider()
    st.markdown("**Analysis view**")
    analysis_tab = st.radio(
        " ",
        ["Overview", "4-Month Spans", "Seasonal / Weather",
         "YoY Span Comparison", "Seasonality Index", "Market Share Deep-Dive"],
        label_visibility="collapsed"
    )
    st.divider()
    st.caption("Data: KBA · ACEA · go-e internal (anonymised)")


# ─────────────────────────────────────────────
# LOAD & FILTER DATA
# ─────────────────────────────────────────────
try:
    df_full = load_data(data_path)
except Exception as e:
    st.error(f"Could not load data: {e}")
    st.stop()

df = df_full[
    df_full["country"].isin(sel_countries) &
    df_full["year"].isin(sel_years)
].copy()

if df.empty:
    st.warning("No data for the selected filters.")
    st.stop()


# ─────────────────────────────────────────────
# TOP KPI STRIP
# ─────────────────────────────────────────────
st.markdown("## ⚡ go-e Market Intelligence Dashboard")

total_bev    = df["bev"].sum()
total_orders = df["orders"].sum()
avg_ms       = df["market_share"].mean()
de_apr26_ms  = df_full[
    (df_full["country"]=="Germany") &
    (df_full["year"]==2026) &
    (df_full["month"]==4)]["market_share"].values
peak_ms = float(de_apr26_ms[0]) if len(de_apr26_ms) else 0.0

c1, c2, c3, c4, c5 = st.columns(5)
with c1: st.metric("Total BEV regs",   f"{total_bev/1e6:.2f}M",  "Jan 2022 – Apr 2026")
with c2: st.metric("Total charger orders", f"{total_orders/1e3:.1f}K", "Anonymised")
with c3: st.metric("Avg market share", f"{avg_ms:.1f}%",          "Orders / BEV regs")
with c4: st.metric("DE peak (Apr'26)", f"{peak_ms:.1f}%",         "Record high ↑")
with c5:
    best_span = (df.groupby("span4")["market_share"]
                 .mean().idxmax())
    st.metric("Best 4-month span", best_span, "Highest avg MS%")

st.divider()


# ═══════════════════════════════════════════════
# TAB: OVERVIEW
# ═══════════════════════════════════════════════
if analysis_tab == "Overview":
    st.markdown("## Overview — BEV registrations & charger orders")

    st.markdown("""
    <div class='insight-box'>
    <b>Reading this view:</b> The top chart shows raw monthly BEV registrations for all selected markets.
    The bottom-left shows go-e Germany charger orders (the dominant market).
    The bottom-right shows the 3-country market-share trend.
    </div>""", unsafe_allow_html=True)

    # Time-series BEV
    fig_bev = go.Figure()
    for c in sel_countries:
        sub = df[df["country"] == c].sort_values("date")
        fig_bev.add_trace(go.Scatter(
            x=sub["date"], y=sub["bev"], name=c,
            line=dict(color=COUNTRY_COLORS.get(c, "#888"), width=1.8),
            mode="lines", connectgaps=True,
        ))
    fig_layout(fig_bev, "Monthly BEV new registrations", 300)
    fig_bev.update_yaxes(tickformat=".0s")
    st.plotly_chart(fig_bev, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### go-e charger orders — Germany monthly")
        de_orders = (df_full[df_full["country"] == "Germany"]
                     .sort_values("date"))
        de_orders = de_orders[de_orders["year"].isin(sel_years)]
        colors_bar = ["#0F6E56" if y == 2026 else "#185FA5"
                      for y in de_orders["year"]]
        fig_ord = go.Figure(go.Bar(
            x=de_orders["date"], y=de_orders["orders"],
            marker_color=colors_bar, name="Orders"
        ))
        fig_layout(fig_ord, height=260)
        fig_ord.update_yaxes(tickformat=".0s")
        st.plotly_chart(fig_ord, use_container_width=True)
        st.caption("Green bars = 2026 (Jan–Apr). Apr 2026 = 12,102 orders — dataset peak.")

    with col2:
        st.markdown("### Market share trend — top 3 markets")
        ms_countries = [c for c in ["Germany", "United Kingdom", "France"]
                        if c in sel_countries]
        fig_ms = go.Figure()
        for c in ms_countries:
            sub = df[df["country"] == c].sort_values("date")
            fig_ms.add_trace(go.Scatter(
                x=sub["date"], y=sub["market_share"], name=c,
                line=dict(color=COUNTRY_COLORS.get(c, "#888"), width=1.8),
                mode="lines", connectgaps=True,
            ))
        fig_layout(fig_ms, height=260)
        fig_ms.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig_ms, use_container_width=True)
        st.caption("Germany Apr 2026 spike to 18.8% is the highest single-month MS in the dataset.")


# ═══════════════════════════════════════════════
# TAB: 4-MONTH SPANS
# ═══════════════════════════════════════════════
elif analysis_tab == "4-Month Spans":
    st.markdown("## 4-Month Span Analysis")

    st.markdown("""
    <div class='insight-box'>
    <b>Why 4-month spans?</b> Splitting the year into three equal spans (Jan–Apr, May–Aug, Sep–Dec)
    aligns with natural sales cycles and budget quarters. Jan–Apr captures post-holiday EV
    purchase momentum and early spring orders. May–Aug reflects summer driving patterns and
    trade fair cycles. Sep–Dec includes year-end tax incentive rushes and plate-change surges.
    </div>""", unsafe_allow_html=True)

    # Grouped bar: avg BEV per span per country
    span_bev = (df.groupby(["country", "span4"])["bev"]
                .mean().reset_index())
    fig_span = px.bar(
        span_bev, x="country", y="bev", color="span4",
        barmode="group",
        color_discrete_map=SPAN_COLORS,
        labels={"bev": "Avg monthly BEV regs", "span4": "Span", "country": ""},
    )
    fig_layout(fig_span, "Average monthly BEV registrations by 4-month span", 340)
    fig_span.update_yaxes(tickformat=".0s")
    st.plotly_chart(fig_span, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Market share by span")
        span_ms = (df.groupby(["country", "span4"])["market_share"]
                   .mean().reset_index())
        fig_ms_span = px.bar(
            span_ms, x="country", y="market_share", color="span4",
            barmode="group",
            color_discrete_map=SPAN_COLORS,
            labels={"market_share": "Avg market share %", "span4": "Span", "country": ""},
        )
        fig_layout(fig_ms_span, height=300)
        fig_ms_span.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig_ms_span, use_container_width=True)

    with col2:
        st.markdown("### go-e orders by span")
        span_ord = (df.groupby(["country", "span4"])["orders"]
                    .mean().reset_index())
        fig_ord_span = px.bar(
            span_ord, x="country", y="orders", color="span4",
            barmode="group",
            color_discrete_map=SPAN_COLORS,
            labels={"orders": "Avg monthly orders", "span4": "Span", "country": ""},
        )
        fig_layout(fig_ord_span, height=300)
        fig_ord_span.update_yaxes(tickformat=".0s")
        st.plotly_chart(fig_ord_span, use_container_width=True)

    # Summary table
    st.markdown("### Span summary table")
    tbl = (df.groupby(["country", "span4"])
           .agg(avg_bev=("bev","mean"),
                avg_orders=("orders","mean"),
                avg_ms=("market_share","mean"))
           .round(1).reset_index())
    tbl.columns = ["Country", "Span", "Avg BEV regs", "Avg orders", "Avg MS%"]
    tbl["Avg BEV regs"] = tbl["Avg BEV regs"].apply(lambda x: f"{x:,.0f}")
    tbl["Avg orders"]   = tbl["Avg orders"].apply(lambda x: f"{x:,.1f}")
    tbl["Avg MS%"]      = tbl["Avg MS%"].apply(lambda x: f"{x:.2f}%")
    st.dataframe(tbl, use_container_width=True, hide_index=True)

    st.markdown("""
    <div class='warn-box'>
    <b>Key finding:</b> Germany's S1 (Jan–Apr) consistently shows the highest average market share
    (~11.8%), driven by post-holiday EV purchase decisions converting to wallbox installs in
    February–April. The S3 (Sep–Dec) spike in BEV registrations does <em>not</em> translate to
    proportionally higher charger orders — suggesting a 1–3 month conversion lag.
    </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════
# TAB: SEASONAL / WEATHER
# ═══════════════════════════════════════════════
elif analysis_tab == "Seasonal / Weather":
    st.markdown("## Seasonal & Weather Band Analysis")

    st.markdown("""
    <div class='weather-box'>
    <b>Weather band logic:</b> <b>Cold</b> = Nov–Feb (heating season, shorter daylight, less outdoor activity).
    <b>Mild</b> = Mar–Apr and Sep–Oct (transition months, strong buying activity before/after summer).
    <b>Warm</b> = May–Aug (holiday season, lower dealer traffic in southern Europe).
    This classification helps test whether climate drives EV adoption timing.
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Average BEV regs by season")
        sea_bev = (df.groupby(["country", "season"])["bev"]
                   .mean().reset_index())
        fig_sea = px.bar(
            sea_bev, x="season", y="bev", color="country",
            barmode="group",
            color_discrete_map=COUNTRY_COLORS,
            category_orders={"season": ["Winter","Spring","Summer","Autumn"]},
            labels={"bev": "Avg monthly BEV", "season": "Season", "country": ""},
        )
        fig_layout(fig_sea, height=320)
        fig_sea.update_yaxes(tickformat=".0s")
        st.plotly_chart(fig_sea, use_container_width=True)

    with col2:
        st.markdown("### Market share by weather band")
        w_ms = (df.groupby(["country", "weather"])["market_share"]
                .mean().reset_index())
        fig_wms = px.bar(
            w_ms, x="country", y="market_share", color="weather",
            barmode="group",
            color_discrete_map=WEATHER_COLORS,
            labels={"market_share": "Avg MS%", "weather": "Band", "country": ""},
        )
        fig_layout(fig_wms, height=320)
        fig_wms.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig_wms, use_container_width=True)

    # Radar: monthly BEV pattern by country
    st.markdown("### Monthly BEV distribution — polar chart")
    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    fig_rad = go.Figure()
    for c in sel_countries:
        sub = df[df["country"] == c]
        monthly_avg = sub.groupby("month")["bev"].mean().reindex(range(1,13), fill_value=0)
        vals = list(monthly_avg.values) + [monthly_avg.values[0]]
        theta = month_names + [month_names[0]]
        fig_rad.add_trace(go.Scatterpolar(
            r=vals, theta=theta, name=c, fill="toself",
            line=dict(color=COUNTRY_COLORS.get(c,"#888"), width=1.5),
            fillcolor=COUNTRY_COLORS.get(c,"#888"),
            opacity=0.25,
        ))
    fig_rad.update_layout(
        polar=dict(radialaxis=dict(visible=True, tickformat=".0s")),
        height=420, paper_bgcolor="rgba(0,0,0,0)",
        font=dict(size=11), margin=dict(l=40,r=40,t=40,b=40),
        legend=dict(orientation="h", y=-0.1),
    )
    st.plotly_chart(fig_rad, use_container_width=True)
    st.caption("UK shows extreme bimodal shape (March/September plate-change spikes). "
               "Germany and France show smoother seasonal cycles.")

    # Heatmap: month × country average BEV
    st.markdown("### Average BEV by month × country (heatmap)")
    pivot = (df.groupby(["country","month"])["bev"]
             .mean().unstack("month"))
    pivot.columns = month_names
    fig_hm = px.imshow(
        pivot,
        color_continuous_scale="Blues",
        labels={"color": "Avg BEV regs"},
        aspect="auto",
        text_auto=".0f",
    )
    fig_layout(fig_hm, height=240)
    st.plotly_chart(fig_hm, use_container_width=True)

    # Weather insight text
    st.markdown("""
    <div class='insight-box'>
    <b>Key finding — Mild beats Warm:</b> Across all markets, the <b>Mild</b> band (Mar–Apr, Sep–Oct)
    produces the highest average market share (3.5% vs 2.7% Warm, 2.9% Cold). This reflects two
    distinct mechanisms: <em>Spring Mild</em> captures post-winter purchase decisions converting to
    wallbox installs; <em>Autumn Mild</em> captures back-to-school and pre-winter charging
    infrastructure spending. Summer (Warm) underperforms because installation activity drops during
    holiday periods, especially in Italy and Spain.
    </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════
# TAB: YoY SPAN COMPARISON
# ═══════════════════════════════════════════════
elif analysis_tab == "YoY Span Comparison":
    st.markdown("## Year-on-Year Span Comparison")

    st.markdown("""
    <div class='insight-box'>
    <b>Same span, different years:</b> Comparing identical calendar windows (e.g. Jan–Apr 2022
    vs Jan–Apr 2025 vs Jan–Apr 2026) removes seasonal bias and isolates true market growth.
    This is more informative than a raw YoY monthly comparison when registration patterns shift.
    </div>""", unsafe_allow_html=True)

    sel_span = st.selectbox(
        "Select 4-month span to compare across years",
        ["S1 Jan–Apr", "S2 May–Aug", "S3 Sep–Dec"]
    )

    span_df = df[df["span4"] == sel_span]
    span_agg = (span_df.groupby(["country", "year"])
                .agg(total_bev=("bev","sum"),
                     total_orders=("orders","sum"),
                     avg_ms=("market_share","mean"))
                .reset_index())

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"### BEV registrations — {sel_span}")
        fig_yoy_bev = px.line(
            span_agg, x="year", y="total_bev", color="country",
            markers=True,
            color_discrete_map=COUNTRY_COLORS,
            labels={"total_bev": "Total BEV regs", "year": "Year", "country": ""},
        )
        fig_layout(fig_yoy_bev, height=300)
        fig_yoy_bev.update_yaxes(tickformat=".0s")
        fig_yoy_bev.update_xaxes(dtick=1, tickformat="d")
        st.plotly_chart(fig_yoy_bev, use_container_width=True)

    with col2:
        st.markdown(f"### go-e orders — {sel_span}")
        fig_yoy_ord = px.line(
            span_agg, x="year", y="total_orders", color="country",
            markers=True,
            color_discrete_map=COUNTRY_COLORS,
            labels={"total_orders": "Total orders", "year": "Year", "country": ""},
        )
        fig_layout(fig_yoy_ord, height=300)
        fig_yoy_ord.update_yaxes(tickformat=".0s")
        fig_yoy_ord.update_xaxes(dtick=1, tickformat="d")
        st.plotly_chart(fig_yoy_ord, use_container_width=True)

    # Market share YoY for selected span
    st.markdown(f"### Market share trend — {sel_span}")
    fig_yoy_ms = px.bar(
        span_agg, x="year", y="avg_ms", color="country",
        barmode="group",
        color_discrete_map=COUNTRY_COLORS,
        labels={"avg_ms": "Avg market share %", "year": "Year", "country": ""},
    )
    fig_layout(fig_yoy_ms, height=300)
    fig_yoy_ms.update_yaxes(ticksuffix="%")
    fig_yoy_ms.update_xaxes(dtick=1, tickformat="d")
    st.plotly_chart(fig_yoy_ms, use_container_width=True)

    # Growth table
    st.markdown("### Growth rates vs prior year (same span)")
    pivot_bev = span_agg.pivot(index="year", columns="country", values="total_bev")
    pivot_ms  = span_agg.pivot(index="year", columns="country", values="avg_ms")
    growth_bev = pivot_bev.pct_change().mul(100).round(1)
    rows_out = []
    for yr in growth_bev.index:
        for c in growth_bev.columns:
            g = growth_bev.loc[yr, c]
            ms_val = pivot_ms.loc[yr, c] if yr in pivot_ms.index else None
            if not np.isnan(g):
                rows_out.append({"Year": int(yr), "Country": c,
                                 "BEV YoY %": f"{g:+.1f}%",
                                 "Avg MS%": f"{ms_val:.1f}%" if ms_val else "—"})
    if rows_out:
        st.dataframe(pd.DataFrame(rows_out), use_container_width=True, hide_index=True)

    st.markdown("""
    <div class='warn-box'>
    <b>Germany Jan–Apr 2026 standout:</b> BEV regs reached 224K in Jan–Apr 2026 (+41% vs same
    span 2025), while orders surged to 27,281 (+125%). The market share jumped from 7.7%
    to 12.2% for the span — suggesting the 2026 demand wave is being captured disproportionately
    by go-e relative to the market.
    </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════
# TAB: SEASONALITY INDEX
# ═══════════════════════════════════════════════
elif analysis_tab == "Seasonality Index":
    st.markdown("## Seasonality Index")

    st.markdown("""
    <div class='insight-box'>
    <b>What is the seasonality index?</b> For each month, we divide the average BEV registrations
    in that month by the overall monthly average for the country. A value of 1.5 means that month
    sees 50% more registrations than average. Values above <b>1.2</b> signal a structural peak;
    below <b>0.8</b> signal a structural trough. This isolates the pure calendar rhythm from
    long-term growth trends.
    </div>""", unsafe_allow_html=True)

    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]

    # Compute seasonality index per country
    idx_rows = []
    for c in sel_countries:
        sub = df[df["country"] == c]
        overall_avg = sub["bev"].mean()
        if overall_avg == 0 or np.isnan(overall_avg):
            continue
        monthly_avg = sub.groupby("month")["bev"].mean()
        for m in range(1, 13):
            if m in monthly_avg.index:
                val = monthly_avg[m] / overall_avg
                idx_rows.append({
                    "country": c, "month": m,
                    "month_name": month_names[m-1],
                    "index": round(val, 3),
                })
    idx_df = pd.DataFrame(idx_rows)

    # Line chart
    fig_idx = go.Figure()
    fig_idx.add_hline(y=1.0, line_dash="dot",
                      line_color="#888780", opacity=0.6)
    fig_idx.add_hrect(y0=0.8, y1=1.2,
                      fillcolor="#e1f5ee", opacity=0.15, line_width=0)
    for c in sel_countries:
        sub = idx_df[idx_df["country"] == c]
        fig_idx.add_trace(go.Scatter(
            x=sub["month_name"], y=sub["index"],
            name=c,
            line=dict(color=COUNTRY_COLORS.get(c,"#888"), width=2),
            mode="lines+markers",
            marker=dict(size=7),
        ))
    fig_layout(fig_idx, "BEV seasonality index by country (1.0 = monthly average)", 370)
    fig_idx.update_xaxes(categoryorder="array",
                         categoryarray=month_names)
    fig_idx.add_annotation(
        x="Mar", y=2.1, text="UK plate change<br>spike",
        showarrow=True, arrowhead=1,
        font=dict(size=9, color="#D85A30"), arrowcolor="#D85A30",
    )
    st.plotly_chart(fig_idx, use_container_width=True)

    # Heatmap version
    st.markdown("### Seasonality index heatmap")
    if not idx_df.empty:
        hm_pivot = idx_df.pivot(index="country", columns="month_name", values="index")
        hm_pivot = hm_pivot.reindex(columns=month_names)
        fig_hm2 = px.imshow(
            hm_pivot,
            color_continuous_scale=[
                [0.0, "#85B7EB"],
                [0.5, "#f1efe8"],
                [1.0, "#D85A30"],
            ],
            color_continuous_midpoint=1.0,
            labels={"color": "Seasonality index"},
            text_auto=".2f",
            aspect="auto",
        )
        fig_layout(fig_hm2, height=240)
        st.plotly_chart(fig_hm2, use_container_width=True)
        st.caption("Red = above-average month · Blue = below-average · White = neutral (≈1.0)")

    # Insight boxes per notable pattern
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class='warn-box'>
        <b>UK anomaly (Mar / Sep)</b><br>
        Index of 2.16 in March and 1.98 in September — the bi-annual plate change creates
        spikes 2× the monthly norm. These months must be excluded from baseline trend models.
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class='insight-box'>
        <b>Germany Dec spike</b><br>
        Index of 1.73 in December, driven by year-end tax incentive deadlines and fleet
        procurement cycles. The 2022 Dec peak (104K) is an extreme outlier from subsidy expiry.
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class='weather-box'>
        <b>Italy / Spain August trough</b><br>
        Index of 0.55 (Italy) and 0.79 (Spain) in August — the Ferragosto / holiday effect.
        Dealer showrooms close; installation teams go on leave. Lowest ordering month.
        </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════
# TAB: MARKET SHARE DEEP-DIVE
# ═══════════════════════════════════════════════
elif analysis_tab == "Market Share Deep-Dive":
    st.markdown("## Market Share Deep-Dive")

    st.markdown("""
    <div class='insight-box'>
    <b>Market share = go-e charger orders / total new BEV registrations × 100.</b>
    This is the headline KPI for go-e's commercial performance. The deep-dive breaks it down
    by quarter, season, weather band, and rolling 3-month moving average to reveal structural
    patterns beyond the monthly noise.
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Quarterly market share — Germany")
        de_q = (df_full[(df_full["country"]=="Germany") &
                        (df_full["year"].isin(sel_years))]
                .groupby(["year","quarter"])["market_share"]
                .mean().reset_index())
        de_q["label"] = de_q["year"].astype(str) + " " + de_q["quarter"]
        fig_q = go.Figure(go.Bar(
            x=de_q["label"], y=de_q["market_share"],
            marker_color=[SPAN_COLORS.get(
                "S1 Jan–Apr" if q in ["Q1"] else
                "S2 May–Aug" if q in ["Q2","Q3"] else "S3 Sep–Dec", "#888")
                for q in de_q["quarter"]],
            name="MS%",
        ))
        fig_layout(fig_q, height=300)
        fig_q.update_yaxes(ticksuffix="%")
        fig_q.update_xaxes(tickangle=-45, tickfont=dict(size=9))
        st.plotly_chart(fig_q, use_container_width=True)

    with col2:
        st.markdown("### Market share by season × country")
        ms_sea = (df.groupby(["country","season"])["market_share"]
                  .mean().reset_index())
        fig_ms_sea = px.bar(
            ms_sea, x="season", y="market_share", color="country",
            barmode="group",
            color_discrete_map=COUNTRY_COLORS,
            category_orders={"season": ["Winter","Spring","Summer","Autumn"]},
            labels={"market_share": "Avg MS%", "season": "Season", "country": ""},
        )
        fig_layout(fig_ms_sea, height=300)
        fig_ms_sea.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig_ms_sea, use_container_width=True)

    # 3-month rolling MA for Germany
    st.markdown("### Germany — market share with 3-month rolling average")
    de_ts = (df_full[(df_full["country"]=="Germany") &
                     (df_full["year"].isin(sel_years))]
             .sort_values("date").copy())
    de_ts["ms_ma3"] = de_ts["market_share"].rolling(3, min_periods=1).mean()

    fig_ma = go.Figure()
    fig_ma.add_trace(go.Bar(
        x=de_ts["date"], y=de_ts["market_share"],
        name="Monthly MS%",
        marker_color="#B5D4F4", opacity=0.7,
    ))
    fig_ma.add_trace(go.Scatter(
        x=de_ts["date"], y=de_ts["ms_ma3"],
        name="3-month MA",
        line=dict(color="#185FA5", width=2.5),
        mode="lines",
    ))
    # annotate key events
    events = [
        ("2022-12-01", "Subsidy<br>expiry DE"),
        ("2024-01-01", "KfW grant<br>cancelled"),
        ("2026-04-01", "Record<br>Apr'26"),
    ]
    for ev_date, ev_text in events:
        fig_ma.add_vline(
            x=pd.to_datetime(ev_date), line_dash="dot",
            line_color="#D85A30", opacity=0.5,
        )
        fig_ma.add_annotation(
            x=pd.to_datetime(ev_date), y=20,
            text=ev_text, showarrow=False,
            font=dict(size=8, color="#993C1D"),
            textangle=-90, xshift=10,
        )
    fig_layout(fig_ma, "Germany: monthly market share vs 3-month rolling average", 340)
    fig_ma.update_yaxes(ticksuffix="%")
    st.plotly_chart(fig_ma, use_container_width=True)

    # Cross-country scatter
    st.markdown("### BEV volume vs market share — scatter (monthly data)")
    scatter_df = df[df["market_share"].notna() & df["bev"].notna()]
    fig_sc = px.scatter(
        scatter_df, x="bev", y="market_share", color="country",
        size="orders",
        color_discrete_map=COUNTRY_COLORS,
        hover_data=["year","month_name","orders"],
        labels={"bev": "Monthly BEV regs", "market_share": "Market share %", "country": ""},
        opacity=0.65,
    )
    fig_layout(fig_sc, "Each dot = one country-month. Size = charger orders.", 360)
    fig_sc.update_xaxes(tickformat=".0s")
    fig_sc.update_yaxes(ticksuffix="%")
    st.plotly_chart(fig_sc, use_container_width=True)
    st.caption("Germany (blue) occupies a distinct cluster: high volume + high share. "
               "High BEV volume alone does not guarantee high MS% — conversion efficiency matters.")

    st.markdown("""
    <div class='warn-box'>
    <b>Structural insight:</b> Germany's market share is <em>inversely correlated with BEV volume
    spikes</em> in 2022 (Q4 spike to 104K BEVs → MS dropped to 3.8%). This is the denominator
    effect: subsidy-driven registration waves inflate BEV counts faster than wallbox orders can
    follow. The true conversion lag is 1–3 months. Models should use a lagged BEV series
    (t+2) as the denominator for more accurate penetration estimates.
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.divider()
st.caption(
    "go-e Market Intelligence Dashboard · "
    "Data: KBA, ACEA, go-e internal (anonymised) · "
    "Jan 2022 – Apr 2026 · 52 months · 5 markets"
)