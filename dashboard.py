"""
Mortgage Portfolio Risk Analytics — Live Interactive Dashboard
Cross-filtering: click any chart element → all other charts dim & highlight.
Run:  python dashboard.py
Open: http://127.0.0.1:8050
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, State, callback, ctx
import warnings; warnings.filterwarnings("ignore")

# ── Data ──────────────────────────────────────────────────────────────────────
df = pd.read_csv("data/processed/mortgage_clean.csv", parse_dates=["origination_date"])

np.random.seed(42)
months     = pd.date_range("2023-01-01", "2024-12-01", freq="MS")
rate_cycle = np.concatenate([np.linspace(5.0, 7.2, 12), np.linspace(7.2, 6.5, 12)])
kpi_rows   = []
for i, m in enumerate(months):
    sf = 1 + (rate_cycle[i] - 5.0) / 20
    kpi_rows.append({
        "month": m, "avg_rate_pct": rate_cycle[i],
        "total_ead_b":        12.4 + np.random.normal(0, 0.1),
        "npl_rate_pct":       0.018 * sf * 100 + np.random.normal(0, 0.05),
        "arrears_30_pct":     0.032 * sf * 100 + np.random.normal(0, 0.08),
        "avg_nim_pct":        2.1 - (rate_cycle[i] - 5.0) * 0.08 + np.random.normal(0, 0.05),
        "expected_loss_m":    28 * sf + np.random.normal(0, 1.5),
    })
kpi = pd.DataFrame(kpi_rows)

# ── Palette ───────────────────────────────────────────────────────────────────
BRAND_BLUE  = "#003087"
BRAND_RED   = "#E31837"
BRAND_AMBER = "#E5A000"
BRAND_GREEN = "#28A745"
DIM       = "rgba(180,180,180,0.18)"

BAND_ORDER  = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]
BAND_COLORS = [BRAND_BLUE, "#1D6FA4", "#4B9CD3", BRAND_AMBER, "#F97316", BRAND_RED, "#8B0000"]
STATES      = sorted(df["state"].unique())
PURPOSES    = sorted(df["loan_purpose"].unique())
PRODUCTS    = sorted(df["product_type"].unique())
ARREARS_ORDER  = ["Current", "30-59 DPD", "60-89 DPD", "90+ DPD"]

LAYOUT_BASE = dict(
    paper_bgcolor="white", plot_bgcolor="white",
    margin=dict(l=0, r=0, t=8, b=0),
    font=dict(family="Segoe UI, Arial", size=11),
    hoverlabel=dict(bgcolor="white", font_size=12),
)

# ── UI helpers (defined before layout) ───────────────────────────────────────
def kpi_card(title, value, subtitle="", color=BRAND_BLUE, border=BRAND_BLUE):
    return html.Div([
        html.P(title,    style={"margin":"0 0 2px","fontSize":"11px","color":"#6B7280",
                                "fontWeight":"600","textTransform":"uppercase","letterSpacing":"0.04em"}),
        html.H3(value,   style={"margin":"0","fontSize":"24px","fontWeight":"700","color":color}),
        html.P(subtitle, style={"margin":"3px 0 0","fontSize":"11px","color":"#9CA3AF"}),
    ], style={
        "background":"#fff","borderRadius":"10px","padding":"16px 20px",
        "borderLeft":f"4px solid {border}",
        "boxShadow":"0 1px 6px rgba(0,0,0,0.07)","flex":"1","minWidth":"130px"
    })


def card(title, subtitle, graph_id, height=270, flex=1):
    return html.Div([
        html.H4(title,    style={"margin":"0 0 2px","color":BRAND_BLUE,"fontSize":"13px","fontWeight":"700"}),
        html.P(subtitle,  style={"margin":"0 0 8px","color":"#9CA3AF","fontSize":"11px"}),
        dcc.Graph(id=graph_id, config={"displayModeBar": graph_id=="ch-scatter"},
                  style={"height": f"{height}px"}),
    ], style={
        "background":"white","borderRadius":"10px","padding":"18px",
        "boxShadow":"0 1px 6px rgba(0,0,0,0.07)","flex":str(flex)
    })


def row(*children):
    return html.Div(list(children), style={"display":"flex","gap":"14px","padding":"0 30px 14px"})


# ── App & layout ──────────────────────────────────────────────────────────────
app = Dash(__name__, title="Mortgage Risk Dashboard",
           suppress_callback_exceptions=True)

app.layout = html.Div(style={"fontFamily":"'Segoe UI',Arial,sans-serif",
                              "background":"#F0F4F8","minHeight":"100vh"}, children=[

    dcc.Store(id="xf-store", data={}),

    # Header
    html.Div([
        html.Div([
            html.H1("Mortgage Portfolio",
                    style={"margin":"0","color":"white","fontSize":"21px","fontWeight":"700"}),
            html.P("Risk Analytics Dashboard  |  10,000 loans  |  AUD 5.3B exposure",
                   style={"margin":"1px 0 0","color":"#B8C9E8","fontSize":"12px"}),
        ]),
        html.Div([
            html.Span("● LIVE", style={"color":BRAND_GREEN,"fontWeight":"700",
                                        "fontSize":"12px","marginRight":"16px"}),
            html.Button("✕ Clear Selection", id="btn-clear", n_clicks=0, style={
                "background":"transparent","border":"1px solid rgba(255,255,255,0.4)",
                "color":"white","borderRadius":"6px","padding":"5px 14px",
                "cursor":"pointer","fontSize":"12px"
            }),
        ], style={"display":"flex","alignItems":"center"}),
    ], style={"background":BRAND_BLUE,"padding":"16px 30px","display":"flex",
              "justifyContent":"space-between","alignItems":"center",
              "boxShadow":"0 2px 8px rgba(0,0,0,0.15)"}),

    # Active selection chips
    html.Div(id="active-chips", style={
        "padding":"6px 30px","background":"#EEF2FF","borderBottom":"1px solid #C7D2FE",
        "minHeight":"30px","display":"flex","alignItems":"center","flexWrap":"wrap","gap":"6px"
    }),

    # Dropdown filters
    html.Div([
        html.Div([
            html.Label("State",   style={"fontSize":"11px","fontWeight":"600","color":"#374151","marginBottom":"3px"}),
            dcc.Dropdown(id="dd-state",
                options=[{"label":"All States","value":"ALL"}]+[{"label":s,"value":s} for s in STATES],
                value="ALL", clearable=False, style={"fontSize":"12px"}),
        ], style={"flex":"1"}),
        html.Div([
            html.Label("Purpose", style={"fontSize":"11px","fontWeight":"600","color":"#374151","marginBottom":"3px"}),
            dcc.Dropdown(id="dd-purpose",
                options=[{"label":"All","value":"ALL"}]+[{"label":p,"value":p} for p in PURPOSES],
                value="ALL", clearable=False, style={"fontSize":"12px"}),
        ], style={"flex":"1"}),
        html.Div([
            html.Label("Product", style={"fontSize":"11px","fontWeight":"600","color":"#374151","marginBottom":"3px"}),
            dcc.Dropdown(id="dd-product",
                options=[{"label":"All","value":"ALL"}]+[{"label":p,"value":p} for p in PRODUCTS],
                value="ALL", clearable=False, style={"fontSize":"12px"}),
        ], style={"flex":"1"}),
        html.Div([
            html.Label("LVR Range (%)", style={"fontSize":"11px","fontWeight":"600","color":"#374151","marginBottom":"3px"}),
            dcc.RangeSlider(id="sl-lvr", min=0, max=120, step=5, value=[0,120],
                marks={0:"0",40:"40",80:"80",120:"120"},
                tooltip={"placement":"bottom","always_visible":False}),
        ], style={"flex":"2","paddingTop":"4px"}),
    ], style={"background":"white","padding":"14px 30px","display":"flex","gap":"20px",
              "alignItems":"flex-end","borderBottom":"1px solid #E5E7EB"}),

    # KPI cards
    html.Div(id="kpi-row", style={"display":"flex","gap":"14px","padding":"18px 30px","flexWrap":"wrap"}),

    # Chart rows
    row(
        card("Arrears Trend (2023–2024)",
             "Hover to compare NPL vs 30+ DPD vs rate cycle",
             "ch-trend", flex=2),
        card("Arrears Waterfall",
             "Click a bucket → all charts highlight that tier",
             "ch-waterfall", flex=1),
    ),
    row(
        card("LVR Distribution",
             "Click a bar → filter all charts to that LVR band",
             "ch-lvr", flex=1),
        card("NPL Rate — State × LVR Heatmap",
             "Click a cell → filter to that state + LVR combination",
             "ch-heat", flex=1.5),
    ),
    row(
        card("EAD by Credit Band",
             "Click a band → dim everything else across all charts",
             "ch-band", flex=1),
        card("NIM vs Expected Loss Rate",
             "Margin compression during 2023 rate hike cycle",
             "ch-nim",  flex=1),
        card("Vintage Default Rate",
             "Click a bar → filter to that origination year",
             "ch-vintage", flex=1),
    ),
    row(
        card("PD vs LVR Scatter",
             "Hover any dot for full loan details. Click to highlight that state.",
             "ch-scatter", height=310, flex=1.5),
        card("Expected Loss by State",
             "Click a bar → cross-filter all charts to that state",
             "ch-el", height=310, flex=1),
    ),

    html.Div(
        "Mortgage Risk Analytics  |  Synthetic data  |  Basel III / APRA APS 112"
        "  |  Click any chart to cross-filter all panels  |  ✕ Clear Selection to reset",
        style={"textAlign":"center","padding":"12px","fontSize":"11px","color":"#9CA3AF",
               "borderTop":"1px solid #E5E7EB","background":"white"}
    ),
])


# ══════════════════════════════════════════════════════════════════════════════
# CROSS-FILTER STORE
# ══════════════════════════════════════════════════════════════════════════════
@callback(
    Output("xf-store", "data"),
    Input("ch-waterfall", "clickData"),
    Input("ch-el",        "clickData"),
    Input("ch-band",      "clickData"),
    Input("ch-heat",      "clickData"),
    Input("ch-scatter",   "clickData"),
    Input("ch-vintage",   "clickData"),
    Input("ch-lvr",       "clickData"),
    Input("btn-clear",    "n_clicks"),
    State("xf-store",     "data"),
    prevent_initial_call=True,
)
def update_store(wf, el, band, heat, scatter, vintage, lvr_click, clear_n, current):
    triggered = ctx.triggered_id
    xf = dict(current or {})

    if triggered == "btn-clear":
        return {}

    if triggered == "ch-waterfall" and wf:
        val = wf["points"][0]["x"]
        xf  = {} if xf.get("arrears_status") == val else {"arrears_status": val}

    elif triggered == "ch-el" and el:
        val = el["points"][0]["y"]
        xf  = {} if xf.get("state") == val else {"state": val}

    elif triggered == "ch-band" and band:
        val = band["points"][0]["x"]
        xf  = {} if xf.get("credit_band") == val else {"credit_band": val}

    elif triggered == "ch-heat" and heat:
        pt  = heat["points"][0]
        st  = pt.get("y")
        lvb = pt.get("x")
        xf  = {} if (xf.get("state")==st and xf.get("lvr_bucket")==lvb) \
              else {"state": st, "lvr_bucket": lvb}

    elif triggered == "ch-scatter" and scatter:
        cd  = scatter["points"][0].get("customdata", [])
        val = cd[3] if len(cd) > 3 else None
        if val:
            xf = {} if xf.get("state") == val else {"state": val}

    elif triggered == "ch-vintage" and vintage:
        val = str(vintage["points"][0]["x"])
        xf  = {} if xf.get("orig_year") == val else {"orig_year": val}

    elif triggered == "ch-lvr" and lvr_click:
        mid = lvr_click["points"][0]["x"]
        bucket = ("<60%" if mid < 60 else "60-70%" if mid < 70
                  else "70-80%" if mid < 80 else "80-90%" if mid < 90 else "90%+")
        xf  = {} if xf.get("lvr_bucket") == bucket else {"lvr_bucket": bucket}

    return xf


# Active chips bar
@callback(Output("active-chips", "children"), Input("xf-store", "data"))
def show_chips(xf):
    if not xf:
        return html.Span(
            "No selection active — click any chart element to cross-filter all panels",
            style={"fontSize":"11px","color":"#6B7280","fontStyle":"italic"})
    labels = {"state":"State","credit_band":"Credit Band","arrears_status":"Arrears",
              "lvr_bucket":"LVR Bucket","loan_purpose":"Purpose","orig_year":"Vintage"}
    chips  = [html.Span(f"{labels.get(k,k)}: {v}", style={
                  "background":BRAND_BLUE,"color":"white","borderRadius":"12px",
                  "padding":"3px 12px","fontSize":"11px","fontWeight":"600"})
              for k, v in xf.items()]
    chips += [html.Span("← applies to all charts",
                        style={"fontSize":"11px","color":"#6B7280","fontStyle":"italic"})]
    return chips


# ══════════════════════════════════════════════════════════════════════════════
# SHARED HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def base_filter(state, purpose, product, lvr_range):
    d = df.copy()
    if state   != "ALL": d = d[d["state"]       == state]
    if purpose != "ALL": d = d[d["loan_purpose"] == purpose]
    if product != "ALL": d = d[d["product_type"] == product]
    return d[(d["current_lvr"] >= lvr_range[0]) & (d["current_lvr"] <= lvr_range[1])]


def xf_mask(d, xf):
    if not xf:
        return pd.Series(True, index=d.index), False
    mask = pd.Series(True, index=d.index)
    if "state"          in xf: mask &= d["state"]          == xf["state"]
    if "credit_band"    in xf: mask &= d["credit_band"]    == xf["credit_band"]
    if "arrears_status" in xf: mask &= d["arrears_status"] == xf["arrears_status"]
    if "lvr_bucket"     in xf: mask &= d["lvr_bucket"].astype(str) == xf["lvr_bucket"]
    if "loan_purpose"   in xf: mask &= d["loan_purpose"]   == xf["loan_purpose"]
    if "orig_year"      in xf: mask &= d["orig_year"].astype(str) == xf["orig_year"]
    return mask, True


# ══════════════════════════════════════════════════════════════════════════════
# KPI CARDS
# ══════════════════════════════════════════════════════════════════════════════
@callback(
    Output("kpi-row","children"),
    Input("dd-state","value"), Input("dd-purpose","value"),
    Input("dd-product","value"), Input("sl-lvr","value"),
    Input("xf-store","data"),
)
def upd_kpis(state, purpose, product, lvr, xf):
    d = base_filter(state, purpose, product, lvr)
    mask, has = xf_mask(d, xf)
    d = d[mask] if has else d
    if not len(d):
        return [html.P("No data for current selection.")]
    npl = d["is_npl"].mean() * 100
    arr = (d["arrears_status"] != "Current").mean() * 100
    nim = d["net_interest_margin_pct"].mean()
    return [
        kpi_card("Total EAD",       f"AUD {d['ead'].sum()/1e9:.2f}B",  f"{len(d):,} loans", BRAND_BLUE, BRAND_BLUE),
        kpi_card("NPL Rate",        f"{npl:.2f}%", "90+ DPD",
                 BRAND_RED   if npl>2    else BRAND_GREEN, BRAND_RED   if npl>2    else BRAND_GREEN),
        kpi_card("Total Arrears",   f"{arr:.2f}%", "30+ DPD",
                 BRAND_AMBER if arr>4    else BRAND_GREEN, BRAND_AMBER if arr>4    else BRAND_GREEN),
        kpi_card("Avg LVR",         f"{d['current_lvr'].mean():.1f}%", "Current", BRAND_BLUE, BRAND_BLUE),
        kpi_card("Avg Credit Score",f"{d['credit_score'].mean():.0f}", "300–850", BRAND_BLUE, BRAND_BLUE),
        kpi_card("Expected Loss",   f"AUD {d['expected_loss'].sum()/1e6:.1f}M", "PD×LGD×EAD", BRAND_AMBER, BRAND_AMBER),
        kpi_card("Avg NIM",         f"{nim:.2f}%", "Net margin",
                 BRAND_GREEN if nim>1.5  else BRAND_RED,  BRAND_GREEN if nim>1.5  else BRAND_RED),
    ]


# ══════════════════════════════════════════════════════════════════════════════
# ARREARS TREND
# ══════════════════════════════════════════════════════════════════════════════
@callback(Output("ch-trend","figure"), Input("xf-store","data"))
def upd_trend(xf):
    sel = xf.get("arrears_status")
    a_npl = 1.0 if (not sel or sel=="90+ DPD")   else 0.12
    a_30  = 1.0 if (not sel or sel=="30-59 DPD") else 0.12
    fig   = make_subplots(specs=[[{"secondary_y":True}]])
    fig.add_trace(go.Scatter(
        x=kpi["month"], y=kpi["npl_rate_pct"], name="NPL (90+ DPD)",
        line=dict(color=f"rgba(227,24,55,{a_npl})", width=2.5),
        fill="tozeroy", fillcolor=f"rgba(227,24,55,{a_npl*0.12})"
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=kpi["month"], y=kpi["arrears_30_pct"], name="30+ DPD",
        line=dict(color=f"rgba(229,160,0,{a_30})", width=2, dash="dash")
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=kpi["month"], y=kpi["avg_rate_pct"], name="Avg Rate %",
        line=dict(color="rgba(0,48,135,0.45)", width=1.5, dash="dot")
    ), secondary_y=True)
    fig.add_hline(y=2.0, line_dash="dot", line_color="#9CA3AF", annotation_text="2% NPL threshold")
    fig.update_layout(**LAYOUT_BASE,
        legend=dict(orientation="h", y=-0.18, x=0, bgcolor="rgba(0,0,0,0)"),
        yaxis=dict(title="Rate (%)", gridcolor="#F3F4F6"),
        yaxis2=dict(title="Interest Rate (%)"),
        hovermode="x unified")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# ARREARS WATERFALL
# ══════════════════════════════════════════════════════════════════════════════
@callback(
    Output("ch-waterfall","figure"),
    Input("dd-state","value"), Input("dd-purpose","value"),
    Input("dd-product","value"), Input("sl-lvr","value"),
    Input("xf-store","data"),
)
def upd_waterfall(state, purpose, product, lvr, xf):
    d      = base_filter(state, purpose, product, lvr)
    sel    = xf.get("arrears_status")
    counts = d["arrears_status"].value_counts().reindex(ARREARS_ORDER).fillna(0)
    base   = [BRAND_GREEN, BRAND_AMBER, "#F97316", BRAND_RED]
    colors = [c if (not sel or a==sel) else DIM for a,c in zip(ARREARS_ORDER, base)]
    fig = go.Figure(go.Bar(
        x=counts.index, y=counts.values, marker_color=colors,
        text=[f"{v:,.0f}\n({v/max(len(d),1)*100:.1f}%)" for v in counts.values],
        textposition="outside",
        hovertemplate="%{x}<br>Count: %{y:,}<extra></extra>"
    ))
    fig.update_layout(**LAYOUT_BASE, showlegend=False,
        yaxis=dict(gridcolor="#F3F4F6"))
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# LVR HISTOGRAM
# ══════════════════════════════════════════════════════════════════════════════
@callback(
    Output("ch-lvr","figure"),
    Input("dd-state","value"), Input("dd-purpose","value"),
    Input("dd-product","value"), Input("sl-lvr","value"),
    Input("xf-store","data"),
)
def upd_lvr(state, purpose, product, lvr, xf):
    d      = base_filter(state, purpose, product, lvr)
    sel    = xf.get("lvr_bucket")
    bins   = [0,60,70,80,90,120]
    labels = ["<60%","60-70%","70-80%","80-90%","90%+"]
    bcolors= [BRAND_GREEN,"#4B9CD3",BRAND_AMBER,"#F97316",BRAND_RED]
    fig    = go.Figure()
    for i,(lo,hi) in enumerate(zip(bins,bins[1:])):
        seg = d[(d["current_lvr"]>=lo) & (d["current_lvr"]<hi)]
        col = bcolors[i] if (not sel or sel==labels[i]) else DIM
        fig.add_trace(go.Bar(
            x=[(lo+hi)/2], y=[len(seg)], width=hi-lo-0.5,
            marker_color=col, name=labels[i], showlegend=False,
            hovertemplate=f"{labels[i]}<br>Loans: {len(seg):,}<extra></extra>"
        ))
    fig.add_vline(x=80, line_dash="dash", line_color=BRAND_RED, line_width=1.5,
                  annotation_text="APRA 80%", annotation_font_color=BRAND_RED)
    fig.update_layout(**LAYOUT_BASE, barmode="overlay",
        xaxis=dict(title="Current LVR (%)", gridcolor="#F3F4F6"),
        yaxis=dict(title="Loans",           gridcolor="#F3F4F6"))
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# NPL HEATMAP
# ══════════════════════════════════════════════════════════════════════════════
@callback(
    Output("ch-heat","figure"),
    Input("dd-state","value"), Input("dd-purpose","value"),
    Input("dd-product","value"), Input("sl-lvr","value"),
    Input("xf-store","data"),
)
def upd_heat(state, purpose, product, lvr, xf):
    d     = base_filter(state, purpose, product, lvr)
    pivot = d.pivot_table(values="is_npl",index="state",
                          columns="lvr_bucket",aggfunc="mean").fillna(0)*100
    sel_s = xf.get("state")
    sel_l = xf.get("lvr_bucket")
    fig   = px.imshow(pivot, color_continuous_scale="YlOrRd",
                      labels=dict(color="NPL %"), text_auto=".2f",
                      zmin=0, zmax=max(pivot.values.max(), 0.01))
    shapes = []
    if sel_s or sel_l:
        for ri, rs in enumerate(pivot.index):
            for ci, cs in enumerate(pivot.columns):
                if not ((not sel_s or rs==sel_s) and (not sel_l or str(cs)==sel_l)):
                    shapes.append(dict(type="rect",xref="x",yref="y",
                        x0=ci-.5,x1=ci+.5,y0=ri-.5,y1=ri+.5,
                        fillcolor="rgba(255,255,255,0.72)",line_width=0))
    fig.update_layout(**LAYOUT_BASE, shapes=shapes,
        coloraxis_colorbar=dict(title="NPL %",thickness=12),
        xaxis=dict(title="LVR Bucket"), yaxis=dict(title="State"))
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# CREDIT BAND
# ══════════════════════════════════════════════════════════════════════════════
@callback(
    Output("ch-band","figure"),
    Input("dd-state","value"), Input("dd-purpose","value"),
    Input("dd-product","value"), Input("sl-lvr","value"),
    Input("xf-store","data"),
)
def upd_band(state, purpose, product, lvr, xf):
    d        = base_filter(state, purpose, product, lvr)
    sel      = xf.get("credit_band")
    band_ead = d.groupby("credit_band")["ead"].sum().reindex(BAND_ORDER).fillna(0)/1e6
    colors   = [c if (not sel or b==sel) else DIM for b,c in zip(BAND_ORDER,BAND_COLORS)]
    fig = go.Figure(go.Bar(
        x=band_ead.index, y=band_ead.values, marker_color=colors,
        text=[f"${v:.0f}M" for v in band_ead.values], textposition="outside",
        hovertemplate="%{x}<br>EAD: $%{y:.0f}M<extra></extra>"
    ))
    fig.update_layout(**LAYOUT_BASE, showlegend=False,
        xaxis=dict(title="Credit Band", gridcolor="#F3F4F6"),
        yaxis=dict(title="EAD (AUD M)", gridcolor="#F3F4F6"))
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# NIM CHART
# ══════════════════════════════════════════════════════════════════════════════
@callback(Output("ch-nim","figure"), Input("xf-store","data"))
def upd_nim(_xf):
    el_rate = kpi["expected_loss_m"] / (kpi["total_ead_b"]*1000) * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=kpi["month"], y=kpi["avg_nim_pct"], name="NIM %",
        line=dict(color=BRAND_BLUE, width=2.5),
        fill="tozeroy", fillcolor="rgba(0,48,135,0.10)"
    ))
    fig.add_trace(go.Scatter(
        x=kpi["month"], y=el_rate, name="EL Rate %",
        line=dict(color=BRAND_RED, width=2, dash="dash")
    ))
    fig.update_layout(**LAYOUT_BASE,
        legend=dict(orientation="h",y=-0.18,x=0,bgcolor="rgba(0,0,0,0)"),
        yaxis=dict(title="Rate (%)", gridcolor="#F3F4F6"),
        hovermode="x unified")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# VINTAGE
# ══════════════════════════════════════════════════════════════════════════════
@callback(
    Output("ch-vintage","figure"),
    Input("dd-state","value"), Input("dd-purpose","value"),
    Input("dd-product","value"), Input("sl-lvr","value"),
    Input("xf-store","data"),
)
def upd_vintage(state, purpose, product, lvr, xf):
    d       = base_filter(state, purpose, product, lvr)
    sel_yr  = xf.get("orig_year")
    vintage = d.groupby("orig_year").agg(
        volume_m=("loan_amount_at_origination", lambda x: x.sum()/1e6),
        default_rate=("is_default","mean")
    ).reset_index()
    colors  = [BRAND_BLUE if (not sel_yr or str(y)==sel_yr) else DIM
               for y in vintage["orig_year"]]
    fig = make_subplots(specs=[[{"secondary_y":True}]])
    fig.add_trace(go.Bar(
        x=vintage["orig_year"], y=vintage["volume_m"],
        name="Volume (AUD M)", marker_color=colors, opacity=0.85,
        hovertemplate="Year %{x}<br>Volume: $%{y:.0f}M<extra></extra>"
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=vintage["orig_year"], y=vintage["default_rate"]*100,
        name="Default %", line=dict(color=BRAND_RED,width=2.5), mode="lines+markers"
    ), secondary_y=True)
    fig.update_layout(**LAYOUT_BASE,
        legend=dict(orientation="h",y=-0.18,x=0,bgcolor="rgba(0,0,0,0)"),
        yaxis=dict(title="AUD M", gridcolor="#F3F4F6"),
        yaxis2=dict(title="Default Rate (%)"), hovermode="x unified")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# SCATTER
# ══════════════════════════════════════════════════════════════════════════════
@callback(
    Output("ch-scatter","figure"),
    Input("dd-state","value"), Input("dd-purpose","value"),
    Input("dd-product","value"), Input("sl-lvr","value"),
    Input("xf-store","data"),
)
def upd_scatter(state, purpose, product, lvr, xf):
    d      = base_filter(state, purpose, product, lvr)
    mask, has = xf_mask(d, xf)
    sample = d.sample(min(3000, len(d)), random_state=42)
    smask  = mask.reindex(sample.index).fillna(False)

    color_map = {"Current":BRAND_BLUE,"30-59 DPD":BRAND_AMBER,"60-89 DPD":"#F97316","90+ DPD":BRAND_RED}
    fig = go.Figure()
    for status in ARREARS_ORDER:
        seg    = sample[sample["arrears_status"]==status]
        s_op   = 0.75 if (not has or smask.reindex(seg.index).fillna(False).any()) else 0.07
        fig.add_trace(go.Scatter(
            x=seg["current_lvr"], y=seg["pd_estimate"],
            mode="markers", name=status,
            marker=dict(
                color=color_map[status],
                size=(seg["ead"]/seg["ead"].max()*10+3).clip(3,13),
                opacity=s_op, line=dict(width=0)
            ),
            customdata=seg[["loan_id","credit_score","outstanding_balance","state","arrears_status"]].values,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "State: %{customdata[3]}<br>"
                "LVR: %{x:.1f}%<br>"
                "PD: %{y:.3f}<br>"
                "Credit Score: %{customdata[1]}<br>"
                "Balance: $%{customdata[2]:,.0f}<br>"
                "Arrears: %{customdata[4]}<extra></extra>"
            )
        ))
    fig.add_vline(x=80, line_dash="dash", line_color="#9CA3AF",
                  line_width=1.5, annotation_text="APRA 80%")
    fig.update_layout(**LAYOUT_BASE,
        legend=dict(orientation="h",y=-0.14,x=0,title_text="",bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title="Current LVR (%)", gridcolor="#F3F4F6"),
        yaxis=dict(title="PD Estimate",     gridcolor="#F3F4F6"))
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# EXPECTED LOSS BY STATE
# ══════════════════════════════════════════════════════════════════════════════
@callback(
    Output("ch-el","figure"),
    Input("dd-state","value"), Input("dd-purpose","value"),
    Input("dd-product","value"), Input("sl-lvr","value"),
    Input("xf-store","data"),
)
def upd_el(state, purpose, product, lvr, xf):
    d       = base_filter(state, purpose, product, lvr)
    sel_st  = xf.get("state")
    el_data = (d.groupby(["state","loan_purpose"])["expected_loss"]
                .sum().reset_index())
    el_data["el_m"] = el_data["expected_loss"]/1e6
    el_data  = el_data.sort_values("el_m", ascending=True)
    fig = go.Figure()
    for purp, col in [("Owner Occupied", BRAND_BLUE), ("Investment", BRAND_RED)]:
        seg    = el_data[el_data["loan_purpose"]==purp]
        colors = [col if (not sel_st or s==sel_st) else DIM for s in seg["state"]]
        fig.add_trace(go.Bar(
            x=seg["el_m"], y=seg["state"], orientation="h",
            name=purp, marker_color=colors,
            hovertemplate="%{y} — "+purp+"<br>EL: $%{x:.2f}M<extra></extra>"
        ))
    fig.update_layout(**LAYOUT_BASE, barmode="stack",
        legend=dict(orientation="h",y=-0.12,x=0,bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title="Expected Loss (AUD M)", gridcolor="#F3F4F6"),
        yaxis=dict(title=""))
    return fig


if __name__ == "__main__":
    print("\n" + "="*58)
    print("  Mortgage Risk Dashboard — Cross-filter Edition")
    print("  Open: http://127.0.0.1:8050")
    print("  Click any chart element → all panels update instantly")
    print("  Click again or '✕ Clear Selection' to reset")
    print("="*58 + "\n")
    app.run(debug=False, port=8050)
