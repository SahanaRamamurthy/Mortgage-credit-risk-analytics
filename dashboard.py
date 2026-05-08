"""
Mortgage Portfolio Risk Analytics — Live Interactive Dashboard
Data source: Google BigQuery (mortgage-risk-analytics.mortgage_portfolio)
Features: Cross-filter portfolio | Monte Carlo VaR | SHAP Explainability | AI Credit Memo
Run:  python dashboard.py
Open: http://127.0.0.1:8050
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, State, callback, ctx
from google.cloud import bigquery
import sys, os
import warnings; warnings.filterwarnings("ignore")

sys.path.insert(0, "src")
from monte_carlo   import run_monte_carlo
from shap_analysis import prepare_features, train_model, get_shap_values, get_loan_shap, get_global_importance, FEATURES, FEATURE_LABELS
from credit_memo   import generate_credit_memo

# ── BigQuery connection ────────────────────────────────────────────────────────
PROJECT_ID = "mortgage-risk-analytics"
DATASET    = "mortgage_portfolio"
bq_client  = bigquery.Client(project=PROJECT_ID)

print("Fetching data from BigQuery...")
df = bq_client.query(f"""
    SELECT * FROM `{PROJECT_ID}.{DATASET}.loans`
""").to_dataframe()
df["origination_date"] = pd.to_datetime(df["origination_date"])
df["orig_year"] = df["origination_date"].dt.year

kpi = bq_client.query(f"""
    SELECT * FROM `{PROJECT_ID}.{DATASET}.kpi_monthly`
    ORDER BY month
""").to_dataframe()
kpi["month"] = pd.to_datetime(kpi["month"])
print(f"✓ Loaded {len(df):,} loans from BigQuery")

# ── Pre-compute SHAP model (once at startup) ──────────────────────────────────
print("Training SHAP model...")
df_feat = prepare_features(df)
shap_model, X_all = train_model(df)
_, shap_values    = get_shap_values(shap_model, X_all)
global_importance = get_global_importance(shap_values, X_all)
print("✓ SHAP model ready")

# ── Pre-compute Monte Carlo (once at startup) ─────────────────────────────────
print("Running Monte Carlo simulation (10,000 scenarios)...")
mc_results = run_monte_carlo(df)
print(f"✓ Monte Carlo complete | 99.9% VaR: AUD {mc_results['var_999']/1e6:.1f}M")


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

GLOSSARY = [
    ("📊 Portfolio Metrics", [
        ("EAD — Exposure at Default",
         "The total amount of money the bank is owed at the moment a borrower defaults. For a mortgage, this is roughly the outstanding loan balance."),
        ("NPL Rate — Non-Performing Loan Rate",
         "The percentage of loans that are 90+ days overdue. A loan is 'non-performing' when the borrower has stopped making repayments for 3 months."),
        ("LVR — Loan-to-Value Ratio",
         "Loan amount ÷ Property value. If you borrowed $800K on a $1M house, your LVR is 80%. Higher LVR = less equity = more risk for the bank. APRA flags anything above 80%."),
        ("DSR — Debt Service Ratio",
         "Annual loan repayments ÷ Annual income. If you earn $100K and repayments are $35K/year, your DSR is 35%. APRA considers DSR above 35-40% a stress indicator."),
        ("NIM — Net Interest Margin",
         "The profit the bank makes on a loan: Interest rate charged to borrower minus the bank's cost of funding. Example: charge 6%, fund at 4%, NIM = 2%."),
        ("DPD — Days Past Due",
         "How many days a borrower is late on their repayment. 30 DPD = 1 month late. 90+ DPD = non-performing (NPL)."),
        ("LMI — Lenders Mortgage Insurance",
         "Insurance the borrower pays when LVR > 80%. It protects the bank (not the borrower) if there is a default and the property sale doesn't cover the loan."),
    ]),
    ("⚠️ Credit Risk (PD · LGD · EAD)", [
        ("PD — Probability of Default",
         "The estimated chance that a borrower will stop repaying their loan over the next 12 months. Expressed as a percentage. E.g. PD = 2.5% means a 1-in-40 chance of default."),
        ("LGD — Loss Given Default",
         "If a borrower defaults, how much of the loan does the bank actually lose? If property is sold for $750K but loan is $800K, LGD = $50K ÷ $800K = 6.25%. Lower LGD = more equity = smaller loss."),
        ("Expected Loss (EL)",
         "EL = PD × LGD × EAD. The average dollar loss the bank expects on a loan. Example: PD 2%, LGD 20%, EAD $500K → EL = $2,000. This drives how much the bank sets aside as a provision."),
        ("Credit Band (AAA → CCC)",
         "A risk grade assigned to each loan based on the borrower's credit score. AAA = very safe (score 800-850, low risk weight). CCC = high risk (score below 550, high risk weight). Banks use these to calculate regulatory capital."),
    ]),
    ("🎲 Monte Carlo VaR", [
        ("Monte Carlo Simulation",
         "Running thousands of 'what if' scenarios — what if property prices fall 20%? What if 500 borrowers default at once? The model runs 10,000 such scenarios and shows the range of possible portfolio losses."),
        ("VaR — Value at Risk",
         "The maximum loss the portfolio would suffer at a given confidence level. VaR 99% = $80M means: in 99 out of 100 scenarios, losses stay below $80M. The 1-in-100 scenario is the one to worry about."),
        ("CVaR — Conditional Value at Risk",
         "Also called Expected Shortfall. When losses DO exceed the VaR threshold, what is the average loss? CVaR is more informative than VaR because it captures the severity of tail events, not just whether they happen."),
        ("VaR @ 99.9% (ICAAP)",
         "APRA requires banks to hold enough capital to survive a 1-in-1000 year loss event. The 99.9% VaR is that threshold — it drives how much regulatory capital the bank must hold under Basel III Pillar 2."),
        ("Unexpected Loss (UL)",
         "UL = VaR 99.9% minus Expected Loss. The EL is already covered by loan pricing and provisions. The UL is the surprise — the extra loss that needs to be covered by capital."),
    ]),
    ("🔍 SHAP Explainability", [
        ("SHAP — SHapley Additive exPlanations",
         "A mathematical method that explains ML model predictions by showing each feature's contribution. Think of it as: 'Your PD is 4.2% — LVR adds +1.8%, DSR adds +1.1%, good credit score reduces it by -0.7%...'"),
        ("SHAP Waterfall Chart",
         "A chart for one specific loan showing which features push the PD up (red bars, positive SHAP) and which push it down (green bars, negative SHAP). The sum of all bars = the loan's predicted PD."),
        ("Global Feature Importance",
         "The average absolute SHAP value across all loans. Shows which features matter most for the entire portfolio. If LVR has the highest importance, it means LVR is the strongest predictor of default across all loans."),
        ("APRA CPG 220",
         "APRA's model risk management guidelines. They require banks to be able to explain why their credit risk models produce specific outputs — SHAP is the industry standard tool for this."),
    ]),
    ("🏛️ Regulatory Terms", [
        ("APRA — Australian Prudential Regulation Authority",
         "Australia's banking regulator. Sets the rules for how much capital banks must hold, how they assess credit risk, and what standards their models must meet."),
        ("Basel III",
         "International banking regulations agreed by 27 countries. Sets minimum capital requirements: banks must hold at least 8% of Risk-Weighted Assets as capital, plus a 2.5% conservation buffer."),
        ("IRB — Internal Ratings Based Approach",
         "A Basel III method where banks use their own PD, LGD, EAD models (instead of APRA's standard formulas) to calculate risk-weighted assets and capital. Requires APRA approval."),
        ("Risk-Weighted Assets (RWA)",
         "Not all loans are equally risky. APRA assigns risk weights: a AAA loan might have a 20% weight, a CCC loan gets 150%. RWA = Loan balance × Risk weight. Capital requirement is calculated on RWA."),
        ("ICAAP — Internal Capital Adequacy Assessment Process",
         "A bank's own analysis of how much capital it needs to survive extreme stress — including the 99.9% VaR scenario. Submitted to APRA annually."),
        ("NCCP Act",
         "National Consumer Credit Protection Act. Australia's responsible lending law. Requires banks to verify borrower income and expenses, ensure loans are 'not unsuitable', and document their assessment."),
        ("IO — Interest Only",
         "A loan type where the borrower only pays interest for a set period (e.g. 5 years), not principal. At the end of the IO period, repayments jump significantly. Major risk flag for APRA."),
    ]),
    ("📅 Vintage Analysis", [
        ("Vintage",
         "The year a loan was originated (written). Loans written in 2021 (near-zero interest rates) may perform very differently from loans written in 2023 (high rates). Vintage analysis tracks this."),
        ("Seasoning",
         "'Months on Book' — how long the loan has been active. Newly originated loans often look fine; defaults tend to peak 2-4 years after origination as financial stress builds."),
    ]),
]

def glossary_term(term, definition):
    return html.Div([
        html.P(term, style={"margin":"0 0 3px","fontWeight":"700","fontSize":"13px","color":"#1F2937"}),
        html.P(definition, style={"margin":"0","fontSize":"12px","color":"#4B5563","lineHeight":"1.6"}),
    ], style={"padding":"10px 0","borderBottom":"1px solid #F3F4F6"})

def glossary_panel():
    sections = []
    for section_title, terms in GLOSSARY:
        sections.append(html.P(section_title, style={
            "margin":"16px 0 8px","fontSize":"13px","fontWeight":"700",
            "color":BRAND_BLUE,"background":"#EEF2FF","padding":"6px 10px",
            "borderRadius":"6px"
        }))
        for term, defn in terms:
            sections.append(glossary_term(term, defn))
    return sections

app.layout = html.Div(style={"fontFamily":"'Segoe UI',Arial,sans-serif",
                              "background":"#F0F4F8","minHeight":"100vh"}, children=[

    dcc.Store(id="xf-store", data={}),
    dcc.Store(id="glossary-open", data=False),

    # ── Glossary side panel ────────────────────────────────────────────────────
    html.Div([
        html.Div([
            html.Div([
                html.H3("📖 Glossary of Terms",
                        style={"margin":"0","fontSize":"16px","fontWeight":"700","color":BRAND_BLUE}),
                html.P("Plain-English explanations of every term on this dashboard",
                       style={"margin":"4px 0 0","fontSize":"11px","color":"#6B7280"}),
            ]),
            html.Button("✕", id="glossary-close", n_clicks=0, style={
                "background":"transparent","border":"none","fontSize":"20px",
                "cursor":"pointer","color":"#6B7280","lineHeight":"1","padding":"0"
            }),
        ], style={"display":"flex","justifyContent":"space-between","alignItems":"flex-start",
                  "padding":"20px 20px 12px","borderBottom":"2px solid #EEF2FF"}),
        html.Div(glossary_panel(), style={
            "padding":"0 20px 20px","overflowY":"auto","height":"calc(100vh - 90px)"
        }),
    ], id="glossary-panel", style={
        "position":"fixed","top":"0","right":"-420px","width":"400px","height":"100vh",
        "background":"white","boxShadow":"-4px 0 20px rgba(0,0,0,0.12)",
        "zIndex":"9999","transition":"right 0.3s ease","overflowY":"hidden"
    }),

    # ── Floating ? button ──────────────────────────────────────────────────────
    html.Button("?", id="glossary-open-btn", n_clicks=0, style={
        "position":"fixed","bottom":"28px","right":"28px","zIndex":"9998",
        "width":"48px","height":"48px","borderRadius":"50%",
        "background":BRAND_BLUE,"color":"white","border":"none",
        "fontSize":"20px","fontWeight":"700","cursor":"pointer",
        "boxShadow":"0 4px 14px rgba(0,48,135,0.4)","lineHeight":"1"
    }),

    # Header
    html.Div([
        html.Div([
            html.H1("Mortgage Portfolio",
                    style={"margin":"0","color":"white","fontSize":"21px","fontWeight":"700"}),
            html.P("Risk Analytics Dashboard  |  10,000 loans  |  AUD 5.3B exposure  |  Powered by BigQuery",
                   style={"margin":"1px 0 0","color":"#B8C9E8","fontSize":"12px"}),
        ]),
        html.Div([
            html.Button("✕ Clear Selection", id="btn-clear", n_clicks=0, style={
                "background":"transparent","border":"none",
                "color":"rgba(255,255,255,0.7)","padding":"5px 0",
                "cursor":"pointer","fontSize":"12px"
            }),
        ], style={"display":"flex","alignItems":"center"}),
    ], style={"background":BRAND_BLUE,"padding":"16px 30px","display":"flex",
              "justifyContent":"space-between","alignItems":"center"}),

    # ── TABS ──────────────────────────────────────────────────────────────────
    dcc.Tabs(id="main-tabs", value="tab-portfolio", style={"fontFamily":"'Segoe UI',Arial"},
        children=[

        # ════════════════════════════════════════════════════════
        # TAB 1 — PORTFOLIO OVERVIEW (existing cross-filter dash)
        # ════════════════════════════════════════════════════════
        dcc.Tab(label="📊 Portfolio Overview", value="tab-portfolio",
            style={"padding":"10px 20px","fontWeight":"600","fontSize":"13px"},
            selected_style={"padding":"10px 20px","fontWeight":"700","fontSize":"13px",
                           "borderTop":f"3px solid {BRAND_BLUE}","color":BRAND_BLUE}),

        # ════════════════════════════════════════════════════════
        # TAB 2 — MONTE CARLO VaR
        # ════════════════════════════════════════════════════════
        dcc.Tab(label="🎲 Monte Carlo VaR", value="tab-mc",
            style={"padding":"10px 20px","fontWeight":"600","fontSize":"13px"},
            selected_style={"padding":"10px 20px","fontWeight":"700","fontSize":"13px",
                           "borderTop":f"3px solid {BRAND_BLUE}","color":BRAND_BLUE}),

        # ════════════════════════════════════════════════════════
        # TAB 3 — SHAP EXPLAINABILITY
        # ════════════════════════════════════════════════════════
        dcc.Tab(label="🔍 SHAP Explainability", value="tab-shap",
            style={"padding":"10px 20px","fontWeight":"600","fontSize":"13px"},
            selected_style={"padding":"10px 20px","fontWeight":"700","fontSize":"13px",
                           "borderTop":f"3px solid {BRAND_BLUE}","color":BRAND_BLUE}),

        # ════════════════════════════════════════════════════════
        # TAB 4 — AI CREDIT MEMO
        # ════════════════════════════════════════════════════════
        dcc.Tab(label="🤖 AI Credit Memo", value="tab-ai",
            style={"padding":"10px 20px","fontWeight":"600","fontSize":"13px"},
            selected_style={"padding":"10px 20px","fontWeight":"700","fontSize":"13px",
                           "borderTop":f"3px solid {BRAND_BLUE}","color":BRAND_BLUE}),

        dcc.Tab(label="⚡ Rate Shock", value="tab-rateshock",
            style={"padding":"10px 20px","fontWeight":"600","fontSize":"13px"},
            selected_style={"padding":"10px 20px","fontWeight":"700","fontSize":"13px",
                           "borderTop":f"3px solid {BRAND_RED}","color":BRAND_RED}),
    ]),

    html.Div(id="tab-content"),

    html.Div(
        "Mortgage Portfolio Risk Analytics  |  BigQuery  |  Basel III / APRA APS 112  |  Monte Carlo VaR  |  SHAP  |  AI Credit Memo",
        style={"textAlign":"center","padding":"10px","fontSize":"11px","color":"#9CA3AF",
               "borderTop":"1px solid #E5E7EB","background":"white"}
    ),
])


# ══════════════════════════════════════════════════════════════════════════════
# CROSS-FILTER STORE
# ══════════════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════
# TAB CONTENT ROUTER
# ══════════════════════════════════════════════════════════════════════════════

def portfolio_tab_layout():
    return html.Div([
        html.Div(id="active-chips", style={
            "padding":"6px 30px","background":"#EEF2FF","borderBottom":"1px solid #C7D2FE",
            "minHeight":"30px","display":"flex","alignItems":"center","flexWrap":"wrap","gap":"6px"
        }),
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
        html.Div(id="kpi-row", style={"display":"flex","gap":"14px","padding":"18px 30px","flexWrap":"wrap"}),
        row(card("Arrears Trend (2023–2024)","Hover to compare NPL vs 30+ DPD vs rate cycle","ch-trend",flex=2),
            card("Arrears Waterfall","Click a bucket → all charts highlight that tier","ch-waterfall",flex=1)),
        row(card("LVR Distribution","Click a bar → filter all charts to that LVR band","ch-lvr",flex=1),
            card("NPL Rate — State × LVR Heatmap","Click a cell → filter to that state + LVR combination","ch-heat",flex=1.5)),
        row(card("EAD by Credit Band","Click a band → dim everything else across all charts","ch-band",flex=1),
            card("NIM vs Expected Loss Rate","Margin compression during 2023 rate hike cycle","ch-nim",flex=1),
            card("Vintage Default Rate","Click a bar → filter to that origination year","ch-vintage",flex=1)),
        row(card("PD vs LVR Scatter","Hover any dot for full loan details. Click to highlight that state.","ch-scatter",height=310,flex=1.5),
            card("Expected Loss by State","Click a bar → cross-filter all charts to that state","ch-el",height=310,flex=1)),
    ])


def monte_carlo_tab_layout():
    losses = mc_results["losses"] / 1e6
    var95  = mc_results["var_95"]  / 1e6
    var99  = mc_results["var_99"]  / 1e6
    var999 = mc_results["var_999"] / 1e6
    el     = mc_results["el"]      / 1e6
    ul     = mc_results["unexpected_loss"] / 1e6

    # Loss distribution histogram
    fig_dist = go.Figure()
    fig_dist.add_trace(go.Histogram(
        x=losses, nbinsx=80, name="Simulated Loss",
        marker_color=BRAND_BLUE, opacity=0.75
    ))
    fig_dist.add_vline(x=el,    line_color=BRAND_GREEN, line_dash="dash", line_width=2,
                       annotation_text=f"EL: ${el:.0f}M", annotation_font_color=BRAND_GREEN)
    fig_dist.add_vline(x=var95, line_color=BRAND_AMBER, line_dash="dot", line_width=2,
                       annotation_text=f"95% VaR: ${var95:.0f}M", annotation_font_color=BRAND_AMBER)
    fig_dist.add_vline(x=var99, line_color=BRAND_RED, line_dash="dot", line_width=2,
                       annotation_text=f"99% VaR: ${var99:.0f}M", annotation_font_color=BRAND_RED)
    fig_dist.add_vline(x=var999,line_color="#8B0000", line_dash="solid", line_width=2.5,
                       annotation_text=f"99.9% VaR: ${var999:.0f}M", annotation_font_color="#8B0000")
    fig_dist.update_layout(**LAYOUT_BASE, showlegend=False,
        xaxis=dict(title="Portfolio Loss (AUD M)", gridcolor="#F3F4F6"),
        yaxis=dict(title="Frequency (scenarios)", gridcolor="#F3F4F6"),
        height=380)

    # VaR summary bar
    fig_var = go.Figure(go.Bar(
        x=["Expected Loss", "VaR 95%", "VaR 99%", "VaR 99.9%", "CVaR 99.9%"],
        y=[el, var95, var99, var999, mc_results["cvar_999"]/1e6],
        marker_color=[BRAND_GREEN, BRAND_AMBER, BRAND_RED, "#8B0000", "#4B0000"],
        text=[f"${v:.1f}M" for v in [el, var95, var99, var999, mc_results["cvar_999"]/1e6]],
        textposition="outside"
    ))
    fig_var.update_layout(**LAYOUT_BASE, showlegend=False, height=300,
        yaxis=dict(title="AUD Million", gridcolor="#F3F4F6"),
        xaxis=dict(gridcolor="#F3F4F6"))

    def mc_kpi(title, value, color, note=""):
        return html.Div([
            html.P(title, style={"margin":"0 0 2px","fontSize":"11px","color":"#6B7280","fontWeight":"600","textTransform":"uppercase"}),
            html.H3(value, style={"margin":"0","fontSize":"22px","fontWeight":"700","color":color}),
            html.P(note,  style={"margin":"2px 0 0","fontSize":"11px","color":"#9CA3AF"}),
        ], style={"background":"white","borderRadius":"10px","padding":"16px 20px",
                  "borderLeft":f"4px solid {color}","boxShadow":"0 1px 6px rgba(0,0,0,0.07)","flex":"1"})

    return html.Div([
        html.Div([
            html.H2("Monte Carlo Portfolio Loss Simulation",
                    style={"margin":"0 0 4px","color":BRAND_BLUE,"fontSize":"18px","fontWeight":"700"}),
            html.P("10,000 correlated default scenarios using single-factor Gaussian copula (Basel II IRB methodology). "
                   "Systematic factor represents macroeconomic shocks; idiosyncratic factor represents borrower-specific risk.",
                   style={"margin":"0","color":"#6B7280","fontSize":"12px"}),
        ], style={"padding":"20px 30px 10px"}),

        html.Div([
            mc_kpi("Expected Loss",    f"AUD {el:.1f}M",     BRAND_GREEN, "Mean of distribution"),
            mc_kpi("VaR @ 95%",        f"AUD {var95:.1f}M",  BRAND_AMBER, "1-in-20 year event"),
            mc_kpi("VaR @ 99%",        f"AUD {var99:.1f}M",  BRAND_RED,   "1-in-100 year event"),
            mc_kpi("VaR @ 99.9%",      f"AUD {var999:.1f}M", "#8B0000",   "APRA ICAAP requirement"),
            mc_kpi("Unexpected Loss",  f"AUD {ul:.1f}M",     BRAND_BLUE,  "VaR 99.9% minus EL"),
            mc_kpi("Capital Required", f"AUD {mc_results['capital_req']/1e6:.1f}M", BRAND_BLUE, "8% of UL (Basel III)"),
        ], style={"display":"flex","gap":"14px","padding":"10px 30px 16px","flexWrap":"wrap"}),

        html.Div([
            html.Div([
                html.H4("Loss Distribution — 10,000 Scenarios",
                        style={"margin":"0 0 4px","color":BRAND_BLUE,"fontSize":"13px","fontWeight":"700"}),
                html.P("Histogram of simulated portfolio losses. VaR thresholds marked.",
                       style={"margin":"0 0 8px","color":"#9CA3AF","fontSize":"11px"}),
                dcc.Graph(figure=fig_dist, config={"displayModeBar":False}),
            ], style={"background":"white","borderRadius":"10px","padding":"18px",
                      "boxShadow":"0 1px 6px rgba(0,0,0,0.07)","flex":"2"}),
            html.Div([
                html.H4("VaR & CVaR Summary",
                        style={"margin":"0 0 4px","color":BRAND_BLUE,"fontSize":"13px","fontWeight":"700"}),
                html.P("Expected Loss → VaR 95% → 99% → 99.9% → CVaR",
                       style={"margin":"0 0 8px","color":"#9CA3AF","fontSize":"11px"}),
                dcc.Graph(figure=fig_var, config={"displayModeBar":False}),
                html.Div([
                    html.P("📌 APRA ICAAP requires banks to hold capital against 99.9% VaR. "
                           "The Unexpected Loss (UL = VaR 99.9% − EL) drives capital requirements under Basel III Pillar 2.",
                           style={"fontSize":"11px","color":"#374151","background":"#EEF2FF",
                                  "padding":"10px","borderRadius":"6px","margin":"10px 0 0"}),
                ]),
            ], style={"background":"white","borderRadius":"10px","padding":"18px",
                      "boxShadow":"0 1px 6px rgba(0,0,0,0.07)","flex":"1"}),
        ], style={"display":"flex","gap":"14px","padding":"0 30px 24px"}),
    ])


def shap_tab_layout():
    # Global importance bar
    gi = global_importance
    fig_global = go.Figure(go.Bar(
        x=gi["importance"], y=gi["feature"], orientation="h",
        marker_color=BRAND_BLUE, opacity=0.85,
        text=[f"{v:.4f}" for v in gi["importance"]], textposition="outside"
    ))
    fig_global.update_layout(**LAYOUT_BASE, showlegend=False, height=350,
        xaxis=dict(title="Mean |SHAP value|", gridcolor="#F3F4F6"),
        yaxis=dict(title=""), margin=dict(l=0,r=60,t=8,b=0))

    loan_options = [{"label": f"{row['loan_id']} — {row['state']} | LVR {row['current_lvr']:.0f}% | {row['arrears_status']}",
                     "value": i}
                    for i, row in df[df["arrears_status"]!="Current"].head(50).iterrows()]

    return html.Div([
        html.Div([
            html.H2("SHAP Explainability — Why Does This Loan Have This PD?",
                    style={"margin":"0 0 4px","color":BRAND_BLUE,"fontSize":"18px","fontWeight":"700"}),
            html.P("SHAP (SHapley Additive exPlanations) shows the exact contribution of each feature to a loan's default probability. "
                   "Required by APRA CPG 220 model governance for all IRB models.",
                   style={"margin":"0","color":"#6B7280","fontSize":"12px"}),
        ], style={"padding":"20px 30px 10px"}),

        html.Div([
            html.Div([
                html.H4("Global Feature Importance",
                        style={"margin":"0 0 4px","color":BRAND_BLUE,"fontSize":"13px","fontWeight":"700"}),
                html.P("Average absolute SHAP across all 10,000 loans — which factors drive PD most?",
                       style={"margin":"0 0 8px","color":"#9CA3AF","fontSize":"11px"}),
                dcc.Graph(figure=fig_global, config={"displayModeBar":False}),
            ], style={"background":"white","borderRadius":"10px","padding":"18px",
                      "boxShadow":"0 1px 6px rgba(0,0,0,0.07)","flex":"1"}),

            html.Div([
                html.H4("Individual Loan Waterfall",
                        style={"margin":"0 0 4px","color":BRAND_BLUE,"fontSize":"13px","fontWeight":"700"}),
                html.P("Select a flagged loan to see exactly why it has its PD — feature by feature.",
                       style={"margin":"0 0 8px","color":"#9CA3AF","fontSize":"11px"}),
                dcc.Dropdown(id="shap-loan-select",
                    options=loan_options,
                    value=loan_options[0]["value"] if loan_options else None,
                    clearable=False,
                    placeholder="Select a loan...",
                    style={"fontSize":"12px","marginBottom":"10px"}),
                dcc.Graph(id="shap-waterfall", config={"displayModeBar":False},
                          style={"height":"300px"}),
            ], style={"background":"white","borderRadius":"10px","padding":"18px",
                      "boxShadow":"0 1px 6px rgba(0,0,0,0.07)","flex":"1"}),
        ], style={"display":"flex","gap":"14px","padding":"0 30px 24px"}),
    ])


def ai_memo_tab_layout():
    high_risk = df[
        (df["arrears_status"] != "Current") |
        (df["current_lvr"] > 85) |
        (df["pd_estimate"] > 0.05)
    ].head(100)
    loan_opts = [
        {"label": f"{r['loan_id']} — {r['state']} | PD {r['pd_estimate']*100:.2f}% | LVR {r['current_lvr']:.0f}% | {r['arrears_status']}",
         "value": i}
        for i, r in high_risk.iterrows()
    ]
    return html.Div([
        html.Div([
            html.H2("AI Credit Assessment Memo Generator",
                    style={"margin":"0 0 4px","color":BRAND_BLUE,"fontSize":"18px","fontWeight":"700"}),
            html.P("Select any flagged loan — the AI generates a structured credit officer memo with risk drivers, "
                   "mitigants, regulatory flags, and a formal recommendation. Powered by Claude.",
                   style={"margin":"0","color":"#6B7280","fontSize":"12px"}),
        ], style={"padding":"20px 30px 10px"}),

        html.Div([
            html.Div([
                html.Label("Select a high-risk loan:",
                           style={"fontSize":"12px","fontWeight":"600","color":"#374151","marginBottom":"6px","display":"block"}),
                dcc.Dropdown(id="memo-loan-select",
                    options=loan_opts,
                    value=loan_opts[0]["value"] if loan_opts else None,
                    clearable=False, style={"fontSize":"12px","marginBottom":"12px"}),
                html.Button("Generate Credit Memo", id="memo-btn", n_clicks=0, style={
                    "background":BRAND_BLUE,"color":"white","border":"none",
                    "borderRadius":"8px","padding":"10px 24px","cursor":"pointer",
                    "fontSize":"13px","fontWeight":"600","width":"100%"
                }),
                html.Div(id="loan-snapshot", style={"marginTop":"16px"}),
            ], style={"background":"white","borderRadius":"10px","padding":"20px",
                      "boxShadow":"0 1px 6px rgba(0,0,0,0.07)","flex":"0 0 340px"}),

            html.Div([
                html.Div(id="memo-output", style={
                    "background":"white","borderRadius":"10px","padding":"24px",
                    "boxShadow":"0 1px 6px rgba(0,0,0,0.07)",
                    "minHeight":"400px","whiteSpace":"pre-wrap",
                    "fontFamily":"'Segoe UI',Arial","fontSize":"13px","lineHeight":"1.7",
                    "color":"#1F2937"
                }),
            ], style={"flex":"1"}),
        ], style={"display":"flex","gap":"16px","padding":"0 30px 24px","alignItems":"flex-start"}),
    ])


def rate_shock_tab_layout():
    return html.Div([
        # Header
        html.Div([
            html.H2("⚡ Rate Shock Analyser",
                    style={"margin":"0 0 4px","color":BRAND_RED,"fontSize":"18px","fontWeight":"700"}),
            html.P("Simulate an RBA rate change and see how every metric across the portfolio reacts in real time. "
                   "Drag the slider — all charts, KPIs and stress signals update instantly.",
                   style={"margin":"0","color":"#6B7280","fontSize":"12px"}),
        ], style={"padding":"20px 30px 10px"}),

        # Slider
        html.Div([
            html.Div([
                html.Label("RBA Rate Change (basis points)",
                           style={"fontSize":"13px","fontWeight":"700","color":"#1F2937","marginBottom":"8px","display":"block"}),
                dcc.Slider(
                    id="rate-shock-slider",
                    min=-100, max=300, step=25, value=0,
                    marks={
                        -100: {"label": "−100bps\nRate Cut", "style": {"color": BRAND_GREEN, "fontWeight":"600","fontSize":"11px"}},
                        0:    {"label": "0\nNo Change", "style": {"color": "#374151","fontWeight":"600","fontSize":"11px"}},
                        100:  {"label": "+100bps",    "style": {"color": BRAND_AMBER,"fontWeight":"600","fontSize":"11px"}},
                        200:  {"label": "+200bps",    "style": {"color": BRAND_RED,  "fontWeight":"600","fontSize":"11px"}},
                        300:  {"label": "+300bps\nGFC Level","style": {"color": "#8B0000","fontWeight":"600","fontSize":"11px"}},
                    },
                    tooltip={"placement":"top","always_visible":True},
                ),
            ], style={"flex":"1"}),
            html.Div(id="shock-scenario-label", style={
                "flex":"0 0 200px","background":BRAND_BLUE,"color":"white",
                "borderRadius":"10px","padding":"14px 18px","textAlign":"center",
                "alignSelf":"center"
            }),
        ], style={"display":"flex","gap":"24px","alignItems":"center",
                  "background":"white","padding":"20px 30px","borderBottom":"1px solid #E5E7EB",
                  "boxShadow":"0 1px 4px rgba(0,0,0,0.05)"}),

        # KPI impact row
        html.Div(id="shock-kpi-row",
                 style={"display":"flex","gap":"14px","padding":"18px 30px 4px","flexWrap":"wrap"}),

        # Charts row 1
        html.Div([
            html.Div([
                html.H4("DSR Distribution — Before vs After",
                        style={"margin":"0 0 4px","color":BRAND_BLUE,"fontSize":"13px","fontWeight":"700"}),
                html.P("How the rate change shifts borrower affordability across the portfolio",
                       style={"margin":"0 0 8px","color":"#9CA3AF","fontSize":"11px"}),
                dcc.Graph(id="shock-dsr-chart", config={"displayModeBar":False}, style={"height":"280px"}),
            ], style={"background":"white","borderRadius":"10px","padding":"18px",
                      "boxShadow":"0 1px 6px rgba(0,0,0,0.07)","flex":"1"}),

            html.Div([
                html.H4("Breach Rate by State",
                        style={"margin":"0 0 4px","color":BRAND_BLUE,"fontSize":"13px","fontWeight":"700"}),
                html.P("% of loans exceeding DSR 40% threshold after rate shock",
                       style={"margin":"0 0 8px","color":"#9CA3AF","fontSize":"11px"}),
                dcc.Graph(id="shock-breach-state", config={"displayModeBar":False}, style={"height":"280px"}),
            ], style={"background":"white","borderRadius":"10px","padding":"18px",
                      "boxShadow":"0 1px 6px rgba(0,0,0,0.07)","flex":"1"}),

            html.Div([
                html.H4("Expected Loss — Before vs After",
                        style={"margin":"0 0 4px","color":BRAND_BLUE,"fontSize":"13px","fontWeight":"700"}),
                html.P("How EL changes by loan purpose under the shock",
                       style={"margin":"0 0 8px","color":"#9CA3AF","fontSize":"11px"}),
                dcc.Graph(id="shock-el-chart", config={"displayModeBar":False}, style={"height":"280px"}),
            ], style={"background":"white","borderRadius":"10px","padding":"18px",
                      "boxShadow":"0 1px 6px rgba(0,0,0,0.07)","flex":"1"}),
        ], style={"display":"flex","gap":"14px","padding":"10px 30px 14px"}),

        # Charts row 2
        html.Div([
            html.Div([
                html.H4("PD Shift by LVR Bucket",
                        style={"margin":"0 0 4px","color":BRAND_BLUE,"fontSize":"13px","fontWeight":"700"}),
                html.P("Which LVR segments see the biggest jump in default probability",
                       style={"margin":"0 0 8px","color":"#9CA3AF","fontSize":"11px"}),
                dcc.Graph(id="shock-pd-lvr", config={"displayModeBar":False}, style={"height":"280px"}),
            ], style={"background":"white","borderRadius":"10px","padding":"18px",
                      "boxShadow":"0 1px 6px rgba(0,0,0,0.07)","flex":"1"}),

            html.Div([
                html.H4("Most At-Risk Loans — Watchlist",
                        style={"margin":"0 0 4px","color":BRAND_BLUE,"fontSize":"13px","fontWeight":"700"}),
                html.P("Top 10 loans that breach serviceability after this rate shock",
                       style={"margin":"0 0 8px","color":"#9CA3AF","fontSize":"11px"}),
                html.Div(id="shock-watchlist", style={"overflowX":"auto"}),
            ], style={"background":"white","borderRadius":"10px","padding":"18px",
                      "boxShadow":"0 1px 6px rgba(0,0,0,0.07)","flex":"1.5"}),
        ], style={"display":"flex","gap":"14px","padding":"0 30px 24px"}),
    ])


# ── Rate Shock callbacks ──────────────────────────────────────────────────────

def apply_rate_shock(shock_bps):
    """Return shocked copy of df with recalculated DSR and PD."""
    d = df.copy()
    shock = shock_bps / 100  # convert bps to percentage points
    d["shocked_rate"]    = (d["interest_rate_pct"] + shock).clip(0)
    # Recalculate monthly repayment with new rate
    monthly_rate         = d["shocked_rate"] / 100 / 12
    n_payments           = d["loan_term_years"] * 12
    # P&I repayment formula
    pi_mask              = d["repayment_type"] == "Principal & Interest"
    mr                   = monthly_rate.copy()
    mr[mr == 0]          = 1e-9
    new_repayment        = d["monthly_repayment"].copy()
    new_repayment[pi_mask] = (
        d.loc[pi_mask, "outstanding_balance"] *
        (mr[pi_mask] * (1 + mr[pi_mask])**n_payments[pi_mask]) /
        ((1 + mr[pi_mask])**n_payments[pi_mask] - 1)
    )
    # IO: only interest changes
    io_mask              = ~pi_mask
    new_repayment[io_mask] = d.loc[io_mask, "outstanding_balance"] * mr[io_mask]

    d["shocked_repayment"] = new_repayment
    d["shocked_dsr"]       = (d["shocked_repayment"] * 12) / d["gross_annual_income"]
    d["dsr_breach"]        = d["shocked_dsr"] > 0.40
    d["dsr_breach_orig"]   = d["debt_service_ratio"] > 0.40

    # Simple PD uplift: each 100bps raises PD by ~15% relatively for high DSR loans
    uplift = (shock / 1.0) * 0.15 * (d["shocked_dsr"] / 0.35).clip(0.5, 3)
    d["shocked_pd"]        = (d["pd_estimate"] * (1 + uplift)).clip(0, 0.5)
    d["shocked_el"]        = d["shocked_pd"] * d["lgd_estimate"] * d["ead"]
    return d


def shock_kpi_card(title, before, after, unit="", color_flip=False):
    delta = after - before
    pct   = (delta / before * 100) if before != 0 else 0
    up    = delta > 0
    # For metrics where up = bad (losses, breaches), color red when up
    bad   = up if not color_flip else not up
    arrow = "↑" if up else "↓"
    color = BRAND_RED if bad else BRAND_GREEN
    return html.Div([
        html.P(title, style={"margin":"0 0 2px","fontSize":"11px","color":"#6B7280",
                              "fontWeight":"600","textTransform":"uppercase"}),
        html.H3(f"{after:.2f}{unit}", style={"margin":"0","fontSize":"22px",
                                              "fontWeight":"700","color":"#1F2937"}),
        html.P(f"{arrow} {abs(delta):.2f}{unit} ({abs(pct):.1f}%)",
               style={"margin":"2px 0 0","fontSize":"12px","color":color,"fontWeight":"600"}),
    ], style={"background":"white","borderRadius":"10px","padding":"16px 18px",
              "borderLeft":f"4px solid {color}",
              "boxShadow":"0 1px 6px rgba(0,0,0,0.07)","flex":"1","minWidth":"140px"})


@callback(
    Output("shock-scenario-label","children"),
    Output("shock-kpi-row","children"),
    Output("shock-dsr-chart","figure"),
    Output("shock-breach-state","figure"),
    Output("shock-el-chart","figure"),
    Output("shock-pd-lvr","figure"),
    Output("shock-watchlist","children"),
    Input("rate-shock-slider","value"),
)
def update_rate_shock(shock_bps):
    d = apply_rate_shock(shock_bps)

    # Scenario label
    if shock_bps == 0:
        label_txt = "No Change"; label_color = BRAND_BLUE
    elif shock_bps < 0:
        label_txt = f"Rate Cut\n{shock_bps}bps"; label_color = BRAND_GREEN
    elif shock_bps <= 100:
        label_txt = f"Mild Shock\n+{shock_bps}bps"; label_color = BRAND_AMBER
    elif shock_bps <= 200:
        label_txt = f"Moderate Shock\n+{shock_bps}bps"; label_color = BRAND_RED
    else:
        label_txt = f"Severe / GFC\n+{shock_bps}bps"; label_color = "#8B0000"

    scenario_label = html.Div([
        html.P(label_txt.split("\n")[0],
               style={"margin":"0","fontSize":"14px","fontWeight":"700"}),
        html.P(label_txt.split("\n")[1] if "\n" in label_txt else "",
               style={"margin":"2px 0 0","fontSize":"20px","fontWeight":"700"}),
    ], style={"background":label_color,"color":"white","borderRadius":"10px",
              "padding":"14px 18px","textAlign":"center"})

    # KPI cards
    kpis = html.Div([
        shock_kpi_card("Avg DSR",
                       df["debt_service_ratio"].mean()*100,
                       d["shocked_dsr"].mean()*100, unit="%"),
        shock_kpi_card("DSR Breaches >40%",
                       df["debt_service_ratio"].gt(0.40).sum(),
                       d["dsr_breach"].sum(), unit=" loans"),
        shock_kpi_card("Avg PD",
                       df["pd_estimate"].mean()*100,
                       d["shocked_pd"].mean()*100, unit="%"),
        shock_kpi_card("Total Expected Loss",
                       df["expected_loss"].sum()/1e6,
                       d["shocked_el"].sum()/1e6, unit="M AUD"),
        shock_kpi_card("Breach Rate",
                       df["debt_service_ratio"].gt(0.40).mean()*100,
                       d["dsr_breach"].mean()*100, unit="%"),
    ], style={"display":"flex","gap":"14px","flexWrap":"wrap","width":"100%"})

    # ── DSR distribution before vs after ─────────────────────────────────────
    fig_dsr = go.Figure()
    fig_dsr.add_trace(go.Histogram(
        x=df["debt_service_ratio"]*100, nbinsx=50, name="Before shock",
        marker_color=BRAND_BLUE, opacity=0.6
    ))
    fig_dsr.add_trace(go.Histogram(
        x=d["shocked_dsr"]*100, nbinsx=50, name=f"After +{shock_bps}bps",
        marker_color=BRAND_RED, opacity=0.6
    ))
    fig_dsr.add_vline(x=40, line_dash="dash", line_color="#374151",
                      line_width=1.5, annotation_text="40% APRA threshold")
    fig_dsr.update_layout(**LAYOUT_BASE, barmode="overlay",
        legend=dict(orientation="h",y=-0.18,x=0,bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title="DSR (%)", gridcolor="#F3F4F6"),
        yaxis=dict(title="Loans",   gridcolor="#F3F4F6"))

    # ── Breach rate by state ──────────────────────────────────────────────────
    state_breach = d.groupby("state").agg(
        before=("dsr_breach_orig","mean"),
        after =("dsr_breach","mean")
    ).reset_index().sort_values("after", ascending=True)
    state_breach["before"] *= 100
    state_breach["after"]  *= 100

    fig_breach = go.Figure()
    fig_breach.add_trace(go.Bar(
        y=state_breach["state"], x=state_breach["before"],
        name="Before", orientation="h", marker_color=BRAND_BLUE, opacity=0.7
    ))
    fig_breach.add_trace(go.Bar(
        y=state_breach["state"], x=state_breach["after"],
        name="After", orientation="h", marker_color=BRAND_RED, opacity=0.85
    ))
    fig_breach.update_layout(**LAYOUT_BASE, barmode="group",
        legend=dict(orientation="h",y=-0.18,x=0,bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title="DSR Breach Rate (%)", gridcolor="#F3F4F6"),
        yaxis=dict(title=""))

    # ── Expected Loss before vs after by purpose ──────────────────────────────
    el_before = df.groupby("loan_purpose")["expected_loss"].sum()/1e6
    el_after  = d.groupby("loan_purpose")["shocked_el"].sum()/1e6
    purposes  = el_before.index.tolist()

    fig_el = go.Figure()
    fig_el.add_trace(go.Bar(
        x=purposes, y=el_before.values, name="Before",
        marker_color=BRAND_BLUE, opacity=0.7
    ))
    fig_el.add_trace(go.Bar(
        x=purposes, y=el_after.values, name="After",
        marker_color=BRAND_RED, opacity=0.85
    ))
    fig_el.update_layout(**LAYOUT_BASE, barmode="group",
        legend=dict(orientation="h",y=-0.18,x=0,bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title="Loan Purpose", gridcolor="#F3F4F6"),
        yaxis=dict(title="Expected Loss (AUD M)", gridcolor="#F3F4F6"))

    # ── PD shift by LVR bucket ────────────────────────────────────────────────
    d["lvr_bucket2"] = pd.cut(d["current_lvr"],
        bins=[0,60,70,80,90,200],
        labels=["<60%","60-70%","70-80%","80-90%","90%+"])
    pd_lvr = d.groupby("lvr_bucket2", observed=True).agg(
        pd_before=("pd_estimate","mean"),
        pd_after =("shocked_pd","mean")
    ).reset_index()
    pd_lvr["pd_before"] *= 100
    pd_lvr["pd_after"]  *= 100
    pd_lvr["delta"]      = pd_lvr["pd_after"] - pd_lvr["pd_before"]

    bar_colors = [BRAND_RED if v > 0 else BRAND_GREEN for v in pd_lvr["delta"]]
    fig_pd = go.Figure()
    fig_pd.add_trace(go.Bar(
        x=pd_lvr["lvr_bucket2"].astype(str), y=pd_lvr["pd_before"],
        name="PD Before", marker_color=BRAND_BLUE, opacity=0.7
    ))
    fig_pd.add_trace(go.Bar(
        x=pd_lvr["lvr_bucket2"].astype(str), y=pd_lvr["pd_after"],
        name="PD After", marker_color=BRAND_RED, opacity=0.85
    ))
    fig_pd.update_layout(**LAYOUT_BASE, barmode="group",
        legend=dict(orientation="h",y=-0.18,x=0,bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title="LVR Bucket", gridcolor="#F3F4F6"),
        yaxis=dict(title="Avg PD (%)", gridcolor="#F3F4F6"))

    # ── Watchlist table ───────────────────────────────────────────────────────
    # New breaches: loans that were fine before but breach after shock
    new_breaches = d[
        (~d["dsr_breach_orig"]) & d["dsr_breach"]
    ].sort_values("shocked_el", ascending=False).head(10)

    if len(new_breaches) == 0:
        watchlist = html.P("No new DSR breaches at this shock level.",
                          style={"color":BRAND_GREEN,"fontWeight":"600","fontSize":"13px","padding":"20px 0"})
    else:
        header_style = {"background":BRAND_BLUE,"color":"white","padding":"8px 10px",
                        "fontSize":"11px","fontWeight":"700","textAlign":"left"}
        cell_style   = {"padding":"7px 10px","fontSize":"11px","borderBottom":"1px solid #F3F4F6"}
        red_cell     = {**cell_style,"color":BRAND_RED,"fontWeight":"600"}

        rows = [html.Tr([
            html.Th("Loan ID",     style=header_style),
            html.Th("State",       style=header_style),
            html.Th("DSR Before",  style=header_style),
            html.Th("DSR After",   style=header_style),
            html.Th("LVR",         style=header_style),
            html.Th("Credit Score",style=header_style),
            html.Th("Exp. Loss ↑", style=header_style),
        ])]
        for _, r in new_breaches.iterrows():
            rows.append(html.Tr([
                html.Td(r["loan_id"],                              style=cell_style),
                html.Td(r["state"],                                style=cell_style),
                html.Td(f"{r['debt_service_ratio']*100:.1f}%",    style=cell_style),
                html.Td(f"{r['shocked_dsr']*100:.1f}%",           style=red_cell),
                html.Td(f"{r['current_lvr']:.1f}%",               style=cell_style),
                html.Td(f"{r['credit_score']:.0f}",               style=cell_style),
                html.Td(f"AUD {r['shocked_el']:,.0f}",            style=red_cell),
            ]))

        watchlist = html.Table(rows, style={
            "width":"100%","borderCollapse":"collapse",
            "borderRadius":"8px","overflow":"hidden"
        })

    return scenario_label, kpis, fig_dsr, fig_breach, fig_el, fig_pd, watchlist


# ── Glossary open/close ───────────────────────────────────────────────────────
@callback(
    Output("glossary-panel", "style"),
    Input("glossary-open-btn", "n_clicks"),
    Input("glossary-close",    "n_clicks"),
    State("glossary-panel",    "style"),
    prevent_initial_call=True,
)
def toggle_glossary(open_clicks, close_clicks, current_style):
    triggered = ctx.triggered_id
    style = dict(current_style)
    if triggered == "glossary-open-btn":
        style["right"] = "0px"
    else:
        style["right"] = "-420px"
    return style


@callback(Output("tab-content","children"), Input("main-tabs","value"))
def render_tab(tab):
    if tab == "tab-portfolio":  return portfolio_tab_layout()
    if tab == "tab-mc":        return monte_carlo_tab_layout()
    if tab == "tab-shap":      return shap_tab_layout()
    if tab == "tab-ai":        return ai_memo_tab_layout()
    if tab == "tab-rateshock": return rate_shock_tab_layout()
    return html.Div("Select a tab")


# ── SHAP waterfall callback ───────────────────────────────────────────────────
@callback(Output("shap-waterfall","figure"), Input("shap-loan-select","value"),
          prevent_initial_call=True)
def upd_shap_waterfall(loan_idx):
    if loan_idx is None:
        return go.Figure()
    shap_df = get_loan_shap(shap_values, X_all, loan_idx)
    loan    = df.loc[loan_idx]
    base_pd = shap_model.predict_proba(X_all.iloc[[loan_idx]])[0][1]

    colors = [BRAND_RED if v > 0 else BRAND_GREEN for v in shap_df["shap_value"]]
    fig = go.Figure(go.Bar(
        x=shap_df["shap_value"], y=shap_df["feature"],
        orientation="h", marker_color=colors, opacity=0.85,
        text=[f"{v:+.4f}" for v in shap_df["shap_value"]],
        textposition="outside",
        hovertemplate="%{y}<br>SHAP: %{x:+.4f}<br>Value: %{customdata}<extra></extra>",
        customdata=shap_df["feature_value"].round(3),
    ))
    fig.add_vline(x=0, line_color="#374151", line_width=1)
    fig.update_layout(**LAYOUT_BASE, showlegend=False,
        title=dict(text=f"{loan['loan_id']} | PD: {base_pd*100:.3f}% | {loan['arrears_status']}",
                   font=dict(size=12, color=BRAND_BLUE)),
        xaxis=dict(title="SHAP value (red=raises PD, green=lowers PD)", gridcolor="#F3F4F6"),
        yaxis=dict(title=""), margin=dict(l=0,r=60,t=40,b=0))
    return fig


# ── AI Memo callbacks ─────────────────────────────────────────────────────────
@callback(Output("loan-snapshot","children"), Input("memo-loan-select","value"),
          prevent_initial_call=True)
def upd_snapshot(loan_idx):
    if loan_idx is None: return ""
    loan = df.loc[loan_idx]
    rows = [
        ("Loan ID",       loan["loan_id"]),
        ("State",         loan["state"]),
        ("Purpose",       loan["loan_purpose"]),
        ("Repayment",     loan["repayment_type"]),
        ("Arrears",       loan["arrears_status"]),
        ("Current LVR",   f"{loan['current_lvr']:.1f}%"),
        ("DSR",           f"{loan['debt_service_ratio']*100:.1f}%"),
        ("Credit Score",  f"{loan['credit_score']:.0f}"),
        ("PD Estimate",   f"{loan['pd_estimate']*100:.3f}%"),
        ("Exp. Loss",     f"AUD {loan['expected_loss']:,.0f}"),
    ]
    return html.Table([
        html.Tbody([
            html.Tr([
                html.Td(k, style={"fontSize":"11px","color":"#6B7280","padding":"3px 8px 3px 0","fontWeight":"600"}),
                html.Td(v, style={"fontSize":"11px","color":"#1F2937","padding":"3px 0","fontWeight":"500"}),
            ]) for k,v in rows
        ])
    ], style={"width":"100%","borderCollapse":"collapse"})


@callback(Output("memo-output","children"),
          Input("memo-btn","n_clicks"),
          State("memo-loan-select","value"),
          prevent_initial_call=True)
def generate_memo(n_clicks, loan_idx):
    if not n_clicks or loan_idx is None:
        return "Select a loan and click Generate."
    loan    = df.loc[loan_idx]
    shap_df = get_loan_shap(shap_values, X_all, loan_idx)
    try:
        memo = generate_credit_memo(loan, shap_df)
        return dcc.Markdown(memo, style={"lineHeight":"1.8","fontSize":"13px"})
    except Exception as e:
        return f"Error generating memo: {e}\n\nMake sure ANTHROPIC_API_KEY is set."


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
