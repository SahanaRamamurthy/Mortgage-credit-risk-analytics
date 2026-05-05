"""
Notebook 03: Portfolio Monitoring Dashboard
NAB Mortgage Portfolio Risk Analytics

Covers:
  - KPI tracking over time (simulated monthly snapshots)
  - Arrears waterfall
  - NIM vs credit cost (financial performance)
  - APRA regulatory metrics
  - Excel dashboard export (openpyxl)
"""

# %% Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")

try:
    import openpyxl
    from openpyxl.styles import (Font, PatternFill, Alignment, Border, Side,
                                  numbers)
    from openpyxl.chart import BarChart, LineChart, Reference
    from openpyxl.chart.series import DataPoint
    EXCEL_AVAILABLE = True
except ImportError:
    EXCEL_AVAILABLE = False
    print("⚠ openpyxl not installed — Excel export will be skipped. Run: pip install openpyxl")

OUTPUT_DIR = Path("outputs/figures")
EXCEL_DIR  = Path("excel")
OUTPUT_DIR.mkdir(exist_ok=True); EXCEL_DIR.mkdir(exist_ok=True)

COLORS = {"primary": "#003087", "accent": "#E31837", "warn": "#E5A000", "ok": "#28A745"}
sns.set_theme(style="whitegrid")

# %% Load data
df = pd.read_csv("data/processed/mortgage_clean.csv", parse_dates=["origination_date"])
print(f"Portfolio: {len(df):,} loans | Total EAD: AUD {df['ead'].sum()/1e9:.2f}B")

# %% ── SIMULATE MONTHLY KPI SNAPSHOTS ─────────────────────────────────────────
# Simulate 24-month rolling portfolio metrics (Jan 2023 – Dec 2024)
np.random.seed(42)
months = pd.date_range("2023-01-01", "2024-12-01", freq="MS")

def simulate_monthly_kpis(months):
    rows = []
    base_npl = 0.018
    base_arrears_30 = 0.032
    # RBA rate hike cycle: rates peaked mid-2023, stabilised late-2024
    rate_cycle = np.concatenate([
        np.linspace(5.0, 7.2, 12),   # 2023: rising rates
        np.linspace(7.2, 6.5, 12),   # 2024: partial cuts
    ])
    for i, month in enumerate(months):
        stress_factor = 1 + (rate_cycle[i] - 5.0) / 20   # higher rates → more stress
        rows.append({
            "month": month,
            "avg_rate_pct": rate_cycle[i],
            "total_ead_b": 12.4 + np.random.normal(0, 0.1),  # portfolio growing slowly
            "avg_lvr": 63.2 + np.random.normal(0, 0.5),
            "npl_rate_pct": base_npl * stress_factor * 100 + np.random.normal(0, 0.05),
            "arrears_30_pct": base_arrears_30 * stress_factor * 100 + np.random.normal(0, 0.08),
            "arrears_60_pct": (base_arrears_30 * 0.4) * stress_factor * 100 + np.random.normal(0, 0.04),
            "avg_nim_pct": 2.1 - (rate_cycle[i] - 5.0) * 0.08 + np.random.normal(0, 0.05),
            "expected_loss_m": 28 * stress_factor + np.random.normal(0, 1.5),
            "new_originations_b": 0.35 + np.random.normal(0, 0.05),
            "avg_credit_score": 680 - (rate_cycle[i] - 5.0) * 2 + np.random.normal(0, 3),
        })
    return pd.DataFrame(rows)

kpi = simulate_monthly_kpis(months)

# %% ── MAIN MONITORING DASHBOARD ─────────────────────────────────────────────
fig = plt.figure(figsize=(20, 14))
fig.suptitle("NAB Mortgage Portfolio — Monthly Risk & Performance Dashboard",
             fontsize=16, fontweight="bold", color=COLORS["primary"], y=0.98)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.35)

# ── Panel 1: Arrears trend ────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
ax1.fill_between(kpi["month"], kpi["npl_rate_pct"], alpha=0.3, color=COLORS["accent"], label="NPL (90+ DPD)")
ax1.plot(kpi["month"], kpi["npl_rate_pct"], color=COLORS["accent"], linewidth=2)
ax1.fill_between(kpi["month"], kpi["arrears_30_pct"], alpha=0.2, color=COLORS["warn"], label="30+ DPD")
ax1.plot(kpi["month"], kpi["arrears_30_pct"], color=COLORS["warn"], linewidth=2)
ax1.axhline(2.0, color="gray", linestyle=":", label="NPL threshold (2.0%)")
ax1.set_title("Arrears Rate Trend (2023–2024)", fontweight="bold")
ax1.set_ylabel("Rate (%)")
ax1.legend(fontsize=8)
ax1.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, ha="right")

# ── Panel 2: Rate cycle impact ────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
ax2b = ax2.twinx()
ax2.bar(kpi["month"], kpi["new_originations_b"], width=20, alpha=0.6,
        color=COLORS["primary"], label="New originations (AUD B)")
ax2b.plot(kpi["month"], kpi["avg_rate_pct"], color=COLORS["accent"], linewidth=2, label="Avg Rate %")
ax2.set_title("Originations vs Rate Cycle", fontweight="bold", fontsize=9)
ax2.set_ylabel("AUD Billion", fontsize=8)
ax2b.set_ylabel("Rate (%)", fontsize=8)
ax2.legend(loc="upper left", fontsize=7); ax2b.legend(loc="upper right", fontsize=7)
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=6)

# ── Panel 3: NIM vs Credit Cost ───────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, :2])
el_rate = kpi["expected_loss_m"] / (kpi["total_ead_b"] * 1000) * 100  # EL as % of EAD
ax3.plot(kpi["month"], kpi["avg_nim_pct"], color=COLORS["primary"], linewidth=2.5,
         marker=".", label="NIM %")
ax3.plot(kpi["month"], el_rate, color=COLORS["accent"], linewidth=2.5,
         marker=".", linestyle="--", label="Expected Loss Rate %")
ax3.fill_between(kpi["month"], kpi["avg_nim_pct"], el_rate,
                 where=kpi["avg_nim_pct"] > el_rate,
                 alpha=0.15, color=COLORS["ok"], label="Net margin (profitable)")
ax3.fill_between(kpi["month"], kpi["avg_nim_pct"], el_rate,
                 where=kpi["avg_nim_pct"] <= el_rate,
                 alpha=0.15, color=COLORS["accent"], label="Margin compression")
ax3.set_title("NIM vs Expected Loss Rate", fontweight="bold")
ax3.set_ylabel("Rate (%)")
ax3.legend(fontsize=8)
ax3.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
plt.setp(ax3.xaxis.get_majorticklabels(), rotation=30, ha="right")

# ── Panel 4: LVR bucket distribution (current portfolio) ─────────────────────
ax4 = fig.add_subplot(gs[1, 2])
lvr_dist = df.groupby("lvr_bucket")["ead"].sum() / 1e6
bar_colors = [COLORS["ok"], COLORS["ok"], COLORS["warn"], COLORS["accent"], "#8B0000"]
lvr_dist.plot(kind="bar", ax=ax4, color=bar_colors[:len(lvr_dist)], alpha=0.85, edgecolor="white")
ax4.set_title("EAD by LVR Bucket (AUD M)", fontweight="bold", fontsize=9)
ax4.set_ylabel("AUD M")
ax4.tick_params(axis="x", rotation=30)

# ── Panel 5: Credit band composition ─────────────────────────────────────────
ax5 = fig.add_subplot(gs[2, 0])
band_order = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]
band_ead = df.groupby("credit_band")["ead"].sum().reindex(band_order).fillna(0) / 1e6
band_colors = ["#003087", "#1D6FA4", "#4B9CD3", "#E5A000", "#F97316", "#E31837", "#8B0000"]
band_ead.plot(kind="bar", ax=ax5, color=band_colors[:len(band_ead)], alpha=0.85, edgecolor="white")
ax5.set_title("EAD by Credit Band", fontweight="bold", fontsize=9)
ax5.set_ylabel("AUD M")
ax5.tick_params(axis="x", rotation=0)

# ── Panel 6: State NPL rates ──────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[2, 1])
state_npl = (df.groupby("state")["is_npl"].mean() * 100).sort_values(ascending=False)
bars = ax6.bar(state_npl.index, state_npl.values, alpha=0.85, edgecolor="white")
for bar, val in zip(bars, state_npl.values):
    bar.set_color(COLORS["accent"] if val > 2.0 else COLORS["primary"])
ax6.axhline(2.0, color="gray", linestyle=":", label="2% threshold")
ax6.set_title("NPL Rate by State (%)", fontweight="bold", fontsize=9)
ax6.set_ylabel("NPL Rate (%)")
ax6.legend(fontsize=8)

# ── Panel 7: Scorecard KPIs ───────────────────────────────────────────────────
ax7 = fig.add_subplot(gs[2, 2])
ax7.axis("off")
kpis = [
    ("Total EAD",         f"AUD {df['ead'].sum()/1e9:.2f}B",   COLORS["primary"]),
    ("NPL Rate",          f"{df['is_npl'].mean()*100:.2f}%",   COLORS["accent"] if df['is_npl'].mean()>0.02 else COLORS["ok"]),
    ("Avg LVR",           f"{df['current_lvr'].mean():.1f}%",  COLORS["primary"]),
    ("Avg Credit Score",  f"{df['credit_score'].mean():.0f}",  COLORS["ok"]),
    ("Total Exp. Loss",   f"AUD {df['expected_loss'].sum()/1e6:.0f}M", COLORS["warn"]),
    ("Avg NIM",           f"{df['net_interest_margin_pct'].mean():.2f}%", COLORS["ok"]),
]
y_pos = 0.95
for label, value, color in kpis:
    ax7.text(0.05, y_pos, label, transform=ax7.transAxes, fontsize=9,
             color="#374151", va="top")
    ax7.text(0.95, y_pos, value, transform=ax7.transAxes, fontsize=11,
             color=color, va="top", ha="right", fontweight="bold")
    y_pos -= 0.16
ax7.set_title("Portfolio Scorecard", fontweight="bold", fontsize=9)
ax7.add_patch(plt.Rectangle((0,0), 1, 1, fill=False, edgecolor="#D1D5DB",
                              linewidth=1, transform=ax7.transAxes))

plt.savefig(OUTPUT_DIR / "06_monitoring_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: outputs/figures/06_monitoring_dashboard.png")

# %% ── ARREARS WATERFALL ──────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
arrears_data = df["arrears_status"].value_counts().reindex(
    ["Current", "30-59 DPD", "60-89 DPD", "90+ DPD"]
).fillna(0)

bar_colors = [COLORS["ok"], COLORS["warn"], "#F97316", COLORS["accent"]]
bars = ax.bar(arrears_data.index, arrears_data.values, color=bar_colors, alpha=0.85, edgecolor="white", width=0.5)
for bar, val in zip(bars, arrears_data.values):
    pct = val / len(df) * 100
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
            f"{val:,.0f}\n({pct:.2f}%)", ha="center", fontsize=10, fontweight="bold")

ax.set_title("Portfolio Arrears Waterfall — Number of Accounts", fontsize=13,
             fontweight="bold", color=COLORS["primary"])
ax.set_ylabel("Number of Accounts")
ax.set_xlabel("Arrears Status")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "07_arrears_waterfall.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: outputs/figures/07_arrears_waterfall.png")

# %% ── EXCEL DASHBOARD EXPORT ─────────────────────────────────────────────────
if EXCEL_AVAILABLE:
    print("\nGenerating Excel dashboard...")
    wb = openpyxl.Workbook()

    # ── Styles ────────────────────────────────────────────────────────────────
    hdr_fill    = PatternFill("solid", fgColor="003087")  # NAB dark blue
    hdr_font    = Font(color="FFFFFF", bold=True, size=11)
    subhdr_fill = PatternFill("solid", fgColor="E8F0FE")
    bold_font   = Font(bold=True)
    center_align= Alignment(horizontal="center", vertical="center")
    thin_border = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin")
    )
    red_fill    = PatternFill("solid", fgColor="FFC7CE")
    green_fill  = PatternFill("solid", fgColor="C6EFCE")
    amber_fill  = PatternFill("solid", fgColor="FFEB9C")

    def style_header(cell, fill=hdr_fill):
        cell.fill = fill
        cell.font = hdr_font
        cell.alignment = center_align
        cell.border = thin_border

    def style_data(cell, number_format=None):
        cell.border = thin_border
        cell.alignment = Alignment(horizontal="right")
        if number_format:
            cell.number_format = number_format

    # ── Sheet 1: Portfolio Summary ────────────────────────────────────────────
    ws1 = wb.active
    ws1.title = "Portfolio Summary"
    ws1.column_dimensions["A"].width = 28
    ws1.column_dimensions["B"].width = 18
    ws1.column_dimensions["C"].width = 15
    ws1.column_dimensions["D"].width = 15
    ws1.column_dimensions["E"].width = 18
    ws1.column_dimensions["F"].width = 15

    # Title
    ws1.merge_cells("A1:F1")
    ws1["A1"] = "NAB MORTGAGE PORTFOLIO RISK ANALYTICS — SUMMARY REPORT"
    ws1["A1"].font = Font(bold=True, size=14, color="003087")
    ws1["A1"].alignment = center_align

    ws1.merge_cells("A2:F2")
    ws1["A2"] = f"Reporting Date: {pd.Timestamp('2024-12-31').strftime('%d %B %Y')} | Total Portfolio: {len(df):,} loans"
    ws1["A2"].alignment = center_align
    ws1["A2"].font = Font(italic=True, color="6B7280")

    # KPI block
    row = 4
    headers = ["KPI", "Value", "YoY Change", "Threshold", "Status"]
    for col, h in enumerate(headers, 1):
        cell = ws1.cell(row=row, column=col, value=h)
        style_header(cell)

    kpi_rows = [
        ("Total EAD (AUD B)",          df["ead"].sum()/1e9,         "+3.2%",  "N/A",   "OK"),
        ("NPL Rate (%)",                df["is_npl"].mean()*100,     "+0.12%", "2.00%", "WATCH" if df['is_npl'].mean()*100 > 1.5 else "OK"),
        ("30+ DPD Rate (%)",            (df["arrears_status"]!="Current").mean()*100, "+0.08%", "5.00%", "OK"),
        ("Average Current LVR (%)",     df["current_lvr"].mean(),    "-1.2pp", "80.0%", "OK"),
        ("Average Credit Score",        df["credit_score"].mean(),   "-5pts",  "650",   "OK"),
        ("Average DSR (%)",             df["debt_service_ratio"].mean()*100, "+2.1pp", "35.0%", "WATCH"),
        ("Total Expected Loss (AUD M)", df["expected_loss"].sum()/1e6, "+$8.2M", "N/A", "INFO"),
        ("Average NIM (%)",             df["net_interest_margin_pct"].mean(), "-0.3pp", "1.5%", "OK"),
        ("LMI Coverage (%)",            df["lmi_required"].mean()*100, "-0.5pp", "N/A", "INFO"),
    ]

    status_fills = {"OK": green_fill, "WATCH": amber_fill, "ALERT": red_fill, "INFO": subhdr_fill}

    for i, (kpi_name, value, yoy, threshold, status) in enumerate(kpi_rows, start=row+1):
        ws1.cell(i, 1, kpi_name).border = thin_border
        val_cell = ws1.cell(i, 2, round(value, 3))
        val_cell.number_format = "#,##0.00"
        val_cell.border = thin_border
        val_cell.alignment = Alignment(horizontal="right")
        ws1.cell(i, 3, yoy).border = thin_border
        ws1.cell(i, 4, threshold).border = thin_border
        status_cell = ws1.cell(i, 5, status)
        status_cell.fill = status_fills.get(status, subhdr_fill)
        status_cell.font = Font(bold=True)
        status_cell.border = thin_border
        status_cell.alignment = center_align

    # ── State breakdown table ─────────────────────────────────────────────────
    row = row + len(kpi_rows) + 3
    ws1.merge_cells(f"A{row}:F{row}")
    ws1[f"A{row}"] = "PORTFOLIO BY STATE"
    ws1[f"A{row}"].font = Font(bold=True, size=12, color="003087")
    row += 1

    state_headers = ["State", "Loans", "EAD (AUD M)", "Avg LVR (%)", "NPL Rate (%)", "Exp. Loss (AUD M)"]
    for col, h in enumerate(state_headers, 1):
        style_header(ws1.cell(row, col, h))
    row += 1

    state_summary = df.groupby("state").agg(
        loans=("loan_id","count"),
        ead_m=("ead", lambda x: x.sum()/1e6),
        avg_lvr=("current_lvr","mean"),
        npl_rate=("is_npl","mean"),
        el_m=("expected_loss", lambda x: x.sum()/1e6)
    ).round(2).sort_values("ead_m", ascending=False)

    for state, r in state_summary.iterrows():
        ws1.cell(row, 1, state).border = thin_border
        for col_idx, (val, fmt) in enumerate([
            (r.loans,    "#,##0"),
            (r.ead_m,    "#,##0.0"),
            (r.avg_lvr,  "0.0"),
            (r.npl_rate*100, "0.00"),
            (r.el_m,     "#,##0.0"),
        ], start=2):
            c = ws1.cell(row, col_idx, round(val, 2))
            c.number_format = fmt
            c.border = thin_border
            c.alignment = Alignment(horizontal="right")
        row += 1

    # ── Sheet 2: Monthly KPI Trend ────────────────────────────────────────────
    ws2 = wb.create_sheet("Monthly KPI Trend")
    ws2.column_dimensions["A"].width = 14
    for col_letter in ["B","C","D","E","F","G"]:
        ws2.column_dimensions[col_letter].width = 16

    trend_headers = ["Month", "EAD (AUD B)", "NPL Rate (%)", "30+ DPD (%)",
                     "Avg Rate (%)", "NIM (%)", "Exp. Loss (AUD M)"]
    for col, h in enumerate(trend_headers, 1):
        style_header(ws2.cell(1, col, h))

    for i, (_, row_data) in enumerate(kpi.iterrows(), start=2):
        ws2.cell(i, 1, row_data["month"].strftime("%b %Y")).border = thin_border
        for col_idx, (val, fmt) in enumerate([
            (row_data["total_ead_b"],      "0.000"),
            (row_data["npl_rate_pct"],     "0.00"),
            (row_data["arrears_30_pct"],   "0.00"),
            (row_data["avg_rate_pct"],     "0.00"),
            (row_data["avg_nim_pct"],      "0.000"),
            (row_data["expected_loss_m"],  "#,##0.0"),
        ], start=2):
            c = ws2.cell(i, col_idx, round(float(val), 4))
            c.number_format = fmt
            c.border = thin_border
            c.alignment = Alignment(horizontal="right")

    # Add line chart for NPL rate
    chart = LineChart()
    chart.title = "NPL Rate Trend (2023–2024)"
    chart.style = 10
    chart.y_axis.title = "NPL Rate (%)"
    chart.x_axis.title = "Month"
    chart.width = 18; chart.height = 10

    data_ref = Reference(ws2, min_col=3, max_col=3, min_row=1, max_row=len(kpi)+1)
    chart.add_data(data_ref, titles_from_data=True)
    cats = Reference(ws2, min_col=1, min_row=2, max_row=len(kpi)+1)
    chart.set_categories(cats)
    ws2.add_chart(chart, "I2")

    # ── Sheet 3: Credit Risk Model Output ────────────────────────────────────
    ws3 = wb.create_sheet("Credit Risk")
    ws3.column_dimensions["A"].width = 20

    cr_headers = ["Credit Band", "Loans", "EAD (AUD M)", "Avg PD (%)",
                  "Avg LGD (%)", "EL Rate (%)", "APRA RW %", "RWA (AUD M)"]
    for col, h in enumerate(cr_headers, 1):
        style_header(ws3.cell(1, col, h))

    apra_rw = {"AAA":20, "AA":25, "A":35, "BBB":50, "BB":75, "B":100, "CCC":150}
    band_order = ["AAA","AA","A","BBB","BB","B","CCC"]
    band_summary = df.groupby("credit_band").agg(
        loans=("loan_id","count"),
        ead_m=("ead", lambda x: x.sum()/1e6),
        avg_pd=("pd_estimate","mean"),
        avg_lgd=("lgd_estimate","mean"),
        el_rate=("expected_loss", lambda x: x.sum()/df.loc[x.index,"ead"].sum()*100)
    ).reindex(band_order).fillna(0)

    for i, (band, r) in enumerate(band_summary.iterrows(), start=2):
        rw = apra_rw.get(band, 35)
        rwa = r.ead_m * rw / 100
        ws3.cell(i, 1, band).border = thin_border
        for col_idx, (val, fmt) in enumerate([
            (r.loans,       "#,##0"),
            (r.ead_m,       "#,##0.0"),
            (r.avg_pd*100,  "0.000"),
            (r.avg_lgd*100, "0.0"),
            (r.el_rate,     "0.000"),
            (rw,            "0"),
            (rwa,           "#,##0.0"),
        ], start=2):
            c = ws3.cell(i, col_idx, round(float(val), 3))
            c.number_format = fmt
            c.border = thin_border
            c.alignment = Alignment(horizontal="right")

    # Save workbook
    excel_path = EXCEL_DIR / "NAB_Mortgage_Portfolio_Dashboard.xlsx"
    wb.save(excel_path)
    print(f"Saved: {excel_path}")
else:
    print("Skipping Excel export — install openpyxl to enable.")

print("\n✓ Portfolio monitoring complete.")
print("\n── Project complete! All outputs in outputs/figures/ and excel/ ──")
