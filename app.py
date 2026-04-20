"""
Quant Financial Analyst — Streamlit App
========================================
Run locally:   streamlit run app.py
Deploy to:     share.streamlit.io
"""
import warnings; warnings.filterwarnings("ignore")

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Quant Financial Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Syne:wght@700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Mono', monospace;
    background-color: #060810;
    color: #c8d8f0;
}
h1, h2, h3 { font-family: 'Syne', sans-serif; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0c1020;
    border-right: 1px solid #1a2540;
}
section[data-testid="stSidebar"] * { color: #c8d8f0 !important; }

/* Metric cards */
[data-testid="metric-container"] {
    background: #0c1020;
    border: 1px solid #1a2540;
    border-radius: 6px;
    padding: 16px 20px;
}
[data-testid="metric-container"] label { color: #4a6080 !important; font-size: 11px !important; }
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'Syne', sans-serif;
    font-size: 22px !important;
    font-weight: 800;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 12px !important;
    letter-spacing: 0.08em;
    color: #4a6080 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #00e5a0 !important;
    border-bottom-color: #00e5a0 !important;
}

/* DataFrame table */
[data-testid="stDataFrame"] { border: 1px solid #1a2540 !important; border-radius: 4px; }

/* Buttons */
.stButton button {
    background: #00e5a0 !important;
    color: #000 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 600;
    letter-spacing: 0.1em;
    border: none !important;
    border-radius: 2px !important;
}
.stButton button:hover { background: #00ffb3 !important; }

/* Divider */
hr { border-color: #1a2540; }

/* Ticker badge strip */
.ticker-badge {
    display: inline-block;
    background: #0c1020;
    border: 1px solid #1a2540;
    border-radius: 3px;
    padding: 3px 10px;
    font-size: 11px;
    font-family: 'IBM Plex Mono', monospace;
    color: #00e5a0;
    margin: 2px;
}
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────────
PALETTE = ['#00e5a0','#4d9fff','#ff6b35','#c792ea',
           '#ffcb6b','#f07178','#89ddff','#82aaff']

PRESET_UNIVERSES = {
    "🇺🇸 Big Tech":       ["AAPL","MSFT","GOOG","AMZN","META"],
    "⚡ EV / Energy":     ["TSLA","RIVN","NIO","ENPH","NEE"],
    "🏦 Financials":      ["JPM","GS","BAC","MS","BLK"],
    "💊 Healthcare":      ["JNJ","UNH","PFE","ABBV","MRK"],
    "🎮 Gaming / Media":  ["NVDA","AMD","MSFT","NFLX","EA"],
    "📦 Custom":          [],
}

# ── Helpers ────────────────────────────────────────────────────────────────────
def style_ax(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor('#0c1020')
    ax.tick_params(colors='#4a6080', labelsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor('#1a2540')
    if title:  ax.set_title(title,  color='white',  fontsize=10, fontweight='bold', pad=8)
    if xlabel: ax.set_xlabel(xlabel, color='#4a6080', fontsize=8)
    if ylabel: ax.set_ylabel(ylabel, color='#4a6080', fontsize=8)


@st.cache_data(show_spinner=False)
def load_data(tickers: tuple, period: str):
    raw = yf.download(list(tickers), period=period, auto_adjust=True, progress=False)
    close  = raw["Close"].dropna()
    volume = raw["Volume"].dropna()
    if isinstance(close, pd.Series):
        close  = close.to_frame(tickers[0])
        volume = volume.to_frame(tickers[0])
    return close, volume


def compute_metrics(close, log_ret, rf, var_conf):
    rows = []
    for ticker in close.columns:
        lr      = log_ret[ticker].dropna()
        prices  = close[ticker].dropna()
        ann_ret = float(lr.mean() * 252)
        ann_vol = float(lr.std()  * np.sqrt(252))
        sharpe  = (ann_ret - rf) / ann_vol if ann_vol != 0 else np.nan
        var_95  = float(np.percentile(lr, (1 - var_conf) * 100))
        cum     = (1 + lr).cumprod()
        max_dd  = float(((cum - cum.cummax()) / cum.cummax()).min())
        rows.append({
            "Ticker":          ticker,
            "Days":            len(lr),
            "Ann. Return":     ann_ret,
            "Ann. Volatility": ann_vol,
            "Sharpe Ratio":    sharpe,
            "95% VaR (1d)":   var_95,
            "Max Drawdown":    max_dd,
        })
    return pd.DataFrame(rows).set_index("Ticker")


def fmt_metrics(df):
    out = df.copy()
    out["Days"]            = out["Days"].astype(int)
    out["Ann. Return"]     = out["Ann. Return"].map("{:+.2%}".format)
    out["Ann. Volatility"] = out["Ann. Volatility"].map("{:.2%}".format)
    out["Sharpe Ratio"]    = out["Sharpe Ratio"].map("{:.3f}".format)
    out["95% VaR (1d)"]   = out["95% VaR (1d)"].map("{:.3%}".format)
    out["Max Drawdown"]    = out["Max Drawdown"].map("{:.2%}".format)
    return out


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Controls")
    st.divider()

    preset = st.selectbox("Stock Universe", list(PRESET_UNIVERSES.keys()))
    if preset == "📦 Custom":
        custom = st.text_input("Tickers (comma-separated)", "AAPL,MSFT,TSLA")
        tickers = [t.strip().upper() for t in custom.split(",") if t.strip()]
    else:
        tickers = PRESET_UNIVERSES[preset]
        st.caption("Tickers: " + "  ".join(
            f"`{t}`" for t in tickers
        ))

    period = st.select_slider(
        "Time Period",
        options=["1mo","3mo","6mo","ytd","1y","2y","5y"],
        value="1y",
    )

    rf_pct = st.slider(
        "Risk-Free Rate (%)",
        min_value=0.0, max_value=10.0, value=4.5, step=0.25,
        help="Annualised risk-free rate used in Sharpe ratio calculation"
    )
    rf = rf_pct / 100

    var_conf = st.select_slider(
        "VaR Confidence",
        options=[0.90, 0.95, 0.99],
        value=0.95,
        format_func=lambda x: f"{x:.0%}",
    )

    st.divider()
    run = st.button("⚡  Run Analysis", use_container_width=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<h1 style='font-family:Syne,sans-serif;font-size:42px;font-weight:800;
           color:#fff;letter-spacing:-0.02em;margin-bottom:4px;'>
  Quant Financial<br>
  <span style='color:transparent;-webkit-text-stroke:1px #00e5a0;'>Analyst</span>
</h1>
<p style='color:#4a6080;font-size:13px;margin-top:0;margin-bottom:24px;'>
  Live market data · Log returns · Volatility · Sharpe · VaR · Drawdown
</p>
""", unsafe_allow_html=True)

if not tickers:
    st.warning("Add at least one ticker in the sidebar.")
    st.stop()

if not run:
    st.info("👈  Configure your analysis in the sidebar, then click **Run Analysis**.")
    st.stop()

# ── Load data ──────────────────────────────────────────────────────────────────
with st.spinner("📡 Downloading live market data…"):
    try:
        close, volume = load_data(tuple(tickers), period)
    except Exception as e:
        st.error(f"Data download failed: {e}")
        st.stop()

if close.empty:
    st.error("No data returned. Check ticker symbols.")
    st.stop()

log_ret = np.log(close / close.shift(1)).dropna()

# ── Metrics row ────────────────────────────────────────────────────────────────
with st.spinner("🧮 Computing quant metrics…"):
    metrics = compute_metrics(close, log_ret, rf, var_conf)

st.markdown("### 📐 Quant Metrics Summary")
cols = st.columns(len(tickers))
for i, ticker in enumerate(tickers):
    if ticker not in metrics.index: continue
    ann_ret = metrics.loc[ticker, "Ann. Return"]
    sharpe  = metrics.loc[ticker, "Sharpe Ratio"]
    ann_vol = metrics.loc[ticker, "Ann. Volatility"]
    with cols[i]:
        delta_str = f"Sharpe {sharpe:.2f}"
        st.metric(
            label=ticker,
            value=f"{ann_ret:+.1%}",
            delta=delta_str,
            delta_color="normal" if ann_ret >= 0 else "inverse",
        )

st.divider()

# ── Styled metrics table ───────────────────────────────────────────────────────
st.markdown("#### Full Metrics Table")
st.dataframe(
    fmt_metrics(metrics),
    use_container_width=True,
    height=min(50 + 35 * len(tickers), 350),
)
st.caption(
    f"Risk-free rate: **{rf:.1%}** · VaR confidence: **{var_conf:.0%}** · "
    f"Period: **{period}** · ⚠️ Educational only — not financial advice."
)

st.divider()

# ── Tabs for charts ────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Price",
    "📊 Returns",
    "📉 Drawdown",
    "🌡️ Correlation",
    "📋 Metrics Detail",
])

# ── Tab 1: Normalised price + per-ticker MA ────────────────────────────────────
with tab1:
    fig, axes = plt.subplots(
        1 + 1, 1,
        figsize=(14, 9),
        facecolor='#060810',
        gridspec_kw={'height_ratios': [2, 1], 'hspace': 0.4}
    )

    # Rebased
    ax0 = axes[0]
    style_ax(ax0, title="Normalised Price (rebased to 100)", ylabel="Index")
    rebased = close / close.iloc[0] * 100
    for i, t in enumerate(close.columns):
        ax0.plot(rebased.index, rebased[t],
                 color=PALETTE[i % len(PALETTE)], linewidth=1.8, label=t)
    ax0.axhline(100, color='#1a2540', linestyle='--', linewidth=0.8)
    ax0.legend(fontsize=9, facecolor='#0c1020', labelcolor='white',
               framealpha=0.7, loc='upper left')
    ax0.xaxis.set_tick_params(rotation=20)

    # Volume (first ticker)
    ax1 = axes[1]
    t0  = list(close.columns)[0]
    style_ax(ax1, title=f"{t0} Volume", ylabel="Volume")
    vol_data = volume[t0].dropna()
    colors_v = ['#00e5a0' if v >= 0 else '#ff4d6d'
                for v in close[t0].diff()][:len(vol_data)]
    ax1.bar(vol_data.index, vol_data, color=colors_v, alpha=0.7, width=1)
    ax1.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f'{x/1e6:.0f}M'))
    ax1.xaxis.set_tick_params(rotation=20)

    st.pyplot(fig, use_container_width=True)
    plt.close()

# ── Tab 2: Return distributions ────────────────────────────────────────────────
with tab2:
    n   = len(tickers)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig2, axes2 = plt.subplots(
        nrows, ncols,
        figsize=(6 * ncols, 4 * nrows),
        facecolor='#060810',
        squeeze=False,
    )
    for idx, ticker in enumerate(tickers):
        ax  = axes2[idx // ncols][idx % ncols]
        clr = PALETTE[idx % len(PALETTE)]
        style_ax(ax, title=f"{ticker} Return Distribution",
                 xlabel="Log Return", ylabel="Density")
        data = log_ret[ticker].dropna()
        ax.hist(data, bins=60, density=True, color=clr, alpha=0.65, edgecolor='none')
        mu, sigma = data.mean(), data.std()
        x = np.linspace(data.min(), data.max(), 200)
        ax.plot(x, stats.norm.pdf(x, mu, sigma), 'w--', lw=1.5, label='Normal fit')
        var_line = np.percentile(data, (1 - var_conf) * 100)
        ax.axvline(var_line, color='#ff4d6d', lw=1.5, label=f'VaR {var_conf:.0%}')
        ax.legend(fontsize=7, facecolor='#0c1020', labelcolor='white', framealpha=0.6)
        ax.text(0.97, 0.97,
                f'μ={mu:.4f}\nσ={sigma:.4f}\nSkew={data.skew():.2f}\nKurt={data.kurt():.2f}',
                transform=ax.transAxes, fontsize=7, va='top', ha='right',
                color='#c9d1d9',
                bbox=dict(boxstyle='round,pad=0.3', fc='#0c1020', alpha=0.9, ec='#1a2540'))
    for idx in range(n, nrows * ncols):
        axes2[idx // ncols][idx % ncols].set_visible(False)
    fig2.tight_layout(pad=2)
    st.pyplot(fig2, use_container_width=True)
    plt.close()

# ── Tab 3: Drawdown ────────────────────────────────────────────────────────────
with tab3:
    fig3, axes3 = plt.subplots(
        nrows, ncols,
        figsize=(6 * ncols, 3.5 * nrows),
        facecolor='#060810',
        squeeze=False,
    )
    for idx, ticker in enumerate(tickers):
        ax  = axes3[idx // ncols][idx % ncols]
        style_ax(ax, title=f"{ticker} Drawdown", ylabel="Drawdown %")
        lr  = log_ret[ticker].dropna()
        cum = (1 + lr).cumprod()
        dd  = (cum - cum.cummax()) / cum.cummax()
        ax.fill_between(dd.index, dd, 0, color='#ff4d6d', alpha=0.45)
        ax.plot(dd.index, dd, color='#ff4d6d', linewidth=0.9)
        ax.axhline(float(dd.min()), color='white', lw=0.8, linestyle='--')
        ax.text(dd.idxmin(), float(dd.min()),
                f'  {dd.min():.2%}', color='white', fontsize=8, va='top')
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
        ax.xaxis.set_tick_params(rotation=20)
    for idx in range(n, nrows * ncols):
        axes3[idx // ncols][idx % ncols].set_visible(False)
    fig3.tight_layout(pad=2)
    st.pyplot(fig3, use_container_width=True)
    plt.close()

# ── Tab 4: Correlation heatmap ─────────────────────────────────────────────────
with tab4:
    fig4, ax4 = plt.subplots(
        figsize=(max(5, n * 1.3), max(4, n * 1.1)),
        facecolor='#060810'
    )
    style_ax(ax4, title="Log Return Correlation Matrix")
    sns.heatmap(
        log_ret.corr(), ax=ax4,
        annot=True, fmt='.3f', cmap='RdYlGn', vmin=-1, vmax=1,
        linewidths=0.5, linecolor='#1a2540',
        annot_kws={'size': 12, 'weight': 'bold'},
        cbar_kws={'shrink': 0.7},
    )
    ax4.tick_params(colors='#c9d1d9')
    ax4.set_xticklabels(ax4.get_xticklabels(), color='#c9d1d9', fontweight='bold')
    ax4.set_yticklabels(ax4.get_yticklabels(), color='#c9d1d9', fontweight='bold', rotation=0)
    ax4.collections[0].colorbar.ax.tick_params(colors='#c9d1d9')
    st.pyplot(fig4, use_container_width=True)
    plt.close()

    if n >= 2:
        st.markdown("**Pairwise correlation values**")
        corr_df = log_ret.corr().round(4)
        st.dataframe(corr_df, use_container_width=True)

# ── Tab 5: Metric definitions ──────────────────────────────────────────────────
with tab5:
    st.markdown("""
    ### 📋 What Each Metric Means

    | Metric | Formula | Interpretation |
    |--------|---------|---------------|
    | **Ann. Return** | mean(log_ret) × 252 | Expected yearly gain in log terms |
    | **Ann. Volatility** | std(log_ret) × √252 | Yearly risk — higher = more uncertain |
    | **Sharpe Ratio** | (Ann.Ret − rf) / Ann.Vol | Return per unit of risk. >1 is good, >2 is great |
    | **95% VaR (1d)** | 5th percentile of daily log returns | On a bad day (1-in-20), you lose at least this much |
    | **Max Drawdown** | Largest peak-to-trough decline | Worst loss from peak if you bought at the worst time |

    ### 🧮 Maths Reference

    ```
    Log return       rₜ = ln(Pₜ / Pₜ₋₁)
    Ann. Vol         σ_ann = σ_daily × √252
    Sharpe           S = (μ_ann − rf) / σ_ann
    VaR (95%)        VaR = percentile(r, 5%)
    Max Drawdown     MDD = min( (cumret − peak) / peak )
    ```

    ### ⚠️ Limitations
    - Historical VaR assumes the past represents the future — it doesn't capture tail events (black swans)
    - Sharpe ratio assumes returns are normally distributed — most stocks have fat tails
    - This tool is for **educational purposes only** and does not constitute financial advice
    """)
