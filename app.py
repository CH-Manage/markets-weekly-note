import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import io
import warnings

warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Markets Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Asset definitions ─────────────────────────────────────────────────────────
ASSETS = {
    "XAUUSD – Gold": "GC=F",
    "USTEC – Nasdaq 100": "NQ=F",
}

TIMEFRAMES = {
    "1 Week (1h bars)":   ("7d",  "1h"),
    "1 Month (4h bars)":  ("1mo", "1h"),
    "3 Months (1d bars)": ("3mo", "1d"),
    "6 Months (1d bars)": ("6mo", "1d"),
    "1 Year (1wk bars)":  ("1y",  "1wk"),
}

# ── Indicator helpers ─────────────────────────────────────────────────────────
def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_f = ema(series, fast)
    ema_s = ema(series, slow)
    line = ema_f - ema_s
    sig = ema(line, signal)
    hist = line - sig
    return line, sig, hist

def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(period).mean()

def pivot_levels(df: pd.DataFrame, lookback: int = 10):
    """Return recent swing highs and lows from OHLC data."""
    highs, lows = [], []
    for i in range(lookback, len(df) - lookback):
        window_h = df["High"].iloc[i - lookback : i + lookback + 1]
        window_l = df["Low"].iloc[i - lookback : i + lookback + 1]
        if df["High"].iloc[i] == window_h.max():
            highs.append(df["High"].iloc[i])
        if df["Low"].iloc[i] == window_l.min():
            lows.append(df["Low"].iloc[i])
    return sorted(set(highs))[-4:], sorted(set(lows))[:4]

# ── Market Bias Score ──────────────────────────────────────────────────────────
def bias_score(df: pd.DataFrame) -> tuple[float, dict]:
    """
    Composite bull/bear score 0–100 from four components:
      RSI (0–30 pts)      – normalised from RSI value
      MACD cross (0–25 pts) – 25 if line > signal, else 0
      EMA stack (0–30 pts)  – degree of bullish EMA alignment
      Price vs EMA200 (0–15 pts) – 15 if close > EMA200
    """
    close = df["Close"]
    rsi_v  = float(rsi(close).iloc[-1])
    ml, ms, _ = macd(close)
    macd_bull = float(ml.iloc[-1]) > float(ms.iloc[-1])

    e9   = float(ema(close, 9).iloc[-1])
    e21  = float(ema(close, 21).iloc[-1])
    e50  = float(ema(close, 50).iloc[-1])
    e200 = float(ema(close, 200).iloc[-1])
    price = float(close.iloc[-1])

    # RSI component: 0 → score 0, 100 → score 30
    rsi_pts = round(min(max(rsi_v, 0), 100) / 100 * 30, 1)

    # MACD component
    macd_pts = 25.0 if macd_bull else 0.0

    # EMA stack component (7 tiers)
    if e9 > e21 > e50 > e200:
        ema_pts = 30.0
    elif e9 > e21 > e50:
        ema_pts = 23.0
    elif e9 > e21:
        ema_pts = 16.0
    elif e9 == e21:
        ema_pts = 10.0
    elif e9 < e21 < e50 < e200:
        ema_pts = 0.0
    elif e9 < e21 < e50:
        ema_pts = 4.0
    else:
        ema_pts = 8.0

    # Price vs EMA200
    p200_pts = 15.0 if price > e200 else 0.0

    total = round(rsi_pts + macd_pts + ema_pts + p200_pts, 1)
    breakdown = {
        "RSI": rsi_pts,
        "MACD Cross": macd_pts,
        "EMA Stack": ema_pts,
        "Price vs EMA200": p200_pts,
    }
    return total, breakdown


def gauge_chart(score: float, asset_name: str, breakdown: dict) -> go.Figure:
    """Plotly gauge indicator for the bias score."""
    if score >= 65:
        color = "#26a69a"
        label = "Bullish"
    elif score >= 50:
        color = "#66bb6a"
        label = "Mildly Bullish"
    elif score >= 40:
        color = "#ffb74d"
        label = "Neutral"
    elif score >= 25:
        color = "#ef8c34"
        label = "Mildly Bearish"
    else:
        color = "#ef5350"
        label = "Bearish"

    breakdown_text = "  |  ".join(f"{k}: {v}" for k, v in breakdown.items())

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": "", "font": {"size": 36, "color": color}},
        title={
            "text": (
                f"<b>{asset_name}</b><br>"
                f"<span style='font-size:14px;color:{color}'>{label}</span><br>"
                f"<span style='font-size:10px;color:#888'>{breakdown_text}</span>"
            ),
            "font": {"size": 16, "color": "#c9d1d9"},
        },
        gauge={
            "axis": {
                "range": [0, 100],
                "tickvals": [0, 25, 40, 50, 65, 100],
                "ticktext": ["0", "25", "40", "50", "65", "100"],
                "tickfont": {"color": "#888", "size": 10},
            },
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "#1a1f2e",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  25], "color": "rgba(239,83,80,0.18)"},
                {"range": [25, 40], "color": "rgba(239,140,52,0.15)"},
                {"range": [40, 50], "color": "rgba(255,183,77,0.12)"},
                {"range": [50, 65], "color": "rgba(102,187,106,0.12)"},
                {"range": [65,100], "color": "rgba(38,166,154,0.18)"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.8,
                "value": score,
            },
        },
    ))
    fig.update_layout(
        height=260,
        margin=dict(t=80, b=10, l=30, r=30),
        paper_bgcolor="#0e1117",
        font=dict(family="Inter, sans-serif", color="#c9d1d9"),
    )
    return fig

# ── Data loader ───────────────────────────────────────────────────────────────
@st.cache_data(ttl=1800, show_spinner=False)
def load_data(ticker: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.dropna()
    return df

# ── Chart builder ─────────────────────────────────────────────────────────────
def build_chart(df: pd.DataFrame, asset_name: str, ema_periods: list, show_levels: bool) -> go.Figure:
    macd_line, macd_sig, macd_hist = macd(df["Close"])
    rsi_vals = rsi(df["Close"])
    atr_vals = atr(df["High"], df["Low"], df["Close"])

    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        row_heights=[0.55, 0.15, 0.15, 0.15],
        vertical_spacing=0.02,
        subplot_titles=(f"{asset_name} – Candlestick", "MACD", "RSI (14)", "ATR (14)"),
    )

    # ── Candlestick ──────────────────────────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"],
        name="Price",
        increasing_line_color="#26a69a",
        decreasing_line_color="#ef5350",
        increasing_fillcolor="#26a69a",
        decreasing_fillcolor="#ef5350",
    ), row=1, col=1)

    ema_colors = {9: "#f0e040", 21: "#ff9800", 50: "#2196f3", 200: "#9c27b0"}
    for p in ema_periods:
        fig.add_trace(go.Scatter(
            x=df.index, y=ema(df["Close"], p),
            name=f"EMA {p}", line=dict(color=ema_colors.get(p, "#ffffff"), width=1.2),
            hovertemplate=f"EMA {p}: %{{y:.2f}}<extra></extra>",
        ), row=1, col=1)

    if show_levels:
        swing_highs, swing_lows = pivot_levels(df)
        for lvl in swing_highs:
            fig.add_hline(y=lvl, line=dict(color="rgba(239,83,80,0.6)", width=1, dash="dot"),
                          row=1, col=1)
        for lvl in swing_lows:
            fig.add_hline(y=lvl, line=dict(color="rgba(38,166,154,0.6)", width=1, dash="dot"),
                          row=1, col=1)

    # ── MACD ─────────────────────────────────────────────────────────────────
    colors = ["#26a69a" if v >= 0 else "#ef5350" for v in macd_hist.fillna(0)]
    fig.add_trace(go.Bar(x=df.index, y=macd_hist, name="MACD Hist",
                         marker_color=colors, showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=macd_line, name="MACD",
                             line=dict(color="#2196f3", width=1.2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=macd_sig, name="Signal",
                             line=dict(color="#ff9800", width=1.2)), row=2, col=1)

    # ── RSI ───────────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(x=df.index, y=rsi_vals, name="RSI",
                             line=dict(color="#ab47bc", width=1.4)), row=3, col=1)
    fig.add_hline(y=70, line=dict(color="rgba(239,83,80,0.5)", width=1, dash="dash"), row=3, col=1)
    fig.add_hline(y=30, line=dict(color="rgba(38,166,154,0.5)", width=1, dash="dash"), row=3, col=1)
    fig.add_hline(y=50, line=dict(color="rgba(150,150,150,0.3)", width=1, dash="dot"), row=3, col=1)

    # ── ATR ───────────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(x=df.index, y=atr_vals, name="ATR",
                             line=dict(color="#ff7043", width=1.4),
                             fill="tozeroy", fillcolor="rgba(255,112,67,0.1)"), row=4, col=1)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        font=dict(family="Inter, sans-serif", size=12, color="#c9d1d9"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1,
                    bgcolor="rgba(0,0,0,0.3)", bordercolor="rgba(255,255,255,0.1)", borderwidth=1),
        margin=dict(t=40, b=10, l=60, r=20),
        xaxis_rangeslider_visible=False,
        height=820,
        hovermode="x unified",
    )
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.1)")
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.03)", showspikes=True,
                     spikecolor="rgba(255,255,255,0.3)", spikethickness=1)

    # RSI y-axis fixed range
    fig.update_yaxes(range=[0, 100], row=3, col=1)

    return fig

# ── Summary stats card ────────────────────────────────────────────────────────
def stats_row(df: pd.DataFrame):
    close = df["Close"].iloc[-1]
    prev  = df["Close"].iloc[-2]
    chg   = close - prev
    pct   = chg / prev * 100
    high  = df["High"].max()
    low   = df["Low"].min()
    rsi_v = rsi(df["Close"]).iloc[-1]
    atr_v = atr(df["High"], df["Low"], df["Close"]).iloc[-1]
    macd_l, macd_s, _ = macd(df["Close"])
    macd_cross = "🔼 Bullish" if macd_l.iloc[-1] > macd_s.iloc[-1] else "🔽 Bearish"

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Last Price", f"{close:,.2f}", f"{chg:+.2f} ({pct:+.2f}%)")
    col2.metric("Period High", f"{high:,.2f}")
    col3.metric("Period Low",  f"{low:,.2f}")
    col4.metric("RSI (14)", f"{rsi_v:.1f}",
                "Overbought" if rsi_v > 70 else ("Oversold" if rsi_v < 30 else "Neutral"))
    col5.metric("ATR (14)", f"{atr_v:,.2f}")
    col6.metric("MACD Cross", macd_cross)

# ── PDF helpers ───────────────────────────────────────────────────────────────
def _bias_label(score: float) -> str:
    if score >= 65: return "Bullish"
    if score >= 50: return "Mildly Bullish"
    if score >= 40: return "Neutral"
    if score >= 25: return "Mildly Bearish"
    return "Bearish"

def _bias_hex(score: float) -> str:
    if score >= 65: return "#26a69a"
    if score >= 50: return "#66bb6a"
    if score >= 40: return "#ff9800"
    if score >= 25: return "#ef8c34"
    return "#ef5350"

def _mpl_chart_img(df: pd.DataFrame, title: str, w_pt: float, h_pt: float):
    """Render a candlestick + EMA overlay chart via mplfinance → reportlab Image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplfinance as mpf
    from reportlab.platypus import Image as RLImage

    PTS_PER_INCH = 72.0
    w_in = w_pt / PTS_PER_INCH
    h_in = h_pt / PTS_PER_INCH

    df_mpf = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    if not isinstance(df_mpf.index, pd.DatetimeIndex):
        df_mpf.index = pd.to_datetime(df_mpf.index)
    df_mpf = df_mpf.dropna(subset=["Open", "High", "Low", "Close"])

    ema_cols = {9: "#2196f3", 21: "#ff9800", 50: "#9c27b0", 200: "#ef5350"}
    adds = []
    for period, color in ema_cols.items():
        ev = ema(df["Close"], period).reindex(df_mpf.index)
        if ev.notna().any():
            adds.append(mpf.make_addplot(ev, color=color, width=1.3, label=f"EMA {period}"))

    mpf_style = mpf.make_mpf_style(
        base_mpf_style="charles",
        marketcolors=mpf.make_marketcolors(
            up="#26a69a", down="#ef5350",
            edge="inherit", wick="inherit", volume="in",
        ),
        gridcolor="#e0e0e0",
        gridstyle="--",
        facecolor="white",
        figcolor="white",
        y_on_right=True,
    )

    buf = io.BytesIO()
    try:
        mpf.plot(
            df_mpf,
            type="candle",
            style=mpf_style,
            title=f"\n{title}",
            figsize=(w_in, h_in),
            addplot=adds,
            savefig=dict(fname=buf, format="png", dpi=150, bbox_inches="tight"),
        )
    except Exception:
        fig, ax = plt.subplots(figsize=(w_in, h_in))
        ax.plot(df_mpf.index, df_mpf["Close"], color="#0d1b2a", linewidth=1)
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)

    buf.seek(0)
    return RLImage(buf, width=w_pt, height=h_pt)


# ── PDF export ────────────────────────────────────────────────────────────────
def generate_pdf(
    df_gold: pd.DataFrame,
    df_nq: pd.DataFrame,
    fig_gold: go.Figure,
    fig_nq: go.Figure,
    score_gold: float,
    bd_gold: dict,
    score_nq: float,
    bd_nq: dict,
) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        PageBreak, HRFlowable,
    )
    from reportlab.lib.enums import TA_CENTER, TA_LEFT

    NAVY       = colors.HexColor("#0d1b2a")
    NAVY_MID   = colors.HexColor("#1a2e44")
    GOLD_C     = colors.HexColor("#c9a84c")
    TEAL       = colors.HexColor("#26a69a")
    RED_C      = colors.HexColor("#ef5350")
    GRAY       = colors.HexColor("#888888")
    STRIPE     = colors.HexColor("#f4f6f9")
    LINE       = colors.HexColor("#dddddd")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=1.8 * cm, rightMargin=1.8 * cm,
        topMargin=1.5 * cm, bottomMargin=1.8 * cm,
    )
    W = doc.width   # usable width in points (~17.4 cm)

    styles = getSampleStyleSheet()

    def P(text, **kw):
        return Paragraph(text, ParagraphStyle("_p", parent=styles["Normal"], **kw))

    def section_bar(title: str, subtitle: str = ""):
        content = f"<b>{title}</b>"
        if subtitle:
            content += f"  <font size=9 color='#aaaaaa'>{subtitle}</font>"
        t = Table([[P(content, fontSize=13, textColor=colors.white,
                      fontName="Helvetica-Bold", leading=18)]],
                  colWidths=[W])
        t.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, -1), NAVY),
            ("TOPPADDING",    (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ]))
        return t

    def stats_table(df: pd.DataFrame, avail_w: float = None) -> Table:
        close = float(df["Close"].iloc[-1])
        prev  = float(df["Close"].iloc[-2])
        chg   = close - prev
        pct   = chg / prev * 100
        rsi_v = float(rsi(df["Close"]).iloc[-1])
        atr_v = float(atr(df["High"], df["Low"], df["Close"]).iloc[-1])
        ml, ms, _ = macd(df["Close"])
        ev = {p: float(ema(df["Close"], p).iloc[-1]) for p in [9, 21, 50, 200]}
        rsi_tag = "OB" if rsi_v > 70 else ("OS" if rsi_v < 30 else "Ntrl")
        rows = [
            ["Last Price",  f"{close:,.2f}",
             "Period High", f"{float(df['High'].max()):,.2f}"],
            ["Change",      f"{chg:+.2f} ({pct:+.2f}%)",
             "Period Low",  f"{float(df['Low'].min()):,.2f}"],
            ["RSI (14)",    f"{rsi_v:.1f} ({rsi_tag})",
             "ATR (14)",    f"{atr_v:,.2f}"],
            ["MACD Line",   f"{float(ml.iloc[-1]):,.4f}",
             "MACD Sig.",   f"{float(ms.iloc[-1]):,.4f}"],
            ["EMA 9",       f"{ev[9]:,.2f}",
             "EMA 50",      f"{ev[50]:,.2f}"],
            ["EMA 21",      f"{ev[21]:,.2f}",
             "EMA 200",     f"{ev[200]:,.2f}"],
        ]
        tbl_w = avail_w if avail_w is not None else W
        CW = tbl_w / 4
        t = Table(rows, colWidths=[CW * 1.1, CW * 0.9, CW * 1.1, CW * 0.9])
        t.setStyle(TableStyle([
            ("FONTSIZE",       (0, 0), (-1, -1), 7.5),
            ("FONTNAME",       (0, 0), (0, -1),  "Helvetica-Bold"),
            ("FONTNAME",       (2, 0), (2, -1),  "Helvetica-Bold"),
            ("TEXTCOLOR",      (0, 0), (0, -1),  NAVY),
            ("TEXTCOLOR",      (2, 0), (2, -1),  NAVY),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, STRIPE]),
            ("GRID",           (0, 0), (-1, -1), 0.4, LINE),
            ("VALIGN",         (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING",    (0, 0), (-1, -1), 5),
            ("RIGHTPADDING",   (0, 0), (-1, -1), 5),
            ("TOPPADDING",     (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING",  (0, 0), (-1, -1), 4),
        ]))
        return t

    def levels_table(df: pd.DataFrame) -> Table:
        sh, sl = pivot_levels(df)
        rows = [
            [P("<b>Resistance (Swing Highs)</b>", fontSize=8, textColor=RED_C),
             P("<b>Support (Swing Lows)</b>",     fontSize=8, textColor=TEAL)]
        ]
        for i in range(max(len(sh), len(sl))):
            r = f"{sh[i]:,.2f}" if i < len(sh) else "—"
            s = f"{sl[i]:,.2f}" if i < len(sl) else "—"
            rows.append([r, s])
        t = Table(rows, colWidths=[W / 2, W / 2])
        t.setStyle(TableStyle([
            ("FONTSIZE",       (0, 0), (-1, -1), 8.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, STRIPE]),
            ("GRID",           (0, 0), (-1, -1), 0.4, LINE),
            ("TOPPADDING",     (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING",  (0, 0), (-1, -1), 4),
            ("LEFTPADDING",    (0, 0), (-1, -1), 6),
            ("ALIGN",          (0, 0), (-1, -1), "CENTER"),
        ]))
        return t

    def bias_bullets(df: pd.DataFrame, score: float, bd: dict) -> list:
        items = []
        ev = {p: float(ema(df["Close"], p).iloc[-1]) for p in [9, 21, 50, 200]}
        rsi_v = float(rsi(df["Close"]).iloc[-1])
        ml, ms, _ = macd(df["Close"])
        atr_v = float(atr(df["High"], df["Low"], df["Close"]).iloc[-1])
        atr_mean = float(atr(df["High"], df["Low"], df["Close"]).mean())
        lbl = _bias_label(score)
        hex_c = _bias_hex(score)
        items.append(P(
            f"<b>Composite Bias Score: <font color='{hex_c}'>{score:.1f} / 100 — {lbl}</font></b>  "
            f"(RSI {bd['RSI']}  |  MACD {bd['MACD Cross']}  |  "
            f"EMA Stack {bd['EMA Stack']}  |  vs EMA200 {bd['Price vs EMA200']})",
            fontSize=8.5, leading=13,
        ))
        items.append(Spacer(1, 0.15 * cm))
        bullets = []
        if ev[9] > ev[21] > ev[50] > ev[200]:
            bullets.append("EMA stack fully aligned bullish (9 > 21 > 50 > 200) — strong uptrend structure.")
        elif ev[9] < ev[21] < ev[50] < ev[200]:
            bullets.append("EMA stack fully aligned bearish (9 < 21 < 50 < 200) — strong downtrend structure.")
        else:
            bullets.append("EMA stack mixed — no clear single-direction trend alignment across all periods.")
        if rsi_v > 70:
            bullets.append(f"RSI at {rsi_v:.1f} — overbought territory; watch for potential pullback or consolidation.")
        elif rsi_v < 30:
            bullets.append(f"RSI at {rsi_v:.1f} — oversold territory; monitor for a potential bounce or reversal.")
        else:
            bullets.append(f"RSI at {rsi_v:.1f} — neutral momentum zone, no extreme reading.")
        if float(ml.iloc[-1]) > float(ms.iloc[-1]):
            bullets.append("MACD line above signal line — bullish momentum in force.")
        else:
            bullets.append("MACD line below signal line — bearish momentum in force.")
        if atr_v > atr_mean * 1.2:
            bullets.append(f"ATR ({atr_v:,.2f}) is elevated above its average ({atr_mean:,.2f}) — heightened volatility; widen stops.")
        else:
            bullets.append(f"ATR ({atr_v:,.2f}) is within its normal range (avg {atr_mean:,.2f}) — stable volatility conditions.")
        for b in bullets:
            items.append(P(f"• {b}", fontSize=8.5, leading=13, leftIndent=8))
        return items

    story = []

    # ════════════════════════════════════════════════════════════════════════
    # COVER PAGE
    # ════════════════════════════════════════════════════════════════════════

    # Main header block — MARKETS RESEARCH first, then Weekly Note subtitle
    hdr = Table(
        [["MARKETS RESEARCH"], ["Weekly Note"]],
        colWidths=[W],
    )
    hdr.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), NAVY),
        ("BACKGROUND",    (0, 1), (-1, 1), NAVY_MID),
        ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
        ("TEXTCOLOR",     (0, 1), (-1, 1), GOLD_C),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME",      (0, 1), (-1, 1), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, 0), 30),
        ("FONTSIZE",      (0, 1), (-1, 1), 17),
        ("TOPPADDING",    (0, 0), (-1, 0), 22),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
        ("TOPPADDING",    (0, 1), (-1, 1), 8),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 14),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
    ]))
    story.append(hdr)
    story.append(Spacer(1, 1.2 * cm))

    story.append(P(datetime.now().strftime("%A, %d %B %Y"),
                   fontSize=22, fontName="Helvetica-Bold",
                   alignment=TA_CENTER, textColor=NAVY, spaceAfter=4))
    story.append(P("Financial Markets Technical Analysis",
                   fontSize=12, alignment=TA_CENTER, textColor=GRAY, spaceAfter=2))
    story.append(P(f"Timeframe: {tf_label}",
                   fontSize=10, alignment=TA_CENTER, textColor=GRAY))
    story.append(Spacer(1, 1.2 * cm))
    story.append(HRFlowable(width="100%", thickness=1, color=NAVY))
    story.append(Spacer(1, 1.0 * cm))

    story.append(P("ASSETS COVERED IN THIS REPORT",
                   fontSize=8, fontName="Helvetica-Bold",
                   alignment=TA_CENTER, textColor=GRAY, spaceAfter=8))

    # Cover asset cards
    lbl_g = _bias_label(score_gold);  hex_g = _bias_hex(score_gold)
    lbl_n = _bias_label(score_nq);    hex_n = _bias_hex(score_nq)
    close_g = float(df_gold["Close"].iloc[-1])
    close_n = float(df_nq["Close"].iloc[-1])
    rsi_g   = float(rsi(df_gold["Close"]).iloc[-1])
    rsi_n   = float(rsi(df_nq["Close"]).iloc[-1])

    cards = Table(
        [
            [P("<b>XAUUSD – Gold</b><br/>Gold Futures (GC=F)",
               fontSize=11, alignment=TA_CENTER, leading=16),
             P("<b>USTEC – Nasdaq 100</b><br/>Nasdaq 100 Futures (NQ=F)",
               fontSize=11, alignment=TA_CENTER, leading=16)],
            [P(f"<font color='{hex_g}'><b>{score_gold:.1f} / 100</b></font>",
               fontSize=22, alignment=TA_CENTER),
             P(f"<font color='{hex_n}'><b>{score_nq:.1f} / 100</b></font>",
               fontSize=22, alignment=TA_CENTER)],
            [P(f"<font color='{hex_g}'><b>{lbl_g}</b></font>",
               fontSize=13, alignment=TA_CENTER),
             P(f"<font color='{hex_n}'><b>{lbl_n}</b></font>",
               fontSize=13, alignment=TA_CENTER)],
            [P(f"Last: {close_g:,.2f}  ·  RSI: {rsi_g:.1f}",
               fontSize=9, alignment=TA_CENTER, textColor=GRAY),
             P(f"Last: {close_n:,.2f}  ·  RSI: {rsi_n:.1f}",
               fontSize=9, alignment=TA_CENTER, textColor=GRAY)],
        ],
        colWidths=[W * 0.48, W * 0.48],
        hAlign="CENTER",
    )
    cards.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (0, -1), colors.HexColor("#fdf8ed")),
        ("BACKGROUND",    (1, 0), (1, -1), colors.HexColor("#edf8f7")),
        ("BOX",           (0, 0), (0, -1), 1.2, colors.HexColor("#d4b85a")),
        ("BOX",           (1, 0), (1, -1), 1.2, colors.HexColor("#7ec8c2")),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(cards)
    story.append(Spacer(1, 2.5 * cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=LINE))
    story.append(Spacer(1, 0.6 * cm))
    story.append(P(
        "This report is generated automatically from real-time market data via Yahoo Finance. "
        "Technical indicators: EMA (9, 21, 50, 200), RSI (14), MACD (12/26/9), ATR (14). "
        "Bias score is composite: RSI 30 pts · MACD Cross 25 pts · EMA Stack 30 pts · Price vs EMA200 15 pts. "
        "For informational purposes only — not investment advice.",
        fontSize=7.5, alignment=TA_CENTER, textColor=GRAY, leading=11,
    ))
    story.append(PageBreak())

    # ════════════════════════════════════════════════════════════════════════
    # ASSET SECTIONS
    # ════════════════════════════════════════════════════════════════════════
    for label, ticker_sym, df_a, fig_a, score_a, bd_a in [
        ("XAUUSD – Gold",       "GC=F", df_gold, fig_gold, score_gold, bd_gold),
        ("USTEC – Nasdaq 100",  "NQ=F", df_nq,   fig_nq,   score_nq,   bd_nq),
    ]:
        # Section header
        story.append(section_bar(label, ticker_sym))
        story.append(Spacer(1, 0.3 * cm))

        # Score panel + stats table side by side (no kaleido needed)
        hex_a   = _bias_hex(score_a)
        lbl_a   = _bias_label(score_a)
        panel_w = 9.0 * cm
        fill_w  = panel_w * (score_a / 100)
        empty_w = panel_w - fill_w
        bar = Table([["", ""]], colWidths=[fill_w, empty_w], rowHeights=[10])
        bar.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (0, 0), colors.HexColor(hex_a)),
            ("BACKGROUND",    (1, 0), (1, 0), colors.HexColor("#dddddd")),
            ("TOPPADDING",    (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ("LEFTPADDING",   (0, 0), (-1, -1), 0),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 0),
        ]))
        bd_text = "  ·  ".join(f"{k}: {v}" for k, v in bd_a.items())
        score_panel = Table(
            [
                [P(f"<b><font color='{hex_a}'>{score_a:.1f} / 100</font></b>",
                   fontSize=26, leading=30)],
                [bar],
                [P(f"<b><font color='{hex_a}'>{lbl_a}</font></b>",
                   fontSize=13, spaceBefore=4)],
                [P(bd_text, fontSize=8, textColor=GRAY, spaceBefore=6)],
            ],
            colWidths=[panel_w],
        )
        score_panel.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, -1), STRIPE),
            ("BOX",           (0, 0), (-1, -1), 1, LINE),
            ("TOPPADDING",    (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING",   (0, 0), (-1, -1), 10),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
        ]))
        st_tbl = stats_table(df_a, avail_w=W - panel_w - 0.4 * cm)
        combo = Table([[score_panel, st_tbl]],
                      colWidths=[panel_w + 0.4 * cm, W - panel_w - 0.4 * cm])
        combo.setStyle(TableStyle([
            ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING",  (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ]))
        story.append(combo)
        story.append(Spacer(1, 0.35 * cm))

        # Candlestick chart via mplfinance — full width, no kaleido
        chart_h_pt = 8.2 * cm
        chart_img = _mpl_chart_img(df_a, label, W, chart_h_pt)
        story.append(chart_img)
        story.append(Spacer(1, 0.35 * cm))

        # Key levels
        story.append(P("<b>Key Price Levels</b>", fontSize=9,
                       textColor=NAVY, spaceAfter=3))
        story.append(levels_table(df_a))
        story.append(Spacer(1, 0.35 * cm))

        # Bias analysis bullets
        story.append(P("<b>Technical Bias Analysis</b>", fontSize=9,
                       textColor=NAVY, spaceAfter=3))
        for item in bias_bullets(df_a, score_a, bd_a):
            story.append(item)

        story.append(PageBreak())

    # Remove trailing page break
    if story and isinstance(story[-1], PageBreak):
        story.pop()

    doc.build(story)
    return buf.getvalue()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("---")

    asset_name = st.selectbox("Asset", list(ASSETS.keys()))
    ticker = ASSETS[asset_name]

    tf_label = st.selectbox("Timeframe", list(TIMEFRAMES.keys()), index=1)
    period, interval = TIMEFRAMES[tf_label]

    st.markdown("---")
    st.subheader("Indicators")
    ema_opts = st.multiselect(
        "EMA Periods",
        options=[9, 21, 50, 200],
        default=[9, 21, 50, 200],
    )
    show_levels = st.toggle("Key Levels (Swing H/L)", value=True)

    st.markdown("---")
    refresh = st.button("🔄 Refresh Data", use_container_width=True)

# ── Clear cache on manual refresh ────────────────────────────────────────────
if refresh:
    st.cache_data.clear()

# ── Main content ──────────────────────────────────────────────────────────────
st.title("📈 Financial Markets Analysis")
st.caption(f"Live data via Yahoo Finance · {datetime.now().strftime('%d %b %Y %H:%M UTC')}")

# ── Dual bias gauges (always both assets) ────────────────────────────────────
st.markdown("### 🎯 Market Bias Score")
st.caption("Composite 0–100 bull/bear gauge — RSI (30 pts) · MACD Cross (25 pts) · EMA Stack (30 pts) · Price vs EMA200 (15 pts)")

gauge_col1, gauge_col2 = st.columns(2)

with gauge_col1:
    with st.spinner("Loading XAUUSD bias…"):
        df_gold = load_data("GC=F", period, interval)
    if not df_gold.empty:
        score_gold, breakdown_gold = bias_score(df_gold)
        st.plotly_chart(gauge_chart(score_gold, "XAUUSD – Gold", breakdown_gold),
                        use_container_width=True, key="gauge_gold")
    else:
        st.warning("XAUUSD data unavailable")

with gauge_col2:
    with st.spinner("Loading USTEC bias…"):
        df_nq = load_data("NQ=F", period, interval)
    if not df_nq.empty:
        score_nq, breakdown_nq = bias_score(df_nq)
        st.plotly_chart(gauge_chart(score_nq, "USTEC – Nasdaq 100", breakdown_nq),
                        use_container_width=True, key="gauge_nq")
    else:
        st.warning("USTEC data unavailable")

st.divider()

# ── Selected asset data ───────────────────────────────────────────────────────
with st.spinner(f"Fetching {asset_name} data…"):
    df = load_data(ticker, period, interval)

if df.empty:
    st.error(f"Could not retrieve data for {asset_name} ({ticker}). Yahoo Finance may not support this ticker/interval combination. Try a different timeframe.")
    st.stop()

# Stats row
st.markdown("### Summary")
stats_row(df)

st.divider()

# Tabs
tab_chart, tab_levels, tab_data, tab_report = st.tabs(
    ["📊 Chart", "🎯 Key Levels", "🗂 Raw Data", "📄 Weekly Report"]
)

with tab_chart:
    fig = build_chart(df, asset_name, ema_opts, show_levels)
    st.plotly_chart(fig, use_container_width=True)

with tab_levels:
    swing_highs, swing_lows = pivot_levels(df)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🔴 Resistance (Swing Highs)")
        if swing_highs:
            close_now = float(df["Close"].iloc[-1])
            for lvl in reversed(swing_highs):
                dist = (lvl - close_now) / close_now * 100
                st.metric(f"{lvl:,.2f}", f"+{dist:.2f}% from current")
        else:
            st.info("Not enough data for swing high detection.")

    with c2:
        st.markdown("#### 🟢 Support (Swing Lows)")
        if swing_lows:
            close_now = float(df["Close"].iloc[-1])
            for lvl in swing_lows:
                dist = (close_now - lvl) / close_now * 100
                st.metric(f"{lvl:,.2f}", f"-{dist:.2f}% from current")
        else:
            st.info("Not enough data for swing low detection.")

    st.divider()
    st.markdown("#### EMA Values")
    ema_data = {
        "EMA 9":   [round(float(ema(df["Close"], 9).iloc[-1]),  2)],
        "EMA 21":  [round(float(ema(df["Close"], 21).iloc[-1]), 2)],
        "EMA 50":  [round(float(ema(df["Close"], 50).iloc[-1]), 2)],
        "EMA 200": [round(float(ema(df["Close"], 200).iloc[-1]),2)],
    }
    st.dataframe(pd.DataFrame(ema_data), use_container_width=True)

with tab_data:
    display_df = df.copy()
    display_df["EMA_9"]  = ema(df["Close"], 9).round(2)
    display_df["EMA_21"] = ema(df["Close"], 21).round(2)
    display_df["EMA_50"] = ema(df["Close"], 50).round(2)
    display_df["EMA_200"]= ema(df["Close"], 200).round(2)
    display_df["RSI_14"] = rsi(df["Close"]).round(2)
    ml, ms, mh = macd(df["Close"])
    display_df["MACD"]       = ml.round(4)
    display_df["MACD_Signal"]= ms.round(4)
    display_df["MACD_Hist"]  = mh.round(4)
    display_df["ATR_14"]     = atr(df["High"], df["Low"], df["Close"]).round(2)
    display_df = display_df.sort_index(ascending=False)

    st.markdown(f"**{len(display_df)} bars · {interval} interval**")
    st.dataframe(display_df.style.format("{:.2f}", subset=["Open","High","Low","Close","Volume"]), use_container_width=True)

    csv = display_df.to_csv().encode("utf-8")
    st.download_button(
        "⬇ Download CSV",
        data=csv,
        file_name=f"{asset_name.split('–')[0].strip()}_{interval}_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

with tab_report:
    st.markdown("### 📄 Markets Research — Weekly Note")
    st.markdown(
        "Generates a professional 3-page PDF report: **cover page** with date and asset scores, "
        "then one full page per asset with the bias gauge, candlestick chart, key levels, and bias analysis."
    )

    missing = []
    if df_gold.empty: missing.append("XAUUSD")
    if df_nq.empty:   missing.append("USTEC")
    if missing:
        st.warning(f"Data unavailable for {', '.join(missing)} — PDF will be incomplete.")

    if st.button("Generate PDF Report", type="primary", use_container_width=True):
        with st.spinner("Rendering charts and building PDF (this takes ~15 s)…"):
            try:
                fig_pdf_gold = build_chart(
                    df_gold if not df_gold.empty else df,
                    "XAUUSD – Gold", [9, 21, 50, 200], True,
                )
                fig_pdf_nq = build_chart(
                    df_nq if not df_nq.empty else df,
                    "USTEC – Nasdaq 100", [9, 21, 50, 200], True,
                )
                s_gold = score_gold if not df_gold.empty else 50.0
                s_nq   = score_nq   if not df_nq.empty   else 50.0
                b_gold = breakdown_gold if not df_gold.empty else {}
                b_nq   = breakdown_nq   if not df_nq.empty   else {}

                pdf_bytes = generate_pdf(
                    df_gold if not df_gold.empty else df,
                    df_nq   if not df_nq.empty   else df,
                    fig_pdf_gold,
                    fig_pdf_nq,
                    s_gold, b_gold,
                    s_nq,   b_nq,
                )
                fname = f"markets_weekly_note_{datetime.now().strftime('%Y%m%d')}.pdf"
                st.download_button(
                    label="⬇ Download PDF — Markets Research Weekly Note",
                    data=pdf_bytes,
                    file_name=fname,
                    mime="application/pdf",
                    use_container_width=True,
                )
                st.success("Report ready — click above to download.")
            except Exception as e:
                st.error(f"PDF generation failed: {e}")
                st.exception(e)
