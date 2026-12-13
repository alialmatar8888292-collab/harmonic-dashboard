"""
Scott Carney Scanner - Clean chart + no duplicate Telegram alerts
"""
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.signal import argrelextrema
from datetime import datetime
import plotly.graph_objects as go
import requests
import hashlib

DEFAULT_TICKERS = ["SPY", "QQQ", "SPCX", "AAPL", "MSFT", "AMZN", "NVDA", "META", "TSLA"]
TIMEFRAMES = {
    "5m": ("5m", "5d"),
    "15m": ("15m", "10d"),
    "1H": ("1h", "1mo"),
    "4H": ("4h", "3mo"),
    "Daily": ("1d", "6mo"),
}
PATTERN_DEFS = {
    "Gartley":   {"AB_XA": (0.55, 0.70), "BC_AB": (0.35, 0.95), "AD_XA": (0.75, 0.85)},
    "Bat":       {"AB_XA": (0.35, 0.55), "BC_AB": (0.35, 0.95), "AD_XA": (0.85, 0.92)},
    "AltBat":    {"AB_XA": (0.35, 0.45), "BC_AB": (0.35, 0.95), "AD_XA": (1.08, 1.20)},
    "Butterfly": {"AB_XA": (0.75, 0.85), "BC_AB": (0.35, 0.95), "AD_XA": (1.20, 1.40)},
    "Crab":      {"AB_XA": (0.35, 0.65), "BC_AB": (0.35, 0.95), "AD_XA": (1.55, 1.70)},
    "DeepCrab":  {"AB_XA": (0.85, 0.92), "BC_AB": (0.35, 0.95), "AD_XA": (1.55, 1.70)},
    "Cypher":    {"AB_XA": (0.35, 0.65), "BC_AB": (1.05, 1.50), "AD_XA": (0.75, 0.85)},
    "Shark":     {"AB_XA": (0.35, 0.65), "BC_AB": (1.05, 1.70), "AD_XA": (0.85, 1.20)},
    "5-0":       {"AB_XA": (1.05, 1.70), "BC_AB": (1.50, 2.40), "AD_XA": (0.45, 0.55)},
}

# نسب مرجعية إضافية للتقييم فقط (لا تلغي أي نموذج أو قاعدة موجودة)
PATTERN_IDEALS = {
    "Gartley":   {"AB_XA": 0.618, "BCD": (1.272, 1.618)},
    "Bat":       {"AB_XA": 0.500, "BCD": (1.618, 2.618)},
    "AltBat":    {"AB_XA": 0.382, "BCD": (2.000, 3.618)},
    "Butterfly": {"AB_XA": 0.786, "BCD": (1.618, 2.240)},
    "Crab":      {"AB_XA": 0.618, "BCD": (2.240, 3.618)},
    "DeepCrab":  {"AB_XA": 0.886, "BCD": (2.000, 3.618)},
    "Cypher":    {"AB_XA": 0.618, "BCD": (0.786, 1.414)},
    "Shark":     {"AB_XA": 0.618, "BCD": (1.618, 2.240)},
    "5-0":       {"AB_XA": 1.272, "BCD": (1.618, 2.240)},
}

UP_COLOR, DOWN_COLOR = "#26a69a", "#ef5350"
BG, GRID, TXT = "#0B0E14", "#1a1f2e", "#d0d4dc"


def dir_ar(d):
    return "صعود" if d == "Bullish" else "هبوط"


def send_telegram(token, chat_id, message):
    if not token or not chat_id: return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message, "parse_mode": "HTML"}, timeout=12)
        return r.status_code == 200
    except: return False


def alert_fingerprint(signals):
    parts = [f"{s['ticker']}|{s['timeframe']}|{s['pattern']}|{s['direction']}|{round(s['ideal_D'],1)}" for s in signals]
    return hashlib.md5("|".join(sorted(parts)).encode()).hexdigest()


@st.cache_data(ttl=90, show_spinner=False)
def get_ohlcv(ticker, interval, period):
    try:
        # yfinance لا يدعم 4h مباشرة: نجلب 1h ونجمّعها
        fetch_interval = "1h" if interval == "4h" else interval
        df = yf.download(ticker, period=period, interval=fetch_interval,
                         progress=False, auto_adjust=True, threads=False)
        if df.empty: return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if interval == "4h":
            df = df.resample("4h", offset="30min").agg({
                "Open": "first", "High": "max", "Low": "min",
                "Close": "last", "Volume": "sum"}).dropna()
        return df
    except: return pd.DataFrame()


def detect_swings(df, order=4):
    if len(df) < order*3: return []
    high, low, times = df["High"].values, df["Low"].values, df.index
    peaks = argrelextrema(high, np.greater_equal, order=order)[0]
    troughs = argrelextrema(low, np.less_equal, order=order)[0]
    swings = [{"idx":int(i),"price":float(high[i]),"type":"H","time":times[i]} for i in peaks]
    swings += [{"idx":int(i),"price":float(low[i]),"type":"L","time":times[i]} for i in troughs]
    swings = sorted(swings, key=lambda x: x["idx"])
    cleaned = []
    for s in swings:
        if not cleaned: cleaned.append(s); continue
        if s["type"] == cleaned[-1]["type"]:
            if (s["type"]=="H" and s["price"]>cleaned[-1]["price"]) or (s["type"]=="L" and s["price"]<cleaned[-1]["price"]):
                cleaned[-1] = s
        else: cleaned.append(s)
    return cleaned


def ratio_in_range(value, rng):
    return rng[0] <= value <= rng[1]



def calc_rsi(df, period=14):
    """RSI بسيط للتأكيد فقط؛ يعيد None عند نقص البيانات."""
    try:
        if df is None or len(df) < period + 2:
            return None
        delta = df["Close"].diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        value = float(rsi.iloc[-1])
        return round(value, 1) if value == value else None
    except Exception:
        return None


def reversal_confirmation(df, direction):
    """تأكيد انعكاس من آخر شمعة + RSI، دون إلغاء أي إشارة."""
    if df is None or len(df) < 3:
        return False, "لا توجد بيانات كافية", None
    try:
        last, prev = df.iloc[-1], df.iloc[-2]
        rsi = calc_rsi(df)
        rng = float(last["High"] - last["Low"]) or 1e-8
        close_pos = float(last["Close"] - last["Low"]) / rng
        if direction == "Bullish":
            candle = (last["Close"] > last["Open"] and close_pos >= 0.6) or \
                     (last["Close"] > prev["Open"] and prev["Close"] < prev["Open"])
            rsi_ok = rsi is not None and rsi <= 45
            label = "شمعة صاعدة" if candle else "بانتظار شمعة صاعدة"
        else:
            candle = (last["Close"] < last["Open"] and close_pos <= 0.4) or \
                     (last["Close"] < prev["Open"] and prev["Close"] > prev["Open"])
            rsi_ok = rsi is not None and rsi >= 55
            label = "شمعة هابطة" if candle else "بانتظار شمعة هابطة"
        if rsi is not None:
            label += f" · RSI {rsi}"
        return bool(candle and rsi_ok), label, rsi
    except Exception:
        return False, "تعذر حساب التأكيد", None


def trade_levels(direction, ideal_d, c_price, xa, prz_low, prz_high):
    """وقف بعد PRZ وهدفان من امتداد CD، مع نسبة العائد للمخاطرة."""
    cd = abs(ideal_d - c_price)
    buffer = max(abs(ideal_d) * 0.003, xa * 0.05)
    if direction == "Bullish":
        stop = prz_low - buffer
        tp1 = ideal_d + cd * 0.382
        tp2 = ideal_d + cd * 0.618
    else:
        stop = prz_high + buffer
        tp1 = ideal_d - cd * 0.382
        tp2 = ideal_d - cd * 0.618
    risk = abs(ideal_d - stop)
    rr = abs(tp2 - ideal_d) / risk if risk > 0 else 0
    return round(stop, 2), round(tp1, 2), round(tp2, 2), round(rr, 2)


def detect_harmonic_patterns(swings, current_price, lookback=25, df=None):
    if len(swings) < 4: return []
    pts = swings[-lookback:]
    results = []
    for i in range(len(pts) - 3):
        X, A, B, C = pts[i], pts[i+1], pts[i+2], pts[i+3]
        if not (X["type"] != A["type"] and A["type"] != B["type"] and B["type"] != C["type"]): continue
        XA = abs(A["price"] - X["price"]); AB = abs(B["price"] - A["price"]); BC = abs(C["price"] - B["price"])
        if XA < 1e-8 or AB < 1e-8: continue
        ab_xa, bc_ab = AB / XA, BC / AB
        for name, rules in PATTERN_DEFS.items():
            if not ratio_in_range(ab_xa, rules["AB_XA"]): continue
            if not ratio_in_range(bc_ab, rules["BC_AB"]): continue
            ad_mid = (rules["AD_XA"][0] + rules["AD_XA"][1]) / 2
            # X قاع => D أعلى القمة => منطقة انعكاس هبوطي (Bearish)، والعكس صحيح
            if X["type"] == "L":
                ideal_d = X["price"] + XA * ad_mid; direction = "Bearish"
            else:
                ideal_d = X["price"] - XA * ad_mid; direction = "Bullish"
            dist = abs(current_price - ideal_d)
            full = abs(C["price"] - ideal_d) + 1e-8
            completion = max(0.0, min(100.0, (1.0 - dist / full) * 100))
            quality = 55
            if 0.58 <= ab_xa <= 0.65: quality += 12
            if 0.38 <= bc_ab <= 0.90: quality += 8
            if abs(current_price - ideal_d) / XA < 0.04: quality += 15
            quality = min(95, quality)
            # إضافات تقييمية: منطقة PRZ كاملة، نسب BCD/XAD، التأكيد، ومستويات الصفقة
            if X["type"] == "L":
                prz_a = X["price"] + XA * rules["AD_XA"][0]
                prz_b = X["price"] + XA * rules["AD_XA"][1]
            else:
                prz_a = X["price"] - XA * rules["AD_XA"][0]
                prz_b = X["price"] - XA * rules["AD_XA"][1]
            prz_low, prz_high = round(min(prz_a, prz_b), 2), round(max(prz_a, prz_b), 2)
            bcd_ratio = abs(ideal_d - C["price"]) / BC if BC > 1e-8 else 0
            xad_ratio = abs(ideal_d - X["price"]) / XA if XA > 1e-8 else 0
            ideal_ref = PATTERN_IDEALS.get(name, {})
            bcd_ok = ratio_in_range(bcd_ratio, ideal_ref.get("BCD", (0, 99)))
            closeness = abs(ab_xa - ideal_ref.get("AB_XA", ab_xa))
            confirmed, confirm_label, rsi_value = reversal_confirmation(df, direction)
            stop_loss, target_1, target_2, rr_ratio = trade_levels(
                direction, ideal_d, C["price"], XA, prz_low, prz_high)
            if bcd_ok:
                quality += 5
            if closeness <= 0.03:
                quality += 5
            elif closeness <= 0.07:
                quality += 3
            if confirmed:
                quality += 8
            quality = min(98, quality)
            results.append({
                "pattern": name, "direction": direction,
                "X_price": round(X["price"], 2), "A_price": round(A["price"], 2),
                "B_price": round(B["price"], 2), "C_price": round(C["price"], 2),
                "ideal_D": round(ideal_d, 2), "current": round(current_price, 2),
                "X_time": X["time"], "A_time": A["time"], "B_time": B["time"], "C_time": C["time"],
                "completion": round(completion, 1), "quality": quality,
                "prz_dist_pct": round(abs(current_price - ideal_d) / current_price * 100, 2),
                "prz_low": prz_low, "prz_high": prz_high,
                "ab_xa": round(ab_xa, 3), "bc_ab": round(bc_ab, 3),
                "bcd": round(bcd_ratio, 3), "xad": round(xad_ratio, 3),
                "bcd_ok": bcd_ok, "confirmed": confirmed,
                "confirmation": confirm_label, "rsi": rsi_value,
                "stop_loss": stop_loss, "target_1": target_1,
                "target_2": target_2, "rr": rr_ratio
            })
    results = sorted(results, key=lambda x: (-x["completion"], -x["quality"]))
    unique, seen = [], set()
    for r in results:
        key = (r["pattern"], r["direction"], round(r["ideal_D"], 1))
        if key not in seen:
            seen.add(key); unique.append(r)
    return unique[:5]


def simple_volume_profile(df, bins=20):
    if df.empty or "Volume" not in df.columns: return {"poc": None}
    try:
        prices = (df["High"] + df["Low"] + df["Close"]) / 3
        hist, edges = np.histogram(prices, bins=bins, weights=df["Volume"].values)
        poc = (edges[np.argmax(hist)] + edges[np.argmax(hist)+1]) / 2
        return {"poc": round(float(poc), 2)}
    except: return {"poc": None}


def _base_layout(fig, title, rangebreaks):
    fig.update_xaxes(rangebreaks=rangebreaks, rangeslider_visible=False,
                     showgrid=True, gridcolor="rgba(255,255,255,0.045)",
                     linecolor=GRID, tickfont=dict(size=11, color=TXT))
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.09)", showgrid=True, side="right",
                     zeroline=False, tickformat=",.2f",
                     tickfont=dict(size=12, color="#FFFFFF"))
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#FFFFFF"), x=0.5, y=0.97),
        height=650, template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
        margin=dict(l=10, r=72, t=58, b=34), showlegend=False,
        dragmode="pan", hovermode="x unified", font=dict(size=12))


def make_chart(df, ticker, patterns, vp, tf_label=""):
    """شارت نظيف: شموع + XABCD + منطقة PRZ + POC. بدون فراغات زمنية وبدون ازدحام نصوص."""
    intraday = tf_label != "Daily"
    rb = [dict(bounds=["sat", "mon"])]
    if intraday:
        rb.append(dict(bounds=[16, 9.5], pattern="hour"))  # خارج جلسة نيويورك

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        increasing=dict(line=dict(color=UP_COLOR, width=1.9), fillcolor=UP_COLOR),
        decreasing=dict(line=dict(color=DOWN_COLOR, width=1.9), fillcolor=DOWN_COLOR),
        whiskerwidth=0.4, name=""
    ))
    if not patterns:
        _base_layout(fig, f"{ticker} · {tf_label}", rb)
        return fig

    p = patterns[0]
    color = "#00E676" if p["direction"] == "Bullish" else "#FF5252"
    pts = []
    for lab, tkey, pkey in [("X", "X_time", "X_price"), ("A", "A_time", "A_price"),
                            ("B", "B_time", "B_price"), ("C", "C_time", "C_price")]:
        if p.get(tkey) is not None and p.get(pkey) is not None:
            pts.append((lab, p[tkey], float(p[pkey])))
    d_time = df.index[-1]
    d_price = float(p["ideal_D"])

    # أي النقاط قمم (تُكتب فوقها) وأيها قيعان (تُكتب تحتها)
    highs = {"A", "C", "D"} if p["direction"] == "Bearish" else {"X", "B"}

    if len(pts) >= 3:
        xs = [t[1] for t in pts]
        ys = [t[2] for t in pts]
        # توهج خفيف خلف خط النموذج لتمييزه عن الشموع
        fig.add_trace(go.Scatter(x=xs + [d_time], y=ys + [d_price], mode="lines",
            line=dict(color=color, width=9), opacity=0.16,
            showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines",
            line=dict(color=color, width=3.5), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[xs[-1], d_time], y=[ys[-1], d_price], mode="lines",
            line=dict(color=color, width=3.5, dash="dot"), showlegend=False, hoverinfo="skip"))

        allp = pts + [("D", d_time, d_price)]
        fig.add_trace(go.Scatter(
            x=[t for _, t, _ in allp], y=[pr for _, _, pr in allp],
            mode="markers", text=[lab for lab, _, _ in allp],
            marker=dict(size=14, color=color, line=dict(width=2.5, color="#FFFFFF")),
            cliponaxis=False, showlegend=False,
            hovertemplate="<b>%{text}</b> %{y:.2f}<extra></extra>"))
        for lab, t, pr in allp:
            fig.add_annotation(
                x=t, y=pr, text=f"<b>{lab}</b> {pr:.2f}", showarrow=True,
                arrowhead=0, arrowwidth=1, arrowcolor=color,
                ax=0, ay=-34 if lab in highs else 34,
                font=dict(size=13, color="#FFFFFF", family="Arial Black"),
                bgcolor=color, bordercolor="#FFFFFF", borderwidth=1, borderpad=4)

        # نسب الأرجل على منتصف كل ضلع
        P = {lab: pr for lab, _, pr in allp}
        T = {lab: t for lab, t, _ in allp}
        XA = abs(P["A"] - P["X"]) if "X" in P and "A" in P else 0
        AB = abs(P["B"] - P["A"]) if "A" in P and "B" in P else 0
        BC = abs(P["C"] - P["B"]) if "B" in P and "C" in P else 0
        legs = []
        if XA and AB: legs.append(("A", "B", AB / XA, ""))
        if AB and BC: legs.append(("B", "C", BC / AB, ""))
        if XA and "X" in P: legs.append(("C", "D", abs(P["D"] - P["X"]) / XA, " XA"))
        for a, b, ratio, suffix in legs:
            fig.add_annotation(
                x=T[a] + (T[b] - T[a]) / 2, y=(P[a] + P[b]) / 2,
                text=f"{ratio:.3f}{suffix}", showarrow=False,
                font=dict(size=12, color="#FFD166", family="Arial Black"),
                bgcolor="rgba(13,15,22,0.92)", bordercolor="#FFD166",
                borderwidth=1, borderpad=4)

    # PRZ كمنطقة كاملة واضحة، والنص على اليمين خارج الشموع
    prz_low = float(p.get("prz_low") or d_price * 0.9975)
    prz_high = float(p.get("prz_high") or d_price * 1.0025)
    prz_fill = "rgba(0,230,118,0.16)" if p["direction"] == "Bullish" else "rgba(255,82,82,0.16)"
    fig.add_hrect(y0=prz_low, y1=prz_high, fillcolor=prz_fill,
                  line_width=1, line_dash="dash", line_color=color)
    fig.add_hline(y=d_price, line_color=color, line_width=1.5, line_dash="dash")
    fig.add_annotation(xref="paper", x=0.99, y=d_price, xanchor="right", yanchor="bottom",
                       text=f"PRZ {prz_low:.2f} - {prz_high:.2f}", showarrow=False,
                       font=dict(size=12, color="#FFFFFF", family="Arial Black"),
                       bgcolor=color, bordercolor="#FFFFFF", borderwidth=1, borderpad=4)

    # مستويات الصفقة على الشارت نفسه: وقف وهدفان، كل بخط ولون مختلف
    for _key, _label, _col in [("stop_loss", "وقف", "#FF9800"),
                               ("target_1", "هدف1", "#29B6F6"),
                               ("target_2", "هدف2", "#AB47BC")]:
        if p.get(_key):
            _lvl = float(p[_key])
            fig.add_hline(y=_lvl, line_color=_col, line_width=1.5, line_dash="dashdot")
            fig.add_annotation(xref="paper", x=0.99, y=_lvl, xanchor="right", yanchor="bottom",
                               text=f"{_label} {_lvl:.2f}", showarrow=False,
                               font=dict(size=12, color="#FFFFFF", family="Arial Black"),
                               bgcolor=_col, bordercolor="#FFFFFF", borderwidth=1, borderpad=4)

    # خط السعر الحالي
    if p.get("current"):
        _cur = float(p["current"])
        fig.add_hline(y=_cur, line_color="#FFFFFF", line_width=1, line_dash="dot")
        fig.add_annotation(xref="paper", x=0.01, y=_cur, xanchor="left", yanchor="bottom",
                           text=f"السعر {_cur:.2f}", showarrow=False,
                           font=dict(size=12, color="#0B0E14", family="Arial Black"),
                           bgcolor="#FFFFFF", borderpad=4)

    # صندوق معلومات النموذج أعلى يسار الشارت
    _confirm_icon = "✅ مؤكد" if p.get("confirmed") else "⏳ بانتظار التأكيد"
    fig.add_annotation(
        xref="paper", yref="paper", x=0.01, y=0.99, xanchor="left", yanchor="top",
        text=(f"<b>{p['pattern']} {dir_ar(p['direction'])}</b> · اكتمال {p['completion']}%"
              f"<br>جودة {p.get('quality', '-')} · {_confirm_icon}"
              f"<br>{p.get('confirmation', '')}"),
        showarrow=False, align="left",
        font=dict(size=12, color="#FFFFFF"),
        bgcolor="rgba(13,15,22,0.88)", bordercolor=color, borderwidth=1.5, borderpad=7)

    # POC خط خفيف، والنص على اليسار
    if vp.get("poc"):
        fig.add_hline(y=vp["poc"], line_color="#FFD600", line_width=1, line_dash="dot")
        fig.add_annotation(xref="paper", x=0.01, y=vp["poc"], xanchor="left", yanchor="top",
                           text=f"POC {vp['poc']}", showarrow=False,
                           font=dict(size=12, color="#0B0E14", family="Arial Black"),
                           bgcolor="#FFD600", borderpad=4)

    # نطاق العرض: من قبل X بـ 12 شمعة إلى آخر شمعة، ومحور رأسي مضبوط على النموذج
    try:
        ix = int(df.index.searchsorted(pts[0][1])) if pts else 0
        start = max(0, ix - 12)
        view = df.iloc[start:]
        try:
            _step = df.index.to_series().diff().median()
            _end = df.index[-1] + _step * 4
        except Exception:
            _end = df.index[-1]
        fig.update_xaxes(range=[df.index[start], _end])
        prices = [t[2] for t in pts] + [d_price, float(p["current"])]
        for _k in ("prz_low", "prz_high", "stop_loss", "target_1", "target_2"):
            if p.get(_k):
                prices.append(float(p[_k]))
        if vp.get("poc"):
            prices.append(float(vp["poc"]))
        lo = min(float(view["Low"].min()), min(prices))
        hi = max(float(view["High"].max()), max(prices))
        pad = (hi - lo) * 0.10 if hi > lo else abs(hi) * 0.02
        fig.update_yaxes(range=[lo - pad, hi + pad])
    except: pass

    title = (f"{ticker} · {tf_label} · {p['pattern']} {dir_ar(p['direction'])}"
             f" · اكتمال {p['completion']}% · جودة {p.get('quality', '-')}")
    _base_layout(fig, title, rb)
    return fig


st.set_page_config(page_title="Harmonic Clean", page_icon="🎯", layout="wide")
st.title("🎯 Scott Carney Harmonic Scanner")
st.caption("شارت نظيف · تنبيه تيليجرام واحد بدون تكرار")

if "last_alert_fp" not in st.session_state:
    st.session_state.last_alert_fp = None

with st.sidebar:
    st.header("⚙️ الإعدادات")
    custom = st.text_area("الرموز", value=",".join(DEFAULT_TICKERS), height=80)
    tickers = [t.strip().upper() for t in custom.split(",") if t.strip()]
    selected_tfs = st.multiselect("الفواصل", list(TIMEFRAMES.keys()), default=["Daily", "4H", "1H"])
    if not selected_tfs: selected_tfs = ["Daily", "4H", "1H"]
    min_comp = st.slider("أقل اكتمال %", 30, 100, 50)
    min_qual = st.slider("أقل جودة", 40, 98, 60)
    max_dist = st.slider("أقصى بعد %", 0.5, 8.0, 5.0)
    confirmed_only = st.checkbox("إظهار الإشارات المؤكدة فقط", False)
    st.markdown("---")
    st.subheader("🔔 تيليجرام")
    default_token, default_chat = "", ""
    try:
        default_token = st.secrets["telegram"]["token"]
        default_chat = str(st.secrets["telegram"]["chat_id"])
    except: pass
    tg_token = st.text_input("Bot Token", value=default_token, type="password")
    tg_chat = st.text_input("Chat ID", value=default_chat)
    alert_th = st.slider("تنبيه ≥", 50, 100, 75)
    alert_on = st.checkbox("تفعيل التنبيهات", True)
    force_alert = st.checkbox("إرسال تنبيه حتى لو مكرر (تجربة)", False)
    if st.button("🔄 مسح الآن", type="primary", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

status = st.empty()
progress = st.progress(0)
all_signals = []
total = max(1, len(tickers) * len(selected_tfs))
step = 0
for ticker in tickers:
    for tf_label in selected_tfs:
        step += 1
        status.info(f"**{ticker}** · **{tf_label}** ({step}/{total})")
        interval, period = TIMEFRAMES[tf_label]
        df = get_ohlcv(ticker, interval, period)
        if df.empty or len(df) < 40:
            progress.progress(step / total)
            continue
        current = float(df["Close"].iloc[-1])
        order = 4 if tf_label in ["5m", "15m"] else 3
        swings = detect_swings(df, order)
        patterns = detect_harmonic_patterns(swings, current, df=df)
        vp = simple_volume_profile(df.tail(120))
        for p in patterns:
            if p["completion"] >= min_comp and p["quality"] >= min_qual and p["prz_dist_pct"] <= max_dist and (not confirmed_only or p.get("confirmed")):
                p["ticker"] = ticker
                p["timeframe"] = tf_label
                p["vp_poc"] = vp.get("poc")
                all_signals.append(p)
        progress.progress(step / total)
status.empty(); progress.empty()
all_signals = sorted(all_signals, key=lambda x: (-x["completion"], -x["quality"]))

c1, c2, c3, c4 = st.columns(4)
c1.metric("الإشارات", len(all_signals))
c2.metric("أعلى اكتمال", f"{max((s['completion'] for s in all_signals), default=0):.0f}%")
c3.metric("الفواصل", len(selected_tfs))
c4.metric("التحديث", datetime.now().strftime("%H:%M"))

# Telegram: one message, no repeat for same set
if alert_on and tg_token and tg_chat:
    strong = [s for s in all_signals if s["completion"] >= alert_th]
    if strong:
        fp = alert_fingerprint(strong)
        if force_alert or fp != st.session_state.last_alert_fp:
            msg = f"<b>🎯 تنبيه هارمونيك</b>\n{datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
            for s in strong[:8]:
                e = "🟢" if s["direction"] == "Bullish" else "🔴"
                msg += f"{e} <b>{s['ticker']}</b> [{s['timeframe']}] {s['pattern']} <b>{dir_ar(s['direction'])}</b>\nاكتمال: <b>{s['completion']}%</b> | PRZ: {s['ideal_D']}\n\n"
                msg += f"تأكيد: {'✅' if s.get('confirmed') else '⏳'} {s.get('confirmation', '')}\n"
                msg += f"وقف: {s.get('stop_loss')} | هدف1: {s.get('target_1')} | هدف2: {s.get('target_2')} | R:R {s.get('rr')}\n\n"
            if send_telegram(tg_token, tg_chat, msg):
                st.session_state.last_alert_fp = fp
                st.success(f"✅ تم إرسال تنبيه واحد ({len(strong)} إشارة)")
            else:
                st.error("❌ فشل إرسال تيليجرام")
        else:
            st.info("التنبيه سبق إرساله لنفس الإشارات — لن يتكرر.")

st.markdown("---")
if not all_signals:
    st.warning("لا توجد إشارات. خفّض الفلاتر.")
else:
    st.subheader("📋 الإشارات")
    st.dataframe(pd.DataFrame([{
        "الرمز": s["ticker"], "الفاصل": s["timeframe"], "النموذج": s["pattern"],
        "الاتجاه": dir_ar(s["direction"]), "اكتمال%": s["completion"], "الجودة": s["quality"],
        "PRZ": s["ideal_D"], "السعر": s["current"], "بعد%": s["prz_dist_pct"],
        "منطقة PRZ": f"{s.get('prz_low')} - {s.get('prz_high')}",
        "تأكيد": "✅" if s.get("confirmed") else "⏳",
        "RSI": s.get("rsi"), "وقف": s.get("stop_loss"),
        "هدف1": s.get("target_1"), "هدف2": s.get("target_2"), "R:R": s.get("rr"),
        "BCD": s.get("bcd"), "XAD": s.get("xad")
    } for s in all_signals]), use_container_width=True, height=320)

    # تنزيل سجل الإشارات لمتابعة النتائج لاحقاً
    _log_cols = ["ticker", "timeframe", "pattern", "direction", "completion",
                 "quality", "ideal_D", "prz_low", "prz_high", "current",
                 "confirmed", "confirmation", "rsi", "stop_loss",
                 "target_1", "target_2", "rr", "ab_xa", "bc_ab", "bcd", "xad"]
    st.download_button(
        "⬇️ تنزيل سجل الإشارات CSV",
        pd.DataFrame(all_signals)[[c for c in _log_cols if c in pd.DataFrame(all_signals).columns]].to_csv(index=False).encode("utf-8-sig"),
        file_name=f"harmonic_signals_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
    )

    st.subheader("📊 الشارت")
    sel = st.selectbox("اختر الرمز", sorted(set(s["ticker"] for s in all_signals)))
    if sel:
        sigs = [s for s in all_signals if s["ticker"] == sel]
        daily = [s for s in sigs if s["timeframe"] == "Daily"]
        best = daily[0] if daily else sigs[0]
        # فقط الفواصل التي فيها إشارة، حتى لا يُرسم نموذج فاصل على شارت فاصل آخر
        opts = list(dict.fromkeys([best["timeframe"]] + [s["timeframe"] for s in sigs]))
        chart_tf = st.radio("فاصل الشارت", opts, horizontal=True, index=0)
        interval, period = TIMEFRAMES.get(chart_tf, TIMEFRAMES["Daily"])
        df = get_ohlcv(sel, interval, period)
        vp = simple_volume_profile(df.tail(150))
        same_tf = [s for s in sigs if s["timeframe"] == chart_tf]
        draw_pat = same_tf[0] if same_tf else best

        st.markdown(
            f'<a href="https://finance.yahoo.com/chart/{sel}" target="_blank" style="display:inline-block;padding:10px 16px;background:#6A1B9A;color:white;text-decoration:none;border-radius:8px;font-weight:bold;margin:4px 6px 12px 0;">📈 Yahoo</a>'
            f'<a href="https://www.tradingview.com/chart/?symbol={sel}" target="_blank" style="display:inline-block;padding:10px 16px;background:#1E88E5;color:white;text-decoration:none;border-radius:8px;font-weight:bold;margin:4px 0 12px 0;">📊 TradingView</a>',
            unsafe_allow_html=True
        )
        st.plotly_chart(make_chart(df, sel, [draw_pat], vp, chart_tf),
                        use_container_width=True,
                        config={"displayModeBar": False, "scrollZoom": True})

        st.markdown("#### نقاط النموذج")
        rows = []
        if draw_pat.get("X_price") is not None:
            rows.append({"النقطة": "X", "السعر": draw_pat["X_price"]})
        rows += [
            {"النقطة": "A", "السعر": draw_pat["A_price"]},
            {"النقطة": "B", "السعر": draw_pat["B_price"]},
            {"النقطة": "C", "السعر": draw_pat["C_price"]},
            {"النقطة": "D (PRZ)", "السعر": draw_pat["ideal_D"]},
        ]
        st.table(pd.DataFrame(rows))
        st.markdown(
            f"**منطقة PRZ:** {draw_pat.get('prz_low')} - {draw_pat.get('prz_high')} · "
            f"**التأكيد:** {'✅' if draw_pat.get('confirmed') else '⏳'} {draw_pat.get('confirmation', '')} · "
            f"**الوقف:** {draw_pat.get('stop_loss')} · "
            f"**هدف1:** {draw_pat.get('target_1')} · **هدف2:** {draw_pat.get('target_2')} · "
            f"**R:R:** {draw_pat.get('rr')}"
        )
