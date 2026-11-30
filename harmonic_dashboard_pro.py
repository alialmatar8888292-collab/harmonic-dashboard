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


def detect_harmonic_patterns(swings, current_price, lookback=25):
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
            results.append({
                "pattern": name, "direction": direction,
                "X_price": round(X["price"], 2), "A_price": round(A["price"], 2),
                "B_price": round(B["price"], 2), "C_price": round(C["price"], 2),
                "ideal_D": round(ideal_d, 2), "current": round(current_price, 2),
                "X_time": X["time"], "A_time": A["time"], "B_time": B["time"], "C_time": C["time"],
                "completion": round(completion, 1), "quality": quality,
                "prz_dist_pct": round(abs(current_price - ideal_d) / current_price * 100, 2)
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
                     showgrid=False, tickfont=dict(size=11, color=TXT))
    fig.update_yaxes(gridcolor=GRID, showgrid=True, side="right",
                     tickfont=dict(size=11, color=TXT))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#FFFFFF"), x=0.5, y=0.97),
        height=560, template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
        margin=dict(l=8, r=8, t=56, b=30), showlegend=False,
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
        increasing=dict(line=dict(color=UP_COLOR, width=1.5), fillcolor=UP_COLOR),
        decreasing=dict(line=dict(color=DOWN_COLOR, width=1.5), fillcolor=DOWN_COLOR),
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
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines",
            line=dict(color=color, width=3), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[xs[-1], d_time], y=[ys[-1], d_price], mode="lines",
            line=dict(color=color, width=3, dash="dot"), showlegend=False, hoverinfo="skip"))

        allp = pts + [("D", d_time, d_price)]
        fig.add_trace(go.Scatter(
            x=[t for _, t, _ in allp], y=[pr for _, _, pr in allp],
            mode="markers+text", text=[lab for lab, _, _ in allp],
            textposition=["top center" if lab in highs else "bottom center" for lab, _, _ in allp],
            marker=dict(size=10, color=color, line=dict(width=2, color="#FFFFFF")),
            textfont=dict(size=16, color="#FFFFFF", family="Arial Black"),
            cliponaxis=False, showlegend=False,
            hovertemplate="<b>%{text}</b> %{y:.2f}<extra></extra>"))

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
                font=dict(size=11, color="#FFD166"),
                bgcolor="rgba(13,15,22,0.85)", borderpad=2)

    # PRZ كمنطقة شفافة، والنص على اليمين خارج الشموع
    fig.add_hrect(y0=d_price * 0.9975, y1=d_price * 1.0025,
                  fillcolor="rgba(255,255,255,0.10)", line_width=0)
    fig.add_hline(y=d_price, line_color=color, line_width=1, line_dash="dash")
    fig.add_annotation(xref="paper", x=0.99, y=d_price, xanchor="right", yanchor="bottom",
                       text=f"PRZ {d_price}", showarrow=False,
                       font=dict(size=12, color="#FFFFFF"),
                       bgcolor=color, borderpad=3)

    # POC خط خفيف، والنص على اليسار
    if vp.get("poc"):
        fig.add_hline(y=vp["poc"], line_color="#FFD600", line_width=1, line_dash="dot")
        fig.add_annotation(xref="paper", x=0.01, y=vp["poc"], xanchor="left", yanchor="top",
                           text=f"POC {vp['poc']}", showarrow=False,
                           font=dict(size=11, color="#FFD600"))

    # نطاق العرض: من قبل X بـ 12 شمعة إلى آخر شمعة، ومحور رأسي مضبوط على النموذج
    try:
        ix = int(df.index.searchsorted(pts[0][1])) if pts else 0
        start = max(0, ix - 12)
        view = df.iloc[start:]
        fig.update_xaxes(range=[df.index[start], df.index[-1]])
        prices = [t[2] for t in pts] + [d_price, float(p["current"])]
        lo = min(float(view["Low"].min()), min(prices))
        hi = max(float(view["High"].max()), max(prices))
        pad = (hi - lo) * 0.07 if hi > lo else abs(hi) * 0.02
        fig.update_yaxes(range=[lo - pad, hi + pad])
    except: pass

    title = f"{ticker} · {tf_label} · {p['pattern']} {dir_ar(p['direction'])} · {p['completion']}%"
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
        patterns = detect_harmonic_patterns(swings, current)
        vp = simple_volume_profile(df.tail(120))
        for p in patterns:
            if p["completion"] >= min_comp and p["quality"] >= min_qual and p["prz_dist_pct"] <= max_dist:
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
        "PRZ": s["ideal_D"], "السعر": s["current"], "بعد%": s["prz_dist_pct"]
    } for s in all_signals]), use_container_width=True, height=320)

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
