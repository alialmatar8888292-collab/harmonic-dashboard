"""
Scott Carney Scanner - 6mo Daily chart + reversal candles
"""
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.signal import argrelextrema
from datetime import datetime
import plotly.graph_objects as go
import requests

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

def dir_ar(d):
    return "صعود" if d == "Bullish" else "هبوط"

def send_telegram(token, chat_id, message):
    if not token or not chat_id: return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message, "parse_mode": "HTML"}, timeout=12)
        return r.status_code == 200
    except: return False

@st.cache_data(ttl=90, show_spinner=False)
def get_ohlcv(ticker, interval, period):
    try:
        df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True, threads=False)
        if df.empty: return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        return df[["Open","High","Low","Close","Volume"]].dropna()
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
            if X["type"] == "L":
                ideal_d = X["price"] + XA * ad_mid; direction = "Bullish"
            else:
                ideal_d = X["price"] - XA * ad_mid; direction = "Bearish"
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

def detect_reversal_candles(df, lookback=40):
    if len(df) < 5: return []
    out = []
    tail = df.tail(lookback)
    o = tail["Open"].values; h = tail["High"].values; l = tail["Low"].values; c = tail["Close"].values
    idx = tail.index
    for i in range(1, len(tail)):
        body = abs(c[i] - o[i]); rng = h[i] - l[i]
        if rng < 1e-9: continue
        upper = h[i] - max(o[i], c[i]); lower = min(o[i], c[i]) - l[i]
        if lower >= 2 * body and upper <= body * 0.5 and c[i] >= o[i]:
            out.append({"name": "Hammer", "time": idx[i], "price": float(l[i]), "kind": "bull"})
        if upper >= 2 * body and lower <= body * 0.5 and c[i] <= o[i]:
            out.append({"name": "ShootingStar", "time": idx[i], "price": float(h[i]), "kind": "bear"})
        if body / rng < 0.12:
            out.append({"name": "Doji", "time": idx[i], "price": float(c[i]), "kind": "neutral"})
        if c[i-1] < o[i-1] and c[i] > o[i] and c[i] >= o[i-1] and o[i] <= c[i-1]:
            out.append({"name": "Engulf+", "time": idx[i], "price": float(c[i]), "kind": "bull"})
        if c[i-1] > o[i-1] and c[i] < o[i] and c[i] <= o[i-1] and o[i] >= c[i-1]:
            out.append({"name": "Engulf-", "time": idx[i], "price": float(c[i]), "kind": "bear"})
    seen, uniq = set(), []
    for r in reversed(out):
        k = (str(r["time"]), r["name"])
        if k not in seen:
            seen.add(k); uniq.append(r)
        if len(uniq) >= 8: break
    return list(reversed(uniq))

def make_chart(df, ticker, patterns, vp, tf_label="", show_reversals=True):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        increasing_line_color="#26a69a", increasing_fillcolor="#26a69a",
        decreasing_line_color="#ef5350", decreasing_fillcolor="#ef5350",
        line=dict(width=1), whiskerwidth=0.8, name=""
    ))
    if not patterns:
        fig.update_layout(height=600, template="plotly_dark", paper_bgcolor="#0B0E14",
                          plot_bgcolor="#0B0E14", xaxis_rangeslider_visible=False,
                          margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
        return fig
    p = patterns[0]
    is_bull = p["direction"] == "Bullish"
    color = "#00E676" if is_bull else "#FF5252"
    pts = []
    for lab, tkey, pkey in [("X","X_time","X_price"), ("A","A_time","A_price"),
                             ("B","B_time","B_price"), ("C","C_time","C_price")]:
        if p.get(tkey) is not None and p.get(pkey) is not None:
            pts.append((lab, p[tkey], p[pkey]))
    d_time, d_price = df.index[-1], p["ideal_D"]
    if len(pts) >= 3:
        fig.add_trace(go.Scatter(x=[t[1] for t in pts], y=[t[2] for t in pts], mode="lines",
            line=dict(color=color, width=3.5), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[pts[-1][1], d_time], y=[pts[-1][2], d_price], mode="lines",
            line=dict(color=color, width=2.5, dash="dash"), showlegend=False, hoverinfo="skip"))
        positions = ["top center", "bottom center", "top center", "bottom center", "top center"]
        for i, (lab, t, pr) in enumerate(pts + [("D", d_time, d_price)]):
            fig.add_trace(go.Scatter(x=[t], y=[pr], mode="markers+text",
                marker=dict(size=18 if lab=="D" else 14, color=color,
                            symbol="diamond" if lab=="D" else "circle",
                            line=dict(width=2.5, color="white")),
                text=[lab], textposition=positions[i % len(positions)],
                textfont=dict(size=14, color="white", family="Arial Black"), showlegend=False))
    fig.add_hline(y=d_price, line_color=color, line_width=2.5,
                  annotation_text=f"PRZ {d_price}", annotation_position="top right",
                  annotation_font=dict(size=13, color="white"), annotation_bgcolor=color)
    if vp.get("poc"):
        fig.add_hline(y=vp["poc"], line_color="#FFD600", line_width=1.5, line_dash="dot",
                      annotation_text=f"POC {vp['poc']}", annotation_font=dict(size=11, color="#FFD600"))
    if show_reversals:
        for r in detect_reversal_candles(df, 50):
            mcol = "#00E676" if r["kind"]=="bull" else ("#FF5252" if r["kind"]=="bear" else "#90CAF9")
            sym = "triangle-up" if r["kind"]=="bull" else ("triangle-down" if r["kind"]=="bear" else "circle")
            fig.add_trace(go.Scatter(x=[r["time"]], y=[r["price"]], mode="markers+text",
                marker=dict(size=11, color=mcol, symbol=sym, line=dict(width=1, color="white")),
                text=[r["name"]], textposition="top center", textfont=dict(size=9, color=mcol),
                showlegend=False, hovertemplate=f"{r['name']}<extra></extra>"))
    if tf_label != "Daily" and pts:
        times = [t[1] for t in pts] + [d_time]
        prices = [t[2] for t in pts] + [d_price, p["current"]]
        try:
            t0, t1 = min(times), max(times)
            span = t1 - t0
            fig.update_xaxes(range=[t0 - span * 0.2, t1 + span * 0.25])
            lo, hi = min(prices), max(prices)
            pad = (hi - lo) * 0.12 if hi > lo else hi * 0.01
            fig.update_yaxes(range=[lo - pad, hi + pad])
        except: pass
    fig.update_layout(
        title=dict(text=f"{ticker} · {tf_label} · {p['pattern']} {dir_ar(p['direction'])} · {p['completion']}%",
                   font=dict(size=15, color="white"), x=0.5),
        height=600, template="plotly_dark", paper_bgcolor="#0B0E14", plot_bgcolor="#0B0E14",
        margin=dict(l=10, r=10, t=55, b=10), xaxis_rangeslider_visible=False, showlegend=False,
        xaxis=dict(gridcolor="#1a1f2e"), yaxis=dict(gridcolor="#1a1f2e", side="right"), dragmode="pan"
    )
    return fig

st.set_page_config(page_title="Harmonic Clear", page_icon="🎯", layout="wide")
st.title("🎯 Scott Carney Harmonic Scanner")
st.caption("شارت يومي ≈ 6 أشهر · شموع انعكاسية")

with st.sidebar:
    st.header("⚙️ الإعدادات")
    custom = st.text_area("الرموز", value=",".join(DEFAULT_TICKERS), height=80)
    tickers = [t.strip().upper() for t in custom.split(",") if t.strip()]
    selected_tfs = st.multiselect("الفواصل", list(TIMEFRAMES.keys()), default=["Daily", "4H", "1H"])
    if not selected_tfs: selected_tfs = ["Daily", "4H", "1H"]
    min_comp = st.slider("أقل اكتمال %", 30, 100, 50)
    min_qual = st.slider("أقل جودة", 40, 98, 60)
    max_dist = st.slider("أقصى بعد %", 0.5, 8.0, 5.0)
    show_rev = st.checkbox("عرض الشموع الانعكاسية", True)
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

if alert_on and tg_token and tg_chat:
    strong = [s for s in all_signals if s["completion"] >= alert_th]
    if strong:
        msg = f"<b>🎯 تنبيهات هارمونيك</b>\n{datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
        for s in strong[:10]:
            e = "🟢" if s["direction"] == "Bullish" else "🔴"
            msg += f"{e} <b>{s['ticker']}</b> [{s['timeframe']}] {s['pattern']} <b>{dir_ar(s['direction'])}</b>\nاكتمال: <b>{s['completion']}%</b> | PRZ: {s['ideal_D']}\n\n"
        if send_telegram(tg_token, tg_chat, msg):
            st.success(f"✅ تم إرسال {len(strong)} تنبيه")
        else:
            st.error("❌ فشل إرسال تيليجرام")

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
        chart_tf = st.radio("عرض الشارت على", ["Daily", best["timeframe"]], horizontal=True, index=0)
        interval, period = TIMEFRAMES.get(chart_tf, TIMEFRAMES["Daily"])
        df = get_ohlcv(sel, interval, period)
        vp = simple_volume_profile(df.tail(150))
        draw_pat = best if best["timeframe"] == chart_tf else (daily[0] if daily else best)
        st.markdown(
            f'<a href="https://finance.yahoo.com/chart/{sel}?interval=1d" target="_blank" style="display:inline-block;padding:10px 16px;background:#6A1B9A;color:white;text-decoration:none;border-radius:8px;font-weight:bold;margin:4px 6px 12px 0;">📈 Yahoo</a>'
            f'<a href="https://www.tradingview.com/chart/?symbol={sel}" target="_blank" style="display:inline-block;padding:10px 16px;background:#1E88E5;color:white;text-decoration:none;border-radius:8px;font-weight:bold;margin:4px 0 12px 0;">📊 TradingView</a>',
            unsafe_allow_html=True
        )
        st.plotly_chart(make_chart(df, sel, [draw_pat], vp, chart_tf, show_rev), use_container_width=True)
        revs = detect_reversal_candles(df, 40)
        if revs and show_rev:
            st.markdown("#### آخر الشموع الانعكاسية")
            st.table(pd.DataFrame([{"الشمعة": r["name"], "الوقت": str(r["time"]), "السعر": r["price"],
                "النوع": "صعودي" if r["kind"]=="bull" else ("هبوطي" if r["kind"]=="bear" else "محايد")} for r in revs[-6:]]))
        st.markdown("#### نقاط النموذج")
        pts_tbl = []
        if draw_pat.get("X_price") is not None:
            pts_tbl.append({"النقطة": "X", "السعر": draw_pat["X_price"]})
        pts_tbl += [{"النقطة": "A", "السعر": draw_pat["A_price"]}, {"النقطة": "B", "السعر": draw_pat["B_price"]},
                    {"النقطة": "C", "السعر": draw_pat["C_price"]}, {"النقطة": "D (PRZ)", "السعر": draw_pat["ideal_D"]}]
        st.table(pd.DataFrame(pts_tbl))
