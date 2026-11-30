"""
Scott Carney Harmonic Scanner + Manual Gamma Levels
"""
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.signal import argrelextrema
from datetime import datetime
import plotly.graph_objects as go
import requests
import tempfile
import os

DEFAULT_TICKERS = ["SPY", "QQQ", "SPCX", "AAPL", "MSFT", "AMZN", "NVDA", "META", "TSLA"]
TIMEFRAMES = {
    "5m": ("5m", "5d"), "15m": ("15m", "10d"),
    "1H": ("1h", "1mo"), "4H": ("4h", "3mo"), "Daily": ("1d", "1y")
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

def dir_ar(direction):
    return "صعود" if direction == "Bullish" else "هبوط"

def send_telegram_text(token, chat_id, message):
    if not token or not chat_id: return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message, "parse_mode": "HTML"}, timeout=15)
        return r.status_code == 200
    except: return False

def send_telegram_photo(token, chat_id, image_bytes, caption):
    if not token or not chat_id or not image_bytes: return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendPhoto",
            data={"chat_id": chat_id, "caption": caption, "parse_mode": "HTML"},
            files={"photo": ("chart.png", image_bytes, "image/png")}, timeout=30)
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

def gamma_near_prz(prz, gamma_levels, max_pct=1.0):
    near = []
    if not prz or not gamma_levels: return near
    for name, val in gamma_levels.items():
        if val is None: continue
        try:
            v = float(val)
            dist = abs(v - prz) / prz * 100
            if dist <= max_pct:
                near.append((name, v, round(dist, 2)))
        except: pass
    return near

def make_chart(df, ticker, patterns, vp, tf_label="", gamma_levels=None):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        increasing_line_color="#26a69a", increasing_fillcolor="#26a69a",
        decreasing_line_color="#ef5350", decreasing_fillcolor="#ef5350",
        line=dict(width=1.2), whiskerwidth=0.7
    ))
    if not patterns:
        fig.update_layout(height=520, template="plotly_dark", paper_bgcolor="#0B0E14",
                          plot_bgcolor="#0B0E14", xaxis_rangeslider_visible=False)
        return fig
    p = patterns[0]
    color = "#00E676" if p["direction"] == "Bullish" else "#FF5252"
    pts = []
    if p.get("X_time") is not None and p.get("X_price") is not None:
        pts.append(("X", p["X_time"], p["X_price"]))
    if p.get("A_time") is not None: pts.append(("A", p["A_time"], p["A_price"]))
    if p.get("B_time") is not None: pts.append(("B", p["B_time"], p["B_price"]))
    if p.get("C_time") is not None: pts.append(("C", p["C_time"], p["C_price"]))
    d_time, d_price = df.index[-1], p["ideal_D"]
    if len(pts) >= 3:
        fig.add_trace(go.Scatter(x=[t[1] for t in pts], y=[t[2] for t in pts], mode="lines",
            line=dict(color=color, width=4), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[pts[-1][1], d_time], y=[pts[-1][2], d_price], mode="lines",
            line=dict(color=color, width=3, dash="dash"), showlegend=False, hoverinfo="skip"))
        for i, (lab, t, pr) in enumerate(pts + [("D", d_time, d_price)]):
            fig.add_trace(go.Scatter(x=[t], y=[pr], mode="markers+text",
                marker=dict(size=20 if lab=="D" else 15, color=color,
                    symbol="diamond" if lab=="D" else "circle", line=dict(width=3, color="white")),
                text=[lab], textposition="top center" if i%2==0 else "bottom center",
                textfont=dict(size=16, color="white", family="Arial Black"), showlegend=False))
    fig.add_hline(y=d_price, line_color=color, line_width=3,
        annotation_text=f"  {p['pattern']} {dir_ar(p['direction'])} PRZ={d_price}  ",
        annotation_font=dict(size=13, color="white"), annotation_bgcolor=color)
    if vp.get("poc"):
        fig.add_hline(y=vp["poc"], line_color="#FFD600", line_width=1.5,
            annotation_text=f"POC {vp['poc']}", annotation_font=dict(size=11, color="#FFD600"))
    if gamma_levels:
        gcolors = {"Call Wall": "#FF1744", "Put Wall": "#00E676", "Gamma Flip": "#FF9100", "Zero Gamma": "#E040FB"}
        for gname, gval in gamma_levels.items():
            if gval is None: continue
            try:
                gv = float(gval)
                fig.add_hline(y=gv, line_color=gcolors.get(gname, "#90CAF9"), line_width=2, line_dash="dot",
                    annotation_text=f"{gname} {gv}", annotation_font=dict(size=11, color=gcolors.get(gname, "#90CAF9")))
            except: pass
    if pts:
        times = [t[1] for t in pts] + [d_time]
        prices = [t[2] for t in pts] + [d_price]
        if gamma_levels:
            for gval in gamma_levels.values():
                try: prices.append(float(gval))
                except: pass
        try:
            t_min, t_max = min(times), max(times)
            pad = (t_max - t_min) * 0.18
            fig.update_xaxes(range=[t_min - pad, t_max + pad])
            p_min, p_max = min(prices), max(prices)
            margin = (p_max - p_min) * 0.08 or p_max * 0.01
            fig.update_yaxes(range=[p_min - margin, p_max + margin])
        except: pass
    fig.update_layout(
        title=dict(text=f"<b>{ticker}</b> | {tf_label} | {p['pattern']} {dir_ar(p['direction'])} | {p['completion']}%",
                   font=dict(size=15, color="white"), x=0.5),
        height=560, template="plotly_dark", paper_bgcolor="#0B0E14", plot_bgcolor="#0B0E14",
        margin=dict(l=8, r=8, t=55, b=10), xaxis_rangeslider_visible=False, showlegend=False,
        xaxis=dict(gridcolor="#1a1f2e"), yaxis=dict(gridcolor="#1a1f2e", side="right")
    )
    return fig

def fig_to_png_bytes(fig):
    try:
        return fig.to_image(format="png", width=900, height=560, scale=2)
    except Exception:
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                path = tmp.name
            fig.write_image(path, width=900, height=560, scale=2)
            with open(path, "rb") as f:
                data = f.read()
            os.unlink(path)
            return data
        except Exception:
            return None

st.set_page_config(page_title="Harmonic + Gamma", page_icon="🎯", layout="wide")
st.title("🎯 Scott Carney + Gamma Levels")
st.caption("هارمونيك + مستويات الجاما اليدوية | صعود/هبوط | تيليجرام")

with st.sidebar:
    st.header("⚙️ الإعدادات")
    custom = st.text_area("الرموز", value=",".join(DEFAULT_TICKERS), height=70)
    tickers = [t.strip().upper() for t in custom.split(",") if t.strip()]
    selected_tfs = st.multiselect("الفواصل", list(TIMEFRAMES.keys()), default=["1H", "4H", "Daily"])
    if not selected_tfs: selected_tfs = ["1H", "4H", "Daily"]
    min_comp = st.slider("أقل اكتمال %", 30, 100, 50)
    min_qual = st.slider("أقل جودة", 40, 98, 60)
    max_dist = st.slider("أقصى بعد %", 0.5, 8.0, 5.0)
    st.markdown("---")
    st.subheader("🟣 مستويات الجاما (يدوي)")
    st.caption("اترك 0 إذا ما عندك قيمة")
    g_ticker = st.selectbox("رمز الجاما", tickers if tickers else DEFAULT_TICKERS)
    call_wall = st.number_input("Call Wall", value=0.0, step=0.5, format="%.2f")
    put_wall = st.number_input("Put Wall", value=0.0, step=0.5, format="%.2f")
    gamma_flip = st.number_input("Gamma Flip", value=0.0, step=0.5, format="%.2f")
    zero_gamma = st.number_input("Zero Gamma", value=0.0, step=0.5, format="%.2f")
    gamma_near_pct = st.slider("قرب الجاما من PRZ %", 0.3, 3.0, 1.0)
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
    send_chart_img = st.checkbox("إرسال صورة الشارت", True)
    if st.button("🔄 مسح الآن", type="primary", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

gamma_levels = {}
if call_wall and call_wall > 0: gamma_levels["Call Wall"] = call_wall
if put_wall and put_wall > 0: gamma_levels["Put Wall"] = put_wall
if gamma_flip and gamma_flip > 0: gamma_levels["Gamma Flip"] = gamma_flip
if zero_gamma and zero_gamma > 0: gamma_levels["Zero Gamma"] = zero_gamma

status = st.empty()
progress = st.progress(0)
all_signals = []
total = max(1, len(tickers) * len(selected_tfs))
step = 0

for ticker in tickers:
    for tf_label in selected_tfs:
        step += 1
        status.info(f"**{ticker}** • **{tf_label}** ({step}/{total})")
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
                if ticker == g_ticker and gamma_levels:
                    near = gamma_near_prz(p["ideal_D"], gamma_levels, gamma_near_pct)
                    p["gamma_near"] = near
                    p["gamma_score"] = len(near)
                else:
                    p["gamma_near"] = []
                    p["gamma_score"] = 0
                all_signals.append(p)
        progress.progress(step / total)

status.empty(); progress.empty()
all_signals = sorted(all_signals, key=lambda x: (-x.get("gamma_score", 0), -x["completion"], -x["quality"]))

c1, c2, c3, c4 = st.columns(4)
c1.metric("الإشارات", len(all_signals))
c2.metric("أعلى اكتمال", f"{max((s['completion'] for s in all_signals), default=0):.0f}%")
c3.metric("تقاطع جاما", sum(1 for s in all_signals if s.get("gamma_score", 0) > 0))
c4.metric("التحديث", datetime.now().strftime("%H:%M"))

if gamma_levels:
    st.info("مستويات الجاما النشطة: " + " | ".join(f"{k}={v}" for k, v in gamma_levels.items()) + f"  على **{g_ticker}**")

if alert_on and tg_token and tg_chat:
    strong = [s for s in all_signals if s["completion"] >= alert_th]
    if strong:
        summary = f"<b>🎯 تنبيهات هارمونيك + جاما</b>\n{datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
        for s in strong[:8]:
            e = "🟢" if s["direction"] == "Bullish" else "🔴"
            gtxt = ""
            if s.get("gamma_near"):
                gtxt = " | جاما: " + ", ".join(f"{n}({d}%)" for n, v, d in s["gamma_near"])
            summary += f"{e} <b>{s['ticker']}</b> [{s['timeframe']}] {s['pattern']} <b>{dir_ar(s['direction'])}</b>\nاكتمال: <b>{s['completion']}%</b> | PRZ: {s['ideal_D']}{gtxt}\n\n"
        send_telegram_text(tg_token, tg_chat, summary)
        sent_photos = 0
        if send_chart_img:
            for s in strong[:3]:
                try:
                    interval, period = TIMEFRAMES[s["timeframe"]]
                    df = get_ohlcv(s["ticker"], interval, period)
                    if df.empty: continue
                    vp = simple_volume_profile(df.tail(150))
                    gl = gamma_levels if s["ticker"] == g_ticker else None
                    fig = make_chart(df, s["ticker"], [s], vp, s["timeframe"], gl)
                    img = fig_to_png_bytes(fig)
                    caption = (f"{'🟢' if s['direction']=='Bullish' else '🔴'} "
                               f"<b>{s['ticker']}</b> | {s['timeframe']} | {s['pattern']} {dir_ar(s['direction'])}\n"
                               f"اكتمال: {s['completion']}% | PRZ: {s['ideal_D']}")
                    if img and send_telegram_photo(tg_token, tg_chat, img, caption):
                        sent_photos += 1
                except: pass
        if sent_photos:
            st.success(f"✅ تم إرسال الملخص + {sent_photos} صورة")
        else:
            st.success(f"✅ تم إرسال {len(strong)} تنبيه نصي")

st.markdown("---")

if not all_signals:
    st.warning("لا توجد إشارات. خفّض الفلاتر قليلاً.")
else:
    rows = []
    for s in all_signals:
        gtxt = "-"
        if s.get("gamma_near"):
            gtxt = ", ".join(f"{n}" for n, v, d in s["gamma_near"])
        rows.append({
            "الرمز": s["ticker"], "الفاصل": s["timeframe"], "النموذج": s["pattern"],
            "الاتجاه": dir_ar(s["direction"]), "اكتمال%": s["completion"], "الجودة": s["quality"],
            "PRZ": s["ideal_D"], "السعر": s["current"], "جاما قريبة": gtxt
        })
    table_df = pd.DataFrame(rows)
    st.subheader("📋 الإشارات — اضغط صف لعرض الشارت")
    event = st.dataframe(table_df, use_container_width=True, height=340,
                         on_select="rerun", selection_mode="single-row", key="sig_table")
    selected_idx = 0
    try:
        if event.selection.rows:
            selected_idx = int(event.selection.rows[0])
    except: pass
    selected_idx = max(0, min(selected_idx, len(all_signals)-1))
    best = all_signals[selected_idx]

    st.subheader(f"📊 {best['ticker']} — {best['pattern']} {dir_ar(best['direction'])}")
    if best.get("gamma_near"):
        st.success("تقاطع جاما: " + " | ".join(f"{n} @ {v} (بعد {d}%)" for n, v, d in best["gamma_near"]))

    tf_label = best["timeframe"]
    interval, period = TIMEFRAMES[tf_label]
    df = get_ohlcv(best["ticker"], interval, period)
    vp = simple_volume_profile(df.tail(150))
    gl = gamma_levels if best["ticker"] == g_ticker else None

    ymap = {"5m": "5m", "15m": "15m", "1H": "1h", "4H": "1h", "Daily": "1d"}
    yahoo_url = f"https://finance.yahoo.com/chart/{best['ticker']}?interval={ymap.get(tf_label, '1d')}"
    tv_url = f"https://www.tradingview.com/chart/?symbol={best['ticker']}"
    st.markdown(
        f'<a href="{yahoo_url}" target="_blank" style="display:inline-block;padding:10px 16px;background:#6A1B9A;color:white;text-decoration:none;border-radius:8px;font-weight:bold;margin:4px 6px 12px 0;">📈 Yahoo</a>'
        f'<a href="{tv_url}" target="_blank" style="display:inline-block;padding:10px 16px;background:#1E88E5;color:white;text-decoration:none;border-radius:8px;font-weight:bold;margin:4px 0 12px 0;">📊 TradingView</a>',
        unsafe_allow_html=True
    )
    st.plotly_chart(make_chart(df, best["ticker"], [best], vp, tf_label, gl), use_container_width=True)

    st.markdown("#### نقاط النموذج")
    point_data = []
    if best.get("X_price") is not None:
        point_data.append({"النقطة": "X", "السعر": best["X_price"]})
    point_data += [
        {"النقطة": "A", "السعر": best["A_price"]},
        {"النقطة": "B", "السعر": best["B_price"]},
        {"النقطة": "C", "السعر": best["C_price"]},
        {"النقطة": "D (PRZ)", "السعر": best["ideal_D"]},
    ]
    st.table(pd.DataFrame(point_data))
