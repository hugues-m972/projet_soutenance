import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import (
    DATA_PATH, MODEL_PATH, SCALER_X_PATH, SCALER_Y_PATH,
    SERIES_COLORS, MAX_DISPLAY_POINTS, RL_MODULE_ENABLED,
)
from data_loader import load_dataset, load_lstm_model, load_scalers
from prediction import predict_window, compute_metrics
from simulation import run_simulation
from ui_components import downsample, soc_color

st.set_page_config(
    page_title="USV Energy Dashboard",
    page_icon="⛵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS PREMIUM ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
@import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css');

/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; }

:root {
    --navy:    #040d1a;
    --navy2:   #071325;
    --navy3:   #0a1c35;
    --navy4:   #0f2540;
    --border:  rgba(255,255,255,0.07);
    --border-hi: rgba(255,255,255,0.13);
    --accent:  #0ea5e9;
    --accent2: #38bdf8;
    --text-hi: #f0f6ff;
    --text-mid:#8ba4c0;
    --text-lo: #3d5770;
    --green:   #10d988;
    --amber:   #f59e0b;
    --red:     #f43f5e;
    --purple:  #a78bfa;
    --font:    'Space Grotesk', -apple-system, sans-serif;
    --mono:    'JetBrains Mono', monospace;
}

html, body, [class*="css"], .stApp {
    background-color: var(--navy) !important;
    font-family: var(--font) !important;
    color: var(--text-mid) !important;
}

/* ── Hide Streamlit chrome ── */
header[data-testid="stHeader"] {
    background: var(--navy2) !important;
    border-bottom: 1px solid var(--border) !important;
}
#MainMenu, footer, [data-testid="stToolbar"], .stDeployButton { display: none !important; }

/* ── Block container ── */
.block-container { padding: 1rem 1.5rem 2rem 1.5rem !important; max-width: 100% !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--navy2) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * {
    font-family: var(--font) !important;
    color: var(--text-mid) !important;
}

/* ── Sidebar nav buttons ── */
.stButton > button {
    background: transparent !important;
    border: none !important;
    color: var(--text-mid) !important;
    text-align: left !important;
    padding: 8px 12px !important;
    border-radius: 8px !important;
    font-size: 12.5px !important;
    font-weight: 500 !important;
    font-family: var(--font) !important;
    width: 100% !important;
    transition: all 0.15s ease !important;
    letter-spacing: 0.01em !important;
}
.stButton > button:hover {
    background: rgba(14,165,233,0.07) !important;
    color: var(--accent2) !important;
}

/* ── KPI Card Premium ── */
.kpi-card {
    background: var(--navy3);
    border-radius: 12px;
    padding: 14px 14px 12px;
    border: 1px solid var(--border);
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s ease, transform 0.2s ease;
    margin-bottom: 10px;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    border-radius: 12px 12px 0 0;
    background: var(--kpi-accent, var(--accent));
}
.kpi-card:hover {
    border-color: var(--border-hi);
    transform: translateY(-1px);
}
.kpi-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 10px;
}
.kpi-icon { font-size: 14px; opacity: 0.9; }
.kpi-label {
    font-size: 9px;
    font-weight: 600;
    color: var(--text-lo);
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
.kpi-value {
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1;
    margin-bottom: 6px;
}
.kpi-sub {
    font-size: 10px;
    color: var(--text-lo);
}
.kpi-bar-bg {
    margin-top: 8px;
    background: rgba(255,255,255,0.06);
    border-radius: 2px;
    height: 2px;
    overflow: hidden;
}
.kpi-bar-fill {
    height: 100%;
    border-radius: 2px;
    transition: width 0.5s ease;
}

/* ── Section header ── */
.sec-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 18px 0 12px 0;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
}
.sec-header-icon {
    width: 26px; height: 26px;
    border-radius: 7px;
    display: flex; align-items: center; justify-content: center;
    font-size: 11px;
    flex-shrink: 0;
    background: rgba(14,165,233,0.1);
}
.sec-header-title {
    font-size: 9px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: var(--text-lo);
}

/* ── Alert / Notification card ── */
.alert-card {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    background: rgba(255,255,255,0.025);
    border-radius: 8px;
    padding: 9px 11px;
    margin-bottom: 6px;
    border-left: 2px solid var(--alert-color, var(--accent));
    transition: background 0.15s;
}
.alert-card:hover { background: rgba(255,255,255,0.04); }
.alert-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: var(--alert-color, var(--accent));
    flex-shrink: 0;
    margin-top: 4px;
}
.alert-text {
    font-size: 11.5px;
    color: var(--text-mid);
    line-height: 1.5;
}
.alert-val {
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 500;
    margin-top: 2px;
}

/* ── Badge ── */
.badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 9px;
    border-radius: 20px;
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* ── Page title ── */
.page-title {
    font-size: 1.2rem;
    font-weight: 700;
    color: var(--text-hi);
    letter-spacing: -0.02em;
    margin-bottom: 2px;
}
.page-subtitle {
    font-size: 11px;
    color: var(--text-lo);
    margin-bottom: 16px;
    font-family: var(--mono);
}

/* ── Divider ── */
hr { border: none !important; border-top: 1px solid var(--border) !important; margin: 14px 0 !important; }

/* ── Slider ── */
[data-testid="stSlider"] > div > div > div { background: rgba(255,255,255,0.06) !important; }
[data-testid="stSlider"] > div > div > div > div { background: var(--accent) !important; }

/* ── Toggle ── */
[data-testid="stToggle"] span { background: rgba(255,255,255,0.06) !important; }

/* ── Subsystem bar ── */
.sub-row { margin-bottom: 10px; }
.sub-head { display: flex; justify-content: space-between; margin-bottom: 4px; }
.sub-name { font-size: 11.5px; color: var(--text-mid); }
.sub-val  { font-family: var(--mono); font-size: 10.5px; color: var(--text-lo); }
.sub-bar  { height: 3px; background: rgba(255,255,255,0.06); border-radius: 2px; overflow: hidden; }
.sub-fill { height: 100%; border-radius: 2px; }

/* ── LSTM mini metrics ── */
.lstm-metric {
    background: rgba(255,255,255,0.03);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
}
.lstm-metric-label {
    font-size: 9px;
    color: var(--text-lo);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 3px;
}
.lstm-metric-val {
    font-family: var(--mono);
    font-size: 13px;
    font-weight: 600;
}

/* ── RL placeholder ── */
.rl-card {
    background: var(--navy3);
    border: 1px dashed rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 28px;
    text-align: center;
}
</style>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css">
""", unsafe_allow_html=True)

# ── Chargement ────────────────────────────────────────────────────────────────
df = load_dataset(DATA_PATH)
model, model_error = load_lstm_model(MODEL_PATH)
scaler_x, scaler_y = load_scalers(SCALER_X_PATH, SCALER_Y_PATH)

if df is None or df.empty:
    st.error(f"❌ Dataset introuvable : `{DATA_PATH}`")
    st.stop()

model_available = model is not None and scaler_x is not None and scaler_y is not None

for k, v in [("page", "Accueil"), ("slider_index", 0),
             ("sim_solar", float(df["solar_irradiance"].median())),
             ("sim_motor", False), ("sim_camera", False), ("sim_instruments", True)]:
    if k not in st.session_state:
        st.session_state[k] = v

n = len(df)

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="padding:20px 8px 14px;text-align:center;">
        <div style="width:40px;height:40px;background:linear-gradient(135deg,#0ea5e9,#0284c7);
                    border-radius:11px;display:flex;align-items:center;justify-content:center;
                    margin:0 auto 10px;box-shadow:0 4px 16px rgba(14,165,233,0.25);">
            <i class="fa-solid fa-ship" style="color:white;font-size:1.1rem;"></i>
        </div>
        <div style="font-size:13px;font-weight:700;color:#f0f6ff;letter-spacing:-0.01em;">USV Energy</div>
        <div style="font-size:9px;color:#3d5770;margin-top:2px;text-transform:uppercase;letter-spacing:0.1em;">Smart Management System</div>
        <div style="margin-top:12px;display:flex;align-items:center;gap:6px;justify-content:center;
                    background:rgba(16,217,136,0.08);border:1px solid rgba(16,217,136,0.15);
                    border-radius:6px;padding:5px 10px;">
            <div style="width:6px;height:6px;border-radius:50%;background:#10d988;"></div>
            <div style="font-size:9px;font-weight:600;color:#10d988;letter-spacing:0.05em;">SYSTÈME ACTIF</div>
        </div>
    </div>
    <hr>
    """, unsafe_allow_html=True)

    st.markdown('<div style="font-size:9px;color:#3d5770;text-transform:uppercase;letter-spacing:0.12em;padding:0 4px 8px;font-weight:600;">Navigation</div>', unsafe_allow_html=True)

    nav_items = [
        ("fa-gauge-high",  "Accueil",    "Vue d'ensemble"),
        ("fa-chart-area",  "Évolution",  "Séries temporelles"),
        ("fa-microchip",   "Prédiction", "Modèle LSTM"),
        ("fa-sliders",     "Simulation", "Scénarios"),
    ]
    for icon, name, desc in nav_items:
        active = st.session_state.page == name
        if st.button(f"  {name}", key=f"nav_{name}", use_container_width=True):
            st.session_state.page = name

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<div style="font-size:9px;color:#3d5770;text-transform:uppercase;letter-spacing:0.12em;padding:0 4px 8px;font-weight:600;">Exploration temporelle</div>', unsafe_allow_html=True)
    idx = st.slider("", 0, n-1, value=0, key="slider_index")
    current_row = df.iloc[idx]
    ts = current_row["datetime"]
    st.markdown(f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:10px;color:#3d5770;padding:2px 4px;"><i class="fa-regular fa-clock" style="margin-right:5px;"></i>{str(ts)[:16]}</div>', unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    sc = "#10d988" if model_available else "#f43f5e"
    si = "fa-circle-check" if model_available else "fa-circle-xmark"
    st.markdown(f'<div style="font-size:10px;color:{sc};padding:2px 4px;"><i class="fa-solid {si}" style="margin-right:6px;"></i>{"LSTM Opérationnel" if model_available else "LSTM Indisponible"}</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:10px;color:#3d5770;padding:4px 4px 0 4px;"><i class="fa-solid fa-database" style="margin-right:5px;"></i>{n:,} points de données</div>', unsafe_allow_html=True)

# ── Données courantes ─────────────────────────────────────────────────────────
soc_val   = float(current_row["battery_soc"])
power_val = float(current_row["total_power_W"])
solar_val = float(current_row["solar_power_W"])
phase     = str(current_row["mission_phase"]).replace("_", " ").title()
crit      = str(current_row["criticality"])
net_val   = solar_val - power_val
soc_c     = soc_color(soc_val)
crit_colors = {"low": "#10d988", "medium": "#f59e0b", "high": "#f43f5e"}
crit_c    = crit_colors.get(crit.lower(), "#8ba4c0")

LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(10,28,53,0)",
    plot_bgcolor="rgba(10,28,53,0.6)",
    font=dict(color="#8ba4c0", size=11, family="Space Grotesk"),
    xaxis=dict(gridcolor="rgba(255,255,255,0.04)", showgrid=True, zeroline=False,
               linecolor="rgba(255,255,255,0.07)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.04)", showgrid=True, zeroline=False,
               linecolor="rgba(255,255,255,0.07)"),
    margin=dict(t=36, b=28, l=48, r=16),
)

page = st.session_state.page

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE : ACCUEIL
# ═══════════════════════════════════════════════════════════════════════════════
if page == "Accueil":
    # Topbar
    tc1, tc2 = st.columns([3, 1])
    with tc1:
        st.markdown(f'<div class="page-title"><i class="fa-solid fa-gauge-high" style="color:#0ea5e9;margin-right:8px;"></i>Vue d\'ensemble</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="page-subtitle"><i class="fa-regular fa-clock" style="margin-right:5px;"></i>{str(ts)[:16]} &nbsp;·&nbsp; Index {idx:,} / {n-1:,}</div>', unsafe_allow_html=True)
    with tc2:
        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:8px;justify-content:flex-end;margin-top:6px;">
            <span class="badge" style="background:rgba(14,165,233,0.1);color:#38bdf8;border:1px solid rgba(14,165,233,0.18);">{phase}</span>
            <span class="badge" style="background:{crit_c}18;color:{crit_c};border:1px solid {crit_c}30;">{crit.upper()}</span>
        </div>""", unsafe_allow_html=True)

    # ── KPI Cards ─────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)

    bat_icon = "fa-battery-full" if soc_val > 60 else "fa-battery-half" if soc_val > 25 else "fa-battery-quarter"
    with k1:
        st.markdown(f"""
        <div class="kpi-card" style="--kpi-accent:{soc_c};">
            <div class="kpi-head">
                <span class="kpi-icon"><i class="fa-solid {bat_icon}" style="color:{soc_c};"></i></span>
                <span class="kpi-label">Batterie SOC</span>
            </div>
            <div class="kpi-value" style="color:{soc_c};">{soc_val:.1f}%</div>
            <div class="kpi-sub">Niveau de charge</div>
            <div class="kpi-bar-bg"><div class="kpi-bar-fill" style="width:{min(soc_val,100):.0f}%;background:{soc_c};"></div></div>
        </div>""", unsafe_allow_html=True)

    with k2:
        st.markdown(f"""
        <div class="kpi-card" style="--kpi-accent:#38bdf8;">
            <div class="kpi-head">
                <span class="kpi-icon"><i class="fa-solid fa-bolt" style="color:#38bdf8;"></i></span>
                <span class="kpi-label">Consommation</span>
            </div>
            <div class="kpi-value" style="color:#38bdf8;">{power_val:,.0f} W</div>
            <div class="kpi-sub">Puissance totale instantanée</div>
        </div>""", unsafe_allow_html=True)

    with k3:
        st.markdown(f"""
        <div class="kpi-card" style="--kpi-accent:#f59e0b;">
            <div class="kpi-head">
                <span class="kpi-icon"><i class="fa-solid fa-sun" style="color:#f59e0b;"></i></span>
                <span class="kpi-label">Production solaire</span>
            </div>
            <div class="kpi-value" style="color:#f59e0b;">{solar_val:,.0f} W</div>
            <div class="kpi-sub">Énergie renouvelable</div>
            <div class="kpi-bar-bg"><div class="kpi-bar-fill" style="width:{min(solar_val/power_val*100 if power_val else 0,100):.0f}%;background:#f59e0b;"></div></div>
        </div>""", unsafe_allow_html=True)

    nc = "#10d988" if net_val >= 0 else "#f43f5e"
    ni = "fa-arrow-trend-up" if net_val >= 0 else "fa-arrow-trend-down"
    with k4:
        st.markdown(f"""
        <div class="kpi-card" style="--kpi-accent:{nc};">
            <div class="kpi-head">
                <span class="kpi-icon"><i class="fa-solid {ni}" style="color:{nc};"></i></span>
                <span class="kpi-label">Bilan énergétique</span>
            </div>
            <div class="kpi-value" style="color:{nc};">{net_val:+,.0f} W</div>
            <div class="kpi-sub">Solaire − Consommation</div>
        </div>""", unsafe_allow_html=True)

    with k5:
        st.markdown(f"""
        <div class="kpi-card" style="--kpi-accent:{crit_c};">
            <div class="kpi-head">
                <span class="kpi-icon"><i class="fa-solid fa-compass" style="color:{crit_c};"></i></span>
                <span class="kpi-label">Phase de mission</span>
            </div>
            <div class="kpi-value" style="font-size:13px;color:#f0f6ff;padding-top:4px;">{phase}</div>
            <div class="kpi-sub" style="margin-top:6px;">
                <span class="badge" style="background:{crit_c}18;color:{crit_c};border:1px solid {crit_c}30;font-size:9px;">
                    {crit.upper()}
                </span>
            </div>
        </div>""", unsafe_allow_html=True)

    # ── Analyse intelligente ──────────────────────────────────────────────────
    st.markdown("""
    <div class="sec-header">
        <div class="sec-header-icon">
            <i class="fa-solid fa-brain" style="color:#0ea5e9;"></i>
        </div>
        <span class="sec-header-title">Analyse intelligente du système</span>
    </div>
    """, unsafe_allow_html=True)

    phrases = []

    if soc_val < 10:
        phrases.append(("#f43f5e", "fa-triangle-exclamation",
            f"ALERTE CRITIQUE — Batterie à {soc_val:.1f}% : risque d'arrêt imminent.",
            f"SOC {soc_val:.1f}%"))
    elif soc_val < 20:
        phrases.append(("#f43f5e", "fa-circle-exclamation",
            f"Batterie faible ({soc_val:.1f}%) — recharge solaire nécessaire immédiatement.",
            f"SOC {soc_val:.1f}%"))
    elif soc_val < 50:
        phrases.append(("#f59e0b", "fa-battery-half",
            f"Batterie en décharge ({soc_val:.1f}%) — surveillance recommandée.",
            f"SOC {soc_val:.1f}%"))
    else:
        phrases.append(("#10d988", "fa-battery-full",
            f"Batterie en bon état ({soc_val:.1f}%) — autonomie suffisante pour continuer la mission.",
            f"SOC {soc_val:.1f}%"))

    if net_val > 0:
        phrases.append(("#f59e0b", "fa-solar-panel",
            f"Production solaire ({solar_val:,.0f} W) supérieure à la consommation ({power_val:,.0f} W) — batterie en recharge.",
            f"Bilan +{net_val:,.0f} W"))
    elif net_val > -500:
        phrases.append(("#38bdf8", "fa-scale-balanced",
            f"Bilan quasi-équilibré — consommation ({power_val:,.0f} W) proche de la production ({solar_val:,.0f} W).",
            f"Bilan {net_val:+,.0f} W"))
    else:
        phrases.append(("#f43f5e", "fa-plug-circle-minus",
            f"Déficit de {abs(net_val):,.0f} W — la batterie compense le manque de production solaire.",
            f"Bilan {net_val:+,.0f} W"))

    phase_msgs = {
        "data collection": ("fa-satellite-dish", "Phase collecte de données — instruments actifs, consommation modérée.", "Data Collection"),
        "navigation":      ("fa-route",           "Phase navigation — moteur actif, consommation élevée attendue.", "Navigation"),
        "return":          ("fa-flag-checkered",  "Phase retour — optimisation de l'énergie restante.", "Retour base"),
        "idle":            ("fa-moon",            "Système en veille — consommation minimale, recharge prioritaire.", "Veille"),
    }
    for k_phase, (p_icon, msg, label) in phase_msgs.items():
        if k_phase in phase.lower():
            phrases.append(("#8ba4c0", p_icon, msg, label))
            break

    if model_available:
        pred_start  = max(0, idx - 15)
        pred_end    = min(n, idx + 15)
        df_pred_win = df.iloc[pred_start:pred_end].copy()
        preds_home  = predict_window(df, df_pred_win, model, scaler_x, scaler_y)
        if preds_home is not None:
            mid_h  = len(preds_home) // 2
            pred_w = preds_home[mid_h]
            diff   = pred_w - power_val
            trend  = "augmenter" if diff > 200 else "diminuer" if diff < -200 else "rester stable"
            tc     = "#f43f5e" if diff > 200 else "#10d988" if diff < -200 else "#38bdf8"
            phrases.append((tc, "fa-microchip",
                f"LSTM prédit que la consommation va {trend} — prochaine estimation à {pred_w:,.0f} W (actuel : {power_val:,.0f} W).",
                f"{'↑' if diff>0 else '↓'} {abs(diff):,.0f} W prédit"))
            if soc_val < 30 and diff > 0:
                phrases.append(("#f43f5e", "fa-shield-halved",
                    f"Risque énergétique — batterie faible ({soc_val:.1f}%) et hausse de consommation prévue.",
                    "Risque combiné"))

    for color, icon, text, val in phrases:
        st.markdown(f"""
        <div class="alert-card" style="--alert-color:{color};">
            <div class="alert-dot"></div>
            <div style="flex:1;">
                <div class="alert-text">{text}</div>
                <div class="alert-val" style="color:{color};">{val}</div>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    half = MAX_DISPLAY_POINTS // 2
    df_plot = downsample(df.iloc[max(0,idx-half):min(n,idx+half)].copy())

    col_a, col_b = st.columns(2)
    with col_a:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_plot["datetime"], y=df_plot["total_power_W"],
            mode="lines", line=dict(color="#0ea5e9", width=1.5),
            fill="tozeroy", fillcolor="rgba(14,165,233,0.06)", name="Consommation"))
        fig.add_vline(x=ts.isoformat(), line_dash="dash", line_color="#f59e0b", line_width=1.5)
        fig.update_layout(**LAYOUT, height=220, title=dict(text="⚡ Consommation totale (W)", font=dict(size=12, color="#8ba4c0")))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_plot["datetime"], y=df_plot["battery_soc"],
            mode="lines", line=dict(color="#10d988", width=1.5),
            fill="tozeroy", fillcolor="rgba(16,217,136,0.06)", name="Batterie"))
        fig.add_hline(y=20, line_dash="dot", line_color="#f43f5e", line_width=1)
        fig.add_hline(y=50, line_dash="dot", line_color="#f59e0b", line_width=1)
        fig.add_vline(x=ts.isoformat(), line_dash="dash", line_color="#f59e0b", line_width=1.5)
        fig.update_layout(**LAYOUT, height=220, title=dict(text="🔋 Niveau de batterie (%)", font=dict(size=12, color="#8ba4c0")))
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE : ÉVOLUTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Évolution":
    st.markdown('<div class="page-title"><i class="fa-solid fa-chart-area" style="color:#0ea5e9;margin-right:8px;"></i>Évolution temporelle</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-subtitle">Fenêtre de {MAX_DISPLAY_POINTS} points autour de l\'instant sélectionné</div>', unsafe_allow_html=True)

    half    = MAX_DISPLAY_POINTS // 2
    df_plot = downsample(df.iloc[max(0,idx-half):min(n,idx+half)].copy())

    col_a, col_b = st.columns(2)
    with col_a:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_plot["datetime"], y=df_plot["total_power_W"],
            mode="lines", line=dict(color="#0ea5e9", width=1.5),
            fill="tozeroy", fillcolor="rgba(14,165,233,0.06)", name="Consommation"))
        fig.add_vline(x=ts.isoformat(), line_dash="dash", line_color="#f59e0b", line_width=1.5)
        fig.update_layout(**LAYOUT, height=260, title=dict(text="⚡ Consommation totale (W)", font=dict(size=12, color="#8ba4c0")))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_plot["datetime"], y=df_plot["battery_soc"],
            mode="lines", line=dict(color="#10d988", width=1.5),
            fill="tozeroy", fillcolor="rgba(16,217,136,0.06)", name="Batterie"))
        fig.add_hline(y=20, line_dash="dot", line_color="#f43f5e", line_width=1,
                      annotation_text="Critique 20%", annotation_font_color="#f43f5e", annotation_font_size=10)
        fig.add_hline(y=50, line_dash="dot", line_color="#f59e0b", line_width=1,
                      annotation_text="Attention 50%", annotation_font_color="#f59e0b", annotation_font_size=10)
        fig.add_vline(x=ts.isoformat(), line_dash="dash", line_color="#f59e0b", line_width=1.5)
        fig.update_layout(**LAYOUT, height=260, title=dict(text="🔋 Niveau de batterie (%)", font=dict(size=12, color="#8ba4c0")))
        st.plotly_chart(fig, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_plot["datetime"], y=df_plot["solar_power_W"],
            mode="lines", line=dict(color="#f59e0b", width=1.5),
            fill="tozeroy", fillcolor="rgba(245,158,11,0.06)", name="Solaire"))
        fig.add_vline(x=ts.isoformat(), line_dash="dash", line_color="#f59e0b", line_width=1.5)
        fig.update_layout(**LAYOUT, height=260, title=dict(text="☀️ Production solaire (W)", font=dict(size=12, color="#8ba4c0")))
        st.plotly_chart(fig, use_container_width=True)

    with col_d:
        fig = go.Figure()
        for col_name, label, color in [
            ("motor_power_W",       "Moteur",      "#f43f5e"),
            ("camera_power_W",      "Caméra",      "#a78bfa"),
            ("instruments_power_W", "Instruments", "#38bdf8"),
            ("other_power_W",       "Autres",      "#f59e0b"),
        ]:
            fig.add_trace(go.Scatter(x=df_plot["datetime"], y=df_plot[col_name],
                mode="lines", name=label, line=dict(color=color, width=1.5), stackgroup="one"))
        fig.update_layout(**LAYOUT, height=260, title=dict(text="🔌 Décomposition sous-systèmes (W)", font=dict(size=12, color="#8ba4c0")),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)",
                        font=dict(size=10, color="#8ba4c0")))
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE : PRÉDICTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Prédiction":
    st.markdown('<div class="page-title"><i class="fa-solid fa-microchip" style="color:#0ea5e9;margin-right:8px;"></i>Prédiction intelligente — Modèle LSTM</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Anticipation de la consommation future par réseau de neurones récurrents</div>', unsafe_allow_html=True)

    if not model_available:
        st.warning("⚠️ Modèle LSTM non disponible.")
    else:
        pred_start  = max(0, idx - 15)
        pred_end    = min(n, idx + 15)
        df_pred_win = df.iloc[pred_start:pred_end].copy()

        with st.spinner("Inférence LSTM..."):
            preds = predict_window(df, df_pred_win, model, scaler_x, scaler_y)

        if preds is None:
            st.error("❌ Erreur lors de l'inférence.")
        else:
            y_true  = df_pred_win["future_power"].values
            metrics = compute_metrics(y_true, preds)
            mid     = len(preds) // 2
            ecart   = preds[mid] - y_true[mid]
            ecart_c = "#10d988" if abs(ecart) < 500 else "#f59e0b" if abs(ecart) < 1500 else "#f43f5e"

            k1, k2, k3, k4 = st.columns(4)
            for col_w, fa_icon, label, val, color in [
                (k1, "fa-microchip",       "Prédiction LSTM", f"{preds[mid]:,.0f} W",     "#38bdf8"),
                (k2, "fa-circle-check",    "Valeur réelle",   f"{y_true[mid]:,.0f} W",    "#10d988"),
                (k3, "fa-ruler-horizontal","Écart",           f"{ecart:+,.0f} W",         ecart_c),
                (k4, "fa-chart-simple",    "MAE moyen",       f"{metrics['mae']:,.0f} W", "#f59e0b"),
            ]:
                col_w.markdown(f"""
                <div class="kpi-card" style="--kpi-accent:{color};">
                    <div class="kpi-head">
                        <span class="kpi-icon"><i class="fa-solid {fa_icon}" style="color:{color};"></i></span>
                        <span class="kpi-label">{label}</span>
                    </div>
                    <div class="kpi-value" style="color:{color};font-size:18px;">{val}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df_pred_win["datetime"], y=y_true,
                mode="lines+markers", name="Réel (future_power)",
                line=dict(color="#10d988", width=2), marker=dict(size=4)))
            fig.add_trace(go.Scatter(x=df_pred_win["datetime"], y=preds,
                mode="lines+markers", name="Prédiction LSTM",
                line=dict(color="#f43f5e", width=2, dash="dot"),
                marker=dict(size=4, symbol="diamond")))
            fig.add_vline(x=ts.isoformat(), line_dash="dash", line_color="#f59e0b", line_width=1.5)
            fig.update_layout(**LAYOUT, height=340,
                title=dict(text="Consommation future : Réel vs Prédiction LSTM", font=dict(size=12, color="#8ba4c0")),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                            bgcolor="rgba(0,0,0,0)", font=dict(size=10, color="#8ba4c0")))
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(f'<div style="font-family:var(--mono);font-size:10px;color:#3d5770;">RMSE : {metrics["rmse"]:,.0f} W &nbsp;·&nbsp; Points analysés : {len(preds)}</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE : SIMULATION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Simulation":
    st.markdown('<div class="page-title"><i class="fa-solid fa-sliders" style="color:#0ea5e9;margin-right:8px;"></i>Analyse & Simulation de scénarios</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Modifiez les paramètres pour observer l\'impact sur la consommation future prédite</div>', unsafe_allow_html=True)

    sc1, sc2 = st.columns([1, 2])

    with sc1:
        st.markdown('<div style="font-size:11px;font-weight:600;color:#8ba4c0;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:12px;">Paramètres</div>', unsafe_allow_html=True)
        sim_solar = st.slider("☀️ Irradiance solaire", 0.0,
                              float(df["solar_irradiance"].max()),
                              value=st.session_state.sim_solar, step=10.0, key="sim_solar")
        sim_motor       = st.toggle("🔧 Moteur actif",       value=st.session_state.sim_motor,       key="sim_motor")
        sim_camera      = st.toggle("📷 Caméra active",      value=st.session_state.sim_camera,      key="sim_camera")
        sim_instruments = st.toggle("🔬 Instruments actifs", value=st.session_state.sim_instruments, key="sim_instruments")

        st.markdown('<br><div style="font-size:10px;color:#3d5770;line-height:1.6;">Modifiez les paramètres pour simuler différents scénarios énergétiques et observer l\'impact sur la consommation future prédite.</div>', unsafe_allow_html=True)

    with sc2:
        if not model_available:
            st.warning("⚠️ Simulation indisponible sans le modèle LSTM.")
        else:
            result = run_simulation(df=df, idx=idx, solar_irradiance=sim_solar,
                                    motor_active=sim_motor, camera_active=sim_camera,
                                    instruments_active=sim_instruments,
                                    model=model, scaler_x=scaler_x, scaler_y=scaler_y)
            if result is None:
                st.error("❌ Erreur simulation.")
            else:
                delta_c = "#10d988" if result.delta_W <= 0 else "#f43f5e"
                pct_str = f"{result.delta_pct:+.1f}%" if result.delta_pct else "N/A"

                r1, r2, r3 = st.columns(3)
                for col_w, fa_icon, label, val, color in [
                    (r1, "fa-wand-magic-sparkles", "Simulation", f"{result.predicted_W:,.0f} W", "#38bdf8"),
                    (r2, "fa-bookmark",            "Référence",  f"{result.reference_W:,.0f} W", "#8ba4c0"),
                    (r3, "fa-scale-balanced",      "Écart",      f"{result.delta_W:+,.0f} W",    delta_c),
                ]:
                    col_w.markdown(f"""
                    <div class="kpi-card" style="--kpi-accent:{color};">
                        <div class="kpi-head">
                            <span class="kpi-icon"><i class="fa-solid {fa_icon}" style="color:{color};"></i></span>
                            <span class="kpi-label">{label}</span>
                        </div>
                        <div class="kpi-value" style="color:{color};font-size:18px;">{val}</div>
                    </div>""", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # ── Messages contextuels selon les paramètres ─────────────────
                sim_msgs = []

                if sim_motor:
                    sim_msgs.append(("fa-gear", "#ef4444", "#ef444418",
                        f"Moteur activé — consommation en forte hausse. Le moteur est le composant le plus énergivore du bateau. Autonomie réduite."))
                else:
                    sim_msgs.append(("fa-gear", "#10b981", "#10b98118",
                        "Moteur désactivé — économie d'énergie maximale. Le bateau est en mode dérive ou ancré."))

                if sim_camera:
                    sim_msgs.append(("fa-camera", "#f59e0b", "#f59e0b18",
                        "Caméra active — consommation modérée ajoutée. La caméra est utilisée pour la surveillance ou la collecte de données visuelles."))
                else:
                    sim_msgs.append(("fa-camera", "#475569", "#47556918",
                        "Caméra désactivée — aucune consommation liée à la vision. Mode économique."))

                if sim_instruments:
                    sim_msgs.append(("fa-satellite-dish", "#3b82f6", "#3b82f618",
                        "Instruments actifs — capteurs et sondes en fonctionnement. Consommation faible mais continue."))
                else:
                    sim_msgs.append(("fa-satellite-dish", "#475569", "#47556918",
                        "Instruments désactivés — aucune mesure en cours. Le bateau navigue sans collecte de données."))

                if sim_solar > 500:
                    sim_msgs.append(("fa-sun", "#f59e0b", "#f59e0b18",
                        f"Bonne irradiance solaire ({sim_solar:.0f}) — les panneaux solaires compensent une partie de la consommation. Batterie préservée."))
                elif sim_solar > 0:
                    sim_msgs.append(("fa-cloud-sun", "#94a3b8", "#94a3b818",
                        f"Irradiance faible ({sim_solar:.0f}) — production solaire insuffisante pour compenser la consommation."))
                else:
                    sim_msgs.append(("fa-moon", "#475569", "#47556918",
                        "Aucune production solaire — nuit ou ciel couvert. La batterie est la seule source d'énergie."))

                # Alerte globale selon le bilan
                if result.delta_W > 1000:
                    sim_msgs.append(("fa-triangle-exclamation", "#ef4444", "#ef444420",
                        f"ATTENTION — Ce scénario consomme {result.delta_W:,.0f} W de plus que la référence. Risque d'épuisement rapide de la batterie."))
                elif result.delta_W < -500:
                    sim_msgs.append(("fa-circle-check", "#10b981", "#10b98118",
                        f"Scénario économique — ce paramétrage consomme {abs(result.delta_W):,.0f} W de moins que la référence. Autonomie prolongée."))
                else:
                    sim_msgs.append(("fa-equals", "#3b82f6", "#3b82f618",
                        "Scénario équilibré — la consommation simulée est proche de la référence réelle."))

                st.markdown("""
                <div style="font-size:0.65rem;color:#334155;text-transform:uppercase;letter-spacing:1.5px;
                            padding:12px 0 8px 0;font-weight:600;">
                    Analyse du scénario simulé
                </div>""", unsafe_allow_html=True)

                for icon, color, bg, text in sim_msgs:
                    st.markdown(f"""
                    <div class="alert-card" style="border-left-color:{color};">
                        <div class="alert-icon" style="background:{bg};">
                            <i class="fa-solid {icon}" style="color:{color};"></i>
                        </div>
                        <div class="alert-text">{text}</div>
                    </div>""", unsafe_allow_html=True)

                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=["Référence réelle", "Simulation"],
                    y=[result.reference_W, result.predicted_W],
                    marker_color=["#10d988", "#0ea5e9"],
                    marker_line_width=0,
                    text=[f"{result.reference_W:,.0f} W", f"{result.predicted_W:,.0f} W"],
                    textposition="outside",
                    textfont=dict(color="#8ba4c0", size=11, family="JetBrains Mono"),
                    width=0.35,
                ))
                fig.update_layout(**LAYOUT, height=280,
                    title=dict(text=f"Comparaison Référence vs Simulation (écart : {pct_str})",
                               font=dict(size=12, color="#8ba4c0")))
                st.plotly_chart(fig, use_container_width=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div class="rl-card">
        <div style="width:44px;height:44px;background:rgba(14,165,233,0.1);border:1px solid rgba(14,165,233,0.2);
                    border-radius:12px;display:flex;align-items:center;justify-content:center;
                    margin:0 auto 12px;font-size:1.2rem;">🧠</div>
        <div style="font-size:11px;font-weight:600;color:#38bdf8;margin-bottom:8px;letter-spacing:0.05em;text-transform:uppercase;">
            Module Reinforcement Learning — Intégration prévue
        </div>
        <div style="color:#3d5770;font-size:11px;max-width:440px;margin:0 auto;line-height:1.7;">
            Un agent RL optimisera automatiquement la gestion énergétique de l'USV
            en s'appuyant sur les prédictions LSTM pour prendre des décisions en temps réel.
        </div>
    </div>
    """, unsafe_allow_html=True)