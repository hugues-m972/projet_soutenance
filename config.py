# config.py — Constantes centralisées du Smart Energy Management Dashboard

# ── Chemins des fichiers ──────────────────────────────────────────────────────
DATA_PATH    = "usv_energy_dataset.csv"
MODEL_PATH   = "lstm_power_predictor_final.h5"
SCALER_X_PATH = "scaler_X_final.pkl"
SCALER_Y_PATH = "scaler_y_final.pkl"

# ── Seuils batterie (%) ───────────────────────────────────────────────────────
SOC_CRITICAL = 1    # en dessous → rouge
SOC_WARNING  = 10   # entre 1 et 10 → orange

# ── Couleurs batterie ─────────────────────────────────────────────────────────
COLOR_CRITICAL = "#FF4B4B"   # rouge
COLOR_WARNING  = "#FFA500"   # orange
COLOR_OK       = "#00C853"   # vert

# ── Couleurs des séries graphiques ────────────────────────────────────────────
SERIES_COLORS = {
    "total_power_W":       "#00B4D8",
    "battery_soc":         "#90E0EF",
    "solar_power_W":       "#FFD60A",
    "motor_power_W":       "#F72585",
    "camera_power_W":      "#7209B7",
    "instruments_power_W": "#3A0CA3",
    "other_power_W":       "#4CC9F0",
    "future_power":        "#06D6A0",
    "lstm_pred":           "#FF6B6B",
}

# ── Affichage ─────────────────────────────────────────────────────────────────
MAX_DISPLAY_POINTS = 500   # sous-échantillonnage au-delà de ce seuil

# ── Module RL (futur) ─────────────────────────────────────────────────────────
RL_MODULE_ENABLED = False
