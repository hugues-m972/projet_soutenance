import numpy as np
import pandas as pd

# Colonnes numériques de base (identiques à l'entraînement)
STATE_FEATURES_NUM = [
    "total_power_W",
    "motor_power_W",
    "camera_power_W",
    "instruments_power_W",
    "solar_power_W",
    "battery_soc",
    "hour_sin",
    "hour_cos",
    "power_derivative",   # diff de total_power_W
]

# Toutes les colonnes catégorielles possibles (issues du dataset complet)
ALL_MISSION_COLS = ["mission_data_collection", "mission_idle",
                    "mission_navigation", "mission_return"]
ALL_CRIT_COLS    = ["crit_high", "crit_low", "crit_medium"]
ALL_CAT_COLS     = sorted(ALL_MISSION_COLS + ALL_CRIT_COLS)

# Liste complète des features dans l'ordre d'entraînement
FEATURE_COLUMNS = STATE_FEATURES_NUM + ALL_CAT_COLS  # 9 + 7 = 16


SEQ_LEN = 64  # lookback utilisé à l'entraînement


def _build_encoded_df(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduit l'encodage fait lors de l'entraînement."""
    df = df.copy()
    df["power_derivative"] = df["total_power_W"].diff().fillna(0)
    mission_dummies     = pd.get_dummies(df["mission_phase"], prefix="mission")
    criticality_dummies = pd.get_dummies(df["criticality"],   prefix="crit")
    df_enc = pd.concat(
        [df.drop(["mission_phase", "criticality"], axis=1),
         mission_dummies, criticality_dummies],
        axis=1,
    )
    # Garantir que toutes les colonnes catégorielles existent
    for col in ALL_CAT_COLS:
        if col not in df_enc.columns:
            df_enc[col] = 0
    return df_enc


def get_feature_columns(df: pd.DataFrame) -> list:
    """Retourne la liste ordonnée des 16 features."""
    return FEATURE_COLUMNS


def prepare_features(df_window: pd.DataFrame, scaler_x) -> np.ndarray:
    """Prépare une séquence de SEQ_LEN pas pour l'inférence LSTM.

    Returns: shape (1, SEQ_LEN, n_features)
    """
    df_enc = _build_encoded_df(df_window)
    feat_cols = get_feature_columns(df_window)
    # S'assurer que toutes les colonnes existent
    for col in feat_cols:
        if col not in df_enc.columns:
            df_enc[col] = 0
    seq = df_enc[feat_cols].values[-SEQ_LEN:].astype(float)
    if len(seq) < SEQ_LEN:
        pad = np.tile(seq[0], (SEQ_LEN - len(seq), 1))
        seq = np.vstack([pad, seq])
    scaled = scaler_x.transform(seq)
    return scaled.reshape(1, SEQ_LEN, -1)


def prepare_simulation_features(
    df_window: pd.DataFrame,
    solar_irradiance: float,
    motor_active: int,
    camera_active: int,
    instruments_active: int,
    scaler_x,
) -> np.ndarray:
    """Features de simulation — modifie le dernier pas de la séquence."""
    df_enc = _build_encoded_df(df_window)
    feat_cols = get_feature_columns(df_window)
    for col in feat_cols:
        if col not in df_enc.columns:
            df_enc[col] = 0
    seq = df_enc[feat_cols].values[-SEQ_LEN:].copy().astype(float)
    if len(seq) < SEQ_LEN:
        pad = np.tile(seq[0], (SEQ_LEN - len(seq), 1))
        seq = np.vstack([pad, seq])
    col_idx = {c: i for i, c in enumerate(feat_cols)}
    # Modifier solar_power_W proportionnellement à l'irradiance simulée
    if "solar_power_W" in col_idx:
        irr = df_window["solar_irradiance"].iloc[-1]
        ratio = (df_window["solar_power_W"].iloc[-1] / irr) if irr != 0 else 0
        seq[-1, col_idx["solar_power_W"]] = solar_irradiance * ratio
    scaled = scaler_x.transform(seq)
    return scaled.reshape(1, SEQ_LEN, -1)
