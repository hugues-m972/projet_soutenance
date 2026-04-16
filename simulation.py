from dataclasses import dataclass
import numpy as np
import pandas as pd
from preprocessing import SEQ_LEN, prepare_simulation_features


@dataclass
class SimulationResult:
    predicted_W: float
    reference_W: float
    delta_W: float
    delta_pct: float | None


def run_simulation(
    df: pd.DataFrame,
    idx: int,
    solar_irradiance: float,
    motor_active: bool,
    camera_active: bool,
    instruments_active: bool,
    model,
    scaler_x,
    scaler_y,
) -> SimulationResult | None:
    """Lance une inférence LSTM avec les paramètres simulés.
    Le modèle prédit delta_power → future_power = delta + total_power_W.
    """
    try:
        start  = max(0, idx - SEQ_LEN + 1)
        seq_df = df.iloc[start: idx + 1]

        x = prepare_simulation_features(
            seq_df, solar_irradiance,
            int(motor_active), int(camera_active), int(instruments_active),
            scaler_x,
        )
        delta_scaled = model.predict(x, verbose=0)
        delta_pred   = float(
            scaler_y.inverse_transform(delta_scaled.reshape(1, -1)).flatten()[0]
        )
        total_power_W = float(df.iloc[idx]["total_power_W"])
        predicted_W   = delta_pred + total_power_W
        reference_W   = float(df.iloc[idx]["future_power"])
        delta_W       = predicted_W - reference_W
        delta_pct     = (delta_W / reference_W * 100) if reference_W != 0 else None

        return SimulationResult(
            predicted_W=predicted_W,
            reference_W=reference_W,
            delta_W=delta_W,
            delta_pct=delta_pct,
        )
    except Exception:
        return None
