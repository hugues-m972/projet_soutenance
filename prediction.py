import numpy as np
import pandas as pd
from preprocessing import SEQ_LEN, prepare_features, get_feature_columns


def predict_window(
    df: pd.DataFrame,
    df_window: pd.DataFrame,
    model,
    scaler_x,
    scaler_y,
) -> np.ndarray | None:
    """Calcule les prédictions de future_power sur une fenêtre en batch.

    Le modèle prédit delta_power = future_power - total_power_W.
    On reconstitue future_power = delta_pred + total_power_W.
    """
    try:
        feat_cols = get_feature_columns(df)
        n_features = len(feat_cols)
        X_batch = []

        for idx in df_window.index:
            pos = df.index.get_loc(idx)
            start = max(0, pos - SEQ_LEN + 1)
            seq_df = df.iloc[start: pos + 1]

            # Encodage
            from preprocessing import _build_encoded_df
            seq_enc = _build_encoded_df(seq_df)
            for col in feat_cols:
                if col not in seq_enc.columns:
                    seq_enc[col] = 0
            seq = seq_enc[feat_cols].values.astype(float)

            if len(seq) < SEQ_LEN:
                pad = np.tile(seq[0], (SEQ_LEN - len(seq), 1))
                seq = np.vstack([pad, seq])

            X_batch.append(scaler_x.transform(seq))

        X_batch = np.array(X_batch)                          # (n, SEQ_LEN, n_features)
        delta_scaled = model.predict(X_batch, verbose=0)     # (n, 1)
        delta_pred   = scaler_y.inverse_transform(
            delta_scaled.reshape(len(X_batch), -1)
        ).flatten()

        # future_power = delta + total_power_W courant
        total_power = df_window["total_power_W"].values
        return delta_pred + total_power

    except Exception:
        return None


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calcule MAE et RMSE. Toujours >= 0."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"mae": mae, "rmse": rmse}
