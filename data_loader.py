# data_loader.py — Chargement et cache des ressources du dashboard

import pickle
import streamlit as st
import pandas as pd


@st.cache_data
def load_dataset(path: str) -> pd.DataFrame | None:
    """Charge le CSV, parse la colonne datetime en UTC.
    Retourne None si le fichier est introuvable ou invalide."""
    try:
        df = pd.read_csv(path)
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        return df
    except FileNotFoundError:
        return None
    except Exception:
        return None


@st.cache_resource
def load_lstm_model(path: str):
    """Charge le modèle LSTM depuis un fichier .h5.
    Retourne (model, None) ou (None, error_message)."""
    try:
        from tensorflow import keras
        m = keras.models.load_model(path)
        return m, None
    except Exception as e:
        return None, str(e)


@st.cache_resource
def load_scalers(path_x: str, path_y: str) -> tuple:
    """Charge les deux scalers scikit-learn (format joblib).
    Retourne (None, None) si l'un des fichiers est introuvable."""
    try:
        import joblib
        scaler_x = joblib.load(path_x)
        scaler_y = joblib.load(path_y)
        return scaler_x, scaler_y
    except FileNotFoundError:
        return None, None
    except Exception:
        return None, None
