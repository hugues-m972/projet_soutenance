# ui_components.py — Composants UI réutilisables du dashboard

import pandas as pd
import streamlit as st
from config import (
    COLOR_CRITICAL, COLOR_WARNING, COLOR_OK,
    SOC_CRITICAL, SOC_WARNING, MAX_DISPLAY_POINTS,
)

# Couleurs des badges de criticité
_CRITICALITY_COLORS = {
    "low":    ("#00C853", "#000"),
    "medium": ("#FFA500", "#000"),
    "high":   ("#FF4B4B", "#fff"),
}


def soc_color(soc: float) -> str:
    """Retourne la couleur CSS selon le niveau de battery_soc.

    Args:
        soc: Niveau de charge en % (0–100).

    Returns:
        Code couleur hexadécimal.
    """
    if soc < SOC_CRITICAL:
        return COLOR_CRITICAL
    elif soc < SOC_WARNING:
        return COLOR_WARNING
    return COLOR_OK


def render_battery_metric(soc: float) -> None:
    """Affiche la métrique battery_soc avec couleur conditionnelle."""
    color = soc_color(soc)
    st.markdown(
        f"""
        <div style="
            background:{color}22;
            border-left:4px solid {color};
            border-radius:6px;
            padding:12px 16px;
            margin-bottom:8px;
        ">
            <span style="font-size:1.6rem;">🔋</span>
            <span style="font-size:1.1rem; font-weight:600; color:{color};">
                &nbsp;Batterie : {soc:.3f} %
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_phase_badge(phase: str, criticality: str) -> None:
    """Affiche mission_phase et criticality sous forme de badges colorés."""
    bg, fg = _CRITICALITY_COLORS.get(criticality.lower(), ("#888", "#fff"))
    st.markdown(
        f"""
        <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:8px;">
            <span style="
                background:#1E3A5F; color:#90E0EF;
                border-radius:12px; padding:4px 12px; font-size:0.85rem;
            ">🚢 {phase}</span>
            <span style="
                background:{bg}; color:{fg};
                border-radius:12px; padding:4px 12px; font-size:0.85rem;
                font-weight:600;
            ">⚠️ {criticality.upper()}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def downsample(df: pd.DataFrame, max_points: int = MAX_DISPLAY_POINTS) -> pd.DataFrame:
    """Sous-échantillonne le DataFrame si len(df) > max_points.

    Args:
        df: DataFrame à sous-échantillonner.
        max_points: Nombre maximum de points à conserver.

    Returns:
        DataFrame sous-échantillonné ou original si déjà dans les limites.
    """
    if len(df) > max_points:
        step = len(df) // max_points
        return df.iloc[::step].head(max_points).reset_index(drop=True)
    return df
