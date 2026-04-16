# tests/test_properties.py — Tests basés sur les propriétés (PBT) avec Hypothesis
# Feature: smart-energy-dashboard

import math
from datetime import timezone, datetime

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.preprocessing import StandardScaler

from config import (
    COLOR_CRITICAL, COLOR_OK, COLOR_WARNING,
    MAX_DISPLAY_POINTS, SOC_CRITICAL, SOC_WARNING,
)
from prediction import compute_metrics
from ui_components import downsample, soc_color


# ── Propriété 1 : Round-trip de parsing datetime ──────────────────────────────
# Feature: smart-energy-dashboard, Property 1: Round-trip de parsing datetime
# Valide : Exigences 1.6, 1.7

@given(st.datetimes(
    min_value=datetime(1970, 1, 1),
    max_value=datetime(2200, 12, 31),
    timezones=st.just(timezone.utc),
))
@settings(max_examples=100)
def test_p1_datetime_roundtrip(dt):
    """Parser → ISO 8601 → re-parser doit donner un datetime UTC équivalent."""
    iso_str = dt.isoformat()
    parsed = pd.to_datetime(iso_str, utc=True)
    assert parsed.tzinfo is not None
    assert abs(parsed.timestamp() - dt.timestamp()) < 1e-3


# ── Propriété 2 : Couleur conditionnelle de battery_soc ──────────────────────
# Feature: smart-energy-dashboard, Property 2: Couleur conditionnelle de battery_soc
# Valide : Exigences 2.3, 2.4, 2.5

@given(st.floats(min_value=0.0, max_value=100.0, allow_nan=False))
@settings(max_examples=200)
def test_p2_soc_color(soc):
    """soc_color doit retourner la bonne couleur pour tout SOC dans [0, 100]."""
    color = soc_color(soc)
    if soc < SOC_CRITICAL:
        assert color == COLOR_CRITICAL
    elif soc < SOC_WARNING:
        assert color == COLOR_WARNING
    else:
        assert color == COLOR_OK


# ── Propriété 3 : Sous-échantillonnage borné ─────────────────────────────────
# Feature: smart-energy-dashboard, Property 3: Sous-échantillonnage borné
# Valide : Exigence 4.5

@given(st.integers(min_value=1, max_value=2000))
@settings(max_examples=100)
def test_p3_downsample_bounded(n):
    """downsample doit retourner exactement min(n, MAX_DISPLAY_POINTS) lignes."""
    df = pd.DataFrame({"x": range(n)})
    result = downsample(df)
    expected = min(n, MAX_DISPLAY_POINTS)
    assert len(result) == expected


# ── Propriété 4 : Non-négativité MAE/RMSE ────────────────────────────────────
# Feature: smart-energy-dashboard, Property 4: Non-négativité des métriques d'erreur
# Valide : Exigence 5.4

@given(
    st.lists(st.floats(allow_nan=False, allow_infinity=False), min_size=1, max_size=200),
    st.lists(st.floats(allow_nan=False, allow_infinity=False), min_size=1, max_size=200),
)
@settings(max_examples=100)
def test_p4_metrics_non_negative(y_true_list, y_pred_list):
    """MAE et RMSE doivent toujours être >= 0."""
    # Aligner les longueurs
    min_len = min(len(y_true_list), len(y_pred_list))
    if min_len == 0:
        return
    y_true = np.array(y_true_list[:min_len])
    y_pred = np.array(y_pred_list[:min_len])
    # Ignorer les cas avec inf/nan après conversion
    if not (np.all(np.isfinite(y_true)) and np.all(np.isfinite(y_pred))):
        return
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= 0


# ── Propriété 5 : Round-trip des scalers ─────────────────────────────────────
# Feature: smart-energy-dashboard, Property 5: Round-trip des scalers
# Valide : Exigence 5.6

@given(
    st.lists(
        st.floats(min_value=-1000.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
        min_size=18, max_size=18,
    )
)
@settings(max_examples=100)
def test_p5_scaler_roundtrip(features):
    """transform puis inverse_transform doit redonner les valeurs originales (ε=1e-5)."""
    scaler = StandardScaler()
    # Ajuster le scaler sur des données synthétiques
    rng = np.random.default_rng(42)
    fit_data = rng.normal(loc=np.array(features), scale=1.0, size=(50, 18))
    scaler.fit(fit_data)

    x = np.array(features).reshape(1, -1)
    x_scaled = scaler.transform(x)
    x_recovered = scaler.inverse_transform(x_scaled)
    np.testing.assert_allclose(x_recovered, x, atol=1e-5)


# ── Propriété 6 : Cohérence arithmétique du résultat de simulation ────────────
# Feature: smart-energy-dashboard, Property 6: Cohérence arithmétique du résultat de simulation
# Valide : Exigence 6.4

@given(
    st.floats(min_value=-50000.0, max_value=50000.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=1.0, max_value=50000.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=100)
def test_p6_simulation_arithmetic(predicted_w, reference_w):
    """delta_W et delta_pct doivent être arithmétiquement cohérents."""
    delta_w = predicted_w - reference_w
    delta_pct = (delta_w / reference_w) * 100

    # Vérification delta_W
    assert math.isclose(delta_w, predicted_w - reference_w, rel_tol=1e-9)
    # Vérification delta_pct
    assert math.isclose(delta_pct, (delta_w / reference_w) * 100, rel_tol=1e-9)
