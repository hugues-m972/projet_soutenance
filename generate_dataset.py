"""
generate_dataset.py
Génère un dataset synthétique réaliste pour l'USV Hydro-OBS-1
sur 6 mois, minute par minute, avec les équipements réels.

Équipements modélisés :
- 2 moteurs DC (propulsion)
- Caméra IP PoE
- Raspberry Pi 5 (calcul embarqué)
- Routeur MikroTik HEX
- Antenne Groove
- 2 moto-pompes
- Girophare
- Cerveau moteur 180°
- Panneaux solaires + batterie
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

# ── Paramètres ────────────────────────────────────────────────────────────────
START_DATE    = datetime(2025, 1, 1, 6, 0)
DURATION_DAYS = 90           # 3 mois (plus rapide à générer)
BATTERY_MAX   = 10000        # Wh
BATTERY_INIT  = 8000         # Wh départ
SOLAR_PEAK    = 1000         # W max irradiance (W/m²)
SOLAR_PANEL_M2 = 2.0         # Surface panneau (m²)
SOLAR_EFFICIENCY = 0.20      # Rendement 20%

# ── Consommation par équipement (W) ──────────────────────────────────────────
POWER = {
    "motor_dc":        (0,   1400),   # (veille, actif) par moteur x2
    "camera_poe":      (2,   22),
    "raspberry_pi5":   (5,   12),
    "router_hex":      (3,   5),
    "antenna_groove":  (2,   7),
    "moto_pump":       (0,   120),    # par pompe x2
    "girophare":       (0,   18),
    "motor_brain":     (2,   28),
}

# ── Phases de mission ─────────────────────────────────────────────────────────
PHASES = ["navigation", "data_collection", "idle", "return"]

def solar_irradiance(hour: float, month: int) -> float:
    """Irradiance solaire selon l'heure et le mois (variation saisonnière)."""
    # Lever/coucher du soleil selon le mois
    sunrise = 6.0 - (month - 6) * 0.15
    sunset  = 18.0 + (month - 6) * 0.15
    if hour < sunrise or hour > sunset:
        return 0.0
    # Courbe en cloche
    mid = (sunrise + sunset) / 2
    sigma = (sunset - sunrise) / 4
    irr = SOLAR_PEAK * np.exp(-0.5 * ((hour - mid) / sigma) ** 2)
    # Variation nuageuse aléatoire
    cloud = np.random.uniform(0.5, 1.0)
    return max(0, irr * cloud)


def generate_mission_sequence(n_minutes: int) -> list:
    """Génère une séquence de phases de mission réaliste."""
    phases = []
    i = 0
    while i < n_minutes:
        phase    = np.random.choice(PHASES, p=[0.25, 0.30, 0.20, 0.25])
        duration = int(np.random.uniform(30, 180))  # 30 à 180 minutes par phase
        phases.extend([phase] * min(duration, n_minutes - i))
        i += duration
    return phases[:n_minutes]


def criticality_from_soc(soc: float) -> str:
    if soc < 20:
        return "high"
    elif soc < 50:
        return "medium"
    return "low"


# ── Génération ────────────────────────────────────────────────────────────────
n_minutes = DURATION_DAYS * 24 * 60
print(f"Génération de {n_minutes:,} points ({DURATION_DAYS} jours)...")

timestamps = [START_DATE + timedelta(minutes=i) for i in range(n_minutes)]
phases     = generate_mission_sequence(n_minutes)

records = []
battery_wh = BATTERY_INIT

for i, (ts, phase) in enumerate(zip(timestamps, phases)):
    hour  = ts.hour + ts.minute / 60
    month = ts.month

    # ── Activation des équipements selon la phase ──────────────────────────
    if phase == "navigation":
        motor_on    = True
        camera_on   = np.random.random() < 0.3
        pump_on     = np.random.random() < 0.4
        girophare_on= True
        rpi_load    = "high"
    elif phase == "data_collection":
        motor_on    = np.random.random() < 0.2
        camera_on   = True
        pump_on     = True
        girophare_on= False
        rpi_load    = "high"
    elif phase == "idle":
        motor_on    = False
        camera_on   = False
        pump_on     = False
        girophare_on= False
        rpi_load    = "low"
    else:  # return
        motor_on    = True
        camera_on   = False
        pump_on     = np.random.random() < 0.2
        girophare_on= True
        rpi_load    = "medium"

    # ── Calcul des puissances ──────────────────────────────────────────────
    # Moteurs DC (x2) avec variation de charge
    motor_load = np.random.uniform(0.6, 1.0) if motor_on else 0
    motor_W    = 2 * POWER["motor_dc"][1] * motor_load if motor_on else 0

    # Caméra IP PoE
    camera_W   = POWER["camera_poe"][1] if camera_on else POWER["camera_poe"][0]

    # Raspberry Pi 5
    rpi_loads  = {"low": 0.4, "medium": 0.7, "high": 1.0}
    rpi_W      = POWER["raspberry_pi5"][1] * rpi_loads[rpi_load]

    # Routeur + Antenne (toujours actifs, légère variation de charge)
    router_W   = POWER["router_hex"][1] * np.random.uniform(0.85, 1.0)
    antenna_W  = POWER["antenna_groove"][1] * np.random.uniform(0.85, 1.0)

    # Moto-pompes (x2)
    pump_W     = 2 * POWER["moto_pump"][1] if pump_on else 0

    # Girophare
    giro_W     = POWER["girophare"][1] if girophare_on else 0

    # Cerveau moteur
    brain_W    = POWER["motor_brain"][1] if motor_on else POWER["motor_brain"][0]

    # Total
    total_W = motor_W + camera_W + rpi_W + router_W + antenna_W + pump_W + giro_W + brain_W
    # Bruit réaliste
    total_W = max(50, total_W + np.random.normal(0, total_W * 0.03))

    # ── Énergie solaire ────────────────────────────────────────────────────
    irr      = solar_irradiance(hour, month)
    solar_W  = irr * SOLAR_PANEL_M2 * SOLAR_EFFICIENCY * np.random.uniform(0.85, 1.0)
    solar_Wh = solar_W / 60  # par minute

    # ── Batterie ───────────────────────────────────────────────────────────
    consumed_Wh = total_W / 60
    battery_wh  = battery_wh + solar_Wh - consumed_Wh
    battery_wh  = np.clip(battery_wh, 0, BATTERY_MAX)

    # Recharge complète si batterie < 10% (simulation retour base)
    if battery_wh < BATTERY_MAX * 0.10:
        battery_wh = BATTERY_MAX * 0.80

    soc     = (battery_wh / BATTERY_MAX) * 100
    voltage = 48.0 + (soc - 50) * 0.04  # tension varie légèrement avec SOC
    current = (total_W - solar_W) / voltage if voltage > 0 else 0

    # ── Features temporelles ───────────────────────────────────────────────
    hour_sin = np.sin(2 * np.pi * ts.hour / 24)
    hour_cos = np.cos(2 * np.pi * ts.hour / 24)

    # ── Priorités selon la phase ───────────────────────────────────────────
    if phase == "navigation":
        motor_prio, camera_prio, pump_prio = 1, 3, 2
    elif phase == "data_collection":
        motor_prio, camera_prio, pump_prio = 3, 1, 2
    elif phase == "idle":
        motor_prio, camera_prio, pump_prio = 3, 3, 3
    else:
        motor_prio, camera_prio, pump_prio = 1, 3, 3

    records.append({
        "datetime":           ts.strftime("%Y-%m-%d %H:%M:%S"),
        "hour":               ts.hour,
        "day_of_week":        ts.weekday(),
        "month":              ts.month,
        "hour_sin":           round(hour_sin, 6),
        "hour_cos":           round(hour_cos, 6),
        # Consommation globale
        "total_power_W":      round(total_W, 2),
        # Par équipement
        "motor_power_W":      round(motor_W, 2),
        "camera_power_W":     round(camera_W, 2),
        "rpi_power_W":        round(rpi_W, 2),
        "router_power_W":     round(router_W, 2),
        "antenna_power_W":    round(antenna_W, 2),
        "pump_power_W":       round(pump_W, 2),
        "girophare_power_W":  round(giro_W, 2),
        "motor_brain_power_W":round(brain_W, 2),
        # Énergie solaire
        "solar_irradiance":   round(irr, 4),
        "solar_power_W":      round(solar_W, 4),
        "solar_energy_Wh":    round(solar_Wh, 6),
        # Batterie
        "battery_energy_Wh":  round(battery_wh, 4),
        "battery_soc":        round(soc, 4),
        "battery_voltage_V":  round(voltage, 2),
        "battery_current_A":  round(current, 4),
        # Mission
        "mission_phase":      phase,
        "criticality":        criticality_from_soc(soc),
        # Activations
        "motor_active":       int(motor_on),
        "camera_active":      int(camera_on),
        "pump_active":        int(pump_on),
        "girophare_active":   int(girophare_on),
        # Priorités
        "motor_priority":     motor_prio,
        "camera_priority":    camera_prio,
        "pump_priority":      pump_prio,
    })

df = pd.DataFrame(records)

# ── Cibles (future_power = consommation à t+1) ────────────────────────────────
df["future_power"]       = df["total_power_W"].shift(-1).ffill()
df["future_battery_soc"] = df["battery_soc"].shift(-1).ffill()

# ── Sauvegarde ────────────────────────────────────────────────────────────────
output = "usv_energy_dataset_v2.csv"
df.to_csv(output, index=False)

print(f"Dataset sauvegardé : {output}")
print(f"Lignes : {len(df):,}")
print(f"Colonnes : {len(df.columns)}")
print()
print("Stats clés :")
print(df[["total_power_W","motor_power_W","solar_power_W","battery_soc"]].describe().round(1).to_string())
print()
print("Phases :")
print(df["mission_phase"].value_counts().to_string())
print()
print("Criticité :")
print(df["criticality"].value_counts().to_string())
