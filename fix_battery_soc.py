"""
fix_battery_soc.py
Simule des cycles de recharge réalistes pour battery_soc.
Quand la batterie atteint 0, elle recharge progressivement jusqu'à 80%,
puis se vide à nouveau selon la consommation.
"""
import pandas as pd
import numpy as np

df = pd.read_csv("usv_energy_dataset.csv")

# Paramètres du cycle
SOC_MAX        = 80.0   # niveau max après recharge (%)
SOC_MIN        = 5.0    # seuil de déclenchement de la recharge (%)
CHARGE_RATE    = 0.5    # % rechargé par minute quand solaire disponible
DISCHARGE_RATE = 0.006  # % déchargé par Watt consommé par minute

soc = df["battery_soc"].iloc[0]  # valeur initiale réelle
charging = False
new_soc = [soc]

for i in range(1, len(df)):
    solar  = df["solar_power_W"].iloc[i]
    power  = df["total_power_W"].iloc[i]

    # Déclenchement recharge si batterie trop basse
    if soc <= SOC_MIN:
        charging = True
    if soc >= SOC_MAX:
        charging = False

    if charging and solar > 0:
        # Recharge solaire
        soc = min(SOC_MAX, soc + CHARGE_RATE)
    else:
        # Décharge selon consommation
        discharge = power * DISCHARGE_RATE / 1000
        soc = max(0.0, soc - discharge)

    new_soc.append(round(soc, 3))

df["battery_soc"] = new_soc
df.to_csv("usv_energy_dataset.csv", index=False)
print(f"Done. Min SOC: {min(new_soc):.1f}%  Max SOC: {max(new_soc):.1f}%")
print(f"Cycles de recharge simulés : {sum(1 for s in new_soc if s <= SOC_MIN)}")
