"""
EDA complet — USV Hydro-OBS-1
Dataset : usv_energy_dataset_v2.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib.patches import Patch

# ── Style ─────────────────────────────────────────────────────────────────────
plt.style.use("dark_background")
COLORS = {
    "motor":      "#f72585",
    "camera":     "#7209b7",
    "rpi":        "#3a0ca3",
    "router":     "#4361ee",
    "antenna":    "#4cc9f0",
    "pump":       "#06d6a0",
    "girophare":  "#ffd60a",
    "brain":      "#ff6b6b",
    "solar":      "#ffd60a",
    "battery":    "#00ff88",
    "total":      "#00b4d8",
}

df = pd.read_csv("usv_energy_dataset_v2.csv", parse_dates=["datetime"])
print(f"Dataset chargé : {len(df):,} lignes x {len(df.columns)} colonnes")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Vue d'ensemble du dataset
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(3, 1, figsize=(16, 10))
fig.suptitle("EDA — USV Hydro-OBS-1 | Vue d'ensemble temporelle", fontsize=14, fontweight="bold", color="#00b4d8")

# Sous-échantillonnage pour la visualisation
df_plot = df.iloc[::60]  # 1 point par heure

axes[0].plot(df_plot["datetime"], df_plot["total_power_W"], color=COLORS["total"], lw=0.8, label="Consommation totale")
axes[0].fill_between(df_plot["datetime"], df_plot["total_power_W"], alpha=0.15, color=COLORS["total"])
axes[0].set_ylabel("Puissance (W)", color="#94a3b8")
axes[0].set_title("Consommation totale sur 90 jours", color="#94a3b8", fontsize=10)
axes[0].legend(loc="upper right", fontsize=8)

axes[1].plot(df_plot["datetime"], df_plot["battery_soc"], color=COLORS["battery"], lw=0.8, label="Batterie SOC")
axes[1].axhline(y=20, color="#ef4444", lw=0.8, ls="--", label="Seuil critique 20%")
axes[1].axhline(y=50, color="#f59e0b", lw=0.8, ls="--", label="Seuil attention 50%")
axes[1].fill_between(df_plot["datetime"], df_plot["battery_soc"], alpha=0.15, color=COLORS["battery"])
axes[1].set_ylabel("SOC (%)", color="#94a3b8")
axes[1].set_title("Niveau de batterie (SOC)", color="#94a3b8", fontsize=10)
axes[1].legend(loc="upper right", fontsize=8)

axes[2].plot(df_plot["datetime"], df_plot["solar_power_W"], color=COLORS["solar"], lw=0.8, label="Production solaire")
axes[2].fill_between(df_plot["datetime"], df_plot["solar_power_W"], alpha=0.15, color=COLORS["solar"])
axes[2].set_ylabel("Puissance (W)", color="#94a3b8")
axes[2].set_title("Production solaire", color="#94a3b8", fontsize=10)
axes[2].legend(loc="upper right", fontsize=8)

for ax in axes:
    ax.tick_params(colors="#64748b", labelsize=8)
    ax.spines["bottom"].set_color("#1e3a5f")
    ax.spines["left"].set_color("#1e3a5f")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_facecolor("#0d1f35")

plt.tight_layout()
plt.savefig("eda_fig1_overview.png", dpi=150, bbox_inches="tight", facecolor="#080f1a")
plt.close()
print("Figure 1 sauvegardée : eda_fig1_overview.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Distribution des consommations par équipement
# ═══════════════════════════════════════════════════════════════════════════════
equip_cols = ["motor_power_W", "camera_power_W", "rpi_power_W",
              "router_power_W", "antenna_power_W", "pump_power_W",
              "girophare_power_W", "motor_brain_power_W"]
equip_labels = ["Moteurs DC", "Caméra IP PoE", "Raspberry Pi 5",
                "Routeur HEX", "Antenne Groove", "Moto-pompes",
                "Girophare", "Cerveau moteur"]
equip_colors = [COLORS["motor"], COLORS["camera"], COLORS["rpi"],
                COLORS["router"], COLORS["antenna"], COLORS["pump"],
                COLORS["girophare"], COLORS["brain"]]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle("EDA — Distribution de la consommation par équipement", fontsize=14, fontweight="bold", color="#00b4d8")

for i, (col, label, color) in enumerate(zip(equip_cols, equip_labels, equip_colors)):
    ax = axes[i // 4][i % 4]
    data = df[col][df[col] > 0]  # Exclure les valeurs nulles (équipement éteint)
    if len(data) > 0:
        ax.hist(data, bins=40, color=color, alpha=0.8, edgecolor="none")
        ax.axvline(data.mean(), color="white", lw=1.5, ls="--", label=f"Moy: {data.mean():.0f}W")
        ax.legend(fontsize=7)
    ax.set_title(label, color=color, fontsize=9, fontweight="bold")
    ax.set_xlabel("Puissance (W)", color="#64748b", fontsize=7)
    ax.set_ylabel("Fréquence", color="#64748b", fontsize=7)
    ax.tick_params(colors="#64748b", labelsize=7)
    ax.set_facecolor("#0d1f35")
    for spine in ax.spines.values():
        spine.set_color("#1e3a5f")

plt.tight_layout()
plt.savefig("eda_fig2_distributions.png", dpi=150, bbox_inches="tight", facecolor="#080f1a")
plt.close()
print("Figure 2 sauvegardée : eda_fig2_distributions.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Part de chaque équipement dans la consommation totale
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("EDA — Répartition énergétique par équipement", fontsize=14, fontweight="bold", color="#00b4d8")

# Pie chart
means = [df[col].mean() for col in equip_cols]
total_mean = sum(means)
pcts = [m / total_mean * 100 for m in means]

wedges, texts, autotexts = axes[0].pie(
    means, labels=equip_labels, colors=equip_colors,
    autopct="%1.1f%%", startangle=90,
    textprops={"color": "#94a3b8", "fontsize": 8},
    wedgeprops={"edgecolor": "#080f1a", "linewidth": 2},
)
for at in autotexts:
    at.set_fontsize(7)
    at.set_color("white")
axes[0].set_title("Consommation moyenne par équipement", color="#94a3b8", fontsize=10)
axes[0].set_facecolor("#0d1f35")

# Bar chart par phase de mission
phase_means = df.groupby("mission_phase")[equip_cols].mean()
phase_means.columns = equip_labels
phase_means.plot(kind="bar", ax=axes[1], color=equip_colors, edgecolor="none", width=0.7)
axes[1].set_title("Consommation moyenne par phase de mission", color="#94a3b8", fontsize=10)
axes[1].set_xlabel("Phase de mission", color="#64748b", fontsize=9)
axes[1].set_ylabel("Puissance moyenne (W)", color="#64748b", fontsize=9)
axes[1].tick_params(colors="#64748b", labelsize=8, axis="x", rotation=15)
axes[1].tick_params(colors="#64748b", labelsize=8, axis="y")
axes[1].legend(fontsize=7, loc="upper right", ncol=2)
axes[1].set_facecolor("#0d1f35")
for spine in axes[1].spines.values():
    spine.set_color("#1e3a5f")

plt.tight_layout()
plt.savefig("eda_fig3_repartition.png", dpi=150, bbox_inches="tight", facecolor="#080f1a")
plt.close()
print("Figure 3 sauvegardée : eda_fig3_repartition.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Profil journalier moyen
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle("EDA — Profil journalier moyen (par heure)", fontsize=14, fontweight="bold", color="#00b4d8")

hourly = df.groupby("hour").agg({
    "total_power_W": "mean",
    "solar_power_W": "mean",
    "battery_soc":   "mean",
    "motor_power_W": "mean",
    "pump_power_W":  "mean",
    "camera_power_W":"mean",
}).reset_index()

hours = hourly["hour"]

# Consommation vs solaire
axes[0,0].plot(hours, hourly["total_power_W"], color=COLORS["total"], lw=2, label="Consommation totale")
axes[0,0].plot(hours, hourly["solar_power_W"], color=COLORS["solar"], lw=2, label="Production solaire")
axes[0,0].fill_between(hours, hourly["solar_power_W"], alpha=0.2, color=COLORS["solar"])
axes[0,0].set_title("Consommation vs Production solaire", color="#94a3b8", fontsize=9)
axes[0,0].legend(fontsize=8)

# SOC moyen par heure
axes[0,1].plot(hours, hourly["battery_soc"], color=COLORS["battery"], lw=2)
axes[0,1].fill_between(hours, hourly["battery_soc"], alpha=0.2, color=COLORS["battery"])
axes[0,1].axhline(y=20, color="#ef4444", lw=1, ls="--")
axes[0,1].axhline(y=50, color="#f59e0b", lw=1, ls="--")
axes[0,1].set_title("SOC moyen par heure", color="#94a3b8", fontsize=9)

# Moteurs et pompes
axes[1,0].plot(hours, hourly["motor_power_W"], color=COLORS["motor"], lw=2, label="Moteurs DC")
axes[1,0].plot(hours, hourly["pump_power_W"],  color=COLORS["pump"],  lw=2, label="Moto-pompes")
axes[1,0].set_title("Propulsion & Pompes par heure", color="#94a3b8", fontsize=9)
axes[1,0].legend(fontsize=8)

# Phases par heure
phase_hour = df.groupby(["hour", "mission_phase"]).size().unstack(fill_value=0)
phase_colors_map = {"navigation": "#f72585", "data_collection": "#4cc9f0",
                    "idle": "#94a3b8", "return": "#ffd60a"}
for phase in phase_hour.columns:
    axes[1,1].plot(phase_hour.index, phase_hour[phase],
                   color=phase_colors_map.get(phase, "#888"), lw=2, label=phase)
axes[1,1].set_title("Fréquence des phases par heure", color="#94a3b8", fontsize=9)
axes[1,1].legend(fontsize=8)

for ax in axes.flat:
    ax.set_xlabel("Heure", color="#64748b", fontsize=8)
    ax.tick_params(colors="#64748b", labelsize=8)
    ax.set_facecolor("#0d1f35")
    for spine in ax.spines.values():
        spine.set_color("#1e3a5f")

plt.tight_layout()
plt.savefig("eda_fig4_daily_profile.png", dpi=150, bbox_inches="tight", facecolor="#080f1a")
plt.close()
print("Figure 4 sauvegardée : eda_fig4_daily_profile.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Matrice de corrélation
# ═══════════════════════════════════════════════════════════════════════════════
corr_cols = ["total_power_W", "motor_power_W", "camera_power_W", "rpi_power_W",
             "pump_power_W", "solar_power_W", "battery_soc", "future_power",
             "motor_active", "camera_active", "pump_active"]

corr = df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(12, 9))
fig.suptitle("EDA — Matrice de corrélation entre variables", fontsize=14, fontweight="bold", color="#00b4d8")

mask = np.zeros_like(corr, dtype=bool)
mask[np.triu_indices_from(mask)] = True

sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, ax=ax, linewidths=0.5, linecolor="#0d1f35",
            annot_kws={"size": 8},
            cbar_kws={"shrink": 0.8})
ax.set_facecolor("#0d1f35")
ax.tick_params(colors="#94a3b8", labelsize=8)

plt.tight_layout()
plt.savefig("eda_fig5_correlation.png", dpi=150, bbox_inches="tight", facecolor="#080f1a")
plt.close()
print("Figure 5 sauvegardée : eda_fig5_correlation.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 6 — Analyse de la criticité et des alertes
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("EDA — Analyse de la criticité énergétique", fontsize=14, fontweight="bold", color="#00b4d8")

# Distribution criticité
crit_counts = df["criticality"].value_counts()
crit_colors_list = [{"high": "#ef4444", "medium": "#f59e0b", "low": "#10b981"}[c] for c in crit_counts.index]
axes[0].bar(crit_counts.index, crit_counts.values, color=crit_colors_list, edgecolor="none")
axes[0].set_title("Distribution de la criticité", color="#94a3b8", fontsize=9)
axes[0].set_ylabel("Nombre d'occurrences", color="#64748b", fontsize=8)
for i, (v, c) in enumerate(zip(crit_counts.values, crit_counts.index)):
    axes[0].text(i, v + 200, f"{v/len(df)*100:.1f}%", ha="center", color="white", fontsize=8)

# SOC par phase
phase_soc = df.groupby("mission_phase")["battery_soc"].agg(["mean", "min", "max"])
x = range(len(phase_soc))
axes[1].bar(x, phase_soc["mean"], color=COLORS["battery"], alpha=0.8, label="Moyenne")
axes[1].errorbar(x, phase_soc["mean"],
                 yerr=[phase_soc["mean"] - phase_soc["min"], phase_soc["max"] - phase_soc["mean"]],
                 fmt="none", color="white", capsize=4, lw=1)
axes[1].set_xticks(x)
axes[1].set_xticklabels(phase_soc.index, rotation=15, fontsize=8)
axes[1].set_title("SOC moyen par phase de mission", color="#94a3b8", fontsize=9)
axes[1].set_ylabel("SOC (%)", color="#64748b", fontsize=8)
axes[1].axhline(y=20, color="#ef4444", lw=1, ls="--", label="Critique 20%")
axes[1].legend(fontsize=7)

# Bilan énergétique (solaire - consommation)
df["bilan_W"] = df["solar_power_W"] - df["total_power_W"]
bilan_pos = (df["bilan_W"] > 0).sum()
bilan_neg = (df["bilan_W"] <= 0).sum()
axes[2].bar(["Surplus solaire\n(recharge)", "Déficit\n(décharge batterie)"],
            [bilan_pos, bilan_neg],
            color=["#10b981", "#ef4444"], edgecolor="none")
axes[2].set_title("Bilan énergétique global", color="#94a3b8", fontsize=9)
axes[2].set_ylabel("Nombre de minutes", color="#64748b", fontsize=8)
for i, v in enumerate([bilan_pos, bilan_neg]):
    axes[2].text(i, v + 500, f"{v/len(df)*100:.1f}%", ha="center", color="white", fontsize=9)

for ax in axes:
    ax.tick_params(colors="#64748b", labelsize=8)
    ax.set_facecolor("#0d1f35")
    for spine in ax.spines.values():
        spine.set_color("#1e3a5f")

plt.tight_layout()
plt.savefig("eda_fig6_criticality.png", dpi=150, bbox_inches="tight", facecolor="#080f1a")
plt.close()
print("Figure 6 sauvegardée : eda_fig6_criticality.png")

# ═══════════════════════════════════════════════════════════════════════════════
# RAPPORT TEXTUEL
# ═══════════════════════════════════════════════════════════════════════════════
print()
print("=" * 60)
print("RAPPORT EDA — USV Hydro-OBS-1")
print("=" * 60)
print(f"Période : {df['datetime'].iloc[0]} → {df['datetime'].iloc[-1]}")
print(f"Points  : {len(df):,} (1 mesure/minute)")
print(f"Colonnes: {len(df.columns)}")
print(f"Valeurs manquantes : {df.isnull().sum().sum()}")
print()
print("--- CONSOMMATION ---")
print(f"Moyenne totale    : {df['total_power_W'].mean():.0f} W")
print(f"Max               : {df['total_power_W'].max():.0f} W")
print(f"Min               : {df['total_power_W'].min():.0f} W")
print(f"Moteurs DC        : {df['motor_power_W'].mean():.0f} W moy ({df['motor_power_W'].mean()/df['total_power_W'].mean()*100:.1f}%)")
print(f"Moto-pompes       : {df['pump_power_W'].mean():.0f} W moy ({df['pump_power_W'].mean()/df['total_power_W'].mean()*100:.1f}%)")
print()
print("--- BATTERIE ---")
print(f"SOC moyen         : {df['battery_soc'].mean():.1f}%")
print(f"Temps SOC < 20%   : {(df['battery_soc'] < 20).sum()/len(df)*100:.1f}% du temps")
print(f"Temps SOC > 50%   : {(df['battery_soc'] > 50).sum()/len(df)*100:.1f}% du temps")
print()
print("--- SOLAIRE ---")
print(f"Production moy    : {df['solar_power_W'].mean():.1f} W")
print(f"Temps production  : {(df['solar_power_W'] > 0).sum()/len(df)*100:.1f}% du temps (jour)")
print(f"Bilan positif     : {(df['bilan_W'] > 0).sum()/len(df)*100:.1f}% du temps")
print()
print("--- PHASES ---")
for phase, count in df['mission_phase'].value_counts().items():
    print(f"  {phase:20s}: {count:6,} min ({count/len(df)*100:.1f}%)")
print()
print("--- CRITICITE ---")
for crit, count in df['criticality'].value_counts().items():
    print(f"  {crit:10s}: {count:6,} ({count/len(df)*100:.1f}%)")
print()
print("Toutes les figures EDA ont été sauvegardées.")
