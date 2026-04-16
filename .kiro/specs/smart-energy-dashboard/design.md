# Document de Design Technique — Smart Energy Management Dashboard

## Vue d'ensemble

Le Smart Energy Management Dashboard est une application Streamlit mono-fichier principal (`app.py`) organisée en modules Python séparés. Elle charge un dataset CSV historique, un modèle LSTM pré-entraîné et ses scalers, puis expose une interface interactive permettant de visualiser l'état énergétique d'un USV, de comparer les prédictions LSTM aux valeurs réelles et de simuler des scénarios paramétrables.

L'application fonctionne entièrement hors-ligne, sans connexion réseau, en s'appuyant uniquement sur les fichiers locaux du projet.

---

## Architecture

### Structure des fichiers

```
smart-energy-dashboard/
├── app.py                    # Point d'entrée Streamlit — layout principal
├── data_loader.py            # Chargement et cache du dataset, modèle, scalers
├── preprocessing.py          # Préparation des features pour l'inférence LSTM
├── prediction.py             # Inférence LSTM, calcul MAE/RMSE
├── simulation.py             # Logique de simulation de scénarios
├── ui_components.py          # Composants UI réutilisables (métriques colorées, badges)
├── config.py                 # Constantes (chemins de fichiers, seuils batterie, couleurs)
├── usv_energy_dataset.csv    # Dataset historique
├── lstm_power_predictor_final.h5
├── scaler_X_final.pkl
├── scaler_y_final.pkl
└── requirements.txt
```

### Flux de données global

```mermaid
flowchart TD
    A[Démarrage app.py] --> B[data_loader.py\nChargement CSV + modèle + scalers\ncache Streamlit]
    B --> C{Ressources OK ?}
    C -- Non --> D[Affichage erreur / avertissement\nDésactivation section LSTM]
    C -- Oui --> E[app.py\nSlider temporel → index sélectionné]
    E --> F[preprocessing.py\nExtraction features → normalisation scaler_X]
    F --> G[prediction.py\nInférence LSTM → dénormalisation scaler_y]
    G --> H[app.py\nMise à jour métriques + graphiques Plotly]
    E --> I[simulation.py\nRemplacement paramètres → inférence LSTM]
    I --> H
```

### Décisions d'architecture

- **Mono-page Streamlit** : toute la navigation se fait via le scroll et les sections, sans `st.tabs` complexes, pour maximiser la lisibilité lors d'une présentation.
- **Modules séparés** : chaque responsabilité (chargement, preprocessing, prédiction, simulation, UI) est isolée dans son propre fichier pour la maintenabilité.
- **Cache Streamlit** : `@st.cache_resource` pour le modèle et les scalers (objets non-sérialisables), `@st.cache_data` pour le DataFrame.
- **Espace RL réservé** : un composant `st.info()` conditionnel dans `app.py` matérialise le futur module RL sans code fonctionnel.

---

## Composants et Interfaces

### `config.py`

Centralise toutes les constantes pour éviter les valeurs magiques dispersées.

```python
# Chemins
DATA_PATH = "usv_energy_dataset.csv"
MODEL_PATH = "lstm_power_predictor_final.h5"
SCALER_X_PATH = "scaler_X_final.pkl"
SCALER_Y_PATH = "scaler_y_final.pkl"

# Seuils batterie (%)
SOC_CRITICAL = 20
SOC_WARNING = 50

# Couleurs batterie
COLOR_CRITICAL = "#FF4B4B"   # rouge
COLOR_WARNING  = "#FFA500"   # orange
COLOR_OK       = "#00C853"   # vert

# Couleurs séries graphiques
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

# Sous-échantillonnage
MAX_DISPLAY_POINTS = 500

# RL Module
RL_MODULE_ENABLED = False
```

### `data_loader.py`

```python
@st.cache_data
def load_dataset(path: str) -> pd.DataFrame:
    """Charge le CSV, parse datetime en UTC, retourne le DataFrame."""

@st.cache_resource
def load_model(path: str) -> keras.Model | None:
    """Charge le modèle LSTM. Retourne None si introuvable."""

@st.cache_resource
def load_scalers(path_x: str, path_y: str) -> tuple[StandardScaler, StandardScaler] | tuple[None, None]:
    """Charge les deux scalers. Retourne (None, None) si introuvable."""
```

**Contrat** : toutes les fonctions retournent `None` (ou `(None, None)`) en cas d'erreur, sans lever d'exception vers l'appelant. Les messages d'erreur sont affichés dans `app.py`.

### `preprocessing.py`

```python
FEATURE_COLUMNS = [
    "hour", "day_of_week", "month", "hour_sin", "hour_cos",
    "total_power_W", "motor_power_W", "camera_power_W",
    "instruments_power_W", "other_power_W", "solar_irradiance",
    "solar_power_W", "battery_soc", "battery_voltage_V",
    "battery_current_A", "motor_active", "camera_active", "instruments_active",
]

def prepare_features(row: pd.Series, scaler_X: StandardScaler) -> np.ndarray:
    """Extrait et normalise les features d'une ligne du dataset.
    Retourne un tableau de shape (1, 1, n_features) pour le LSTM."""

def prepare_simulation_features(
    base_row: pd.Series,
    solar_irradiance: float,
    motor_active: int,
    camera_active: int,
    instruments_active: int,
    scaler_X: StandardScaler,
) -> np.ndarray:
    """Construit les features de simulation en remplaçant les paramètres modifiés."""
```

### `prediction.py`

```python
def predict_window(
    df_window: pd.DataFrame,
    model: keras.Model,
    scaler_X: StandardScaler,
    scaler_y: StandardScaler,
) -> np.ndarray:
    """Calcule les prédictions LSTM sur une fenêtre de données.
    Retourne un tableau 1D de valeurs en Watts."""

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcule MAE et RMSE. Retourne {"mae": float, "rmse": float}."""
```

### `simulation.py`

```python
def run_simulation(
    base_row: pd.Series,
    solar_irradiance: float,
    motor_active: bool,
    camera_active: bool,
    instruments_active: bool,
    model: keras.Model,
    scaler_X: StandardScaler,
    scaler_y: StandardScaler,
) -> dict[str, float]:
    """Lance une inférence LSTM avec les paramètres simulés.
    Retourne {"predicted_W": float, "delta_W": float, "delta_pct": float}."""
```

### `ui_components.py`

```python
def soc_color(soc: float) -> str:
    """Retourne la couleur CSS selon le niveau de battery_soc."""

def render_battery_metric(soc: float, container) -> None:
    """Affiche la métrique battery_soc avec couleur conditionnelle via st.markdown."""

def render_phase_badge(phase: str, criticality: str) -> None:
    """Affiche mission_phase et criticality sous forme de badges colorés."""

def downsample(df: pd.DataFrame, max_points: int = MAX_DISPLAY_POINTS) -> pd.DataFrame:
    """Sous-échantillonne le DataFrame si len > max_points."""
```

### `app.py` — Layout principal

```
┌─────────────────────────────────────────────────────────────┐
│  🚢 Smart Energy Management Dashboard                        │
├──────────────────────────────┬──────────────────────────────┤
│  ⚡ Métriques principales    │  🔋 Batterie (couleur SOC)   │
│  total_power_W | solar_power │  mission_phase | criticality │
├──────────────────────────────┴──────────────────────────────┤
│  🕐 Slider temporel  [====●========================]        │
│     Horodatage : 2006-12-16 17:24 UTC                       │
├─────────────────────────────────────────────────────────────┤
│  📈 Évolution temporelle                                     │
│  [total_power_W]  [battery_soc]  [solar_power_W]            │
│  [Décomposition sous-systèmes]                              │
├─────────────────────────────────────────────────────────────┤
│  🤖 Prédiction Intelligente (LSTM)                          │
│  [Graphique réel vs prédit]  MAE: X W  RMSE: Y W            │
├─────────────────────────────────────────────────────────────┤
│  🔬 Analyse & Simulation                                     │
│  Sliders: solar_irradiance, motor/camera/instruments        │
│  [Résultat simulation]  Δ = X W (Y %)                       │
├─────────────────────────────────────────────────────────────┤
│  🤖 Module RL — Intégration prévue                          │
└─────────────────────────────────────────────────────────────┘
```

---

## Modèles de données

### DataFrame principal (`df`)

| Colonne | Type Python | Description |
|---|---|---|
| `datetime` | `datetime64[ns, UTC]` | Horodatage UTC parsé |
| `hour`, `day_of_week`, `month` | `int64` | Features temporelles |
| `hour_sin`, `hour_cos` | `float64` | Encodage cyclique de l'heure |
| `total_power_W` | `float64` | Consommation totale (W) |
| `motor_power_W`, `camera_power_W`, `instruments_power_W`, `other_power_W` | `float64` | Consommation par sous-système (W) |
| `solar_irradiance` | `float64` | Irradiance solaire |
| `solar_power_W` | `float64` | Production solaire (W) |
| `battery_soc` | `float64` | État de charge batterie (%) |
| `battery_voltage_V`, `battery_current_A` | `float64` | Paramètres batterie |
| `mission_phase` | `str` | Phase de mission |
| `criticality` | `str` | Niveau de criticité |
| `motor_active`, `camera_active`, `instruments_active` | `int64` | Activation sous-systèmes (0/1) |
| `future_power` | `float64` | Consommation future réelle (W) |
| `future_battery_soc` | `float64` | SOC futur réel (%) |

### Résultat de prédiction

```python
@dataclass
class PredictionResult:
    predictions: np.ndarray   # shape (n,) — valeurs en Watts
    mae: float
    rmse: float
```

### Résultat de simulation

```python
@dataclass
class SimulationResult:
    predicted_W: float    # consommation prédite avec paramètres simulés
    reference_W: float    # consommation réelle de référence
    delta_W: float        # différence absolue
    delta_pct: float      # différence relative (%)
```

### État de session Streamlit

```python
# Variables gérées dans st.session_state
{
    "slider_index": int,          # index courant dans le DataFrame
    "sim_solar": float,           # irradiance simulée
    "sim_motor": bool,
    "sim_camera": bool,
    "sim_instruments": bool,
}
```

---

## Propriétés de Correction

*Une propriété est une caractéristique ou un comportement qui doit être vrai pour toutes les exécutions valides d'un système — essentiellement, un énoncé formel de ce que le système doit faire. Les propriétés servent de pont entre les spécifications lisibles par l'humain et les garanties de correction vérifiables par machine.*

**Réflexion sur la redondance** : Les critères 2.3, 2.4 et 2.5 testent tous la fonction `soc_color` sur des intervalles disjoints et complémentaires. Ils peuvent être consolidés en une seule propriété couvrant l'ensemble du domaine [0, 100]. De même, les critères 5.4 (MAE/RMSE ≥ 0) et 6.4 (cohérence delta) sont des propriétés mathématiques indépendantes et non redondantes. Les propriétés 1.6 et 1.7 sont distinctes : 1.6 vérifie la timezone, 1.7 vérifie le round-trip — elles peuvent être fusionnées en une seule propriété de round-trip qui implique aussi la timezone.

---

### Propriété 1 : Round-trip de parsing datetime

*Pour tout* horodatage valide représentable dans le dataset, parser la chaîne en objet datetime UTC puis reformater en ISO 8601 puis re-parser doit produire un objet temporellement équivalent à l'original, et cet objet doit être timezone-aware en UTC.

**Valide : Exigences 1.6, 1.7**

---

### Propriété 2 : Couleur conditionnelle de battery_soc

*Pour tout* niveau de charge `soc` dans l'intervalle [0, 100] :
- si `soc < 20` alors `soc_color(soc) == COLOR_CRITICAL`
- si `20 ≤ soc < 50` alors `soc_color(soc) == COLOR_WARNING`
- si `soc ≥ 50` alors `soc_color(soc) == COLOR_OK`

**Valide : Exigences 2.3, 2.4, 2.5**

---

### Propriété 3 : Sous-échantillonnage borné

*Pour tout* DataFrame de longueur `n` :
- si `n > MAX_DISPLAY_POINTS` alors `len(downsample(df)) == MAX_DISPLAY_POINTS`
- si `n ≤ MAX_DISPLAY_POINTS` alors `len(downsample(df)) == n`

**Valide : Exigence 4.5**

---

### Propriété 4 : Non-négativité des métriques d'erreur

*Pour tout* couple `(y_true, y_pred)` de tableaux numériques de même longueur non nulle, `compute_metrics` doit retourner `mae ≥ 0` et `rmse ≥ 0`.

**Valide : Exigence 5.4**

---

### Propriété 5 : Round-trip des scalers

*Pour tout* vecteur de features valide `x`, appliquer `scaler.transform(x)` puis `scaler.inverse_transform(...)` doit redonner une valeur numériquement équivalente à `x` (à une tolérance ε = 1e-5 près).

**Valide : Exigence 5.6**

---

### Propriété 6 : Cohérence arithmétique du résultat de simulation

*Pour tout* `SimulationResult` produit par `run_simulation`, les relations suivantes doivent tenir :
- `delta_W == predicted_W - reference_W`
- `delta_pct == (delta_W / reference_W) * 100` (quand `reference_W ≠ 0`)

**Valide : Exigence 6.4**

---

## Gestion des erreurs

| Situation | Comportement attendu |
|---|---|
| `usv_energy_dataset.csv` introuvable | `load_dataset` retourne `None` ; `app.py` affiche `st.error` avec le chemin attendu et arrête le rendu |
| `lstm_power_predictor_final.h5` introuvable | `load_model` retourne `None` ; `app.py` affiche `st.warning` et masque la section LSTM |
| Scaler introuvable | `load_scalers` retourne `(None, None)` ; même comportement que modèle manquant |
| Exception lors de l'inférence LSTM | `predict_window` encapsule dans un `try/except`, retourne `None` ; `app.py` affiche `st.error` localisé dans la section LSTM uniquement |
| `reference_W == 0` dans simulation | `run_simulation` retourne `delta_pct = None` ; l'UI affiche "N/A" à la place du pourcentage |
| DataFrame vide après chargement | `app.py` affiche `st.error` et arrête le rendu |

**Principe** : aucune exception non gérée ne doit remonter jusqu'à Streamlit et interrompre l'affichage des autres sections.

---

## Stratégie de tests

### Approche duale

Les tests sont organisés en deux niveaux complémentaires :

1. **Tests unitaires par exemples** — vérifient des comportements concrets sur des cas spécifiques (erreurs, rendu UI, cas limites).
2. **Tests basés sur les propriétés (PBT)** — vérifient les propriétés universelles définies ci-dessus sur un grand nombre d'entrées générées aléatoirement.

### Bibliothèque PBT

**Hypothesis** (Python) est utilisée pour les tests basés sur les propriétés. Chaque test est configuré avec `@settings(max_examples=100)` minimum.

Format de tag : `# Feature: smart-energy-dashboard, Property {N}: {texte}`

### Tests unitaires (exemples et cas limites)

| Test | Critère | Type |
|---|---|---|
| `load_dataset` avec chemin invalide retourne `None` | 1.4 | EXAMPLE |
| `load_model` avec chemin invalide retourne `None` | 1.5 | EXAMPLE |
| Les trois métriques sont affichées pour une ligne valide | 2.2 | EXAMPLE |
| `mission_phase` et `criticality` sont affichés | 2.6 | EXAMPLE |
| Slider couvre [0, len(df)-1] | 3.3 | EXAMPLE |
| Les 4 traces de décomposition sont présentes dans la figure | 4.4 | EXAMPLE |
| Section LSTM masquée si modèle absent | 5.5 | EXAMPLE |
| Placeholder RL affiché sans erreur | 6.5 | EXAMPLE |
| Exception inférence capturée, autres sections intactes | 8.3 | EXAMPLE |

### Tests basés sur les propriétés

| Propriété | Stratégie de génération | Itérations |
|---|---|---|
| P1 — Round-trip datetime | `hypothesis.strategies.datetimes()` avec timezone UTC | 100 |
| P2 — Couleur SOC | `st.floats(min_value=0.0, max_value=100.0)` | 200 |
| P3 — Sous-échantillonnage | `st.integers(min_value=1, max_value=2000)` pour la taille du DataFrame | 100 |
| P4 — Non-négativité MAE/RMSE | `st.lists(st.floats(allow_nan=False), min_size=1)` pour y_true et y_pred | 100 |
| P5 — Round-trip scalers | Vecteurs de features générés dans les plages observées du dataset | 100 |
| P6 — Cohérence delta simulation | `st.floats` pour predicted_W et reference_W (reference_W ≠ 0) | 100 |

### Tests de fumée (smoke)

- Chargement du dataset, modèle et scalers depuis les chemins réels
- Présence du titre, du slider, des sections dans le layout
- Fonctionnement sans connexion réseau (pas d'appel HTTP dans le code)

### Ce qui n'est pas testé automatiquement

- Rendu visuel et thème (7.1–7.6) : validation manuelle lors de la démonstration
- Performance < 2 secondes (8.2) : mesure manuelle sur la machine cible
