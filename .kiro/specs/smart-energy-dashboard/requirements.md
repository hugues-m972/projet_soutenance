# Document de Spécifications

## Introduction

Ce document décrit les exigences fonctionnelles et non-fonctionnelles du **Smart Energy Management Dashboard**, un tableau de bord interactif Streamlit destiné à la visualisation et à l'analyse du système de gestion intelligente de l'énergie d'un USV (Unmanned Surface Vehicle — bateau autonome). Le dashboard est conçu pour une présentation académique devant jury et doit refléter un niveau professionnel d'ingénierie.

Le système exploite un dataset historique (`usv_energy_dataset.csv`), un modèle LSTM pré-entraîné (`lstm_power_predictor_final.h5`) et ses scalers associés (`scaler_X_final.pkl`, `scaler_y_final.pkl`) pour afficher l'état énergétique en temps réel simulé, les prédictions de consommation future et des analyses comparatives.

---

## Glossaire

- **Dashboard** : L'application Streamlit constituant l'interface principale du système.
- **USV** : Unmanned Surface Vehicle, bateau autonome de surface.
- **LSTM_Model** : Le modèle de réseau de neurones récurrents (Long Short-Term Memory) pré-entraîné pour la prédiction de la consommation future (`lstm_power_predictor_final.h5`).
- **Dataset** : Le fichier `usv_energy_dataset.csv` contenant les données historiques de l'USV.
- **battery_soc** : State of Charge — niveau de charge de la batterie exprimé en pourcentage (0–100 %).
- **total_power_W** : Consommation électrique totale instantanée en Watts.
- **solar_power_W** : Production solaire instantanée en Watts.
- **future_power** : Valeur cible de consommation future (colonne du Dataset, utilisée comme référence réelle).
- **Scaler** : Objet de normalisation scikit-learn (`scaler_X_final.pkl`, `scaler_y_final.pkl`) utilisé pour pré/post-traiter les données du LSTM_Model.
- **mission_phase** : Phase opérationnelle de la mission (ex. `data_collection`, `transit`, `idle`).
- **criticality** : Niveau de criticité de la mission (`low`, `medium`, `high`).
- **Slider_Temporel** : Composant interactif Streamlit permettant à l'utilisateur de sélectionner une fenêtre temporelle dans le Dataset.
- **Section_Simulation** : Panneau du Dashboard permettant d'explorer des scénarios énergétiques paramétrables.
- **RL_Module** : Module futur de Reinforcement Learning, non implémenté dans cette version.

---

## Exigences

### Exigence 1 : Chargement et préparation des données

**User Story :** En tant qu'ingénieur présentant le système, je veux que le dashboard charge automatiquement les données et le modèle au démarrage, afin de ne pas avoir à effectuer de manipulation manuelle avant la démonstration.

#### Critères d'acceptation

1. THE Dashboard SHALL charger le Dataset depuis `usv_energy_dataset.csv` au démarrage de l'application.
2. THE Dashboard SHALL charger le LSTM_Model depuis `lstm_power_predictor_final.h5` au démarrage de l'application.
3. THE Dashboard SHALL charger les Scalers depuis `scaler_X_final.pkl` et `scaler_y_final.pkl` au démarrage de l'application.
4. IF le Dataset est introuvable, THEN THE Dashboard SHALL afficher un message d'erreur explicite indiquant le chemin attendu du fichier.
5. IF le LSTM_Model ou un Scaler est introuvable, THEN THE Dashboard SHALL afficher un avertissement et désactiver la section de prédiction LSTM.
6. THE Dashboard SHALL parser la colonne `datetime` du Dataset en objets datetime Python avec le fuseau horaire UTC.
7. FOR ALL lignes du Dataset, THE Dashboard SHALL garantir que le parsing puis le reformatage de `datetime` produit une valeur temporellement équivalente (propriété de round-trip).

---

### Exigence 2 : Interface principale et métriques en temps réel simulé

**User Story :** En tant que membre du jury, je veux voir immédiatement les indicateurs clés de l'état énergétique de l'USV, afin de comprendre la situation opérationnelle en un coup d'œil.

#### Critères d'acceptation

1. THE Dashboard SHALL afficher le titre "Smart Energy Management Dashboard" en haut de la page.
2. THE Dashboard SHALL afficher trois métriques principales dans une rangée de colonnes : `battery_soc` (%), `total_power_W` (W) et `solar_power_W` (W), correspondant à l'instant sélectionné via le Slider_Temporel.
3. WHEN la valeur de `battery_soc` est inférieure à 20 %, THE Dashboard SHALL afficher la métrique batterie avec une couleur d'alerte rouge.
4. WHEN la valeur de `battery_soc` est comprise entre 20 % et 50 %, THE Dashboard SHALL afficher la métrique batterie avec une couleur d'avertissement orange.
5. WHEN la valeur de `battery_soc` est supérieure ou égale à 50 %, THE Dashboard SHALL afficher la métrique batterie avec une couleur normale verte.
6. THE Dashboard SHALL afficher la `mission_phase` et la `criticality` de l'instant sélectionné sous forme de badges ou d'indicateurs textuels.

---

### Exigence 3 : Slider temporel et sélection de fenêtre

**User Story :** En tant qu'ingénieur, je veux explorer les données historiques de l'USV en faisant glisser un curseur temporel, afin de démontrer l'évolution du système sur différentes périodes.

#### Critères d'acceptation

1. THE Dashboard SHALL afficher un Slider_Temporel permettant à l'utilisateur de sélectionner un index ou une plage d'instants dans le Dataset.
2. WHEN l'utilisateur déplace le Slider_Temporel, THE Dashboard SHALL mettre à jour en temps réel toutes les métriques, graphiques et prédictions affichés.
3. THE Slider_Temporel SHALL couvrir l'intégralité des instants disponibles dans le Dataset chargé.
4. THE Dashboard SHALL afficher l'horodatage (`datetime`) correspondant à la position courante du Slider_Temporel.

---

### Exigence 4 : Graphiques d'évolution temporelle

**User Story :** En tant que membre du jury, je veux visualiser l'évolution de la consommation, de la batterie et de la production solaire sur une fenêtre temporelle, afin d'analyser les tendances et les corrélations.

#### Critères d'acceptation

1. THE Dashboard SHALL afficher un graphique de la série temporelle de `total_power_W` sur la fenêtre sélectionnée par le Slider_Temporel.
2. THE Dashboard SHALL afficher un graphique de la série temporelle de `battery_soc` sur la fenêtre sélectionnée.
3. THE Dashboard SHALL afficher un graphique de la série temporelle de `solar_power_W` sur la fenêtre sélectionnée.
4. THE Dashboard SHALL afficher un graphique de la décomposition de la consommation par sous-système : `motor_power_W`, `camera_power_W`, `instruments_power_W`, `other_power_W`.
5. WHEN la fenêtre temporelle sélectionnée contient plus de 500 points, THE Dashboard SHALL sous-échantillonner les données affichées à 500 points maximum pour maintenir la fluidité de l'interface.
6. THE Dashboard SHALL utiliser des couleurs distinctes et cohérentes pour chaque série sur l'ensemble des graphiques.

---

### Exigence 5 : Section "Prédiction Intelligente" — Modèle LSTM

**User Story :** En tant que membre du jury, je veux voir les prédictions de consommation future générées par le modèle LSTM et les comparer aux valeurs réelles, afin d'évaluer la pertinence du système d'anticipation.

#### Critères d'acceptation

1. THE Dashboard SHALL afficher une section intitulée "Prédiction Intelligente" dédiée aux sorties du LSTM_Model.
2. WHEN l'utilisateur sélectionne un instant via le Slider_Temporel, THE Dashboard SHALL calculer la prédiction du LSTM_Model pour cet instant en utilisant les features d'entrée correspondantes du Dataset.
3. THE Dashboard SHALL afficher un graphique de comparaison entre les valeurs réelles de `future_power` et les valeurs prédites par le LSTM_Model sur la fenêtre sélectionnée.
4. THE Dashboard SHALL afficher les métriques d'erreur MAE (Mean Absolute Error) et RMSE (Root Mean Square Error) calculées sur la fenêtre sélectionnée entre `future_power` et les prédictions.
5. IF le LSTM_Model n'est pas chargé, THEN THE Dashboard SHALL afficher un message indiquant que la prédiction est indisponible et masquer les graphiques de cette section.
6. THE Dashboard SHALL appliquer le Scaler (`scaler_X_final.pkl`) aux features d'entrée avant l'inférence et le Scaler (`scaler_y_final.pkl`) à la sortie du LSTM_Model pour obtenir des valeurs en Watts.

---

### Exigence 6 : Section "Analyse & Simulation"

**User Story :** En tant qu'ingénieur, je veux pouvoir simuler différents scénarios de consommation et d'ensoleillement, afin de démontrer les capacités d'anticipation et d'optimisation du système.

#### Critères d'acceptation

1. THE Dashboard SHALL afficher une section intitulée "Analyse & Simulation" permettant à l'utilisateur de paramétrer des scénarios.
2. THE Dashboard SHALL proposer des curseurs (sliders) permettant de modifier les valeurs de `solar_irradiance` et d'activer/désactiver les sous-systèmes (`motor_active`, `camera_active`, `instruments_active`).
3. WHEN l'utilisateur modifie les paramètres de simulation, THE Dashboard SHALL recalculer et afficher la prédiction du LSTM_Model avec les nouvelles valeurs d'entrée.
4. THE Dashboard SHALL afficher la différence entre la consommation prédite en mode simulation et la consommation réelle de référence, exprimée en Watts et en pourcentage.
5. WHERE le RL_Module est activé, THE Dashboard SHALL réserver un espace visuel dédié avec un message indiquant "Module RL — Intégration prévue" sans lever d'erreur.

---

### Exigence 7 : Qualité visuelle et expérience utilisateur

**User Story :** En tant qu'ingénieur présentant devant un jury académique, je veux un dashboard au rendu professionnel et moderne, afin de valoriser le travail réalisé et de faciliter la compréhension.

#### Critères d'acceptation

1. THE Dashboard SHALL utiliser le thème sombre ou un thème personnalisé cohérent sur l'ensemble de l'interface.
2. THE Dashboard SHALL organiser les composants en colonnes Streamlit pour éviter le défilement excessif et optimiser l'utilisation de l'espace.
3. THE Dashboard SHALL afficher des icônes ou des emojis pertinents associés à chaque section pour améliorer la lisibilité visuelle.
4. THE Dashboard SHALL afficher les graphiques avec des titres, des légendes et des labels d'axes explicites en français.
5. THE Dashboard SHALL utiliser la bibliothèque Plotly pour tous les graphiques interactifs afin de permettre le zoom, le survol et l'export.
6. WHEN le Dashboard est affiché sur un écran de résolution minimale de 1280×720 pixels, THE Dashboard SHALL rendre l'ensemble des composants sans chevauchement ni troncature.

---

### Exigence 8 : Performance et robustesse

**User Story :** En tant qu'ingénieur, je veux que le dashboard réponde rapidement aux interactions, afin d'éviter les temps morts lors de la démonstration devant le jury.

#### Critères d'acceptation

1. THE Dashboard SHALL utiliser le mécanisme de cache Streamlit (`@st.cache_data` ou `@st.cache_resource`) pour le chargement du Dataset, du LSTM_Model et des Scalers.
2. WHEN l'utilisateur interagit avec le Slider_Temporel, THE Dashboard SHALL mettre à jour l'affichage en moins de 2 secondes sur une machine disposant d'au moins 8 Go de RAM et d'un CPU quad-core.
3. IF une exception non gérée survient lors de l'inférence du LSTM_Model, THEN THE Dashboard SHALL capturer l'exception, afficher un message d'erreur lisible et continuer à afficher les autres sections sans interruption.
4. THE Dashboard SHALL fonctionner sans connexion réseau, en utilisant uniquement les fichiers locaux du projet.
