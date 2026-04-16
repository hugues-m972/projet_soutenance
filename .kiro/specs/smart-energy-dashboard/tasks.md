# Plan d'implémentation : Smart Energy Management Dashboard

## Vue d'ensemble

Implémentation incrémentale du dashboard Streamlit en Python, module par module, en partant des fondations (config, chargement) jusqu'au layout principal, avec des tests PBT Hypothesis pour chaque propriété de correction définie dans le design.

## Tâches

- [x] 1. Initialisation du projet
  - Créer `requirements.txt` avec toutes les dépendances (streamlit, pandas, numpy, plotly, tensorflow/keras, scikit-learn, hypothesis)
  - Créer `config.py` avec toutes les constantes : chemins, seuils SOC, couleurs, `MAX_DISPLAY_POINTS`, `RL_MODULE_ENABLED`
  - _Exigences : 1.1, 1.2, 1.3, 7.1_

- [x] 2. Chargement des données
  - [x] 2.1 Implémenter `data_loader.py`
    - Écrire `load_dataset(path)` avec `@st.cache_data` : chargement CSV, parsing datetime UTC, retourne `None` en cas d'erreur
    - Écrire `load_model(path)` avec `@st.cache_resource` : chargement `.h5`, retourne `None` en cas d'erreur
    - Écrire `load_scalers(path_x, path_y)` avec `@st.cache_resource` : chargement `.pkl`, retourne `(None, None)` en cas d'erreur
    - _Exigences : 1.1, 1.2, 1.3, 1.4, 1.5, 8.1_

  - [ ]* 2.2 Écrire les tests unitaires pour `data_loader.py`
    - Tester `load_dataset` avec chemin invalide → retourne `None` (Exigence 1.4)
    - Tester `load_model` avec chemin invalide → retourne `None` (Exigence 1.5)
    - _Exigences : 1.4, 1.5_

- [x] 3. Preprocessing
  - [x] 3.1 Implémenter `preprocessing.py`
    - Définir `FEATURE_COLUMNS` (18 colonnes)
    - Écrire `prepare_features(row, scaler_X)` → shape `(1, 1, n_features)`
    - Écrire `prepare_simulation_features(base_row, solar_irradiance, motor_active, camera_active, instruments_active, scaler_X)` → shape `(1, 1, n_features)`
    - _Exigences : 5.2, 5.6, 6.2, 6.3_

  - [ ]* 3.2 Écrire le test de propriété P5 — Round-trip des scalers
    - **Propriété 5 : Round-trip des scalers**
    - **Valide : Exigence 5.6**
    - Générer des vecteurs de features avec `hypothesis.strategies.lists(st.floats(...))`, appliquer `transform` puis `inverse_transform`, vérifier l'équivalence à ε = 1e-5
    - `@settings(max_examples=100)`

- [x] 4. Prédiction LSTM
  - [x] 4.1 Implémenter `prediction.py`
    - Écrire `predict_window(df_window, model, scaler_X, scaler_y)` → tableau 1D en Watts, avec `try/except` retournant `None` en cas d'exception
    - Écrire `compute_metrics(y_true, y_pred)` → `{"mae": float, "rmse": float}`
    - _Exigences : 5.2, 5.3, 5.4, 5.6, 8.3_

  - [ ]* 4.2 Écrire le test de propriété P4 — Non-négativité MAE/RMSE
    - **Propriété 4 : Non-négativité des métriques d'erreur**
    - **Valide : Exigence 5.4**
    - Générer `y_true` et `y_pred` avec `st.lists(st.floats(allow_nan=False), min_size=1)`, vérifier `mae >= 0` et `rmse >= 0`
    - `@settings(max_examples=100)`

  - [ ]* 4.3 Écrire les tests unitaires pour `prediction.py`
    - Tester que l'exception lors de l'inférence est capturée et retourne `None` (Exigence 8.3)
    - _Exigences : 5.4, 8.3_

- [x] 5. Simulation
  - [x] 5.1 Implémenter `simulation.py`
    - Écrire `run_simulation(base_row, solar_irradiance, motor_active, camera_active, instruments_active, model, scaler_X, scaler_y)` → `SimulationResult` avec `delta_W`, `delta_pct` (ou `None` si `reference_W == 0`)
    - _Exigences : 6.2, 6.3, 6.4_

  - [ ]* 5.2 Écrire le test de propriété P6 — Cohérence arithmétique du résultat de simulation
    - **Propriété 6 : Cohérence arithmétique du résultat de simulation**
    - **Valide : Exigence 6.4**
    - Générer `predicted_W` et `reference_W` (≠ 0) avec `st.floats`, vérifier `delta_W == predicted_W - reference_W` et `delta_pct == (delta_W / reference_W) * 100`
    - `@settings(max_examples=100)`

- [x] 6. Composants UI
  - [x] 6.1 Implémenter `ui_components.py`
    - Écrire `soc_color(soc)` → couleur CSS selon seuils `SOC_CRITICAL` / `SOC_WARNING`
    - Écrire `render_battery_metric(soc, container)` avec `st.markdown` et couleur conditionnelle
    - Écrire `render_phase_badge(phase, criticality)` avec badges colorés
    - Écrire `downsample(df, max_points)` → sous-échantillonnage si `len(df) > max_points`
    - _Exigences : 2.3, 2.4, 2.5, 2.6, 4.5_

  - [ ]* 6.2 Écrire le test de propriété P2 — Couleur conditionnelle de battery_soc
    - **Propriété 2 : Couleur conditionnelle de battery_soc**
    - **Valide : Exigences 2.3, 2.4, 2.5**
    - Générer `soc` avec `st.floats(min_value=0.0, max_value=100.0)`, vérifier les trois branches de `soc_color`
    - `@settings(max_examples=200)`

  - [ ]* 6.3 Écrire le test de propriété P3 — Sous-échantillonnage borné
    - **Propriété 3 : Sous-échantillonnage borné**
    - **Valide : Exigence 4.5**
    - Générer des DataFrames de taille `n` avec `st.integers(min_value=1, max_value=2000)`, vérifier `len(downsample(df)) == min(n, MAX_DISPLAY_POINTS)`
    - `@settings(max_examples=100)`

  - [ ]* 6.4 Écrire les tests unitaires pour `ui_components.py`
    - Tester que les 3 métriques sont affichées pour une ligne valide (Exigence 2.2)
    - Tester que `mission_phase` et `criticality` sont affichés (Exigence 2.6)
    - _Exigences : 2.2, 2.6_

- [x] 7. Checkpoint — Vérifier que tous les tests passent
  - S'assurer que tous les tests unitaires et PBT passent. Demander à l'utilisateur si des questions se posent.

- [x] 8. Layout principal (`app.py`)
  - [x] 8.1 Implémenter le squelette de `app.py` avec chargement et gestion d'erreurs
    - Appeler `load_dataset`, `load_model`, `load_scalers` depuis `data_loader`
    - Afficher `st.error` si dataset absent, `st.warning` si modèle/scalers absents
    - Initialiser `st.session_state` (slider_index, sim_solar, sim_motor, sim_camera, sim_instruments)
    - _Exigences : 1.1, 1.2, 1.3, 1.4, 1.5, 8.1_

  - [x] 8.2 Implémenter la section métriques et slider temporel
    - Afficher le titre "Smart Energy Management Dashboard"
    - Afficher le `Slider_Temporel` couvrant `[0, len(df)-1]` avec horodatage
    - Afficher les 3 métriques (`battery_soc`, `total_power_W`, `solar_power_W`) via `render_battery_metric` et `render_phase_badge`
    - _Exigences : 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 3.1, 3.2, 3.3, 3.4_

  - [x] 8.3 Implémenter la section graphiques temporels
    - Créer les 4 graphiques Plotly (total_power_W, battery_soc, solar_power_W, décomposition sous-systèmes) avec `downsample`
    - Appliquer les couleurs de `SERIES_COLORS`, titres et labels en français
    - _Exigences : 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 7.4, 7.5_

  - [x] 8.4 Implémenter la section "Prédiction Intelligente" (LSTM)
    - Appeler `predict_window` et `compute_metrics`, afficher graphique réel vs prédit et métriques MAE/RMSE
    - Masquer la section si modèle absent, capturer les exceptions d'inférence
    - _Exigences : 5.1, 5.2, 5.3, 5.4, 5.5, 8.3_

  - [x] 8.5 Implémenter la section "Analyse & Simulation"
    - Afficher les sliders de simulation (solar_irradiance, motor/camera/instruments)
    - Appeler `run_simulation`, afficher `delta_W` et `delta_pct` (ou "N/A" si `reference_W == 0`)
    - Afficher le placeholder RL conditionnel via `RL_MODULE_ENABLED`
    - _Exigences : 6.1, 6.2, 6.3, 6.4, 6.5_

  - [ ]* 8.6 Écrire les tests unitaires pour `app.py`
    - Tester que le slider couvre `[0, len(df)-1]` (Exigence 3.3)
    - Tester que la section LSTM est masquée si modèle absent (Exigence 5.5)
    - Tester que le placeholder RL s'affiche sans erreur (Exigence 6.5)
    - Tester que les 4 traces de décomposition sont présentes dans la figure (Exigence 4.4)
    - _Exigences : 3.3, 4.4, 5.5, 6.5_

- [x] 9. Tests de propriété P1 — Round-trip datetime
  - [x]* 9.1 Écrire le test de propriété P1 — Round-trip de parsing datetime
    - **Propriété 1 : Round-trip de parsing datetime**
    - **Valide : Exigences 1.6, 1.7**
    - Générer des datetimes avec `hypothesis.strategies.datetimes(timezones=st.just(timezone.utc))`, parser → reformater ISO 8601 → re-parser, vérifier équivalence temporelle et timezone UTC
    - `@settings(max_examples=100)`

- [x] 10. Checkpoint final — Vérifier que tous les tests passent
  - S'assurer que tous les tests (unitaires, PBT, fumée) passent. Demander à l'utilisateur si des questions se posent.

## Notes

- Les tâches marquées `*` sont optionnelles et peuvent être ignorées pour un MVP rapide
- Chaque tâche référence les exigences spécifiques pour la traçabilité
- Les tests PBT utilisent Hypothesis avec `@settings(max_examples=100)` minimum
- Les tests unitaires couvrent les cas limites et les comportements d'erreur
- Le tag de format pour les tests PBT : `# Feature: smart-energy-dashboard, Property {N}: {texte}`
