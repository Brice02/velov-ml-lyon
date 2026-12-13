# Vélo'v Lyon : prévision de disponibilité et application temps réel

Projet de prévision du nombre de vélos mécaniques, vélos électriques et bornes libres dans les stations Vélo'v de la métropole de Lyon, entraîné sur trois années de relevés toutes les 30 minutes (2023–2025) et connecté aux flux ouverts en direct.

## Contenu du dépôt

- `velov_ml_prediction.ipynb` : notebook principal (préparation des variables, K-Means, progression de `Ridge` / `KNN` / `HistGradientBoosting` à `LightGBM J+1` et `LightGBM H-30 Δy` / `H-1h Δy + KNN`, matrices de confusion et planificateur de trajet).
- `velov_historique_5min.ipynb` : exploration et collecte historique au pas de 5 minutes.
- `app_velov.py` : serveur HTTP local entraînant/chargeant les 5 modèles sur 2023–2025 et exposant les endpoints du labo 2025 (`/api/stations`, `/api/predict`, `/api/trip`) ainsi que les routes temps réel (`/api/live/map`, `/api/live/station`, `/api/live/trip`, `/api/route`).
- `live_service.py` : connecteurs temps réel vers Grand Lyon GBFS, Open-Meteo, OSRM et proxy local de tuiles vectorielles OpenFreeMap.
- `index.html` et `static/` : interface web (carte vectorielle MapLibre de Lyon, page de présentation `/projet` et labo de comparaison `/dev`).

## Installation et lancement

```bash
pip install -r requirements.txt
python3 app_velov.py --port 8000
```

Le serveur écoute ensuite sur `http://127.0.0.1:8000/` (`/projet` pour la présentation, `/dev` pour le benchmark 2025).

## Données locales

Les archives volumineuses (`data_hf/`, `data_5min/`, `*.parquet`) et les caches générés (`web_cache/`, modèles entraînés `.joblib`, cache de tuiles) sont volontairement exclus via `.gitignore`.
