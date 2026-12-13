# Vélo'v Lyon

Quand on prend un Vélo'v à Lyon, on se pose vite deux questions avant de partir : est-ce qu'il restera des vélos à ma station, et est-ce que je pourrai raccrocher le mien à l'arrivée dans 20 ou 30 minutes ?

Ce projet essaie d'y répondre à partir de trois ans d'archives de la métropole de Lyon (2023 à 2025, un relevé toutes les 30 minutes sur 423 stations). On apprend les modèles sur 2023 et 2024, puis on vérifie leurs prédictions sur toute l'année 2025 pour les vélos mécaniques et les vélos électriques. Le résultat est ensuite branché sur une petite carte web qui récupère les compteurs du Grand Lyon en direct, la météo locale et le tracé cyclable réel pour répondre à des trajets dans 30 minutes, dans une heure ou le lendemain.

## Ce qu'il y a dans le dossier

Le cœur du travail se trouve dans `velov_ml_prediction.ipynb`. On y nettoie les 21,7 millions de lignes de départ, on repère les passages de camions qui rééquilibrent les stations, puis on compare des modèles très simples (`Ridge`, `KNN`) à `HistGradientBoosting` et `LightGBM`. À court terme (30 minutes ou 1 heure d'avance), prédire la variation attendue plutôt que le niveau brut supprime l'effet de retard, et l'ajout des stations voisines améliore les prédictions dans les quartiers où la demande se reporte d'une borne à l'autre.

Un second notebook, `velov_historique_5min.ipynb`, a servi plus tôt à explorer les données brutes au pas de 5 minutes.

La partie application web tient dans trois fichiers principaux :

- `app_velov.py` lance le serveur local, entraîne et met en cache les modèles sur 2023 et 2024, puis sert à la fois le mode en direct et la page de comparaison sur 2025.
- `live_service.py` interroge les flux Grand Lyon GBFS (pour les 457 stations actives aujourd'hui), Open-Meteo (météo horaire à 7 jours) et OSRM (itinéraire à vélo), et garde un cache local des tuiles cartographiques.
- `index.html` et le dossier `static/` affichent la carte interactive de Lyon sur `/`, une page qui résume le projet sur `/projet`, et le labo de test des modèles sur `/dev`.

## Lancer l'application en local

```bash
git clone https://github.com/Brice02/velov-ml-lyon.git
cd velov-ml-lyon
pip install -r requirements.txt
```

Pour démarrer tout de suite sans avoir à télécharger les 21,7 millions de lignes d'archives ni ré-entraîner les modèles, décompressez l'archive `velov_web_cache_lite.zip` (34,4 Mo, fournie via le lien privé Google Drive) à la racine du dépôt afin d'obtenir le dossier `web_cache/`, puis lancez :

```bash
python3 app_velov.py --port 8000
```

Ouvrez ensuite `http://127.0.0.1:8000/` dans un navigateur : la carte temps réel (`/`) et la page de présentation (`/projet`) fonctionnent immédiatement. Pour utiliser également l'onglet historique `/dev`, déposez les données sources dans `data_hf/` afin de régénérer `web_cache/test_2025.parquet`.
