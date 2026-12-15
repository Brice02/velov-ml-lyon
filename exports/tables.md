# Extracted tables from velov_ml_prediction_fixed.ipynb

## 01_test_2025_summary.csv

| index | capacity | bikes_mechanical | bikes_electric | altitude_m | temp | rain |
| --- | --- | --- | --- | --- | --- | --- |
| count | 100000.00 | 100000.00 | 100000.00 | 98813.00 | 99995.00 | 99995.00 |
| mean | 21.19 | 4.72 | 3.69 | 183.70 | 13.20 | 0.11 |
| std | 7.46 | 5.17 | 4.35 | 26.38 | 8.35 | 0.54 |
| min | 9.00 | 0.00 | 0.00 | 161.00 | -5.70 | 0.00 |
| 25% | 16.00 | 1.00 | 0.00 | 171.00 | 7.40 | 0.00 |
| 50% | 20.00 | 3.00 | 2.00 | 175.00 | 12.50 | 0.00 |
| 75% | 24.00 | 7.00 | 6.00 | 181.00 | 18.70 | 0.00 |
| max | 145.00 | 49.00 | 34.00 | 284.00 | 39.40 | 14.90 |

## 02_station_clusters_means.csv

| groupe | capacity | bikes_mechanical | bikes_electric | altitude_m |
| --- | --- | --- | --- | --- |
| 0 | 16.55 | 2.87 | 0.75 | 254.820007 |
| 1 | 45.51 | 9.36 | 9.56 | 171.330002 |
| 2 | 24.15 | 6.27 | 5.68 | 173.610001 |
| 3 | 17.39 | 3.69 | 3.00 | 176.800003 |

## 03_step1_baselines.csv

| index | Target | Model | MAE | RMSE | R2 | Ratio_std |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Mechanical | 1. Ridge (simple) | 3.877 | 4.952 | 0.081 | 0.35 |
| 1 | Mechanical | 2. KNN (simple, 15k) | 3.747 | 4.804 | 0.135 | 0.40 |
| 2 | Mechanical | 3. HistGB (simple) | 3.827 | 4.790 | 0.140 | 0.32 |
| 3 | Electric | 1. Ridge (simple) | 4.043 | 4.934 | -0.287 | 0.41 |
| 4 | Electric | 2. KNN (simple, 15k) | 3.714 | 4.761 | -0.198 | 0.51 |
| 5 | Electric | 3. HistGB (simple) | 3.892 | 4.749 | -0.192 | 0.39 |

## 04_step2_d1_models.csv

| index | Target | Model | MAE | RMSE | R2 | Ratio_std |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Mechanical | 4. HistGB (history + roll7d) | 2.704 | 3.844 | 0.446 | 0.71 |
| 1 | Mechanical | 5. HistGB D+1 Poisson (150k, 120 st.) | 2.769 | 3.802 | 0.458 | 0.66 |
| 2 | Mechanical | 6. LightGBM D+1 Tweedie (1M, 423 st.) | 2.722 | 3.758 | 0.471 | 0.65 |
| 3 | Electric | 4. HistGB (history + roll7d) | 2.586 | 3.703 | 0.275 | 0.64 |
| 4 | Electric | 5. HistGB D+1 Poisson (150k, 120 st.) | 2.589 | 3.571 | 0.326 | 0.62 |
| 5 | Electric | 6. LightGBM D+1 Tweedie (1M, 423 st.) | 2.646 | 3.695 | 0.278 | 0.62 |

## 05_all_9_models_scoreboard.csv

| index | Target | Model | MAE | RMSE | R2 | Ratio_std |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Electric | 1. Ridge (simple) | 4.043 | 4.934 | -0.287 | 0.41 |
| 1 | Electric | 2. KNN (simple, 15k) | 3.714 | 4.761 | -0.198 | 0.51 |
| 2 | Electric | 3. HistGB (simple) | 3.892 | 4.749 | -0.192 | 0.39 |
| 3 | Electric | 4. HistGB (history + roll7d) | 2.586 | 3.703 | 0.275 | 0.64 |
| 4 | Electric | 5. HistGB D+1 Poisson (150k, 120 st.) | 2.589 | 3.571 | 0.326 | 0.62 |
| 5 | Electric | 6. LightGBM D+1 Tweedie (1M, 423 st.) | 2.646 | 3.695 | 0.278 | 0.62 |
| 6 | Electric | 7. Naive persistence y(t - 30 min) | 0.793 | 1.464 | 0.887 | 1.00 |
| 7 | Electric | 8. HistGB 30-min (150k, 120 st.) | 0.879 | 1.446 | 0.890 | 0.94 |
| 8 | Electric | 9. LightGBM 30-min Δy (change, 1M, 423 st.) | 0.821 | 1.367 | 0.901 | 0.97 |
| 9 | Mechanical | 1. Ridge (simple) | 3.877 | 4.952 | 0.081 | 0.35 |
| 10 | Mechanical | 2. KNN (simple, 15k) | 3.747 | 4.804 | 0.135 | 0.40 |
| 11 | Mechanical | 3. HistGB (simple) | 3.827 | 4.790 | 0.140 | 0.32 |
| 12 | Mechanical | 4. HistGB (history + roll7d) | 2.704 | 3.844 | 0.446 | 0.71 |
| 13 | Mechanical | 5. HistGB D+1 Poisson (150k, 120 st.) | 2.769 | 3.802 | 0.458 | 0.66 |
| 14 | Mechanical | 6. LightGBM D+1 Tweedie (1M, 423 st.) | 2.722 | 3.758 | 0.471 | 0.65 |
| 15 | Mechanical | 7. Naive persistence y(t - 30 min) | 0.807 | 1.616 | 0.902 | 1.00 |
| 16 | Mechanical | 8. HistGB 30-min (150k, 120 st.) | 0.902 | 1.531 | 0.912 | 0.94 |
| 17 | Mechanical | 9. LightGBM 30-min Δy (change, 1M, 423 st.) | 0.848 | 1.443 | 0.922 | 0.95 |

## 06_30m_vs_persistence.csv

| index | Target | MAE persistence | MAE 30-min Δy | RMSE persistence | RMSE 30-min Δy | RMSE gain (%) | R2 30-min Δy | Right direction (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Mechanical | 0.806 | 0.846 | 1.613 | 1.439 | 10.76 | 0.922 | 69.0 |
| 1 | Electric | 0.792 | 0.820 | 1.461 | 1.364 | 6.62 | 0.902 | 67.0 |

## 07_spatial_knn_standalone.csv

| index | Horizon | Neighbours (n) | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| 0 | H-30 (30 min) | 1 | 3.639 | 5.347 | -0.075 |
| 1 | H-30 (30 min) | 3 | 3.121 | 4.413 | 0.268 |
| 2 | H-30 (30 min) | 5 | 3.046 | 4.225 | 0.329 |
| 3 | H-30 (30 min) | 10 | 3.060 | 4.149 | 0.353 |
| 4 | H-1h (60 min) | 1 | 3.696 | 5.417 | -0.104 |
| 5 | H-1h (60 min) | 3 | 3.178 | 4.492 | 0.240 |
| 6 | H-1h (60 min) | 5 | 3.094 | 4.292 | 0.307 |
| 7 | H-1h (60 min) | 10 | 3.103 | 4.207 | 0.334 |

## 08_30m_1h_knn_comparison.csv

| index | Horizon | Model | MAE | RMSE | RMSE gain (%) | R2 | Right direction (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | H-30 (30 min) | 1. Naive persistence | 0.808 | 1.614 | 0.00 | 0.902 | NaN |
| 1 | H-30 (30 min) | 2. Spatial KNN alone (n=10) | 3.060 | 4.149 | -157.10 | 0.353 | 60.5 |
| 2 | H-30 (30 min) | 3. LightGBM Δy (base) | 0.847 | 1.440 | 10.76 | 0.922 | 69.0 |
| 3 | H-30 (30 min) | 4. LightGBM Δy + spatial KNN | 0.845 | 1.437 | 10.98 | 0.922 | 69.2 |
| 4 | H-1h (60 min) | 1. Naive persistence | 1.224 | 2.295 | 0.00 | 0.802 | NaN |
| 5 | H-1h (60 min) | 2. Spatial KNN alone (n=10) | 3.103 | 4.207 | -83.35 | 0.334 | 62.3 |
| 6 | H-1h (60 min) | 3. LightGBM Δy (base) | 1.194 | 1.942 | 15.36 | 0.858 | 70.1 |
| 7 | H-1h (60 min) | 4. LightGBM Δy + spatial KNN | 1.186 | 1.931 | 15.83 | 0.860 | 70.4 |

## 09_improvement_levers_before_after.csv

| index | Target | Horizon | Version | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Mechanical | D+1 (24h) | Before (Tweedie) | 2.722 | 3.758 | 0.471 |
| 1 | Mechanical | D+1 (24h) | After (+ rate, sin/cos, ctx) | 2.756 | 3.769 | 0.468 |
| 2 | Mechanical | H-30 (30 min) | Before (base Δy) | 0.846 | 1.439 | 0.922 |
| 3 | Mechanical | H-30 (30 min) | After (+ e-bike KNN, sin/cos, hurdle) | 0.811 | 1.437 | 0.923 |
| 4 | Mechanical | H-1h (60 min) | Before (base Δy) | 1.193 | 1.941 | 0.859 |
| 5 | Mechanical | H-1h (60 min) | After (+ e-bike KNN, sin/cos, hurdle) | 1.148 | 1.920 | 0.862 |
| 6 | Electric | D+1 (24h) | Before (Tweedie) | 2.646 | 3.695 | 0.278 |
| 7 | Electric | D+1 (24h) | After (+ rate, sin/cos, ctx) | 2.639 | 3.606 | 0.313 |
| 8 | Electric | H-30 (30 min) | Before (base Δy) | 0.820 | 1.364 | 0.902 |
| 9 | Electric | H-30 (30 min) | After (+ e-bike KNN, sin/cos, hurdle) | 0.799 | 1.377 | 0.900 |
| 10 | Electric | H-1h (60 min) | Before (base Δy) | 1.142 | 1.815 | 0.826 |
| 11 | Electric | H-1h (60 min) | After (+ e-bike KNN, sin/cos, hurdle) | 1.119 | 1.829 | 0.823 |

## 10_quarterly_rolling_retraining.csv

| index | Quarter 2025 | Training window (12 months) | MAE frozen 2024 | MAE rolling | R2 frozen 2024 | R2 rolling |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Q1 2025 | 2024-01 -> 2024-12 | 2.452 | 2.487 | 0.418 | 0.406 |
| 1 | Q2 2025 | 2024-04 -> 2025-03 | 2.702 | 2.422 | 0.284 | 0.445 |
| 2 | Q3 2025 | 2024-07 -> 2025-06 | 2.654 | 2.226 | 0.287 | 0.499 |
| 3 | Q4 2025 | 2024-10 -> 2025-09 | 2.742 | 2.268 | 0.251 | 0.480 |

## 11_shock_filtering_ablation.csv

| index | Horizon (mech.) | Training | MAE all 2025 | RMSE all 2025 | R2 all 2025 | MAE outside shocks |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | D+1 (24h) | With shocks (current) | 2.722 | 3.758 | 0.471 | 2.691 |
| 1 | D+1 (24h) | Without shocks (solal3105) | 2.705 | 3.757 | 0.471 | 2.671 |
| 2 | H-30 (30 min) | With shocks (current) | 0.846 | 1.439 | 0.922 | 0.726 |
| 3 | H-30 (30 min) | Without shocks (solal3105) | 0.830 | 1.454 | 0.921 | 0.703 |

## 12_classifiers_3_states.csv

| index | Classifier (mechanical) | Accuracy | Recall empty (0) | Macro F1 |
| --- | --- | --- | --- | --- |
| 0 | 1. Logistic regression (X_simple) | 0.5220 | 0.3583 | 0.392 |
| 1 | 2. KNN (k=15, 15k) | 0.4994 | 0.2445 | 0.425 |
| 2 | 3. HistGBClassifier (150k, 120 st.) | 0.6122 | 0.6373 | 0.593 |
| 3 | 4. LGBMClassifier D+1 (1M, balanced) | 0.6122 | 0.6481 | 0.593 |

## 13_predict_velov_sample.csv

| index | station_id | nom | capacity | bikes_mechanical | mech_pred | mech_state | bikes_electric | elec_pred | elec_state |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13671 | 10002 | INSA | 55.0 | 21.0 | 17.9 | Available | 13.0 | 9.2 | Available |
| 1658 | 2018 | Hôtel Dieu / Pont de la Guillotière | 50.0 | 0.0 | 9.0 | Available | 0.0 | 6.0 | Available |
| 75 | 1002 | Opéra | 41.0 | 4.0 | 6.0 | Low | 0.0 | 4.1 | Low |
| 13143 | 9033 | Gorge de Loup | 40.0 | 23.0 | 5.1 | Available | 11.0 | 6.2 | Available |
| 9922 | 7035 | Marseille / Université | 40.0 | 14.0 | 12.5 | Available | 7.0 | 5.6 | Available |
| 987 | 2002 | Bellecour / St Exupéry | 40.0 | 0.0 | 6.1 | Available | 0.0 | 4.1 | Low |
| 2282 | 2037 | Place des Archives | 40.0 | 8.0 | 11.0 | Available | 4.0 | 6.1 | Available |
| 3002 | 3014 | Part-Dieu / Pompidou | 40.0 | 17.0 | 16.8 | Available | 6.0 | 10.9 | Available |
| 7162 | 6002 | Porte des Enfants du Rhône | 40.0 | 19.0 | 5.7 | Available | 10.0 | 2.5 | Low |
| 18269 | 20001 | Oullins - Gare | 40.0 | 12.0 | 7.2 | Available | 15.0 | 20.5 | Available |

## 14_trip_plan_massena_debourg.csv

| index | Step | Resource | LightGBM D+1 | LightGBM 30-min Δy | Observed | Verdict D+1 | Verdict 30-min | Verdict observed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1. Take a bike (Masséna, 08:30) | Total bikes (/ 27) | 3.7 | 2.3 | 0 | RISKY | RISKY | NO |
| 1 | 2. Return the bike (Debourg, 09:00) | Free docks (/ 20) | 13.7 | 16.1 | 7 | YES | YES | YES |
