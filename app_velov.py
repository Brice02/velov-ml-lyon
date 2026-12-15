"""Serveur web local comparant 5 modèles Vélo'v 2025 (Ridge, HistGB J+1, LightGBM J+1, LightGBM H-1h Δy+KNN, LightGBM H-30 Δy+KNN)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import mimetypes
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from live_service import (
    LiveDataClient,
    TileProxy,
    build_or_load_live_profiles,
    compute_live_predictions,
    haversine_m,
    predict_live_day_curve,
)

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data_hf"
CACHE_DIR = ROOT_DIR / "web_cache"
STATIC_DIR = ROOT_DIR / "static"
TILES_DIR = CACHE_DIR / "tiles"

MODELES_PATH = CACHE_DIR / "modeles.joblib"
STATIONS_PATH = CACHE_DIR / "stations_meta.json"
STATIONS_ENRICHED_CACHE_PATH = CACHE_DIR / "stations_enriched.parquet"
TEST_PARQUET_PATH = CACHE_DIR / "test_2025.parquet"
LIVE_PROFILES_PATH = CACHE_DIR / "live_profiles.parquet"
INDEX_PATH = ROOT_DIR / "index.html"

X_SIMPLE = [
    "capacity", "slot", "dayofweek", "is_weekend", "saison_num",
    "is_vacances", "temp", "rain", "altitude_m", "groupe_num",
]
X_J1_BASE = [
    "capacity", "slot", "dayofweek", "is_weekend", "saison_num",
    "is_vacances", "temp", "rain", "altitude_m",
    "mech_profil", "elec_profil", "taux_camion_heure",
    "mech_lag24h", "elec_lag24h", "mech_lag7d", "elec_lag7d",
    "mech_roll7d", "elec_roll7d", "mech_roll7d_slot", "elec_roll7d_slot",
    "voisin_mech_lag24h", "voisin_elec_lag24h",
]
X_J1_HGB = X_J1_BASE + ["station_cat", "groupe"]
X_J1_LGB = X_J1_BASE + ["station_all", "groupe"]
X_H30_LGB = X_J1_LGB + [
    "mech_t30", "elec_t30", "camion_t30",
    "mech_delta_profil", "elec_delta_profil",
    "mech_delta_profil_next", "elec_delta_profil_next",
    "mech_gap_profil", "elec_gap_profil",
    "mech_vel_30m", "elec_vel_30m",
    "arr_t30", "dep_t30", "net_flow_t30", "stands_t30", "occ_t30",
    "voisin_mech_t30", "voisin_elec_t30",
    "voisin_taux_m_k3_t30", "voisin_taux_m_k5_t30", "voisin_taux_m_k10_t30",
    "voisin_vel_m_t30", "voisin_vides_m_t30",
]
X_H60_LGB = X_J1_LGB + [
    "mech_t60", "elec_t60",
    "mech_delta_profil_1h", "elec_delta_profil_1h",
    "mech_gap_profil_1h", "elec_gap_profil_1h",
    "voisin_taux_m_k3_t60", "voisin_taux_m_k5_t60", "voisin_taux_m_k10_t60",
    "voisin_vel_m_t60", "voisin_vides_m_t60",
]

CAT_COLS_HGB = ["station_cat", "groupe"]
CAT_COLS_LGB = ["station_all", "groupe"]

ETAT_LABELS = ["Vide (0)", "Faible (1-3)", "Dispo (4+)"]
SAISON_LABELS = {0: "Hiver", 1: "Printemps", 2: "Été", 3: "Automne"}


def en_classe(y: np.ndarray) -> np.ndarray:
    """Convertit un nombre de vélos en classe opérationnelle (0, 1, 2)."""
    arr = np.round(np.clip(y, 0, None))
    return np.where(arr == 0, 0, np.where(arr <= 3, 1, 2)).astype(int)


def prepare_cache(force: bool = False) -> None:
    """Entraîne Ridge, HistGB J+1, LightGBM J+1 et LightGBM H-30 min, puis indexe 2025."""
    if not force and MODELES_PATH.exists() and STATIONS_PATH.exists():
        if TEST_PARQUET_PATH.exists() or (
            LIVE_PROFILES_PATH.exists()
            and STATIONS_ENRICHED_CACHE_PATH.exists()
            and not (DATA_DIR / "train-00000-of-00002.parquet").exists()
        ):
            print("Cache web déjà présent dans web_cache/.")
            return

    CACHE_DIR.mkdir(exist_ok=True)
    print("Préparation du cache web (chargement des données 2023-2025)...")

    df_raw = pd.concat(
        [
            pd.read_parquet(DATA_DIR / "train-00000-of-00002.parquet"),
            pd.read_parquet(DATA_DIR / "train-00001-of-00002.parquet"),
        ],
        ignore_index=True,
    )
    stations = pd.read_parquet(DATA_DIR / "stations_enriched.parquet")
    weather = pd.read_parquet(DATA_DIR / "weather_hourly_2023_2025.parquet")
    calendar = pd.read_parquet(DATA_DIR / "calendar_fr_2023_2025.parquet")

    df_raw = df_raw.sort_values(["station_id", "horodate"]).reset_index(drop=True)
    hp = df_raw["horodate"].dt.tz_convert("Europe/Paris")
    df_raw["date_paris"] = hp.dt.tz_localize(None).dt.normalize()
    df_raw["hour"] = hp.dt.hour.astype("int8")
    df_raw["minute"] = hp.dt.minute.astype("int8")
    df_raw["slot"] = (df_raw["hour"] * 2 + df_raw["minute"] // 30).astype("int8")
    df_raw["is_weekend"] = (hp.dt.dayofweek >= 5).astype("int8")

    # Détection des camions sur transitions exactes de 30 minutes
    dt30 = (df_raw["station_id"] == df_raw["station_id"].shift(1)) & (
        (df_raw["horodate"] - df_raw["horodate"].shift(1)).dt.total_seconds() == 1800
    )
    dt60 = (df_raw["station_id"] == df_raw["station_id"].shift(2)) & (
        (df_raw["horodate"] - df_raw["horodate"].shift(2)).dt.total_seconds() == 3600
    )
    delta = df_raw["bikes_total"] - df_raw["bikes_total"].shift(1)
    depot = dt30 & (df_raw["status"] == "OPEN") & (delta >= 8) & (df_raw["arrivals"] >= 6) & (df_raw["departures"] <= 2)
    retrait = dt30 & (df_raw["status"] == "OPEN") & (delta <= -8) & (df_raw["departures"] >= 6) & (df_raw["arrivals"] <= 2)
    df_raw["camion"] = np.where(depot, 1, np.where(retrait, -1, 0)).astype("int8")

    # Signaux causaux connus à t - 30 min et t - 60 min (pour LightGBM H-30 Δy)
    m_s1 = df_raw["bikes_mechanical"].shift(1)
    e_s1 = df_raw["bikes_electric"].shift(1)
    ok_t30 = dt30 & m_s1.notna() & e_s1.notna()
    df_raw["mech_t30"] = np.where(ok_t30, m_s1, np.nan).astype("float32")
    df_raw["elec_t30"] = np.where(ok_t30, e_s1, np.nan).astype("float32")
    df_raw["camion_t30"] = np.where(dt30, df_raw["camion"].shift(1), 0).astype("int8")

    arr_s1 = df_raw["arrivals"].shift(1)
    dep_s1 = df_raw["departures"].shift(1)
    stands_s1 = df_raw["stands_free"].shift(1)
    df_raw["arr_t30"] = np.where(ok_t30, arr_s1, np.nan).astype("float32")
    df_raw["dep_t30"] = np.where(ok_t30, dep_s1, np.nan).astype("float32")
    df_raw["net_flow_t30"] = np.where(ok_t30, arr_s1 - dep_s1, np.nan).astype("float32")
    df_raw["stands_t30"] = np.where(ok_t30, stands_s1, np.nan).astype("float32")
    cap_safe = np.maximum(df_raw["capacity"].values.astype("float32"), 1.0)
    df_raw["occ_t30"] = ((df_raw["mech_t30"] + df_raw["elec_t30"]) / cap_safe).astype("float32")

    m_s2 = df_raw["bikes_mechanical"].shift(2)
    e_s2 = df_raw["bikes_electric"].shift(2)
    ok_t60_only = dt60 & m_s2.notna() & e_s2.notna()
    df_raw["mech_t60"] = np.where(ok_t60_only, m_s2, np.nan).astype("float32")
    df_raw["elec_t60"] = np.where(ok_t60_only, e_s2, np.nan).astype("float32")
    ok_t60 = dt60 & ok_t30 & m_s2.notna() & e_s2.notna()
    df_raw["mech_vel_30m"] = np.where(ok_t60, df_raw["mech_t30"] - m_s2, np.nan).astype("float32")
    df_raw["elec_vel_30m"] = np.where(ok_t60, df_raw["elec_t30"] - e_s2, np.nan).astype("float32")

    # Lags J-1, J-7 et moyenne mobile sur les 7 derniers jours à la même tranche horaire
    sum_m = np.zeros(len(df_raw), dtype="float32")
    sum_e = np.zeros(len(df_raw), dtype="float32")
    cnt_slot = np.zeros(len(df_raw), dtype="float32")
    st_arr, ts_arr = df_raw["station_id"], df_raw["horodate"]
    m_arr, e_arr = df_raw["bikes_mechanical"], df_raw["bikes_electric"]

    for k in range(1, 8):
        shift_n = 48 * k
        ok_k = (st_arr == st_arr.shift(shift_n)) & ((ts_arr - ts_arr.shift(shift_n)).dt.total_seconds() == 86400 * k)
        m_k, e_k = m_arr.shift(shift_n), e_arr.shift(shift_n)
        valid_k = ok_k & m_k.notna() & e_k.notna()
        sum_m += np.where(valid_k, m_k, 0.0).astype("float32")
        sum_e += np.where(valid_k, e_k, 0.0).astype("float32")
        cnt_slot += valid_k.astype("float32")
        if k == 1:
            df_raw["mech_lag24h"] = np.where(valid_k, m_k, np.nan).astype("float32")
            df_raw["elec_lag24h"] = np.where(valid_k, e_k, np.nan).astype("float32")
        elif k == 7:
            df_raw["mech_lag7d"] = np.where(valid_k, m_k, np.nan).astype("float32")
            df_raw["elec_lag7d"] = np.where(valid_k, e_k, np.nan).astype("float32")

    df_raw["mech_roll7d_slot"] = np.where(cnt_slot > 0, sum_m / np.maximum(cnt_slot, 1.0), np.nan).astype("float32")
    df_raw["elec_roll7d_slot"] = np.where(cnt_slot > 0, sum_e / np.maximum(cnt_slot, 1.0), np.nan).astype("float32")
    del sum_m, sum_e, cnt_slot

    df_open = df_raw[df_raw["status"] == "OPEN"].dropna(subset=["bikes_mechanical", "bikes_electric"]).reset_index(drop=True)
    del df_raw
    gc.collect()

    # Moyenne mobile journalière 7 jours + valeur veille par station (pour l'effet voisinage)
    daily_st = (
        df_open.groupby(["station_id", "date_paris"])[["bikes_mechanical", "bikes_electric"]]
        .mean()
        .reset_index()
        .sort_values(["station_id", "date_paris"])
    )
    daily_st["mech_roll7d"] = (
        daily_st.groupby("station_id")["bikes_mechanical"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
        .astype("float32")
    )
    daily_st["elec_roll7d"] = (
        daily_st.groupby("station_id")["bikes_electric"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
        .astype("float32")
    )
    daily_st["mech_j1"] = daily_st.groupby("station_id")["bikes_mechanical"].shift(1).astype("float32")
    daily_st["elec_j1"] = daily_st.groupby("station_id")["bikes_electric"].shift(1).astype("float32")

    # Effet voisinage : moyenne la veille (J-1) et temps réel (t - 30 min) des 3 stations les plus proches
    st_geo = stations.dropna(subset=["lat", "lon"]).drop_duplicates("station_id").reset_index(drop=True)
    coords = np.column_stack([st_geo["lat"].values, st_geo["lon"].values * np.cos(np.radians(45.76))])
    dist_mat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    np.fill_diagonal(dist_mat, np.inf)
    nearest_idx = np.argsort(dist_mat, axis=1)[:, :3]
    pairs = pd.DataFrame({
        "station_id": np.repeat(st_geo["station_id"].values, 3),
        "voisin_id": st_geo["station_id"].values[nearest_idx.ravel()],
    })
    voisins_j1 = (
        pairs.merge(
            daily_st[["station_id", "date_paris", "mech_j1", "elec_j1"]],
            left_on="voisin_id",
            right_on="station_id",
            suffixes=("", "_v"),
        )
        .groupby(["station_id", "date_paris"])[["mech_j1", "elec_j1"]]
        .mean()
        .rename(columns={"mech_j1": "voisin_mech_lag24h", "elec_j1": "voisin_elec_lag24h"})
        .reset_index()
    )
    for c in ["voisin_mech_lag24h", "voisin_elec_lag24h"]:
        voisins_j1[c] = voisins_j1[c].astype("float32")

    # Disponibilité moyenne des 3 stations voisines à t - 30 min (grille matricielle compacte)
    st_ids_geo = st_geo["station_id"].to_numpy()
    st_to_pos = {int(sid): pos for pos, sid in enumerate(st_ids_geo)}
    ts_sec = (df_open["horodate"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype="int64")
    unique_ts = np.unique(ts_sec)
    row_ts_idx = np.searchsorted(unique_ts, ts_sec)
    row_st_pos = df_open["station_id"].map(st_to_pos).fillna(-1).to_numpy(dtype="int32")
    valid_geo = row_st_pos >= 0

    m_grid = np.full((len(unique_ts), len(st_ids_geo)), np.nan, dtype="float32")
    e_grid = np.full((len(unique_ts), len(st_ids_geo)), np.nan, dtype="float32")
    m_grid[row_ts_idx[valid_geo], row_st_pos[valid_geo]] = df_open.loc[valid_geo, "bikes_mechanical"].to_numpy(dtype="float32")
    e_grid[row_ts_idx[valid_geo], row_st_pos[valid_geo]] = df_open.loc[valid_geo, "bikes_electric"].to_numpy(dtype="float32")

    v_mech = np.zeros_like(m_grid)
    v_elec = np.zeros_like(e_grid)
    cnt_v = np.zeros_like(m_grid)
    for k_v in range(3):
        nb_m = m_grid[:, nearest_idx[:, k_v]]
        nb_e = e_grid[:, nearest_idx[:, k_v]]
        ok_nb = ~np.isnan(nb_m)
        v_mech += np.where(ok_nb, nb_m, 0.0)
        v_elec += np.where(ok_nb, nb_e, 0.0)
        cnt_v += ok_nb
    v_mech = np.where(cnt_v > 0, v_mech / np.maximum(cnt_v, 1.0), np.nan).astype("float32")
    v_elec = np.where(cnt_v > 0, v_elec / np.maximum(cnt_v, 1.0), np.nan).astype("float32")
    del m_grid, e_grid, cnt_v

    ts_prev = ts_sec - 1800
    prev_idx = np.minimum(np.searchsorted(unique_ts, ts_prev), len(unique_ts) - 1)
    ok_prev = valid_geo & (unique_ts[prev_idx] == ts_prev)
    voisin_m_t30 = np.full(len(df_open), np.nan, dtype="float32")
    voisin_e_t30 = np.full(len(df_open), np.nan, dtype="float32")
    voisin_m_t30[ok_prev] = v_mech[prev_idx[ok_prev], row_st_pos[ok_prev]]
    voisin_e_t30[ok_prev] = v_elec[prev_idx[ok_prev], row_st_pos[ok_prev]]
    df_open["voisin_mech_t30"] = voisin_m_t30
    df_open["voisin_elec_t30"] = voisin_e_t30
    del v_mech, v_elec, voisin_m_t30, voisin_e_t30

    # Variables KNN spatiales pondérées par 1 / distance (t - 30 min et t - 60 min)
    coords_m = np.column_stack([
        st_geo["lat"].values * 111_320.0,
        st_geo["lon"].values * 111_320.0 * np.cos(np.radians(45.76)),
    ])
    dists_m, nn_idx = cKDTree(coords_m).query(coords_m, k=11)
    dists_m, nn_idx = dists_m[:, 1:], nn_idx[:, 1:]
    w_knn = (1.0 / np.maximum(dists_m, 20.0)).astype("float32")

    rate_grid = np.full((len(unique_ts), len(st_ids_geo)), np.nan, dtype="float32")
    vel_grid = np.full((len(unique_ts), len(st_ids_geo)), np.nan, dtype="float32")
    empty_grid = np.full((len(unique_ts), len(st_ids_geo)), np.nan, dtype="float32")
    cap_v = np.maximum(df_open.loc[valid_geo, "capacity"].to_numpy(dtype="float32"), 1.0)
    m_v = df_open.loc[valid_geo, "bikes_mechanical"].to_numpy(dtype="float32")
    rate_grid[row_ts_idx[valid_geo], row_st_pos[valid_geo]] = np.clip(m_v / cap_v, 0.0, 1.0)
    vel_grid[row_ts_idx[valid_geo], row_st_pos[valid_geo]] = df_open.loc[valid_geo, "mech_vel_30m"].to_numpy(dtype="float32")
    empty_grid[row_ts_idx[valid_geo], row_st_pos[valid_geo]] = (m_v == 0).astype("float32")

    ts_prev60 = ts_sec - 3600
    prev60_idx = np.minimum(np.searchsorted(unique_ts, ts_prev60), len(unique_ts) - 1)
    ok_prev60 = valid_geo & (unique_ts[prev60_idx] == ts_prev60)
    lags_map = [("t30", prev_idx, ok_prev), ("t60", prev60_idx, ok_prev60)]

    for k_nb in (3, 5, 10):
        num_k = np.zeros_like(rate_grid)
        den_k = np.zeros_like(rate_grid)
        for j in range(k_nb):
            val = rate_grid[:, nn_idx[:, j]]
            ok_j = ~np.isnan(val)
            wj = w_knn[None, :, j]
            num_k += np.where(ok_j, val * wj, 0.0)
            den_k += np.where(ok_j, wj, 0.0)
        grid_k = np.where(den_k > 0, num_k / np.maximum(den_k, 1e-6), np.nan).astype("float32")
        for tag, idx_l, ok_l in lags_map:
            arr_k = np.full(len(df_open), np.nan, dtype="float32")
            arr_k[ok_l] = grid_k[idx_l[ok_l], row_st_pos[ok_l]]
            df_open[f"voisin_taux_m_k{k_nb}_{tag}"] = arr_k
        del num_k, den_k, grid_k

    vel_num, vel_den = np.zeros_like(rate_grid), np.zeros_like(rate_grid)
    emp_num, emp_den = np.zeros_like(rate_grid), np.zeros_like(rate_grid)
    for j in range(5):
        wj = w_knn[None, :, j]
        vv = vel_grid[:, nn_idx[:, j]]
        ok_vv = ~np.isnan(vv)
        vel_num += np.where(ok_vv, vv * wj, 0.0)
        vel_den += np.where(ok_vv, wj, 0.0)
        ev = empty_grid[:, nn_idx[:, j]]
        ok_ev = ~np.isnan(ev)
        emp_num += np.where(ok_ev, ev * wj, 0.0)
        emp_den += np.where(ok_ev, wj, 0.0)
    knn_vel = np.where(vel_den > 0, vel_num / np.maximum(vel_den, 1e-6), np.nan).astype("float32")
    knn_emp = np.where(emp_den > 0, emp_num / np.maximum(emp_den, 1e-6), np.nan).astype("float32")
    for tag, idx_l, ok_l in lags_map:
        for fname, g_f in [("voisin_vel_m", knn_vel), ("voisin_vides_m", knn_emp)]:
            arr_f = np.full(len(df_open), np.nan, dtype="float32")
            arr_f[ok_l] = g_f[idx_l[ok_l], row_st_pos[ok_l]]
            df_open[f"{fname}_{tag}"] = arr_f
    del rate_grid, vel_grid, empty_grid, vel_num, vel_den, emp_num, emp_den, knn_vel, knn_emp

    is_tr = df_open["date_paris"] < "2025-01-01"
    top_stations = set(df_open[is_tr]["station_id"].value_counts().head(120).index)
    profil_slot = (
        df_open[is_tr]
        .groupby(["station_id", "slot", "is_weekend"])[["bikes_mechanical", "bikes_electric"]]
        .mean()
        .rename(columns={"bikes_mechanical": "mech_profil", "bikes_electric": "elec_profil"})
        .reset_index()
    )
    p_prev = profil_slot.copy()
    p_prev["slot"] = (p_prev["slot"] + 1) % 48
    p_prev = p_prev.rename(columns={"mech_profil": "mech_profil_prev", "elec_profil": "elec_profil_prev"})
    p_next = profil_slot.copy()
    p_next["slot"] = (p_next["slot"] - 1) % 48
    p_next = p_next.rename(columns={"mech_profil": "mech_profil_next", "elec_profil": "elec_profil_next"})
    p_prev2 = profil_slot.copy()
    p_prev2["slot"] = (p_prev2["slot"] + 2) % 48
    p_prev2 = p_prev2.rename(columns={"mech_profil": "mech_profil_prev2", "elec_profil": "elec_profil_prev2"})
    profil_slot = (
        profil_slot
        .merge(p_prev, on=["station_id", "slot", "is_weekend"], how="left")
        .merge(p_next, on=["station_id", "slot", "is_weekend"], how="left")
        .merge(p_prev2, on=["station_id", "slot", "is_weekend"], how="left")
    )
    profil_slot["mech_delta_profil"] = (profil_slot["mech_profil"] - profil_slot["mech_profil_prev"]).astype("float32")
    profil_slot["elec_delta_profil"] = (profil_slot["elec_profil"] - profil_slot["elec_profil_prev"]).astype("float32")
    profil_slot["mech_delta_profil_next"] = (profil_slot["mech_profil_next"] - profil_slot["mech_profil"]).astype("float32")
    profil_slot["elec_delta_profil_next"] = (profil_slot["elec_profil_next"] - profil_slot["elec_profil"]).astype("float32")
    profil_slot["mech_delta_profil_1h"] = (profil_slot["mech_profil"] - profil_slot["mech_profil_prev2"]).astype("float32")
    profil_slot["elec_delta_profil_1h"] = (profil_slot["elec_profil"] - profil_slot["elec_profil_prev2"]).astype("float32")
    profil_slot = profil_slot.drop(columns=["mech_profil_next", "elec_profil_next"])
    taux_camion = (
        df_open[is_tr]
        .groupby(["station_id", "hour"])["camion"]
        .mean()
        .rename("taux_camion_heure")
        .reset_index()
    )
    st_train = df_open[is_tr].groupby("station_id")[["capacity", "bikes_mechanical", "bikes_electric"]].mean()

    st_train = st_train.join(stations.set_index("station_id")[["altitude_m"]], how="left")
    st_train = st_train.fillna(st_train.median())
    st_train["groupe_num"] = KMeans(n_clusters=4, random_state=42).fit_predict((st_train - st_train.mean()) / st_train.std())
    groupe_map = st_train[["groupe_num"]].reset_index()

    calendar["saison_num"] = calendar["saison"].map({"Hiver": 0, "Printemps": 1, "Ete": 2, "Automne": 3}).astype("int8")

    def enrichir(d: pd.DataFrame) -> pd.DataFrame:
        d = d.merge(stations[["station_id", "altitude_m"]], on="station_id", how="left")
        d = d.merge(weather[["date_paris", "hour", "temp", "rain"]], on=["date_paris", "hour"], how="left")
        d = d.merge(calendar[["date_paris", "saison_num", "dayofweek", "is_vacances"]], on="date_paris", how="left")
        d = d.merge(profil_slot, on=["station_id", "slot", "is_weekend"], how="left")
        d["mech_gap_profil"] = (d["mech_t30"] - d["mech_profil_prev"]).astype("float32")
        d["elec_gap_profil"] = (d["elec_t30"] - d["elec_profil_prev"]).astype("float32")
        d["mech_gap_profil_1h"] = (d["mech_t60"] - d["mech_profil_prev2"]).astype("float32")
        d["elec_gap_profil_1h"] = (d["elec_t60"] - d["elec_profil_prev2"]).astype("float32")
        d = d.merge(taux_camion, on=["station_id", "hour"], how="left")
        d = d.merge(daily_st[["station_id", "date_paris", "mech_roll7d", "elec_roll7d"]], on=["station_id", "date_paris"], how="left")
        d = d.merge(voisins_j1, on=["station_id", "date_paris"], how="left")
        d = d.merge(groupe_map, on="station_id", how="left")
        d["groupe_num"] = d["groupe_num"].fillna(0).astype("int8")
        d["groupe"] = d["groupe_num"].astype(str)
        d["station_cat"] = np.where(d["station_id"].isin(top_stations), d["station_id"].astype(str), "autre")
        d["station_all"] = d["station_id"].astype(str)
        return d

    print("Entraînement des 5 modèles (Ridge, HistGB J+1, LightGBM J+1, H-1h Δy+KNN, H-30 Δy+KNN)...")
    train_lgb = enrichir(df_open[is_tr].sample(1_000_000, random_state=42).copy())
    train_hgb = train_lgb.sample(150_000, random_state=42).copy()

    cat_hgb = {}
    for col in CAT_COLS_HGB:
        cats = sorted(train_hgb[col].astype(str).unique())
        cat_hgb[col] = cats
        train_hgb[col] = pd.Categorical(train_hgb[col].astype(str), categories=cats)

    cat_lgb = {}
    for col in CAT_COLS_LGB:
        cats = sorted(train_lgb[col].astype(str).unique())
        cat_lgb[col] = cats
        train_lgb[col] = pd.Categorical(train_lgb[col].astype(str), categories=cats)

    # 1. Ridge simple (150k)
    ridge_medians = train_hgb[X_SIMPLE].astype(float).median().to_dict()
    X_tr_ridge = train_hgb[X_SIMPLE].astype(float).fillna(ridge_medians)
    ridge_mech = Ridge().fit(X_tr_ridge, train_hgb["bikes_mechanical"].values)
    ridge_elec = Ridge().fit(X_tr_ridge, train_hgb["bikes_electric"].values)

    # 2. HistGB J+1 Poisson sur taux (150k, top 120 stations) + Quantiles 10-90%
    cap_hgb = np.maximum(train_hgb["capacity"].values, 1.0)
    y_m_rate = np.clip(train_hgb["bikes_mechanical"].values / cap_hgb, 0.0, 1.0)
    y_e_rate = np.clip(train_hgb["bikes_electric"].values / cap_hgb, 0.0, 1.0)

    def fit_hgb_poisson(X, y):
        return HistGradientBoostingRegressor(
            loss="poisson", max_iter=300, learning_rate=0.05, max_leaf_nodes=63,
            min_samples_leaf=30, categorical_features=CAT_COLS_HGB,
            early_stopping=True, n_iter_no_change=15, random_state=42,
        ).fit(X, y)

    def fit_hgb_quant(X, y, q):
        return HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=150, learning_rate=0.06, max_leaf_nodes=31,
            min_samples_leaf=40, categorical_features=CAT_COLS_HGB,
            early_stopping=True, n_iter_no_change=10, random_state=42,
        ).fit(X, y)

    hgb_mech_j1 = fit_hgb_poisson(train_hgb[X_J1_HGB], y_m_rate)
    hgb_elec_j1 = fit_hgb_poisson(train_hgb[X_J1_HGB], y_e_rate)
    q10_mech = fit_hgb_quant(train_hgb[X_J1_HGB], y_m_rate, 0.10)
    q90_mech = fit_hgb_quant(train_hgb[X_J1_HGB], y_m_rate, 0.90)
    q10_elec = fit_hgb_quant(train_hgb[X_J1_HGB], y_e_rate, 0.10)
    q90_elec = fit_hgb_quant(train_hgb[X_J1_HGB], y_e_rate, 0.90)
    del train_hgb
    gc.collect()

    # 3 & 4. LightGBM Tweedie J+1 et H-30 min (1M lignes, toutes les 423 stations, poids 2x sur 2024)
    w_lgb = np.where(train_lgb["date_paris"] >= "2024-01-01", 2.0, 1.0)
    y_m_lgb = train_lgb["bikes_mechanical"].values
    y_e_lgb = train_lgb["bikes_electric"].values
    y_m_cls = en_classe(y_m_lgb)
    y_e_cls = en_classe(y_e_lgb)

    def fit_lgb_reg(X, y, n_est):
        return lgb.LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.2,
            n_estimators=n_est, learning_rate=0.05, num_leaves=63, min_child_samples=40,
            subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
            n_jobs=-1, random_state=42, verbose=-1,
        ).fit(X, y, sample_weight=w_lgb)

    def fit_lgb_clf(X, y):
        return lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=40,
            class_weight="balanced", n_jobs=-1, random_state=42, verbose=-1,
        ).fit(X, y, sample_weight=w_lgb)

    lgb_mech_j1 = fit_lgb_reg(train_lgb[X_J1_LGB], y_m_lgb, 350)
    lgb_elec_j1 = fit_lgb_reg(train_lgb[X_J1_LGB], y_e_lgb, 350)
    clf_mech_j1 = fit_lgb_clf(train_lgb[X_J1_LGB], y_m_cls)
    clf_elec_j1 = fit_lgb_clf(train_lgb[X_J1_LGB], y_e_cls)

    # 4 & 5. LightGBM H-30 Δy + KNN et LightGBM H-1h Δy + KNN
    def fit_lgb_delta(X, dy, sample_w):
        return lgb.LGBMRegressor(
            objective="regression",
            n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=40,
            subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
            n_jobs=-1, random_state=42, verbose=-1,
        ).fit(X, dy, sample_weight=sample_w)

    def fit_lgb_clf_w(X, y_c, sample_w):
        return lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=40,
            class_weight="balanced", n_jobs=-1, random_state=42, verbose=-1,
        ).fit(X, y_c, sample_weight=sample_w)

    train_h30 = train_lgb[train_lgb["mech_t30"].notna() & train_lgb["elec_t30"].notna()].copy()
    w_h30 = np.where(train_h30["date_paris"] >= "2024-01-01", 2.0, 1.0)
    dy_m_h30 = (train_h30["bikes_mechanical"].values - train_h30["mech_t30"].values).astype("float32")
    dy_e_h30 = (train_h30["bikes_electric"].values - train_h30["elec_t30"].values).astype("float32")
    lgb_mech_h30 = fit_lgb_delta(train_h30[X_H30_LGB], dy_m_h30, w_h30)
    lgb_elec_h30 = fit_lgb_delta(train_h30[X_H30_LGB], dy_e_h30, w_h30)
    clf_mech_h30 = fit_lgb_clf_w(train_h30[X_H30_LGB], en_classe(train_h30["bikes_mechanical"].values), w_h30)
    clf_elec_h30 = fit_lgb_clf_w(train_h30[X_H30_LGB], en_classe(train_h30["bikes_electric"].values), w_h30)

    train_h60 = train_lgb[train_lgb["mech_t60"].notna() & train_lgb["elec_t60"].notna()].copy()
    w_h60 = np.where(train_h60["date_paris"] >= "2024-01-01", 2.0, 1.0)
    dy_m_h60 = (train_h60["bikes_mechanical"].values - train_h60["mech_t60"].values).astype("float32")
    dy_e_h60 = (train_h60["bikes_electric"].values - train_h60["elec_t60"].values).astype("float32")
    lgb_mech_h60 = fit_lgb_delta(train_h60[X_H60_LGB], dy_m_h60, w_h60)
    lgb_elec_h60 = fit_lgb_delta(train_h60[X_H60_LGB], dy_e_h60, w_h60)
    clf_mech_h60 = fit_lgb_clf_w(train_h60[X_H60_LGB], en_classe(train_h60["bikes_mechanical"].values), w_h60)
    clf_elec_h60 = fit_lgb_clf_w(train_h60[X_H60_LGB], en_classe(train_h60["bikes_electric"].values), w_h60)

    del train_lgb, train_h30, train_h60
    gc.collect()

    modeles = {
        "h30_mode": "delta",
        "x_h60_lgb": X_H60_LGB,
        "lgb_mech_h60": lgb_mech_h60,
        "lgb_elec_h60": lgb_elec_h60,
        "clf_mech_h60": clf_mech_h60,
        "clf_elec_h60": clf_elec_h60,
        "x_simple": X_SIMPLE,
        "x_j1_hgb": X_J1_HGB,
        "x_j1_lgb": X_J1_LGB,
        "x_h30_lgb": X_H30_LGB,
        "cat_hgb": cat_hgb,
        "cat_lgb": cat_lgb,
        "ridge_medians": ridge_medians,
        "ridge_mech": ridge_mech,
        "ridge_elec": ridge_elec,
        "hgb_mech_j1": hgb_mech_j1,
        "hgb_elec_j1": hgb_elec_j1,
        "q10_mech": q10_mech,
        "q90_mech": q90_mech,
        "q10_elec": q10_elec,
        "q90_elec": q90_elec,
        "lgb_mech_j1": lgb_mech_j1,
        "lgb_elec_j1": lgb_elec_j1,
        "clf_mech_j1": clf_mech_j1,
        "clf_elec_j1": clf_elec_j1,
        "lgb_mech_h30": lgb_mech_h30,
        "lgb_elec_h30": lgb_elec_h30,
        "clf_mech_h30": clf_mech_h30,
        "clf_elec_h30": clf_elec_h30,
    }
    joblib.dump(modeles, MODELES_PATH, compress=3)

    print("Sauvegarde de l'année de test 2025 en Parquet indexé...")
    test_2025 = df_open[~is_tr & (df_open["date_paris"] <= "2025-12-31")][
        [
            "station_id", "date_paris", "hour", "slot", "is_weekend", "capacity",
            "bikes_mechanical", "bikes_electric",
            "mech_lag24h", "elec_lag24h", "mech_lag7d", "elec_lag7d",
            "mech_roll7d_slot", "elec_roll7d_slot", "mech_t30", "elec_t30", "mech_t60", "elec_t60", "camion_t30",
            "mech_vel_30m", "elec_vel_30m",
            "arr_t30", "dep_t30", "net_flow_t30", "stands_t30", "occ_t30",
            "voisin_mech_t30", "voisin_elec_t30",
            "voisin_taux_m_k3_t30", "voisin_taux_m_k5_t30", "voisin_taux_m_k10_t30",
            "voisin_vel_m_t30", "voisin_vides_m_t30",
            "voisin_taux_m_k3_t60", "voisin_taux_m_k5_t60", "voisin_taux_m_k10_t60",
            "voisin_vel_m_t60", "voisin_vides_m_t60",
        ]
    ].copy()
    del df_open
    gc.collect()

    test_2025 = enrichir(test_2025)
    test_2025["date_str"] = test_2025["date_paris"].dt.strftime("%Y-%m-%d")
    test_2025 = test_2025.drop(columns=["date_paris"]).sort_values(["station_id", "date_str", "slot"]).reset_index(drop=True)
    test_2025["station_id"] = test_2025["station_id"].astype("int32")
    float_cols = [
        "capacity", "bikes_mechanical", "bikes_electric", "temp", "rain", "altitude_m",
        "mech_profil", "elec_profil", "mech_profil_prev", "elec_profil_prev",
        "mech_profil_prev2", "elec_profil_prev2",
        "mech_delta_profil", "elec_delta_profil", "mech_delta_profil_next", "elec_delta_profil_next",
        "mech_delta_profil_1h", "elec_delta_profil_1h",
        "mech_gap_profil", "elec_gap_profil", "mech_gap_profil_1h", "elec_gap_profil_1h",
        "taux_camion_heure", "mech_lag24h", "elec_lag24h",
        "mech_lag7d", "elec_lag7d", "mech_roll7d", "elec_roll7d", "mech_roll7d_slot",
        "elec_roll7d_slot", "voisin_mech_lag24h", "voisin_elec_lag24h",
        "mech_t30", "elec_t30", "mech_t60", "elec_t60", "mech_vel_30m", "elec_vel_30m",
        "arr_t30", "dep_t30", "net_flow_t30", "stands_t30", "occ_t30",
        "voisin_mech_t30", "voisin_elec_t30",
        "voisin_taux_m_k3_t30", "voisin_taux_m_k5_t30", "voisin_taux_m_k10_t30",
        "voisin_vel_m_t30", "voisin_vides_m_t30",
        "voisin_taux_m_k3_t60", "voisin_taux_m_k5_t60", "voisin_taux_m_k10_t60",
        "voisin_vel_m_t60", "voisin_vides_m_t60",
    ]
    for col in float_cols:
        test_2025[col] = test_2025[col].astype("float32")

    test_2025.to_parquet(TEST_PARQUET_PATH, index=False, row_group_size=50_000)

    st_2025_cap = test_2025.groupby("station_id")[["capacity", "groupe_num"]].agg({"capacity": "median", "groupe_num": "first"}).reset_index()
    st_meta = st_2025_cap.merge(stations[["station_id", "nom", "commune", "altitude_m"]], on="station_id", how="left")
    st_meta["nom"] = st_meta["nom"].fillna(st_meta["station_id"].map(lambda sid: f"Station {sid}"))
    st_meta["commune"] = st_meta["commune"].fillna("Métropole de Lyon")
    st_meta = st_meta.sort_values(["nom", "station_id"]).reset_index(drop=True)

    records = []
    for row in st_meta.itertuples(index=False):
        records.append({
            "station_id": int(row.station_id),
            "nom": str(row.nom),
            "commune": str(row.commune),
            "altitude_m": None if pd.isna(row.altitude_m) else round(float(row.altitude_m), 1),
            "capacity": int(round(float(row.capacity))),
            "groupe": int(row.groupe_num),
        })
    STATIONS_PATH.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    stations[["station_id", "nom", "commune", "lat", "lon", "altitude_m"]].drop_duplicates("station_id").to_parquet(
        STATIONS_ENRICHED_CACHE_PATH, index=False
    )
    print(f"Cache prêt : {len(records)} stations, {len(test_2025):,} observations 2025.")


class VelovAppState:
    """Charge en mémoire les 5 modèles, le répertoire des stations et leurs coordonnées."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snap_lock = threading.Lock()
        self._snap_cache: dict[tuple[str, str], tuple[float, dict]] = {}

        self.modeles = joblib.load(MODELES_PATH)
        self.stations_list = json.loads(STATIONS_PATH.read_text(encoding="utf-8"))
        st_enriched_path = STATIONS_ENRICHED_CACHE_PATH if STATIONS_ENRICHED_CACHE_PATH.exists() else (DATA_DIR / "stations_enriched.parquet")
        st_geo = pd.read_parquet(
            st_enriched_path,
            columns=["station_id", "nom", "commune", "lat", "lon", "altitude_m"],
        ).drop_duplicates("station_id")
        geo_map = {
            int(r.station_id): (None if pd.isna(r.lat) else float(r.lat), None if pd.isna(r.lon) else float(r.lon))
            for r in st_geo.itertuples(index=False)
        }
        rich_names: dict[int, tuple[str, str]] = {}
        for r in st_geo.itertuples(index=False):
            rich_names[int(r.station_id)] = (str(r.nom), str(r.commune))
        for s in self.stations_list:
            lat, lon = geo_map.get(s["station_id"], (None, None))
            s["lat"] = lat
            s["lon"] = lon
            if s["station_id"] not in rich_names:
                rich_names[s["station_id"]] = (s["nom"], s.get("commune", "Métropole de Lyon"))
        self.stations_by_id = {s["station_id"]: s for s in self.stations_list}

        # Index profils + stats 2025 pour les prédictions temps réel (maintenant -> J+6)
        prof_df, stats_df = build_or_load_live_profiles(TEST_PARQUET_PATH, LIVE_PROFILES_PATH)
        self.prof_lookup: dict[tuple[int, int, int], dict] = {}
        for r in prof_df.itertuples(index=False):
            self.prof_lookup[(int(r.station_id), int(r.slot), int(r.is_weekend))] = {
                "mech_2025_slot": float(r.mech_2025_slot),
                "elec_2025_slot": float(r.elec_2025_slot),
                "mech_profil": float(r.mech_profil),
                "elec_profil": float(r.elec_profil),
                "mech_profil_prev": float(r.mech_profil_prev),
                "elec_profil_prev": float(r.elec_profil_prev),
                "mech_profil_prev2": float(r.mech_profil_prev2),
                "elec_profil_prev2": float(r.elec_profil_prev2),
                "mech_delta_profil": float(r.mech_delta_profil),
                "elec_delta_profil": float(r.elec_delta_profil),
                "mech_delta_profil_next": float(r.mech_delta_profil_next),
                "elec_delta_profil_next": float(r.elec_delta_profil_next),
                "mech_delta_profil_1h": float(r.mech_delta_profil_1h),
                "elec_delta_profil_1h": float(r.elec_delta_profil_1h),
                "taux_camion_heure": float(r.taux_camion_heure),
            }

        self.station_stats: dict[int, dict] = {}
        geo_model_rows = []
        for r in stats_df.itertuples(index=False):
            sid = int(r.station_id)
            alt = 180.0 if pd.isna(r.altitude_m) else float(r.altitude_m)
            self.station_stats[sid] = {
                "capacity_2025": float(r.capacity_2025),
                "altitude_m": alt,
                "groupe_num": int(r.groupe_num),
                "station_cat": str(r.station_cat),
                "station_all": str(r.station_all),
                "groupe": str(r.groupe),
                "mech_2025_day": float(r.mech_2025_day),
                "elec_2025_day": float(r.elec_2025_day),
            }
            lat, lon = geo_map.get(sid, (None, None))
            if lat is not None and lon is not None:
                geo_model_rows.append((sid, lat, lon, float(r.mech_2025_day), float(r.elec_2025_day)))

        self.model_sids = np.array([x[0] for x in geo_model_rows], dtype="int64")
        coords_m = np.array(
            [[x[1] * 111320.0, x[2] * 111320.0 * math.cos(math.radians(45.76))] for x in geo_model_rows],
            dtype="float64",
        )
        self.model_tree = cKDTree(coords_m)
        _, nn3 = self.model_tree.query(coords_m, k=min(4, len(geo_model_rows)))
        m_days = np.array([x[3] for x in geo_model_rows], dtype="float64")
        e_days = np.array([x[4] for x in geo_model_rows], dtype="float64")
        self.model_voisin_2025 = {
            int(self.model_sids[i]): (float(m_days[nn3[i, 1:]].mean()), float(e_days[nn3[i, 1:]].mean()))
            for i in range(len(self.model_sids))
        }
        self.global_2025_mean = (float(m_days.mean()), float(e_days.mean()))

        self.live_client = LiveDataClient(rich_names=rich_names)
        self.tile_proxy = TileProxy(TILES_DIR)

    def predict_station_datetime(self, station_id: int, dt_str: str) -> tuple[int, dict]:
        if not TEST_PARQUET_PATH.exists():
            return 404, {
                "error": "Le labo 2025 demande le fichier web_cache/test_2025.parquet (la carte temps réel et la page Le projet restent actives)."
            }
        if station_id not in self.stations_by_id:
            return 404, {"error": f"Station {station_id} introuvable dans le jeu 2025."}
        try:
            req_ts = pd.Timestamp(dt_str)
        except Exception:
            return 400, {"error": "Format de date/heure invalide. Exemple attendu : 2025-05-14T13:24."}

        snapped_ts = req_ts.round("30min")
        date_str = snapped_ts.strftime("%Y-%m-%d")
        if not ("2025-01-01" <= date_str <= "2025-12-31"):
            return 400, {"error": "Veuillez choisir une date dans l'année de test 2025 (du 01/01/2025 au 31/12/2025)."}

        slot_cible = int(snapped_ts.hour * 2 + snapped_ts.minute // 30)
        with self._lock:
            day_df = pd.read_parquet(
                TEST_PARQUET_PATH,
                filters=[("station_id", "==", station_id), ("date_str", "==", date_str)],
            )
            if day_df.empty:
                return 404, {"error": f"Aucune mesure ouverte pour cette station le {date_str} (station fermée ou panne de collecte)."}

            day_df = day_df.sort_values("slot").reset_index(drop=True)
            m = self.modeles
            cap = day_df["capacity"].values
            meca_real = day_df["bikes_mechanical"].values
            elec_real = day_df["bikes_electric"].values
            meca_cls_real = en_classe(meca_real)
            elec_cls_real = en_classe(elec_real)

            match_idx = day_df.index[day_df["slot"] == slot_cible].tolist()
            if not match_idx:
                return 404, {"error": f"Créneau {snapped_ts.strftime('%H:%M')} absent le {date_str} pour cette station."}
            i = match_idx[0]

            # Préparation des DataFrames pour chaque famille
            X_r = day_df[m["x_simple"]].astype(float).fillna(m["ridge_medians"])

            df_hgb = day_df.copy()
            for col, cats in m["cat_hgb"].items():
                s = df_hgb[col].astype(str)
                if col == "station_cat":
                    s = np.where(s.isin(cats), s, "autre")
                df_hgb[col] = pd.Categorical(s, categories=cats)
            X_h = df_hgb[m["x_j1_hgb"]]

            df_lgb = day_df.copy()
            for col, cats in m["cat_lgb"].items():
                s = df_lgb[col].astype(str)
                df_lgb[col] = pd.Categorical(np.where(s.isin(cats), s, cats[0]), categories=cats)
            X_lj = df_lgb[m["x_j1_lgb"]]
            X_lh = df_lgb[m["x_h30_lgb"]]
            X_lh60 = df_lgb[m["x_h60_lgb"]]

            # Quantiles J+1 (bande probable 10-90%)
            meca_q10 = np.clip(m["q10_mech"].predict(X_h), 0.0, 1.0) * cap
            meca_q90 = np.maximum(meca_q10, np.clip(m["q90_mech"].predict(X_h), 0.0, 1.0) * cap)
            elec_q10 = np.clip(m["q10_elec"].predict(X_h), 0.0, 1.0) * cap
            elec_q90 = np.maximum(elec_q10, np.clip(m["q90_elec"].predict(X_h), 0.0, 1.0) * cap)

            # Classifieurs équilibrés J+1, H-1h et H-30
            cls_m_j1 = m["clf_mech_j1"].predict(X_lj)
            cls_e_j1 = m["clf_elec_j1"].predict(X_lj)
            cls_m_h60 = m["clf_mech_h60"].predict(X_lh60)
            cls_e_h60 = m["clf_elec_h60"].predict(X_lh60)
            cls_m_h30 = m["clf_mech_h30"].predict(X_lh)
            cls_e_h30 = m["clf_elec_h30"].predict(X_lh)

            # Prédictions LightGBM J+1, H-1h Δy + KNN et H-30 Δy + KNN
            mp_lgb_j1 = np.clip(m["lgb_mech_j1"].predict(X_lj), 0.0, cap)
            ep_lgb_j1 = np.clip(m["lgb_elec_j1"].predict(X_lj), 0.0, cap)

            m_t60 = day_df["mech_t60"].values
            e_t60 = day_df["elec_t60"].values
            dm_h60 = m["lgb_mech_h60"].predict(X_lh60)
            de_h60 = m["lgb_elec_h60"].predict(X_lh60)
            mp_h60 = np.where(np.isnan(m_t60), mp_lgb_j1, np.clip(m_t60 + dm_h60, 0.0, cap))
            ep_h60 = np.where(np.isnan(e_t60), ep_lgb_j1, np.clip(e_t60 + de_h60, 0.0, cap))
            dm60_i = None if np.isnan(m_t60[i]) else round(float(dm_h60[i]), 1) + 0.0
            de60_i = None if np.isnan(e_t60[i]) else round(float(de_h60[i]), 1) + 0.0
            valid_p60m, valid_p60e = ~np.isnan(m_t60), ~np.isnan(e_t60)
            pers60_mae_m = round(float(np.mean(np.abs(m_t60[valid_p60m] - meca_real[valid_p60m]))), 2) if valid_p60m.any() else None
            pers60_mae_e = round(float(np.mean(np.abs(e_t60[valid_p60e] - elec_real[valid_p60e]))), 2) if valid_p60e.any() else None

            m_t30 = day_df["mech_t30"].values
            e_t30 = day_df["elec_t30"].values
            dm_h30 = m["lgb_mech_h30"].predict(X_lh)
            de_h30 = m["lgb_elec_h30"].predict(X_lh)
            mp_h30 = np.where(np.isnan(m_t30), mp_lgb_j1, np.clip(m_t30 + dm_h30, 0.0, cap))
            ep_h30 = np.where(np.isnan(e_t30), ep_lgb_j1, np.clip(e_t30 + de_h30, 0.0, cap))
            dm_i = None if np.isnan(m_t30[i]) else round(float(dm_h30[i]), 1) + 0.0
            de_i = None if np.isnan(e_t30[i]) else round(float(de_h30[i]), 1) + 0.0
            valid_pm, valid_pe = ~np.isnan(m_t30), ~np.isnan(e_t30)
            pers_mae_m = round(float(np.mean(np.abs(m_t30[valid_pm] - meca_real[valid_pm]))), 2) if valid_pm.any() else None
            pers_mae_e = round(float(np.mean(np.abs(e_t30[valid_pe] - elec_real[valid_pe]))), 2) if valid_pe.any() else None

            specs = [
                (
                    "ridge", "1. Ridge (simple, J+1)", "Ridge J+1", "j1", "#94a3b8",
                    np.clip(m["ridge_mech"].predict(X_r), 0.0, cap),
                    np.clip(m["ridge_elec"].predict(X_r), 0.0, cap),
                    None, None, None, None, None, None, None, None, None, None,
                ),
                (
                    "hgb_j1", "2. HistGB J+1 (Poisson, 150k)", "HistGB J+1", "j1", "#d97706",
                    np.clip(m["hgb_mech_j1"].predict(X_h), 0.0, 1.0) * cap,
                    np.clip(m["hgb_elec_j1"].predict(X_h), 0.0, 1.0) * cap,
                    meca_q10, meca_q90, elec_q10, elec_q90, None, None, None, None, None, None,
                ),
                (
                    "lgb_j1", "3. LightGBM J+1 (Tweedie, 1M, 423 st.)", "LightGBM J+1", "j1", "#1d4ed8",
                    mp_lgb_j1, ep_lgb_j1,
                    meca_q10, meca_q90, elec_q10, elec_q90, cls_m_j1, cls_e_j1, None, None, None, None,
                ),
                (
                    "lgb_h60", "4. LightGBM H-1h Δy + KNN (1h)", "LightGBM H-1h Δy", "h60", "#7c3aed",
                    mp_h60, ep_h60,
                    None, None, None, None, cls_m_h60, cls_e_h60, dm60_i, de60_i, pers60_mae_m, pers60_mae_e,
                ),
                (
                    "lgb_h30", "5. LightGBM H-30 Δy + KNN (30 min)", "LightGBM H-30 Δy", "h30", "#15803d",
                    mp_h30, ep_h30,
                    None, None, None, None, cls_m_h30, cls_e_h30, dm_i, de_i, pers_mae_m, pers_mae_e,
                ),
            ]

            models_out = {}
            for key, label, short_lbl, horizon, color, mp, ep, mq10, mq90, eq10, eq90, cm, ce, d_m_i, d_e_i, p_m, p_e in specs:
                m_cls = cm if cm is not None else en_classe(mp)
                e_cls = ce if ce is not None else en_classe(ep)

                series = []
                for k in range(len(day_df)):
                    s = int(day_df.loc[k, "slot"])
                    hh, mm = divmod(s * 30, 60)
                    item = {
                        "slot": s,
                        "heure": f"{hh:02d}:{mm:02d}",
                        "meca_pred": round(float(mp[k]), 1),
                        "meca_real": int(round(float(meca_real[k]))),
                        "elec_pred": round(float(ep[k]), 1),
                        "elec_real": int(round(float(elec_real[k]))),
                    }
                    if mq10 is not None:
                        item["meca_q10"] = round(float(mq10[k]), 1)
                        item["meca_q90"] = round(float(mq90[k]), 1)
                        item["elec_q10"] = round(float(eq10[k]), 1)
                        item["elec_q90"] = round(float(eq90[k]), 1)
                    series.append(item)

                mp_i = round(float(mp[i]), 1)
                mr_i = int(round(float(meca_real[i])))
                ep_i = round(float(ep[i]), 1)
                er_i = int(round(float(elec_real[i])))

                models_out[key] = {
                    "label": label,
                    "short_label": short_lbl,
                    "horizon": horizon,
                    "color": color,
                    "point": {
                        "meca_pred": mp_i,
                        "meca_real": mr_i,
                        "meca_ecart": round(mp_i - mr_i, 1),
                        "meca_ecart_abs": round(abs(mp_i - mr_i), 1),
                        "meca_delta_pred": d_m_i,
                        "meca_q10": round(float(mq10[i]), 1) if mq10 is not None else None,
                        "meca_q90": round(float(mq90[i]), 1) if mq90 is not None else None,
                        "meca_etat_pred": ETAT_LABELS[int(m_cls[i])],
                        "meca_etat_real": ETAT_LABELS[int(meca_cls_real[i])],
                        "elec_pred": ep_i,
                        "elec_real": er_i,
                        "elec_ecart": round(ep_i - er_i, 1),
                        "elec_ecart_abs": round(abs(ep_i - er_i), 1),
                        "elec_delta_pred": d_e_i,
                        "elec_q10": round(float(eq10[i]), 1) if eq10 is not None else None,
                        "elec_q90": round(float(eq90[i]), 1) if eq90 is not None else None,
                        "elec_etat_pred": ETAT_LABELS[int(e_cls[i])],
                        "elec_etat_real": ETAT_LABELS[int(elec_cls_real[i])],
                    },
                    "day_mae_meca": round(float(np.mean(np.abs(mp - meca_real))), 2),
                    "day_mae_elec": round(float(np.mean(np.abs(ep - elec_real))), 2),
                    "day_mae_pers_meca": p_m,
                    "day_mae_pers_elec": p_e,
                    "day_series": series,
                }

        def clean_float(val, ndigits=1):
            return None if pd.isna(val) else round(float(val), ndigits)

        payload = {
            "station": self.stations_by_id[station_id],
            "requested_datetime": req_ts.strftime("%Y-%m-%d %H:%M"),
            "snapped_datetime": snapped_ts.strftime("%Y-%m-%d %H:%M"),
            "slot": slot_cible,
            "context": {
                "temp": clean_float(day_df.loc[i, "temp"], 1),
                "rain": clean_float(day_df.loc[i, "rain"], 1),
                "saison": SAISON_LABELS.get(int(day_df.loc[i, "saison_num"]), "") if pd.notna(day_df.loc[i, "saison_num"]) else "",
                "is_weekend": bool(int(day_df.loc[i, "is_weekend"])),
                "is_vacances": bool(int(day_df.loc[i, "is_vacances"])) if pd.notna(day_df.loc[i, "is_vacances"]) else False,
            },
            "models": models_out,
        }
        return 200, payload

    @staticmethod
    def _trip_verdict(val: float) -> str:
        if val >= 4.0:
            return "Oui"
        if val >= 1.0:
            return "Risqué"
        return "Non"

    def predict_trip(self, start_id: int, end_id: int, dt_str: str) -> tuple[int, dict]:
        if start_id not in self.stations_by_id:
            return 404, {"error": f"Station de départ {start_id} introuvable."}
        if end_id not in self.stations_by_id:
            return 404, {"error": f"Station d'arrivée {end_id} introuvable."}
        try:
            dep_req_ts = pd.Timestamp(dt_str)
        except Exception:
            return 400, {"error": "Format de date/heure invalide."}

        s_dep = self.stations_by_id[start_id]
        s_arr = self.stations_by_id[end_id]
        if None not in (s_dep.get("lat"), s_dep.get("lon"), s_arr.get("lat"), s_arr.get("lon")):
            lat1, lon1, lat2, lon2 = np.radians([s_dep["lat"], s_dep["lon"], s_arr["lat"], s_arr["lon"]])
            dlat, dlon = lat2 - lat1, lon2 - lon1
            a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
            dist_km = float(2 * 6371.0 * np.arcsin(np.sqrt(a)) * 1.25)
            duree_min = max(3, int(round(dist_km / 15.0 * 60.0 + 2.0)))
        else:
            dist_km, duree_min = None, 12

        arr_req_ts = dep_req_ts + pd.Timedelta(minutes=duree_min)
        st_d, pay_d = self.predict_station_datetime(start_id, dep_req_ts.strftime("%Y-%m-%dT%H:%M"))
        if st_d != 200:
            return st_d, pay_d
        st_a, pay_a = self.predict_station_datetime(end_id, arr_req_ts.strftime("%Y-%m-%dT%H:%M"))
        if st_a != 200:
            return st_a, pay_a

        cap_dep = float(s_dep["capacity"])
        cap_arr = float(s_arr["capacity"])
        trip_models = {}
        for key, md in pay_d["models"].items():
            ma = pay_a["models"][key]
            pd_pt, pa_pt = md["point"], ma["point"]
            bikes_dep_pred = round(pd_pt["meca_pred"] + pd_pt["elec_pred"], 1)
            bikes_dep_real = int(pd_pt["meca_real"] + pd_pt["elec_real"])
            docks_arr_pred = round(max(0.0, cap_arr - (pa_pt["meca_pred"] + pa_pt["elec_pred"])), 1)
            docks_arr_real = int(max(0, round(cap_arr - (pa_pt["meca_real"] + pa_pt["elec_real"]))))
            trip_models[key] = {
                "label": md["label"],
                "short_label": md["short_label"],
                "color": md["color"],
                "dep_meca_pred": pd_pt["meca_pred"],
                "dep_elec_pred": pd_pt["elec_pred"],
                "dep_bikes_pred": bikes_dep_pred,
                "dep_bikes_real": bikes_dep_real,
                "dep_verdict_pred": self._trip_verdict(bikes_dep_pred),
                "dep_verdict_real": self._trip_verdict(bikes_dep_real),
                "arr_docks_pred": docks_arr_pred,
                "arr_docks_real": docks_arr_real,
                "arr_verdict_pred": self._trip_verdict(docks_arr_pred),
                "arr_verdict_real": self._trip_verdict(docks_arr_real),
            }

        return 200, {
            "depart": s_dep,
            "arrivee": s_arr,
            "distance_km": None if dist_km is None else round(dist_km, 2),
            "duration_min": duree_min,
            "dep_datetime": pay_d["snapped_datetime"],
            "arr_datetime": pay_a["snapped_datetime"],
            "cap_dep": int(cap_dep),
            "cap_arr": int(cap_arr),
            "models": trip_models,
        }

    @staticmethod
    def _live_now_paris() -> pd.Timestamp:
        return pd.Timestamp.now(tz="Europe/Paris").tz_localize(None)

    def _resolve_live_target(self, mode: str, dt_str: str | None) -> tuple[int, tuple[pd.Timestamp, str] | dict]:
        now_paris = self._live_now_paris()
        if mode == "now":
            return 200, (now_paris, "now")
        if mode == "h30":
            return 200, (now_paris + pd.Timedelta(minutes=30), "lgb_h30")
        if mode == "h60":
            return 200, (now_paris + pd.Timedelta(minutes=60), "lgb_h60")
        if mode == "tomorrow":
            base = now_paris + pd.Timedelta(days=1)
            if dt_str and ":" in dt_str:
                try:
                    if "T" in dt_str or "-" in dt_str:
                        cand = pd.Timestamp(dt_str)
                        if cand.tzinfo is not None:
                            cand = cand.tz_convert("Europe/Paris").tz_localize(None)
                        return 200, (cand, "lgb_j1")
                    hh, mm = map(int, dt_str.strip().split(":")[:2])
                    return 200, (base.normalize() + pd.Timedelta(hours=hh, minutes=mm), "lgb_j1")
                except Exception:
                    pass
            return 200, (base, "lgb_j1")

        # mode == "custom" ou date/heure libre
        if not dt_str:
            return 400, {"error": "Paramètre datetime manquant."}
        try:
            target_ts = pd.Timestamp(dt_str)
            if target_ts.tzinfo is not None:
                target_ts = target_ts.tz_convert("Europe/Paris").tz_localize(None)
        except Exception:
            return 400, {"error": "Format de date/heure invalide."}

        if target_ts < now_paris - pd.Timedelta(minutes=20):
            return 400, {"error": "Choisissez un horaire à venir (utilisez Labo pour les données historiques 2025)."}
        if target_ts > now_paris + pd.Timedelta(days=6, hours=12):
            return 400, {"error": "Les prévisions temps réel couvrent jusqu'à 6 jours à l'avance."}

        lead_min = (target_ts - now_paris).total_seconds() / 60.0
        if lead_min <= 10.0:
            horizon = "now"
        elif lead_min <= 45.0:
            horizon = "lgb_h30"
        elif lead_min <= 90.0:
            horizon = "lgb_h60"
        else:
            horizon = "lgb_j1"
        return 200, (target_ts, horizon)

    def _get_live_predictions_cached(
        self, target_ts: pd.Timestamp, horizon: str, force_refresh: bool = False
    ) -> tuple[list[dict], dict[int, dict], dict, dict[tuple[str, int], tuple[float, float]], int]:
        gbfs_stations, past_snap, gbfs_updated = self.live_client.get_gbfs_snapshot(force_refresh=force_refresh)
        weather_map = self.live_client.get_weather_map()

        slot_key = target_ts.strftime("%Y-%m-%d_%H:%M") if horizon == "now" else target_ts.round("30min").strftime("%Y-%m-%d_%H:%M")
        cache_key = (horizon, slot_key)
        now_mono = time.monotonic()

        if not force_refresh:
            with self._snap_lock:
                cached = self._snap_cache.get(cache_key)
                if cached and (now_mono - cached[0]) < 15.0:
                    c = cached[1]
                    return c["gbfs"], c["preds"], c["meta"], weather_map, gbfs_updated

        with self._lock:
            preds, meta = compute_live_predictions(
                gbfs_stations=gbfs_stations,
                past_snap=past_snap,
                target_ts=target_ts,
                horizon=horizon,
                weather_map=weather_map,
                modeles=self.modeles,
                prof_lookup=self.prof_lookup,
                station_stats=self.station_stats,
                model_tree=self.model_tree,
                model_sids=self.model_sids,
                model_voisin_2025=self.model_voisin_2025,
                global_2025_mean=self.global_2025_mean,
            )

        with self._snap_lock:
            self._snap_cache[cache_key] = (now_mono, {"gbfs": gbfs_stations, "preds": preds, "meta": meta})
            if len(self._snap_cache) > 24:
                oldest = min(self._snap_cache.items(), key=lambda kv: kv[1][0])[0]
                del self._snap_cache[oldest]

        return gbfs_stations, preds, meta, weather_map, gbfs_updated

    def get_live_map(self, mode: str, dt_str: str | None, force_refresh: bool = False) -> tuple[int, dict]:
        code, res = self._resolve_live_target(mode, dt_str)
        if code != 200:
            return code, res  # type: ignore[return-value]
        target_ts, horizon = res  # type: ignore[misc]
        try:
            gbfs_stations, preds, meta, _, gbfs_updated = self._get_live_predictions_cached(
                target_ts, horizon, force_refresh=force_refresh
            )
        except Exception as exc:
            return 503, {"error": f"Flux Grand Lyon temporairement indisponible ({exc})."}

        now_paris = self._live_now_paris()
        out_stations = []
        for st in gbfs_stations:
            sid = st["station_id"]
            p = preds[sid]
            st_meta = self.station_stats.get(sid)
            alt_val = None if (st_meta is None or math.isnan(st_meta["altitude_m"])) else round(st_meta["altitude_m"])
            out_stations.append({
                "station_id": sid,
                "nom": st["nom"],
                "address": st["address"],
                "commune": st["commune"],
                "lat": st["lat"],
                "lon": st["lon"],
                "capacity": st["capacity"],
                "altitude_m": alt_val,
                "is_open": st["is_open"],
                "meca": p["meca"],
                "elec": p["elec"],
                "total": p["total"],
                "docks": p["docks"],
                "live_meca": st["live_meca"],
                "live_elec": st["live_elec"],
                "live_total": st["live_total"],
                "live_docks": st["live_docks"],
            })

        return 200, {
            "mode": mode,
            "server_now": now_paris.strftime("%Y-%m-%d %H:%M"),
            "gbfs_updated_ts": gbfs_updated,
            "meta": meta,
            "count": len(out_stations),
            "stations": out_stations,
        }

    def get_live_station(self, station_id: int, mode: str, dt_str: str | None) -> tuple[int, dict]:
        code, res = self._resolve_live_target(mode, dt_str)
        if code != 200:
            return code, res  # type: ignore[return-value]
        target_ts, horizon = res  # type: ignore[misc]
        try:
            gbfs_stations, preds, meta, weather_map, gbfs_updated = self._get_live_predictions_cached(target_ts, horizon)
        except Exception as exc:
            return 503, {"error": f"Flux Grand Lyon temporairement indisponible ({exc})."}

        by_id = {st["station_id"]: st for st in gbfs_stations}
        if station_id not in by_id:
            return 404, {"error": f"Station {station_id} introuvable dans le flux Grand Lyon."}
        st = by_id[station_id]
        p = preds[station_id]
        st_meta = self.station_stats.get(station_id)
        alt_val = None if (st_meta is None or math.isnan(st_meta["altitude_m"])) else round(st_meta["altitude_m"])

        open_m = [s["live_meca"] for s in gbfs_stations if s["is_open"]]
        open_e = [s["live_elec"] for s in gbfs_stations if s["is_open"]]
        ratio_m = float(np.clip((np.mean(open_m) if open_m else self.global_2025_mean[0]) / max(self.global_2025_mean[0], 0.5), 0.60, 1.40))
        ratio_e = float(np.clip((np.mean(open_e) if open_e else self.global_2025_mean[1]) / max(self.global_2025_mean[1], 0.5), 0.60, 1.40))

        with self._lock:
            day_series = predict_live_day_curve(
                st=st,
                target_date_str=meta["snapped_datetime"][:10],
                weather_map=weather_map,
                modeles=self.modeles,
                prof_lookup=self.prof_lookup,
                station_stats=self.station_stats,
                model_tree=self.model_tree,
                model_sids=self.model_sids,
                model_voisin_2025=self.model_voisin_2025,
                global_2025_mean=self.global_2025_mean,
                fleet_ratios=(ratio_m, ratio_e),
                anchor_dt_str=meta["snapped_datetime"],
                anchor_val=(p["meca"], p["elec"]),
            )

        # Stations voisines les plus proches (< 800 m)
        nearby = []
        for other in gbfs_stations:
            if other["station_id"] == station_id or not other["is_open"]:
                continue
            d_m = haversine_m(st["lat"], st["lon"], other["lat"], other["lon"])
            if d_m <= 800.0:
                op = preds[other["station_id"]]
                nearby.append({
                    "station_id": other["station_id"],
                    "nom": other["nom"],
                    "distance_m": int(round(d_m)),
                    "walk_min": max(1, int(round(d_m / 75.0))),
                    "meca": op["meca"],
                    "elec": op["elec"],
                    "total": op["total"],
                    "docks": op["docks"],
                    "capacity": other["capacity"],
                })
        nearby.sort(key=lambda x: x["distance_m"])

        return 200, {
            "meta": meta,
            "gbfs_updated_ts": gbfs_updated,
            "station": {
                **st,
                "altitude_m": alt_val,
                "meca": p["meca"],
                "elec": p["elec"],
                "total": p["total"],
                "docks": p["docks"],
            },
            "day_series": day_series,
            "nearby": nearby[:3],
        }

    def get_live_trip(self, start_id: int, end_id: int, mode: str, dt_str: str | None) -> tuple[int, dict]:
        code, res = self._resolve_live_target(mode, dt_str)
        if code != 200:
            return code, res  # type: ignore[return-value]
        dep_ts, dep_horizon = res  # type: ignore[misc]
        try:
            gbfs_stations, dep_preds, dep_meta, _, gbfs_updated = self._get_live_predictions_cached(dep_ts, dep_horizon)
        except Exception as exc:
            return 503, {"error": f"Flux Grand Lyon temporairement indisponible ({exc})."}

        by_id = {st["station_id"]: st for st in gbfs_stations}
        if start_id not in by_id:
            return 404, {"error": f"Station de départ {start_id} introuvable."}
        if end_id not in by_id:
            return 404, {"error": f"Station d'arrivée {end_id} introuvable."}

        s_dep = by_id[start_id]
        s_arr = by_id[end_id]
        route = self.live_client.get_cycling_route(s_dep["lat"], s_dep["lon"], s_arr["lat"], s_arr["lon"])

        arr_ts = dep_ts + pd.Timedelta(minutes=route["duration_min"])
        now_paris = self._live_now_paris()
        lead_arr = (arr_ts - now_paris).total_seconds() / 60.0
        if lead_arr <= 10.0:
            arr_horizon = "now"
        elif lead_arr <= 45.0:
            arr_horizon = "lgb_h30"
        elif lead_arr <= 90.0:
            arr_horizon = "lgb_h60"
        else:
            arr_horizon = "lgb_j1"

        _, arr_preds, arr_meta, _, _ = self._get_live_predictions_cached(arr_ts, arr_horizon)

        p_dep = dep_preds[start_id]
        p_arr = arr_preds[end_id]

        # Recherche d'alternatives proches (< 550 m) si départ tendu ou arrivée presque pleine
        dep_alts = []
        if (not s_dep["is_open"]) or p_dep["total"] < 3.5:
            for other in gbfs_stations:
                if other["station_id"] == start_id or not other["is_open"]:
                    continue
                d_m = haversine_m(s_dep["lat"], s_dep["lon"], other["lat"], other["lon"])
                op = dep_preds[other["station_id"]]
                if d_m <= 550.0 and op["total"] >= max(3.5, p_dep["total"] + 1.5):
                    dep_alts.append({
                        "station_id": other["station_id"],
                        "nom": other["nom"],
                        "distance_m": int(round(d_m)),
                        "walk_min": max(1, int(round(d_m / 75.0))),
                        "total": op["total"],
                        "meca": op["meca"],
                        "elec": op["elec"],
                    })
            dep_alts.sort(key=lambda x: (-x["total"], x["distance_m"]))

        arr_alts = []
        if (not s_arr["is_open"]) or p_arr["docks"] < 3.5:
            for other in gbfs_stations:
                if other["station_id"] == end_id or not other["is_open"]:
                    continue
                d_m = haversine_m(s_arr["lat"], s_arr["lon"], other["lat"], other["lon"])
                op = arr_preds[other["station_id"]]
                if d_m <= 550.0 and op["docks"] >= max(3.5, p_arr["docks"] + 1.5):
                    arr_alts.append({
                        "station_id": other["station_id"],
                        "nom": other["nom"],
                        "distance_m": int(round(d_m)),
                        "walk_min": max(1, int(round(d_m / 75.0))),
                        "docks": op["docks"],
                        "capacity": other["capacity"],
                    })
            arr_alts.sort(key=lambda x: (-x["docks"], x["distance_m"]))

        return 200, {
            "mode": mode,
            "gbfs_updated_ts": gbfs_updated,
            "dep_datetime": dep_ts.strftime("%Y-%m-%d %H:%M"),
            "arr_datetime": arr_ts.strftime("%Y-%m-%d %H:%M"),
            "distance_km": route["distance_km"],
            "duration_min": route["duration_min"],
            "route": route,
            "dep_meta": dep_meta,
            "arr_meta": arr_meta,
            "depart": {
                **s_dep,
                "meca": p_dep["meca"],
                "elec": p_dep["elec"],
                "total": p_dep["total"],
                "docks": p_dep["docks"],
                "verdict": self._trip_verdict(p_dep["total"]),
                "alternatives": dep_alts[:2],
            },
            "arrivee": {
                **s_arr,
                "meca": p_arr["meca"],
                "elec": p_arr["elec"],
                "total": p_arr["total"],
                "docks": p_arr["docks"],
                "verdict": self._trip_verdict(p_arr["docks"]),
                "alternatives": arr_alts[:2],
            },
        }


def make_handler(state: VelovAppState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_bytes(self, status: int, content_type: str, body: bytes, cache_control: str = "no-store") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", cache_control)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, data: object) -> None:
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html", "/dev", "/projet"):
                self._send_bytes(200, "text/html; charset=utf-8", INDEX_PATH.read_bytes())
                return

            if parsed.path.startswith("/static/"):
                rel = unquote(parsed.path[len("/static/"):]).lstrip("/")
                target = (STATIC_DIR / rel).resolve()
                if not target.is_relative_to(STATIC_DIR.resolve()) or not target.is_file():
                    self._send_json(404, {"error": "Ressource statique introuvable."})
                    return
                ctype, _ = mimetypes.guess_type(str(target))
                if target.suffix == ".woff2":
                    ctype = "font/woff2"
                elif target.suffix == ".css":
                    ctype = "text/css; charset=utf-8"
                elif target.suffix == ".js":
                    ctype = "application/javascript; charset=utf-8"
                self._send_bytes(200, ctype or "application/octet-stream", target.read_bytes(), "public, max-age=86400")
                return

            if parsed.path.startswith("/ofm/"):
                sub = unquote(parsed.path[len("/ofm/"):])
                host_hdr = self.headers.get("Host") or "127.0.0.1:8000"
                proto = (self.headers.get("X-Forwarded-Proto") or "http").split(",")[0].strip()
                status, ctype, data = state.tile_proxy.get_ofm_asset(sub, host_hdr, scheme=proto)
                if status == 200 and data is not None:
                    self._send_bytes(200, ctype, data, "public, max-age=86400")
                    return
                self._send_json(status, {"error": "Ressource cartographique indisponible."})
                return

            if parsed.path.startswith("/tiles/"):
                parts = parsed.path.strip("/").split("/")
                if len(parts) == 5 and parts[4].endswith(".png"):
                    _, style, z_s, x_s, y_file = parts
                    try:
                        z, x, y = int(z_s), int(x_s), int(y_file[:-4])
                    except ValueError:
                        self._send_json(400, {"error": "Coordonnées de tuile invalides."})
                        return
                    status, tile_bytes = state.tile_proxy.get_tile(style, z, x, y)
                    if status == 200 and tile_bytes:
                        self._send_bytes(200, "image/png", tile_bytes, "public, max-age=86400")
                        return
                    self._send_json(status, {"error": "Tuile indisponible."})
                    return

            if parsed.path == "/api/live/map":
                qs = parse_qs(parsed.query)
                mode = qs.get("mode", ["now"])[0]
                dt_raw = qs.get("datetime", [""])[0] or None
                force = qs.get("refresh", ["0"])[0] == "1"
                status, payload = state.get_live_map(mode, dt_raw, force_refresh=force)
                self._send_json(status, payload)
                return

            if parsed.path == "/api/live/station":
                qs = parse_qs(parsed.query)
                sid_raw = qs.get("station_id", [""])[0]
                mode = qs.get("mode", ["now"])[0]
                dt_raw = qs.get("datetime", [""])[0] or None
                try:
                    sid = int(sid_raw)
                except ValueError:
                    self._send_json(400, {"error": "Paramètre station_id invalide."})
                    return
                status, payload = state.get_live_station(sid, mode, dt_raw)
                self._send_json(status, payload)
                return

            if parsed.path == "/api/live/trip":
                qs = parse_qs(parsed.query)
                start_raw = qs.get("start_id", [""])[0]
                end_raw = qs.get("end_id", [""])[0]
                mode = qs.get("mode", ["now"])[0]
                dt_raw = qs.get("datetime", [""])[0] or None
                try:
                    start_id = int(start_raw)
                    end_id = int(end_raw)
                except ValueError:
                    self._send_json(400, {"error": "Paramètres start_id ou end_id invalides."})
                    return
                status, payload = state.get_live_trip(start_id, end_id, mode, dt_raw)
                self._send_json(status, payload)
                return

            if parsed.path == "/api/route":
                qs = parse_qs(parsed.query)
                try:
                    lat1 = float(qs["start_lat"][0])
                    lon1 = float(qs["start_lon"][0])
                    lat2 = float(qs["end_lat"][0])
                    lon2 = float(qs["end_lon"][0])
                except (KeyError, ValueError):
                    self._send_json(400, {"error": "Paramètres de coordonnées invalides."})
                    return
                self._send_json(200, state.live_client.get_cycling_route(lat1, lon1, lat2, lon2))
                return

            if parsed.path == "/api/stations":
                self._send_json(200, state.stations_list)
                return

            if parsed.path == "/api/predict":
                qs = parse_qs(parsed.query)
                sid_raw = qs.get("station_id", [""])[0]
                dt_raw = qs.get("datetime", [""])[0]
                try:
                    sid = int(sid_raw)
                except ValueError:
                    self._send_json(400, {"error": "Paramètre station_id invalide."})
                    return
                status, payload = state.predict_station_datetime(sid, dt_raw)
                self._send_json(status, payload)
                return

            if parsed.path == "/api/trip":
                qs = parse_qs(parsed.query)
                start_raw = qs.get("start_id", [""])[0]
                end_raw = qs.get("end_id", [""])[0]
                dt_raw = qs.get("datetime", [""])[0]
                try:
                    start_id = int(start_raw)
                    end_id = int(end_raw)
                except ValueError:
                    self._send_json(400, {"error": "Paramètres start_id ou end_id invalides."})
                    return
                status, payload = state.predict_trip(start_id, end_id, dt_raw)
                self._send_json(status, payload)
                return

            self._send_json(404, {"error": "Route inconnue."})

        def log_message(self, format: str, *args) -> None:
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Site web local comparant 4 modèles Vélo'v Lyon")
    parser.add_argument("--prepare", action="store_true", help="Construit uniquement le cache web_cache/ puis quitte")
    parser.add_argument("--force", action="store_true", help="Reconstruit le cache web_cache/")
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"),
        help="Adresse IP d'écoute (défaut: 0.0.0.0 si PORT est défini, sinon 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8000")),
        help="Port HTTP d'écoute (défaut: PORT ou 8000)",
    )
    args = parser.parse_args()

    prepare_cache(force=args.force)
    if args.prepare:
        return

    state = VelovAppState()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Serveur Vélo'v multi-modèles démarré sur http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
