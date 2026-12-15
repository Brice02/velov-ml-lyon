"""Services temps réel pour Vélo'v Lyon (GBFS Grand Lyon, Open-Meteo, OSRM, OpenFreeMap/IGN)."""

from __future__ import annotations

import datetime as dt
import json
import math
import threading
import time
import urllib.request
from collections import OrderedDict, deque
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

GBFS_INFO_URL = "https://download.data.grandlyon.com/files/rdata/jcd_jcdecaux.jcdvelov/station_information.json"
GBFS_STATUS_URL = "https://download.data.grandlyon.com/files/rdata/jcd_jcdecaux.jcdvelov/station_status.json"
OPEN_METEO_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=45.7640&longitude=4.8357"
    "&hourly=temperature_2m,precipitation"
    "&timezone=Europe%2FParis&forecast_days=7"
)
OSRM_ROUTE_URL = (
    "https://router.project-osrm.org/route/v1/cycling/{lon1:.6f},{lat1:.6f};{lon2:.6f},{lat2:.6f}"
    "?overview=full&geometries=geojson"
)
TILE_UPSTREAMS = {
    "positron": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    "ign": "https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2&STYLE=normal&FORMAT=image/png&TILEMATRIXSET=PM&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}",
    "dark": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
}
OFM_ORIGIN = "https://tiles.openfreemap.org"

VACANCES_ZONE_A_RANGES = [
    # 2025
    ("2025-01-01", "2025-01-05"), ("2025-02-22", "2025-03-09"), ("2025-04-19", "2025-05-04"),
    ("2025-07-05", "2025-08-31"), ("2025-10-18", "2025-11-02"), ("2025-12-20", "2026-01-04"),
    # 2026
    ("2026-02-07", "2026-02-22"), ("2026-04-04", "2026-04-19"), ("2026-07-04", "2026-08-31"),
    ("2026-10-17", "2026-11-01"), ("2026-12-19", "2027-01-03"),
    # 2027
    ("2027-02-13", "2027-02-28"), ("2027-04-10", "2027-04-25"), ("2027-07-08", "2027-09-01"),
    ("2027-10-23", "2027-11-07"), ("2027-12-18", "2028-01-02"),
]


def _fetch_bytes(url: str, timeout: float = 8.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "VelovLyonApp/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def is_vacances_zone_a(ts: pd.Timestamp) -> int:
    """Indique si la date appartient aux vacances scolaires de l'académie de Lyon (Zone A)."""
    d_str = ts.strftime("%Y-%m-%d")
    for start_s, end_s in VACANCES_ZONE_A_RANGES:
        if start_s <= d_str <= end_s:
            return 1
    return 0


def saison_num_from_date(ts: pd.Timestamp) -> int:
    """Encode la saison météorologique (0: Hiver, 1: Printemps, 2: Été, 3: Automne)."""
    m = ts.month
    if m in (12, 1, 2):
        return 0
    if m in (3, 4, 5):
        return 1
    if m in (6, 7, 8):
        return 2
    return 3


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance géodésique en mètres entre deux coordonnées WGS84."""
    r1, o1, r2, o2 = map(math.radians, (lat1, lon1, lat2, lon2))
    dlat, dlon = r2 - r1, o2 - o1
    a = math.sin(dlat / 2) ** 2 + math.cos(r1) * math.cos(r2) * math.sin(dlon / 2) ** 2
    return 2.0 * 6371000.0 * math.asin(math.sqrt(min(1.0, a)))


def clean_gbfs_name(raw: str) -> str:
    """Met en forme un nom GBFS majuscule quand aucun nom enrichi n'est disponible."""
    low_words = {"de", "du", "des", "la", "le", "les", "et", "en", "à", "au", "aux", "l'", "d'", "sur", "sous"}
    parts = raw.strip().replace("_", " ").split()
    out = []
    for idx, w in enumerate(parts):
        lw = w.lower()
        if idx > 0 and lw in low_words:
            out.append(lw)
        elif lw in ("insa", "sncf", "tcl", "en", "ens", "chu", "lyon"):
            out.append(w.upper() if lw != "lyon" else "Lyon")
        else:
            out.append(w.capitalize())
    return " ".join(out)


def build_or_load_live_profiles(test_parquet_path: Path, out_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extrait la table compacte (station_id, slot, is_weekend) et les moyennes 2025 par station."""
    station_stats_path = out_path.with_name("live_station_stats.parquet")
    if out_path.exists() and station_stats_path.exists():
        return pd.read_parquet(out_path), pd.read_parquet(station_stats_path)

    cols = [
        "station_id", "slot", "is_weekend", "hour", "capacity", "altitude_m",
        "groupe_num", "station_cat", "station_all", "groupe",
        "bikes_mechanical", "bikes_electric",
        "mech_profil", "elec_profil", "mech_profil_prev", "elec_profil_prev",
        "mech_profil_prev2", "elec_profil_prev2", "mech_delta_profil", "elec_delta_profil",
        "mech_delta_profil_next", "elec_delta_profil_next", "mech_delta_profil_1h", "elec_delta_profil_1h",
        "taux_camion_heure",
    ]
    df = pd.read_parquet(test_parquet_path, columns=cols)

    # Moyennes empiriques 2025 par (station, créneau, week-end) et profils statiques déjà calculés sur 2023-2024
    grouped = (
        df.groupby(["station_id", "slot", "is_weekend"], observed=True)
        .agg(
            mech_2025_slot=("bikes_mechanical", "mean"),
            elec_2025_slot=("bikes_electric", "mean"),
            mech_profil=("mech_profil", "first"),
            elec_profil=("elec_profil", "first"),
            mech_profil_prev=("mech_profil_prev", "first"),
            elec_profil_prev=("elec_profil_prev", "first"),
            mech_profil_prev2=("mech_profil_prev2", "first"),
            elec_profil_prev2=("elec_profil_prev2", "first"),
            mech_delta_profil=("mech_delta_profil", "first"),
            elec_delta_profil=("elec_delta_profil", "first"),
            mech_delta_profil_next=("mech_delta_profil_next", "first"),
            elec_delta_profil_next=("elec_delta_profil_next", "first"),
            mech_delta_profil_1h=("mech_delta_profil_1h", "first"),
            elec_delta_profil_1h=("elec_delta_profil_1h", "first"),
            taux_camion_heure=("taux_camion_heure", "first"),
        )
        .reset_index()
    )
    st_stats = (
        df.groupby("station_id", observed=True)
        .agg(
            capacity_2025=("capacity", "median"),
            altitude_m=("altitude_m", "first"),
            groupe_num=("groupe_num", "first"),
            station_cat=("station_cat", "first"),
            station_all=("station_all", "first"),
            groupe=("groupe", "first"),
            mech_2025_day=("bikes_mechanical", "mean"),
            elec_2025_day=("bikes_electric", "mean"),
        )
        .reset_index()
    )
    for col in grouped.select_dtypes(include=["float64"]).columns:
        grouped[col] = grouped[col].astype("float32")
    for col in st_stats.select_dtypes(include=["float64"]).columns:
        st_stats[col] = st_stats[col].astype("float32")

    grouped.to_parquet(out_path, index=False)
    st_stats.to_parquet(station_stats_path, index=False)
    return grouped, st_stats


class TileProxy:
    """Proxy avec cache disque local pour les tuiles raster (Esri / IGN) et vectorielles OpenFreeMap."""

    def __init__(self, tiles_dir: Path) -> None:
        self.tiles_dir = tiles_dir
        self.ofm_dir = tiles_dir / "ofm"
        self._lock = threading.Lock()

    def get_tile(self, style: str, z: int, x: int, y: int) -> tuple[int, bytes | None]:
        if style not in TILE_UPSTREAMS or not (10 <= z <= 18) or x < 0 or y < 0:
            return 400, None
        max_coord = 1 << z
        if x >= max_coord or y >= max_coord:
            return 400, None

        cache_path = self.tiles_dir / style / str(z) / str(x) / f"{y}.png"
        if cache_path.exists():
            return 200, cache_path.read_bytes()

        url = TILE_UPSTREAMS[style].format(z=z, x=x, y=y)
        try:
            data = _fetch_bytes(url, timeout=8.0)
            if len(data) < 100:
                return 502, None
            with self._lock:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(cache_path)
            return 200, data
        except Exception:
            return 502, None

    def get_ofm_asset(self, raw_subpath: str, host_header: str, scheme: str = "http") -> tuple[int, str, bytes | None]:
        """Proxy avec cache local pour OpenFreeMap (styles JSON, planet TileJSON, polices PBF, tuiles MVT)."""
        clean = raw_subpath.lstrip("/")
        if not clean or ".." in clean.split("/"):
            return 400, "application/json; charset=utf-8", None

        cache_rel = clean
        if cache_rel == "planet":
            cache_rel = "planet.json"
        elif cache_rel.startswith("styles/") and not cache_rel.endswith(".json"):
            cache_rel = f"{cache_rel}.json"

        cache_path = (self.ofm_dir / cache_rel).resolve()
        if not cache_path.is_relative_to(self.ofm_dir.resolve()):
            return 403, "application/json; charset=utf-8", None

        if cache_path.exists():
            data = cache_path.read_bytes()
        else:
            quoted = quote(clean, safe="/,:@._-")
            url = f"{OFM_ORIGIN}/{quoted}"
            try:
                data = _fetch_bytes(url, timeout=10.0)
            except Exception:
                return 502, "application/json; charset=utf-8", None
            with self._lock:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(cache_path)

        is_json = cache_rel.endswith(".json")
        if is_json:
            proxy_base = f"{scheme}://{host_header}/ofm".encode("utf-8")
            data = data.replace(OFM_ORIGIN.encode("utf-8"), proxy_base)
            return 200, "application/json; charset=utf-8", data
        if cache_rel.endswith(".pbf"):
            return 200, "application/x-protobuf", data
        if cache_rel.endswith(".png"):
            return 200, "image/png", data
        return 200, "application/octet-stream", data


class LiveDataClient:
    """Clients thread-safe avec TTL pour Grand Lyon GBFS, Open-Meteo et OSRM."""

    def __init__(self, rich_names: dict[int, tuple[str, str]]) -> None:
        self._rich_names = rich_names
        self._gbfs_lock = threading.Lock()
        self._info_ts = 0.0
        self._info_map: dict[int, dict] = {}
        self._status_ts = 0.0
        self._status_updated = 0
        self._status_map: dict[int, dict] = {}
        self._history: deque[tuple[float, dict[int, tuple[int, int]]]] = deque(maxlen=60)

        self._weather_lock = threading.Lock()
        self._weather_ts = 0.0
        self._weather_map: dict[tuple[str, int], tuple[float, float]] = {}

        self._route_lock = threading.Lock()
        self._route_cache: OrderedDict[tuple, dict] = OrderedDict()

    def _refresh_station_info(self, now_mono: float) -> None:
        if self._info_map and (now_mono - self._info_ts) < 600.0:
            return
        try:
            raw = json.loads(_fetch_bytes(GBFS_INFO_URL, timeout=8.0))
            parsed: dict[int, dict] = {}
            for st in raw.get("data", {}).get("stations", []):
                try:
                    sid = int(st["station_id"])
                except (KeyError, TypeError, ValueError):
                    continue
                rich_nom, rich_commune = self._rich_names.get(sid, ("", ""))
                nom = rich_nom or clean_gbfs_name(str(st.get("name", f"Station {sid}")))
                address = str(st.get("address", "")).strip()
                commune = rich_commune or "Métropole de Lyon"
                parsed[sid] = {
                    "station_id": sid,
                    "nom": nom,
                    "address": clean_gbfs_name(address) if address.isupper() else address,
                    "commune": commune,
                    "lat": float(st["lat"]),
                    "lon": float(st["lon"]),
                    "capacity": int(st.get("capacity") or 0),
                }
            if parsed:
                self._info_map = parsed
                self._info_ts = now_mono
        except Exception:
            if not self._info_map:
                raise

    def get_gbfs_snapshot(self, force_refresh: bool = False) -> tuple[list[dict], dict[int, tuple[int, int]], int]:
        """Retourne les stations GBFS fusionnées + historique glissant et l'horodatage GBFS."""
        now_mono = time.monotonic()
        with self._gbfs_lock:
            self._refresh_station_info(now_mono)
            if force_refresh or not self._status_map or (now_mono - self._status_ts) >= 20.0:
                try:
                    raw = json.loads(_fetch_bytes(GBFS_STATUS_URL, timeout=8.0))
                    parsed_st: dict[int, dict] = {}
                    hist_entry: dict[int, tuple[int, int]] = {}
                    for st in raw.get("data", {}).get("stations", []):
                        try:
                            sid = int(st["station_id"])
                        except (KeyError, TypeError, ValueError):
                            continue
                        vt = {x.get("vehicle_type_id"): int(x.get("count") or 0) for x in st.get("vehicle_types_available", [])}
                        mech = vt.get("mechanical", 0)
                        elec = vt.get("electrical", 0)
                        if mech == 0 and elec == 0 and int(st.get("num_bikes_available") or 0) > 0 and not vt:
                            mech = int(st.get("num_bikes_available") or 0)
                        docks = int(st.get("num_docks_available") or 0)
                        is_inst = bool(st.get("is_installed", True))
                        is_open = is_inst and bool(st.get("is_renting", True))
                        parsed_st[sid] = {
                            "meca": mech,
                            "elec": elec,
                            "total": mech + elec,
                            "docks": docks,
                            "is_installed": is_inst,
                            "is_open": is_open,
                            "is_returning": bool(st.get("is_returning", True)),
                            "last_reported": int(st.get("last_reported") or 0),
                        }
                        hist_entry[sid] = (mech, elec)
                    if parsed_st:
                        self._status_map = parsed_st
                        self._status_ts = now_mono
                        self._status_updated = int(raw.get("last_updated") or time.time())
                        if not self._history or (now_mono - self._history[-1][0]) >= 90.0:
                            self._history.append((now_mono, hist_entry))
                except Exception:
                    if not self._status_map:
                        raise

            # Cherche un éventuel snapshot vieux de 20 à 45 minutes pour la vélocité réelle t - 30 min
            past_snap: dict[int, tuple[int, int]] = {}
            best_diff = 1e9
            for ts_m, snap in self._history:
                age = now_mono - ts_m
                if 1200.0 <= age <= 2700.0 and abs(age - 1800.0) < best_diff:
                    best_diff = abs(age - 1800.0)
                    past_snap = snap

            merged: list[dict] = []
            for sid in sorted(self._info_map.keys()):
                info = self._info_map[sid]
                st = self._status_map.get(sid)
                if not st or not st["is_installed"]:
                    continue
                cap = info["capacity"] or max(1, st["total"] + st["docks"])
                merged.append({
                    **info,
                    "capacity": cap,
                    "live_meca": st["meca"],
                    "live_elec": st["elec"],
                    "live_total": st["total"],
                    "live_docks": st["docks"],
                    "is_open": st["is_open"],
                    "is_returning": st["is_returning"],
                })
            return merged, past_snap, self._status_updated

    def get_weather_map(self) -> dict[tuple[str, int], tuple[float, float]]:
        """Prévisions horaires Open-Meteo pour Lyon sur 7 jours."""
        now_mono = time.monotonic()
        with self._weather_lock:
            if self._weather_map and (now_mono - self._weather_ts) < 900.0:
                return self._weather_map
            try:
                raw = json.loads(_fetch_bytes(OPEN_METEO_URL, timeout=6.0))
                hourly = raw.get("hourly", {})
                times = hourly.get("time", [])
                temps = hourly.get("temperature_2m", [])
                rains = hourly.get("precipitation", [])
                wmap: dict[tuple[str, int], tuple[float, float]] = {}
                for t_str, tc, rn in zip(times, temps, rains):
                    # Format attendu : "2026-12-13T17:00"
                    d_str, h_part = t_str.split("T")
                    h_int = int(h_part.split(":")[0])
                    wmap[(d_str, h_int)] = (
                        12.0 if tc is None else float(tc),
                        0.0 if rn is None else float(rn),
                    )
                if wmap:
                    self._weather_map = wmap
                    self._weather_ts = now_mono
            except Exception:
                pass
            return self._weather_map

    def get_cycling_route(self, lat1: float, lon1: float, lat2: float, lon2: float) -> dict:
        """Calcule l'itinéraire cyclable réel via OSRM avec repli géométrique propre."""
        key = (round(lat1, 5), round(lon1, 5), round(lat2, 5), round(lon2, 5))
        with self._route_lock:
            if key in self._route_cache:
                self._route_cache.move_to_end(key)
                return self._route_cache[key]

        result = None
        url = OSRM_ROUTE_URL.format(lon1=lon1, lat1=lat1, lon2=lon2, lat2=lat2)
        try:
            raw = json.loads(_fetch_bytes(url, timeout=4.0))
            routes = raw.get("routes") or []
            if routes:
                r0 = routes[0]
                coords_lonlat = r0["geometry"]["coordinates"]
                coords_latlon = [[round(float(c[1]), 6), round(float(c[0]), 6)] for c in coords_lonlat]
                dist_km = round(float(r0["distance"]) / 1000.0, 2)
                # Ajout de 2 min de prise et dépose en station
                dur_min = max(3, int(round(float(r0["duration"]) / 60.0 + 2.0)))
                result = {
                    "coordinates": coords_latlon,
                    "distance_km": dist_km,
                    "duration_min": dur_min,
                    "source": "osrm",
                }
        except Exception:
            result = None

        if result is None:
            dist_km = round(haversine_m(lat1, lon1, lat2, lon2) / 1000.0 * 1.25, 2)
            dur_min = max(3, int(round(dist_km / 15.0 * 60.0 + 2.0)))
            result = {
                "coordinates": [[round(lat1, 6), round(lon1, 6)], [round(lat2, 6), round(lon2, 6)]],
                "distance_km": dist_km,
                "duration_min": dur_min,
                "source": "haversine",
            }

        with self._route_lock:
            self._route_cache[key] = result
            if len(self._route_cache) > 256:
                self._route_cache.popitem(last=False)
        return result


def compute_live_predictions(
    *,
    gbfs_stations: list[dict],
    past_snap: dict[int, tuple[int, int]],
    target_ts: pd.Timestamp,
    horizon: str,
    weather_map: dict[tuple[str, int], tuple[float, float]],
    modeles: dict,
    prof_lookup: dict[tuple[int, int, int], dict],
    station_stats: dict[int, dict],
    model_tree: cKDTree,
    model_sids: np.ndarray,
    model_voisin_2025: dict[int, tuple[float, float]],
    global_2025_mean: tuple[float, float],
) -> tuple[dict[int, dict], dict]:
    """Calcule en un seul batch vectorisé la disponibilité de toutes les stations GBFS."""
    snapped = target_ts.round("30min")
    d_str = snapped.strftime("%Y-%m-%d")
    slot = int(snapped.hour * 2 + snapped.minute // 30)
    is_wk = 1 if snapped.dayofweek >= 5 else 0
    dow = int(snapped.dayofweek)
    saison = saison_num_from_date(snapped)
    vac = is_vacances_zone_a(snapped)
    temp, rain = weather_map.get((d_str, int(snapped.hour)), (12.0, 0.0))

    n = len(gbfs_stations)
    if horizon == "now":
        preds = {}
        for st in gbfs_stations:
            sid = st["station_id"]
            preds[sid] = {
                "meca": float(st["live_meca"]),
                "elec": float(st["live_elec"]),
                "total": float(st["live_total"]),
                "docks": float(st["live_docks"]),
                "modeled": sid in station_stats,
            }
        return preds, {
            "horizon": "now",
            "model_label": "Grand Lyon GBFS (en direct)",
            "target_datetime": target_ts.strftime("%Y-%m-%d %H:%M"),
            "snapped_datetime": snapped.strftime("%Y-%m-%d %H:%M"),
            "temp": round(temp, 1),
            "rain": round(rain, 1),
            "is_weekend": bool(is_wk),
            "is_vacances": bool(vac),
        }

    # Ratio flotte live vs moyenne historique 2025 pour recaler les lags J+1
    open_m = [s["live_meca"] for s in gbfs_stations if s["is_open"]]
    open_e = [s["live_elec"] for s in gbfs_stations if s["is_open"]]
    ratio_m = float(np.clip((np.mean(open_m) if open_m else global_2025_mean[0]) / max(global_2025_mean[0], 0.5), 0.60, 1.40))
    ratio_e = float(np.clip((np.mean(open_e) if open_e else global_2025_mean[1]) / max(global_2025_mean[1], 0.5), 0.60, 1.40))

    caps = np.array([max(1, s["capacity"]) for s in gbfs_stations], dtype="float32")
    lats = np.array([s["lat"] for s in gbfs_stations], dtype="float64")
    lons = np.array([s["lon"] for s in gbfs_stations], dtype="float64")
    live_m = np.array([s["live_meca"] for s in gbfs_stations], dtype="float32")
    live_e = np.array([s["live_elec"] for s in gbfs_stations], dtype="float32")
    live_docks = np.array([s["live_docks"] for s in gbfs_stations], dtype="float32")
    is_open_arr = np.array([s["is_open"] for s in gbfs_stations], dtype=bool)

    # Projection métrique pour associer les éventuelles nouvelles stations et calculer le KNN live
    coords_m = np.column_stack([lats * 111320.0, lons * 111320.0 * math.cos(math.radians(45.76))])
    _, nearest_model_idx = model_tree.query(coords_m, k=1)

    rows = []
    for idx, st in enumerate(gbfs_stations):
        sid = st["station_id"]
        direct_modeled = sid in station_stats
        ref_sid = sid if direct_modeled else int(model_sids[nearest_model_idx[idx]])
        meta_ref = station_stats[ref_sid]
        cap_scale = 1.0 if direct_modeled else float(caps[idx] / max(meta_ref["capacity_2025"], 1.0))

        p = prof_lookup.get((ref_sid, slot, is_wk))
        if p is None:
            p = prof_lookup.get((ref_sid, slot, 0)) or prof_lookup.get((ref_sid, 24, is_wk))
        if p is None:
            p = {
                "mech_profil": meta_ref["mech_2025_day"],
                "elec_profil": meta_ref["elec_2025_day"],
                "mech_profil_prev": meta_ref["mech_2025_day"],
                "elec_profil_prev": meta_ref["elec_2025_day"],
                "mech_profil_prev2": meta_ref["mech_2025_day"],
                "elec_profil_prev2": meta_ref["elec_2025_day"],
                "mech_delta_profil": 0.0,
                "elec_delta_profil": 0.0,
                "mech_delta_profil_next": 0.0,
                "elec_delta_profil_next": 0.0,
                "mech_delta_profil_1h": 0.0,
                "elec_delta_profil_1h": 0.0,
                "taux_camion_heure": 0.0,
                "mech_2025_slot": meta_ref["mech_2025_day"],
                "elec_2025_slot": meta_ref["elec_2025_day"],
            }

        m_lag_slot = float(p["mech_2025_slot"]) * cap_scale * ratio_m
        e_lag_slot = float(p["elec_2025_slot"]) * cap_scale * ratio_e
        m_day = float(meta_ref["mech_2025_day"]) * cap_scale * ratio_m
        e_day = float(meta_ref["elec_2025_day"]) * cap_scale * ratio_e
        vm_j1, ve_j1 = model_voisin_2025.get(ref_sid, (global_2025_mean[0], global_2025_mean[1]))

        rows.append({
            "capacity": float(caps[idx]),
            "slot": slot,
            "dayofweek": dow,
            "is_weekend": is_wk,
            "saison_num": saison,
            "is_vacances": vac,
            "temp": temp,
            "rain": rain,
            "altitude_m": float(meta_ref["altitude_m"]),
            "mech_profil": float(p["mech_profil"]) * cap_scale,
            "elec_profil": float(p["elec_profil"]) * cap_scale,
            "taux_camion_heure": float(p["taux_camion_heure"]),
            "mech_lag24h": m_lag_slot,
            "elec_lag24h": e_lag_slot,
            "mech_lag7d": m_lag_slot,
            "elec_lag7d": e_lag_slot,
            "mech_roll7d": m_day,
            "elec_roll7d": e_day,
            "mech_roll7d_slot": m_lag_slot,
            "elec_roll7d_slot": e_lag_slot,
            "voisin_mech_lag24h": vm_j1 * ratio_m,
            "voisin_elec_lag24h": ve_j1 * ratio_e,
            "station_all": str(ref_sid),
            "groupe": str(meta_ref["groupe"]),
            "mech_delta_profil": float(p["mech_delta_profil"]) * cap_scale,
            "elec_delta_profil": float(p["elec_delta_profil"]) * cap_scale,
            "mech_delta_profil_next": float(p["mech_delta_profil_next"]) * cap_scale,
            "elec_delta_profil_next": float(p["elec_delta_profil_next"]) * cap_scale,
            "mech_delta_profil_1h": float(p["mech_delta_profil_1h"]) * cap_scale,
            "elec_delta_profil_1h": float(p["elec_delta_profil_1h"]) * cap_scale,
            "_mech_profil_prev": float(p["mech_profil_prev"]) * cap_scale,
            "_elec_profil_prev": float(p["elec_profil_prev"]) * cap_scale,
            "_mech_profil_prev2": float(p["mech_profil_prev2"]) * cap_scale,
            "_elec_profil_prev2": float(p["elec_profil_prev2"]) * cap_scale,
        })

    df_x = pd.DataFrame(rows)
    for col, cats in modeles["cat_lgb"].items():
        s = df_x[col].astype(str)
        df_x[col] = pd.Categorical(np.where(s.isin(cats), s, cats[0]), categories=cats)

    if horizon in ("lgb_h30", "lgb_h60"):
        # Calcul du KNN spatial live (k=3, 5, 10) pondéré par 1 / distance
        k_query = min(11, n)
        dists_m, nn_idx = cKDTree(coords_m).query(coords_m, k=k_query)
        dists_m, nn_idx = dists_m[:, 1:], nn_idx[:, 1:]
        w_knn = 1.0 / np.maximum(dists_m, 20.0)
        rates_live = np.clip(live_m / caps, 0.0, 1.0)
        empty_live = (live_m == 0).astype("float32")

        # 3 voisins directs
        v3_m = live_m[nn_idx[:, :3]].mean(axis=1)
        v3_e = live_e[nn_idx[:, :3]].mean(axis=1)

        def weighted_knn(arr: np.ndarray, k: int) -> np.ndarray:
            kk = min(k, nn_idx.shape[1])
            wk = w_knn[:, :kk]
            vals = arr[nn_idx[:, :kk]]
            return (vals * wk).sum(axis=1) / np.maximum(wk.sum(axis=1), 1e-6)

        v_rate_k3 = weighted_knn(rates_live, 3)
        v_rate_k5 = weighted_knn(rates_live, 5)
        v_rate_k10 = weighted_knn(rates_live, 10)
        v_empty_k5 = weighted_knn(empty_live, 5)

        if past_snap:
            vel_m = np.array(
                [st["live_meca"] - past_snap[st["station_id"]][0] if st["station_id"] in past_snap else np.nan for st in gbfs_stations],
                dtype="float32",
            )
            vel_e = np.array(
                [st["live_elec"] - past_snap[st["station_id"]][1] if st["station_id"] in past_snap else np.nan for st in gbfs_stations],
                dtype="float32",
            )
            vals_v = vel_m[nn_idx[:, :5]]
            wk5 = w_knn[:, :5]
            ok_v = ~np.isnan(vals_v)
            den_v = np.where(ok_v, wk5, 0.0).sum(axis=1)
            v_vel_k5 = np.where(den_v > 0, np.where(ok_v, vals_v * wk5, 0.0).sum(axis=1) / np.maximum(den_v, 1e-6), np.nan)
        else:
            vel_m = np.full(n, np.nan, dtype="float32")
            vel_e = np.full(n, np.nan, dtype="float32")
            v_vel_k5 = np.full(n, np.nan, dtype="float32")

        if horizon == "lgb_h30":
            df_x["mech_t30"] = live_m
            df_x["elec_t30"] = live_e
            df_x["camion_t30"] = np.int8(0)
            df_x["mech_gap_profil"] = live_m - df_x["_mech_profil_prev"].values
            df_x["elec_gap_profil"] = live_e - df_x["_elec_profil_prev"].values
            df_x["mech_vel_30m"] = vel_m
            df_x["elec_vel_30m"] = vel_e
            df_x["arr_t30"] = np.nan
            df_x["dep_t30"] = np.nan
            df_x["net_flow_t30"] = np.nan
            df_x["stands_t30"] = live_docks
            df_x["occ_t30"] = (live_m + live_e) / caps
            df_x["voisin_mech_t30"] = v3_m
            df_x["voisin_elec_t30"] = v3_e
            df_x["voisin_taux_m_k3_t30"] = v_rate_k3
            df_x["voisin_taux_m_k5_t30"] = v_rate_k5
            df_x["voisin_taux_m_k10_t30"] = v_rate_k10
            df_x["voisin_vel_m_t30"] = v_vel_k5
            df_x["voisin_vides_m_t30"] = v_empty_k5

            dm = modeles["lgb_mech_h30"].predict(df_x[modeles["x_h30_lgb"]])
            de = modeles["lgb_elec_h30"].predict(df_x[modeles["x_h30_lgb"]])
            mp = np.clip(live_m + dm, 0.0, caps)
            ep = np.clip(live_e + de, 0.0, caps)
            m_lbl = "LightGBM H-30 Δy + KNN"
        else:
            df_x["mech_t60"] = live_m
            df_x["elec_t60"] = live_e
            df_x["mech_gap_profil_1h"] = live_m - df_x["_mech_profil_prev2"].values
            df_x["elec_gap_profil_1h"] = live_e - df_x["_elec_profil_prev2"].values
            df_x["voisin_taux_m_k3_t60"] = v_rate_k3
            df_x["voisin_taux_m_k5_t60"] = v_rate_k5
            df_x["voisin_taux_m_k10_t60"] = v_rate_k10
            df_x["voisin_vel_m_t60"] = v_vel_k5
            df_x["voisin_vides_m_t60"] = v_empty_k5

            dm = modeles["lgb_mech_h60"].predict(df_x[modeles["x_h60_lgb"]])
            de = modeles["lgb_elec_h60"].predict(df_x[modeles["x_h60_lgb"]])
            mp = np.clip(live_m + dm, 0.0, caps)
            ep = np.clip(live_e + de, 0.0, caps)
            m_lbl = "LightGBM H-1h Δy + KNN"
    else:
        mp = np.clip(modeles["lgb_mech_j1"].predict(df_x[modeles["x_j1_lgb"]]), 0.0, caps)
        ep = np.clip(modeles["lgb_elec_j1"].predict(df_x[modeles["x_j1_lgb"]]), 0.0, caps)
        m_lbl = "LightGBM J+1 Tweedie"

    # Respect strict de la capacité totale de la station
    tot = mp + ep
    over = tot > caps
    if np.any(over):
        scale_over = caps[over] / np.maximum(tot[over], 1e-6)
        mp[over] *= scale_over
        ep[over] *= scale_over
        tot[over] = caps[over]

    preds = {}
    for idx, st in enumerate(gbfs_stations):
        sid = st["station_id"]
        if not is_open_arr[idx]:
            m_val, e_val, t_val, d_val = 0.0, 0.0, 0.0, 0.0
        else:
            m_val = round(float(mp[idx]), 1)
            e_val = round(float(ep[idx]), 1)
            t_val = round(float(m_val + e_val), 1)
            d_val = round(float(max(0.0, caps[idx] - t_val)), 1)
        preds[sid] = {
            "meca": m_val,
            "elec": e_val,
            "total": t_val,
            "docks": d_val,
            "modeled": sid in station_stats,
        }

    return preds, {
        "horizon": horizon,
        "model_label": m_lbl,
        "target_datetime": target_ts.strftime("%Y-%m-%d %H:%M"),
        "snapped_datetime": snapped.strftime("%Y-%m-%d %H:%M"),
        "temp": round(temp, 1),
        "rain": round(rain, 1),
        "is_weekend": bool(is_wk),
        "is_vacances": bool(vac),
    }


def predict_live_day_curve(
    *,
    st: dict,
    target_date_str: str,
    weather_map: dict[tuple[str, int], tuple[float, float]],
    modeles: dict,
    prof_lookup: dict[tuple[int, int, int], dict],
    station_stats: dict[int, dict],
    model_tree: cKDTree,
    model_sids: np.ndarray,
    model_voisin_2025: dict[int, tuple[float, float]],
    global_2025_mean: tuple[float, float],
    fleet_ratios: tuple[float, float],
    anchor_dt_str: str | None = None,
    anchor_val: tuple[float, float] | None = None,
) -> list[dict]:
    """Calcule la courbe prévue sur 48 créneaux (24h) pour une station via LightGBM J+1."""
    base_ts = pd.Timestamp(f"{target_date_str} 00:00")
    is_wk = 1 if base_ts.dayofweek >= 5 else 0
    dow = int(base_ts.dayofweek)
    saison = saison_num_from_date(base_ts)
    vac = is_vacances_zone_a(base_ts)

    sid = st["station_id"]
    cap = float(max(1, st["capacity"]))
    direct_modeled = sid in station_stats
    if direct_modeled:
        ref_sid = sid
    else:
        q = np.array([[st["lat"] * 111320.0, st["lon"] * 111320.0 * math.cos(math.radians(45.76))]])
        _, nn = model_tree.query(q, k=1)
        ref_sid = int(model_sids[nn[0]])

    meta_ref = station_stats[ref_sid]
    cap_scale = 1.0 if direct_modeled else float(cap / max(meta_ref["capacity_2025"], 1.0))
    ratio_m, ratio_e = fleet_ratios
    vm_j1, ve_j1 = model_voisin_2025.get(ref_sid, global_2025_mean)
    m_day = float(meta_ref["mech_2025_day"]) * cap_scale * ratio_m
    e_day = float(meta_ref["elec_2025_day"]) * cap_scale * ratio_e

    rows = []
    for s in range(48):
        hh, mm = divmod(s * 30, 60)
        temp, rain = weather_map.get((target_date_str, hh), (12.0, 0.0))
        p = prof_lookup.get((ref_sid, s, is_wk)) or prof_lookup.get((ref_sid, s, 0)) or {
            "mech_profil": meta_ref["mech_2025_day"],
            "elec_profil": meta_ref["elec_2025_day"],
            "taux_camion_heure": 0.0,
            "mech_2025_slot": meta_ref["mech_2025_day"],
            "elec_2025_slot": meta_ref["elec_2025_day"],
        }
        m_lag_slot = float(p["mech_2025_slot"]) * cap_scale * ratio_m
        e_lag_slot = float(p["elec_2025_slot"]) * cap_scale * ratio_e
        rows.append({
            "capacity": cap,
            "slot": s,
            "dayofweek": dow,
            "is_weekend": is_wk,
            "saison_num": saison,
            "is_vacances": vac,
            "temp": temp,
            "rain": rain,
            "altitude_m": float(meta_ref["altitude_m"]),
            "mech_profil": float(p["mech_profil"]) * cap_scale,
            "elec_profil": float(p["elec_profil"]) * cap_scale,
            "taux_camion_heure": float(p["taux_camion_heure"]),
            "mech_lag24h": m_lag_slot,
            "elec_lag24h": e_lag_slot,
            "mech_lag7d": m_lag_slot,
            "elec_lag7d": e_lag_slot,
            "mech_roll7d": m_day,
            "elec_roll7d": e_day,
            "mech_roll7d_slot": m_lag_slot,
            "elec_roll7d_slot": e_lag_slot,
            "voisin_mech_lag24h": vm_j1 * ratio_m,
            "voisin_elec_lag24h": ve_j1 * ratio_e,
            "station_all": str(ref_sid),
            "groupe": str(meta_ref["groupe"]),
        })

    df_x = pd.DataFrame(rows)
    for col, cats in modeles["cat_lgb"].items():
        s = df_x[col].astype(str)
        df_x[col] = pd.Categorical(np.where(s.isin(cats), s, cats[0]), categories=cats)

    mp = np.clip(modeles["lgb_mech_j1"].predict(df_x[modeles["x_j1_lgb"]]), 0.0, cap)
    ep = np.clip(modeles["lgb_elec_j1"].predict(df_x[modeles["x_j1_lgb"]]), 0.0, cap)

    # Si un point courant / court terme est fourni aujourd'hui, lisse l'offset local autour du point choisi
    if anchor_dt_str and anchor_val is not None and anchor_dt_str.startswith(target_date_str):
        a_ts = pd.Timestamp(anchor_dt_str)
        a_slot = int(a_ts.hour * 2 + a_ts.minute // 30)
        dm0 = anchor_val[0] - float(mp[a_slot])
        de0 = anchor_val[1] - float(ep[a_slot])
        for s in range(48):
            diff_slots = abs(s - a_slot)
            if diff_slots <= 6:
                w = math.exp(-diff_slots / 2.2)
                mp[s] = float(np.clip(mp[s] + w * dm0, 0.0, cap))
                ep[s] = float(np.clip(ep[s] + w * de0, 0.0, cap))
        mp[a_slot] = float(np.clip(anchor_val[0], 0.0, cap))
        ep[a_slot] = float(np.clip(anchor_val[1], 0.0, cap))

    series = []
    for s in range(48):
        hh, mm = divmod(s * 30, 60)
        m_v = round(float(mp[s]), 1)
        e_v = round(float(ep[s]), 1)
        tot = m_v + e_v
        if tot > cap:
            sc = cap / tot
            m_v = round(m_v * sc, 1)
            e_v = round(e_v * sc, 1)
        series.append({
            "slot": s,
            "heure": f"{hh:02d}:{mm:02d}",
            "meca": m_v,
            "elec": e_v,
            "total": round(m_v + e_v, 1),
        })
    return series
