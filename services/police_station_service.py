"""
police_station_service.py - nearest police stations by Haversine distance.

No station is invented: stations come only from (a) a CSV file that YOU supply (verified list), or (b) an optional
import of OpenStreetMap community data around a point (clearly labelled as such, requires internet).
"""
import json
import urllib.parse
import urllib.request
from datetime import date

import numpy as np
import pandas as pd

import models as M
from algorithms.geospatial_intelligence import haversine_km

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
CSV_COLUMNS = ["name", "district", "address", "latitude", "longitude", "phone"]


def directions_url(lat1, lon1, lat2, lon2):
    return ("https://www.google.com/maps/dir/?api=1&origin=" + f"{lat1:.6f},{lon1:.6f}" + "&destination=" + f"{lat2:.6f},{lon2:.6f}" + "&travelmode=driving")


def nearest(db, lat, lon, k=5):
    """The k nearest stations in ascending distance order (empty list if no station dataset has been loaded)."""
    st = M.all_stations(db)
    if not st or lat is None or lon is None:
        return []
    d = haversine_km(float(lat), float(lon), np.array([s["latitude"] for s in st]), np.array([s["longitude"] for s in st]))
    out = []
    for i in np.argsort(d)[:k]:
        s = dict(st[int(i)])
        s["distance_km"] = round(float(d[i]), 2)
        s["directions_url"] = directions_url(float(lat), float(lon), s["latitude"], s["longitude"])
        out.append(s)
    return out


def parse_csv(df):
    """Validates a station CSV.  Returns (stations, skipped_reasons)."""
    cols = {str(c).strip().lower(): c for c in df.columns}

    def pick(*names):
        for n in names:
            if n in cols:
                return cols[n]
        return None
    c_name, c_lat, c_lon = pick("name", "station", "station_name", "police_station"), pick("latitude", "lat"), pick("longitude", "lon", "lng", "long")
    if not (c_name and c_lat and c_lon):
        raise ValueError("The station file needs the columns: name, latitude, longitude (optional: district, address, phone).")
    c_dist, c_addr, c_phone = pick("district"), pick("address"), pick("phone", "contact", "contact_number", "telephone")
    stations, skipped = [], []
    for i, r in df.iterrows():
        name = str(r[c_name]).strip() if pd.notna(r[c_name]) else ""
        try:
            lat, lon = float(r[c_lat]), float(r[c_lon])
        except (TypeError, ValueError):
            skipped.append(f"row {i + 2}: coordinates are not numbers"); continue
        if not name or name.lower() == "nan":
            skipped.append(f"row {i + 2}: missing station name"); continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
            skipped.append(f"row {i + 2}: coordinates out of range"); continue
        g = lambda c: (str(r[c]).strip() if c and pd.notna(r[c]) else None)
        stations.append({"name": name, "district": g(c_dist), "address": g(c_addr), "latitude": lat, "longitude": lon, "phone": g(c_phone)})
    return stations, skipped


def import_csv(db, path, filename):
    df = pd.read_csv(path, encoding="utf-8-sig")
    stations, skipped = parse_csv(df)
    if not stations:
        raise ValueError("No valid station rows were found. " + "; ".join(skipped[:5]))
    n = M.add_stations(db, stations, f"CSV upload: {filename}")
    return n, skipped


def parse_overpass(payload):
    """Turns an Overpass API JSON response into station dicts.  Unnamed features are skipped, never given invented names."""
    stations, unnamed = [], 0
    for el in payload.get("elements", []):
        tags = el.get("tags", {})
        lat = el.get("lat", (el.get("center") or {}).get("lat"))
        lon = el.get("lon", (el.get("center") or {}).get("lon"))
        if lat is None or lon is None:
            continue
        name = (tags.get("name") or tags.get("name:en") or "").strip()
        if not name:
            unnamed += 1; continue
        addr = ", ".join(tags[k] for k in ("addr:housename", "addr:street", "addr:suburb", "addr:city", "addr:postcode") if tags.get(k)) or None
        stations.append({"name": name, "district": tags.get("addr:district") or tags.get("addr:county"), "address": addr, "latitude": float(lat),
                         "longitude": float(lon), "phone": tags.get("phone") or tags.get("contact:phone")})
    return stations, unnamed


def fetch_osm(lat, lon, radius_km=15):
    q = f'[out:json][timeout:25];(node["amenity"="police"](around:{int(radius_km * 1000)},{lat},{lon});way["amenity"="police"](around:{int(radius_km * 1000)},{lat},{lon}););out center tags;'
    req = urllib.request.Request(OVERPASS_URL, data=urllib.parse.urlencode({"data": q}).encode(), headers={"User-Agent": "HI-AWSM-capstone/1.0"})
    with urllib.request.urlopen(req, timeout=40) as resp:
        return json.loads(resp.read().decode("utf-8"))


def import_osm(db, lat, lon, radius_km=15, fetcher=fetch_osm):
    stations, unnamed = parse_overpass(fetcher(lat, lon, radius_km))
    existing = {(s["name"].lower(), round(s["latitude"], 4), round(s["longitude"], 4)) for s in M.all_stations(db)}
    new = [s for s in stations if (s["name"].lower(), round(s["latitude"], 4), round(s["longitude"], 4)) not in existing]
    n = M.add_stations(db, new, f"OpenStreetMap community data (imported {date.today().isoformat()})") if new else 0
    return n, len(stations) - len(new), unnamed
