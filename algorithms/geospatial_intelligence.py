"""geospatial_intelligence.py - district-level geographical crime-risk analysis (Eq. 1) and Haversine distances."""
import numpy as np
import pandas as pd

import config as C


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres (works with scalars or numpy arrays)."""
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(np.asarray(lon2, dtype=float) - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def add_totals(crime):
    crime = crime.copy()
    w = np.array([C.CRIME_WEIGHTS[c] for c in C.CRIME_CATEGORIES])
    crime["total"] = crime[C.CRIME_CATEGORIES].sum(axis=1)
    crime["weighted"] = crime[C.CRIME_CATEGORIES].to_numpy() @ w
    return crime


def compute_rg(crime, train_years):
    """Eq.(1)  R_g(l) = sum_i C_i(l) W_i / max_l( sum_i C_i(l) W_i )  computed from the TRAINING years only."""
    tr = crime[crime["year"].isin(train_years)]
    raw = tr.groupby("district_id")["weighted"].sum()
    return (raw / raw.max()).rename("Rg")


def severe_share(crime, train_years, threshold=0.8):
    """Share of a district's weighted crime that comes from the most severe categories (training years only)."""
    tr = crime[crime["year"].isin(train_years)]
    severe = [c for c in C.CRIME_CATEGORIES if C.CRIME_WEIGHTS[c] >= threshold]
    w = np.array([C.CRIME_WEIGHTS[c] for c in severe])
    sev = (tr[severe].to_numpy() * w).sum(axis=1)
    g = pd.DataFrame({"district_id": tr["district_id"].to_numpy(), "sev": sev, "all": tr["weighted"].to_numpy()}).groupby("district_id").sum()
    return (g["sev"] / g["all"].clip(lower=1e-9)).rename("severe_share")


def risk_zone(rg):
    lo, hi = C.RISK_ZONE_BANDS
    return "Low-risk zone" if rg < lo else "Medium-risk zone" if rg < hi else "High-risk zone"


def district_summary(crime, districts, rg):
    """One row per district: totals per category, weighted total, Rg and zone."""
    cats = crime.groupby("district_id")[C.CRIME_CATEGORIES].sum()
    out = districts.set_index("district_id").join(cats)
    out["total_crimes"] = out[C.CRIME_CATEGORIES].sum(axis=1)
    out["weighted_crime"] = (out[C.CRIME_CATEGORIES] * pd.Series(C.CRIME_WEIGHTS)).sum(axis=1)
    out["Rg"] = rg.reindex(out.index).fillna(0.0)
    out["zone"] = out["Rg"].map(risk_zone)
    return out.reset_index()


def category_distribution(crime):
    tot = crime[C.CRIME_CATEGORIES].sum()
    return {c: int(tot[c]) for c in C.CRIME_CATEGORIES}


def nearest_district(lat, lon, districts):
    """Returns (district_id, distance_km) of the closest district centroid that has coordinates, or (None, None)."""
    d = districts.dropna(subset=["lat", "lon"])
    if d.empty:
        return None, None
    dist = haversine_km(lat, lon, d["lat"].to_numpy(float), d["lon"].to_numpy(float))
    i = int(np.argmin(dist))
    return int(d.iloc[i]["district_id"]), float(dist[i])
