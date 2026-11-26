"""
feature_fusion.py - hybrid feature fusion F_h = [R_g, T_c, X_s] (Eq. 3) with leakage-free splits.

Only features that are really available in the dataset are used.  R_g, T_c, the severity share and the scaler
come from the TRAINING years only; recent-incident features of a slot use only the slots BEFORE it.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config as C
from algorithms import geospatial_intelligence as geo

GROUPS = {
    "Geospatial": ["Rg", "severe_share", "lat", "lon"],
    "Temporal": ["Tc", "slot_sin", "slot_cos", "is_night", "month_sin", "month_cos"],
    "Contextual": ["pop_density", "lighting", "police_density"],
    "Recent history": ["lag1", "lag_mean6", "lag_sev6"],
}
DESCRIPTIONS = {
    "Rg": "Geospatial risk of the district: weighted crime history scaled 0-1 (Eq. 1)",
    "severe_share": "Share of the district's weighted crime that comes from the most severe categories",
    "lat": "Latitude of the district centroid", "lon": "Longitude of the district centroid",
    "Tc": "Temporal intensity of the month and 3-hour slot, scaled 0-1 (Eq. 2)",
    "slot_sin": "Cyclic (sine) encoding of the 3-hour interval", "slot_cos": "Cyclic (cosine) encoding of the 3-hour interval",
    "is_night": "1 for the night intervals 18:00-06:00, otherwise 0",
    "month_sin": "Cyclic (sine) encoding of the month", "month_cos": "Cyclic (cosine) encoding of the month",
    "pop_density": "Population density indicator supplied with the dataset (0-1)", "lighting": "Street-lighting indicator supplied with the dataset (0-1)",
    "police_density": "Police-presence indicator supplied with the dataset (0-1)",
    "lag1": "Incidents in the previous 3-hour slot", "lag_mean6": "Mean incidents of the previous 6 slots (18 hours)",
    "lag_sev6": "Mean severity-weighted incidents of the previous 6 slots",
}


def split_years(years):
    """Chronological split: last 2 years = test, the 2 before = validation, the rest = training (needs >= 5 years)."""
    ys = sorted(set(int(y) for y in years))
    if len(ys) < 5:
        raise ValueError(f"At least 5 distinct years are required for a train/validation/test split (found {len(ys)}).")
    return ys[:-4], ys[-4:-2], ys[-2:]


def feature_columns(districts):
    geo = ["Rg", "severe_share"]
    if {"lat", "lon"} <= set(districts.columns) and districts[["lat", "lon"]].notna().all().all():
        geo += ["lat", "lon"]                      # coordinates are used only when every district has them
    cols = geo + list(GROUPS["Temporal"])
    cols += [c for c in GROUPS["Contextual"] if c in districts.columns and districts[c].notna().all()]
    cols += list(GROUPS["Recent history"])
    return cols


def group_of(feature):
    for g, fs in GROUPS.items():
        if feature in fs:
            return g
    return "Other"


def build_frame(crime, districts, rg, tc, sev, train_years):
    df = crime.sort_values(["district_id", "year", "month", "slot"]).reset_index(drop=True)
    keep = ["district_id", "lat", "lon"] + [c for c in GROUPS["Contextual"] if c in districts.columns]
    df = df.merge(districts[keep], on="district_id", how="left")
    df["Rg"] = df["district_id"].map(rg).fillna(0.0)
    df["severe_share"] = df["district_id"].map(sev).fillna(0.0)
    df["Tc"] = [tc.get((m, s), 0.0) for m, s in zip(df["month"], df["slot"])]
    a = 2 * np.pi * df["slot"] / C.N_SLOTS
    df["slot_sin"], df["slot_cos"] = np.sin(a), np.cos(a)
    am = 2 * np.pi * (df["month"] - 1) / 12
    df["month_sin"], df["month_cos"] = np.sin(am), np.cos(am)
    df["is_night"] = df["slot"].isin(C.NIGHT_SLOTS).astype(float)
    g = df.groupby("district_id")
    prev_total, prev_sev = g["total"].shift(1), g["weighted"].shift(1)
    df["lag1"] = prev_total
    df["lag_mean6"] = prev_total.groupby(df["district_id"]).transform(lambda s: s.rolling(C.SEQ_LEN, min_periods=1).mean())
    df["lag_sev6"] = prev_sev.groupby(df["district_id"]).transform(lambda s: s.rolling(C.SEQ_LEN, min_periods=1).mean())
    for c in ("lag1", "lag_mean6", "lag_sev6"):
        df[c] = df[c].fillna(0.0)
    df["pos_in_series"] = g.cumcount()
    return df


def make_splits(df, cols, train_years, val_years, test_years):
    """Label, split by year, standardise (scaler fitted on training rows) and create LSTM sequences."""
    tr_mask_all = df["year"].isin(train_years).to_numpy()
    thr = max(float(np.quantile(df.loc[tr_mask_all, "total"], C.HIGH_QUANTILE)), 1.0)
    y_all = (df["total"].to_numpy() >= thr).astype(int)
    scaler = StandardScaler().fit(df.loc[tr_mask_all, cols].to_numpy(dtype=float))
    X_all = scaler.transform(df[cols].to_numpy(dtype=float))
    valid = df["pos_in_series"].to_numpy() >= C.WARMUP
    offs = np.arange(-(C.SEQ_LEN - 1), 1)
    out = {"scaler": scaler, "threshold_count": thr, "columns": list(cols)}
    for name, yrs in (("train", train_years), ("val", val_years), ("test", test_years)):
        pos = np.where(valid & df["year"].isin(yrs).to_numpy())[0]
        out[name] = {"X": X_all[pos], "Xseq": X_all[pos[:, None] + offs[None, :]], "y": y_all[pos], "idx": pos}
    return out
