"""
preprocessing_service.py - validation, cleaning and standardisation of crime datasets.

Accepted CSV layout (one row per district x year [x month x 3-hour slot]):
  required : district, year, and the NCRB crime-category columns (names are matched by keyword)
  optional : state, latitude, longitude, month, time_slot (0-7) or hour (0-23), pop_density, lighting, police_density
If month / time-slot are missing (NCRB publishes annual totals only), the annual totals are spread over months and
3-hour slots with a generic profile.  This is an ASSUMPTION and is reported as such in the dataset report.
"""
import numpy as np
import pandas as pd

import config as C

SLOT_PROFILE = np.array([1.6, 1.1, 0.7, 0.7, 0.8, 1.0, 1.5, 2.0])
MONTH_PROFILE = 1.0 + 0.15 * np.sin(2 * np.pi * (np.arange(1, 13) - 3) / 12)
ATTRS = ["pop_density", "lighting", "police_density"]


def read_csv_safely(path):
    last = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as e:
            last = e
        except pd.errors.EmptyDataError:
            raise ValueError("The file is empty.")
        except pd.errors.ParserError as e:
            raise ValueError(f"The file could not be parsed as CSV: {e}")
    raise ValueError(f"The file encoding is not supported: {last}")


def map_columns(df):
    """Returns mapping dict: role -> actual column name (categories -> dict)."""
    cols = {c: str(c).strip().lower() for c in df.columns}
    m, used = {}, set()

    def find(role, exact=(), contains=(), excl=()):
        for c, lc in cols.items():
            if c in used:
                continue
            if lc in exact or (contains and any(k in lc for k in contains) and not any(x in lc for x in excl)):
                m[role] = c; used.add(c); return True
        return False
    find("district", exact=("district", "district_name"), contains=("district",))
    find("year", exact=("year",), contains=("year",))
    find("state", exact=("state", "state/ut", "state_ut"), contains=("state",))
    find("lat", exact=("lat", "latitude"), contains=("latitude",))
    find("lon", exact=("lon", "lng", "longitude", "long"), contains=("longitude",))
    find("month", exact=("month",), contains=("month",))
    find("slot", exact=("time_slot", "slot", "interval", "time_interval"), contains=("time_slot", "interval"))
    find("hour", exact=("hour",), contains=("hour",))
    for a in ATTRS:
        find(a, exact=(a,))
    cats = {}
    for cat, keys in C.CATEGORY_ALIASES.items():
        for c, lc in cols.items():
            if c in used:
                continue
            if any(k in lc for k in keys):
                cats[cat] = c; used.add(c); break
    m["categories"] = cats
    return m


def analyze(df):
    """Validation report that does NOT change the data: columns, missing values, duplicates, summary, distribution."""
    m = map_columns(df)
    problems, warnings = [], []
    for role in ("district", "year"):
        if role not in m:
            problems.append(f"Required column '{role}' was not found.")
    if len(m["categories"]) < 4:
        problems.append(f"Only {len(m['categories'])} of the 7 NCRB crime-category columns were recognised (at least 4 are required).")
    missing_cats = [c for c in C.CRIME_CATEGORIES if c not in m["categories"]]
    if missing_cats and len(m["categories"]) >= 4:
        warnings.append("Crime categories not found (treated as 0): " + ", ".join(missing_cats))
    if "lat" not in m or "lon" not in m:
        warnings.append("Latitude/longitude columns are missing: map, nearest-district search and police-station distances need coordinates.")
    has_month, has_slot = "month" in m, ("slot" in m or "hour" in m)
    if has_month and has_slot:
        temporal = "actual"
    elif has_month:
        temporal = "assumed_slot_profile"
        warnings.append("No time-slot/hour column: incidents are spread over 3-hour slots with a generic night-heavy profile (assumption).")
    else:
        temporal = "assumed_month_and_slot_profile"
        warnings.append("No month or time-slot columns (annual totals): months and 3-hour slots are estimated with a generic profile (assumption). "
                        "Temporal results then describe the assumed profile, not real incident times.")
    if "year" in m:
        yrs = pd.to_numeric(df[m["year"]], errors="coerce").dropna().astype(int).nunique()
        if yrs < 5:
            warnings.append(f"Only {yrs} distinct year(s): at least 5 are needed to train the models (train / validation / test).")
    na = df.isna().sum()
    missing = [{"column": str(c), "missing": int(na[c]), "percent": round(100 * na[c] / max(len(df), 1), 2)} for c in df.columns]
    key = [m[r] for r in ("district", "year", "month", "slot", "hour") if r in m]
    dup_exact = int(df.duplicated().sum())
    dup_key = int(df.duplicated(subset=key).sum()) if key else 0
    summary = []
    for cat, col in m["categories"].items():
        s = pd.to_numeric(df[col], errors="coerce")
        summary.append({"feature": cat, "column": str(col), "mean": round(float(s.mean()), 2) if s.notna().any() else None,
                        "min": float(s.min()) if s.notna().any() else None, "max": float(s.max()) if s.notna().any() else None, "total": int(s.fillna(0).sum())})
    dist = {cat: int(pd.to_numeric(df[col], errors="coerce").fillna(0).sum()) for cat, col in m["categories"].items()}
    return {"rows": int(len(df)), "columns": [str(c) for c in df.columns], "mapping": {k: (v if k != "categories" else dict(v)) for k, v in m.items()},
            "problems": problems, "warnings": warnings, "temporal_source": temporal, "missing": missing, "duplicates_exact": dup_exact,
            "duplicates_key": dup_key, "feature_summary": summary, "category_distribution": dist,
            "n_districts": int(df[m["district"]].nunique()) if "district" in m else None,
            "years": sorted(pd.to_numeric(df[m["year"]], errors="coerce").dropna().astype(int).unique().tolist()) if "year" in m else []}


def _spread(rows, value_cols, target_col, weights, seed):
    """Spread each row's counts over len(weights) cells (multinomial) and return an expanded DataFrame."""
    rng = np.random.default_rng(seed)
    p = np.asarray(weights, float); p = p / p.sum()
    base = rows.reset_index(drop=True)
    expanded = {c: np.zeros((len(base), len(p)), dtype=int) for c in value_cols}
    for c in value_cols:
        vals = base[c].to_numpy(dtype=int)
        for i, n in enumerate(vals):
            expanded[c][i] = rng.multinomial(int(n), p) if n > 0 else 0
    rep = base.loc[base.index.repeat(len(p))].reset_index(drop=True)
    rep[target_col] = np.tile(np.arange(len(p)), len(base))
    for c in value_cols:
        rep[c] = expanded[c].ravel()
    return rep


def preprocess(df, seed=42):
    """Returns (crime_table, districts_table, report).  Raises ValueError for fatal problems."""
    report = analyze(df)
    if report["problems"]:
        raise ValueError(" ".join(report["problems"]))
    m = report["mapping"]
    cat_cols = m["categories"]
    out = pd.DataFrame()
    _txt = lambda v: "" if pd.isna(v) else str(v).strip()         # missing text -> "" on every pandas version
    out["district"] = df[m["district"]].map(_txt)
    out["year"] = pd.to_numeric(df[m["year"]], errors="coerce")
    out["state"] = df[m["state"]].map(_txt) if "state" in m else ""
    out["lat"] = pd.to_numeric(df[m["lat"]], errors="coerce") if "lat" in m and "lon" in m else np.nan
    out["lon"] = pd.to_numeric(df[m["lon"]], errors="coerce") if "lat" in m and "lon" in m else np.nan
    for a in ATTRS:
        if a in m:
            out[a] = pd.to_numeric(df[m[a]], errors="coerce")
    cleaning = {}
    bad_non_numeric = 0
    for cat in C.CRIME_CATEGORIES:
        if cat in cat_cols:
            s = pd.to_numeric(df[cat_cols[cat]], errors="coerce")
            bad_non_numeric += int(s.isna().sum())
            out[cat] = s.fillna(0)
        else:
            out[cat] = 0
    neg = int((out[C.CRIME_CATEGORIES] < 0).sum().sum())
    out[C.CRIME_CATEGORIES] = out[C.CRIME_CATEGORIES].clip(lower=0).round().astype(int)
    cleaning["non_numeric_or_missing_counts_set_to_0"] = bad_non_numeric
    cleaning["negative_counts_set_to_0"] = neg
    has_month = "month" in m
    if has_month:
        out["month"] = pd.to_numeric(df[m["month"]], errors="coerce")
    if "slot" in m:
        out["slot"] = pd.to_numeric(df[m["slot"]], errors="coerce")
    elif "hour" in m:
        out["slot"] = (pd.to_numeric(df[m["hour"]], errors="coerce") // 3)
    before = len(out)
    out = out.dropna(subset=["year"] + (["month"] if has_month else []) + (["slot"] if "slot" in out.columns else []))
    out = out[out["district"].ne("")]
    cleaning["rows_dropped_missing_key_fields"] = before - len(out)
    out["year"] = out["year"].astype(int)
    if has_month:
        out["month"] = out["month"].astype(int)
        out = out[out["month"].between(1, 12)]
    if "slot" in out.columns:
        out["slot"] = out["slot"].astype(int)
        out = out[out["slot"].between(0, C.N_SLOTS - 1)]
    key = ["district", "year"] + (["month"] if has_month else []) + (["slot"] if "slot" in out.columns else [])
    nd = int(out.duplicated(subset=key).sum())
    out = out.drop_duplicates(subset=key, keep="first")
    cleaning["duplicate_rows_removed"] = nd
    out = out.reset_index(drop=True)
    names = sorted(out["district"].unique())
    ids = {n: i for i, n in enumerate(names)}
    out["district_id"] = out["district"].map(ids)
    first = out.sort_values("district_id").groupby("district_id").first().reset_index()
    districts = pd.DataFrame({"district_id": first["district_id"], "district": first["district"], "state": first["state"], "lat": first["lat"], "lon": first["lon"]})
    for a in ATTRS:
        if a in out.columns and out.groupby("district_id")[a].first().notna().all():
            districts[a] = first[a].to_numpy()
    crime = out.drop(columns=["district", "state", "lat", "lon"] + [a for a in ATTRS if a in out.columns])
    if "month" not in crime.columns:
        crime = _spread(crime, C.CRIME_CATEGORIES, "month_idx", MONTH_PROFILE, seed)
        crime["month"] = crime["month_idx"] + 1
        crime = crime.drop(columns=["month_idx"])
    if "slot" not in crime.columns:
        crime = _spread(crime, C.CRIME_CATEGORIES, "slot", SLOT_PROFILE, seed + 1)
    crime = crime[["district_id", "year", "month", "slot"] + C.CRIME_CATEGORIES].astype(int)
    report["cleaning"] = cleaning
    report["processed_rows"] = int(len(crime))
    report["processed_districts"] = int(len(districts))
    report["districts_with_coordinates"] = int(districts[["lat", "lon"]].notna().all(axis=1).sum())
    report["context_attributes_used"] = [a for a in ATTRS if a in districts.columns]
    return crime, districts, report
