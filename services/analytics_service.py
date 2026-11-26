"""analytics_service.py - data for the analysis pages, computed from the ACTIVE dataset and the user's stored assessments."""
import os

import pandas as pd

import config as C
import models as M
from algorithms import feature_fusion as FF
from algorithms import geospatial_intelligence as GEO
from algorithms import temporal_analysis as TEMP
from services import dataset_service as DS

_CACHE = {"key": None, "ctx": None}


def active_context(db):
    """Crime table (with totals), districts, Rg, Tc and district summary of the active dataset (cached)."""
    ds = M.get_active_dataset(db)
    if ds is None or ds["status"] != "processed":
        return None
    p = DS.processed_path(ds["id"])
    if not p.exists():
        return None
    key = (ds["id"], os.path.getmtime(p), str(p))
    if _CACHE["key"] == key:
        return _CACHE["ctx"]
    crime, districts, report = DS.load_processed(ds["id"])
    crime = GEO.add_totals(crime)
    years = sorted(crime["year"].unique())
    train_years = FF.split_years(years)[0] if len(years) >= 5 else years
    rg = GEO.compute_rg(crime, train_years)
    tc = TEMP.compute_tc(crime, train_years)
    ctx = {"dataset": ds, "crime": crime, "districts": districts, "rg": rg, "tc": tc, "report": report, "train_years": train_years,
           "summary": GEO.district_summary(crime, districts, rg)}
    _CACHE.update(key=key, ctx=ctx)
    return ctx


def heat_color(v, vmax):
    """White -> orange -> deep red gradient for the temporal heat map."""
    x = 0 if vmax <= 0 else min(max(v / vmax, 0), 1)
    r = int(255 - 40 * x); g = int(245 - 190 * x); b = int(235 - 200 * x)
    return f"rgb({r},{g},{b})"


def temporal_payload(ctx, district_id=None):
    crime = ctx["crime"]
    hm = TEMP.heatmap(crime, district_id)
    vmax = max(max(r) for r in hm) if hm else 0
    tcm = [[float(ctx["tc"].get((m, s), 0.0)) for s in range(C.N_SLOTS)] for m in range(1, 13)]
    return {"monthly": TEMP.monthly_frequency(crime, district_id), "slots": TEMP.slot_frequency(crime, district_id), "yearly": TEMP.yearly_trend(crime, district_id),
            "heatmap": [[{"v": round(v, 2), "c": heat_color(v, vmax)} for v in row] for row in hm], "tc": tcm}


def geo_payload(ctx):
    s = ctx["summary"]
    pts = []
    for _, r in s.iterrows():
        if pd.notna(r["lat"]) and pd.notna(r["lon"]):
            pts.append({"id": int(r["district_id"]), "name": r["district"], "state": r["state"], "lat": float(r["lat"]), "lon": float(r["lon"]), "rg": round(float(r["Rg"]), 3),
                        "zone": r["zone"], "total": int(r["total_crimes"])})
    zones = s["zone"].value_counts().to_dict()
    top = s.sort_values("Rg", ascending=False).head(15)
    return {"points": pts, "zones": {k: int(v) for k, v in zones.items()}, "categories": GEO.category_distribution(ctx["crime"]),
            "yearly": TEMP.yearly_trend(ctx["crime"]),
            "top": [{"district": r["district"], "state": r["state"], "rg": round(float(r["Rg"]), 3), "total": int(r["total_crimes"]), "zone": r["zone"]} for _, r in top.iterrows()]}


def dashboard_payload(db, user_id):
    ctx = active_context(db)
    out = {"stats": M.assessment_stats(db, user_id), "recent": M.query_assessments(db, user_id, limit=8), "has_dataset": ctx is not None}
    out["distribution"] = [out["stats"]["low"], out["stats"]["medium"], out["stats"]["high"]]
    if ctx is not None:
        t = temporal_payload(ctx)
        out["monthly"], out["slots"] = t["monthly"], t["slots"]
        out["zones"] = ctx["summary"]["zone"].value_counts().to_dict()
        out["dataset"] = ctx["dataset"]
    models = [m for m in M.current_models(db) if m["test_metrics"]]
    out["model_perf"] = [{"name": m["model_name"], "accuracy": m["test_metrics"]["accuracy"], "f1": m["test_metrics"]["f1"], "auc": m["test_metrics"]["roc_auc"]} for m in models]
    return out
