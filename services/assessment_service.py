"""assessment_service.py - the complete prediction workflow for one location and time (the "safety assessment")."""
import re
from datetime import datetime

import numpy as np

import config as C
import models as M
from algorithms import adaptive_decision_fusion as FUS
from algorithms import feature_fusion as FF
from algorithms import geospatial_intelligence as GEO
from algorithms import threat_classifier as TC
from services import police_station_service as PS
from services import training_service as TR


class AssessmentError(ValueError):
    """User-facing validation / availability problem."""


def parse_inputs(form):
    """Validates the form and returns a clean dict."""
    out = {}
    out["location"] = (form.get("location") or "").strip()[:200]
    try:
        d = datetime.strptime((form.get("assessment_date") or "").strip(), "%Y-%m-%d")
    except ValueError:
        raise AssessmentError("Please enter a valid assessment date (YYYY-MM-DD).")
    try:
        t = datetime.strptime((form.get("assessment_time") or "").strip(), "%H:%M")
    except ValueError:
        raise AssessmentError("Please enter a valid assessment time (HH:MM).")
    out["date"], out["time"] = d, t
    lat, lon = (form.get("latitude") or "").strip(), (form.get("longitude") or "").strip()
    if lat or lon:
        try:
            out["lat"], out["lon"] = float(lat), float(lon)
        except ValueError:
            raise AssessmentError("Latitude and longitude must be numbers.")
        if not (-90 <= out["lat"] <= 90 and -180 <= out["lon"] <= 180):
            raise AssessmentError("Latitude must be between -90 and 90 and longitude between -180 and 180.")
    else:
        out["lat"] = out["lon"] = None
    did = (form.get("district_id") or "").strip()
    out["district_id"] = int(did) if did.isdigit() else None
    if out["district_id"] is None and out["lat"] is None:
        raise AssessmentError("Select a district or click a point on the map.")
    out["travel_context"] = (form.get("travel_context") or "").strip()[:60]
    recent = (form.get("recent_counts") or "").strip()
    if recent:
        try:
            vals = [float(x) for x in re.split(r"[,\s]+", recent) if x != ""]
        except ValueError:
            raise AssessmentError("Recent incidents must be numbers separated by commas.")
        if len(vals) != C.SEQ_LEN or any(v < 0 or v > 500 for v in vals):
            raise AssessmentError(f"Enter exactly {C.SEQ_LEN} recent incident counts (0-500), or leave the field empty.")
        out["recent"] = vals
    else:
        out["recent"] = None
    return out


def feature_sequence(meta, district_id, month, slot, recent=None):
    """The 6 consecutive feature rows (oldest -> newest) for the requested slot, built from the same definitions as in training."""
    typ = meta["typical"][district_id]
    hist = [float(typ[month][(slot - j) % C.N_SLOTS]) for j in range(12, 0, -1)]      # counts of the 12 slots before the target
    if recent is not None:
        hist[-C.SEQ_LEN:] = list(recent)
    d = meta["districts"].set_index("district_id").loc[district_id]
    sev_ratio = float(meta["sev_ratio"][district_id])
    rows = []
    for k in range(C.SEQ_LEN):
        s = (slot - (C.SEQ_LEN - 1 - k)) % C.N_SLOTS
        prev = hist[k + 1:k + 1 + C.SEQ_LEN]
        a, am = 2 * np.pi * s / C.N_SLOTS, 2 * np.pi * (month - 1) / 12
        vals = {"Rg": meta["rg"].get(district_id, 0.0), "severe_share": meta["severe_share"].get(district_id, 0.0),
                "lat": d.get("lat", np.nan), "lon": d.get("lon", np.nan), "Tc": meta["tc"].get((month, s), 0.0),
                "slot_sin": np.sin(a), "slot_cos": np.cos(a), "is_night": 1.0 if s in C.NIGHT_SLOTS else 0.0,
                "month_sin": np.sin(am), "month_cos": np.cos(am), "lag1": prev[-1], "lag_mean6": float(np.mean(prev)),
                "lag_sev6": float(np.mean(prev)) * sev_ratio}
        for c in FF.GROUPS["Contextual"]:
            if c in d.index:
                vals[c] = d[c]
        rows.append([float(vals[c]) for c in meta["columns"]])
    return np.array(rows)


def explain(meta, fusion, metrics, x_raw_last, x_scaled_last, district, rg, tc_val, slot, month, probs, p_th, level):
    imp = meta.get("feature_importance") or {}
    cols = meta["columns"]
    contrib = []
    for i, c in enumerate(cols):
        z = float(x_scaled_last[i])
        score = abs(z) * (imp.get(c, 1.0 / len(cols)))
        contrib.append({"feature": c, "group": FF.group_of(c), "description": FF.DESCRIPTIONS.get(c, c), "value": round(float(x_raw_last[i]), 4),
                        "z_score": round(z, 2), "direction": "above typical" if z > 0.25 else "below typical" if z < -0.25 else "typical", "weight": score})
    contrib.sort(key=lambda r: r["weight"], reverse=True)
    top = [{k: v for k, v in r.items() if k != "weight"} for r in contrib[:5]]
    tau1, tau2 = fusion["tau1"], fusion["tau2"]
    votes = sum(1 for p in probs.values() if p is not None and p >= tau2)
    n_ok = sum(1 for p in probs.values() if p is not None)
    lines = [f"District {district}: geospatial risk Rg = {rg:.2f} ({GEO.risk_zone(rg)}).",
             f"Time slot {C.SLOT_LABELS[slot]} in month {month}: temporal intensity Tc = {tc_val:.2f}" + (" (night-time interval)." if slot in C.NIGHT_SLOTS else "."),
             f"{votes} of {n_ok} models estimate a high-threat situation (probability >= {tau2:.2f}).",
             f"The weighted decision fusion gives a threat score of {p_th:.2f}; with the thresholds {tau1:.2f} (medium) and {tau2:.2f} (high) the level is {level}."]
    return {"summary": lines, "top_features": top, "note": "Feature contributions are indicative (global feature importance x deviation from typical); they are not causal explanations."}


def run_assessment(db, user_id, form):
    art = TR.load_artifacts()
    if art is None:
        raise AssessmentError("No trained models are available yet. Open 'AI Prediction Models' and train the models first.")
    meta, fusion = art["meta"], art["fusion"]
    inp = parse_inputs(form)
    districts = meta["districts"]
    dist_km = None
    if inp["district_id"] is not None:
        if inp["district_id"] not in set(districts["district_id"]):
            raise AssessmentError("The selected district is not part of the dataset used for training.")
        did = inp["district_id"]
    else:
        did, dist_km = GEO.nearest_district(inp["lat"], inp["lon"], districts)
        if did is None:
            raise AssessmentError("The training dataset has no district coordinates, so a map point cannot be mapped to a district. Select a district instead.")
        if dist_km > C.MAX_DISTRICT_DISTANCE_KM:
            raise AssessmentError(f"The selected point is {dist_km:.0f} km from the nearest district in the dataset (limit {C.MAX_DISTRICT_DISTANCE_KM:.0f} km). "
                                  "Choose a point near one of the district markers or select a district.")
    drow = districts[districts["district_id"] == did].iloc[0]
    lat = inp["lat"] if inp["lat"] is not None else (None if np.isnan(drow["lat"]) else float(drow["lat"]))
    lon = inp["lon"] if inp["lon"] is not None else (None if np.isnan(drow["lon"]) else float(drow["lon"]))
    month, slot = inp["date"].month, inp["time"].hour // 3
    seq = feature_sequence(meta, did, month, slot, inp["recent"])
    xs = meta["scaler"].transform(seq)
    X, S = xs[-1:], xs[None, :, :]
    probs = {}
    for name in C.MODEL_NAMES:
        m = art["models"].get(name)
        try:
            probs[name] = float(m.proba(X, S)[0]) if m is not None else None
        except Exception:
            probs[name] = None
    p_th, used = FUS.fuse(probs, fusion["weights"])
    level = TC.classify(p_th, fusion["tau1"], fusion["tau2"])
    rg = float(meta["rg"].get(did, 0.0)); tcv = float(meta["tc"].get((month, slot), 0.0))
    ep = TC.emergency_priority_score(p_th, rg)
    priority = TC.assign_priority(level, ep)
    stations = PS.nearest(db, lat, lon, 5) if lat is not None else []
    recs = TC.recommendations(level, priority, slot, inp["travel_context"], stations[0] if stations else None)
    expl = explain(meta, fusion, art["metrics"], seq[-1], xs[-1], drow["district"], rg, tcv, slot, month, probs, p_th, level)
    location = inp["location"] or (f"{lat:.4f}, {lon:.4f}" if lat is not None else str(drow["district"]))
    rec = {"location": location, "district": str(drow["district"]), "state": str(drow["state"]) if drow["state"] else None, "latitude": lat, "longitude": lon,
           "assessment_date": inp["date"].strftime("%Y-%m-%d"), "assessment_time": inp["time"].strftime("%H:%M"), "travel_context": inp["travel_context"],
           "geospatial_risk": rg, "temporal_risk": tcv, "threat_score": p_th, "threat_level": level, "priority_level": priority,
           "decision_fusion_output": {"model_predictions": probs, "weights_configured": fusion["weights"], "weights_used": used, "fused_score": p_th, "kappa": fusion["kappa"],
                                      "tau1": fusion["tau1"], "tau2": fusion["tau2"], "failed_models": [k for k, v in probs.items() if v is None],
                                      "emergency_priority_score": ep, "slot": slot, "slot_label": C.SLOT_LABELS[slot],
                                      "distance_to_district_centroid_km": dist_km},
           "recommendations": recs, "explanation": expl, "police_stations": stations, "dataset_id": meta.get("dataset_id")}
    rec["id"] = M.save_assessment(db, user_id, rec, probs)
    rec["priority_info"] = TC.priority_info(priority)
    return rec


def view_model(a):
    """Adds presentation fields to a stored assessment (priority text, model list, zone)."""
    a = dict(a)
    a["priority_info"] = TC.priority_info(a["priority_level"])
    a["zone"] = GEO.risk_zone(a["geospatial_risk"])
    dfo = a.get("decision_fusion_output") or {}
    a["model_list"] = [{"name": n, "p": a.get(k), "weight": (dfo.get("weights_used") or {}).get(n, 0.0)} for n, k in
                       (("SVM", "svm_prediction"), ("Random Forest", "random_forest_prediction"), ("XGBoost", "xgboost_prediction"), ("ANN", "ann_prediction"), ("LSTM", "lstm_prediction"))]
    a["disclaimer"] = TC.DISCLAIMER
    return a
