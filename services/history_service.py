"""history_service.py - per-user assessment history: search, filters, detail, comparison and CSV export."""
import csv
import io

import models as M

FILTERS = ("q", "date_from", "date_to", "location", "level", "priority")


def list_history(db, user_id, args):
    f = {k: (args.get(k) or "").strip() or None for k in FILTERS}
    if f["level"] and f["level"] not in ("LOW", "MEDIUM", "HIGH"):
        f["level"] = None
    if f["priority"] and f["priority"] not in ("P1", "P2", "P3", "P4"):
        f["priority"] = None
    return M.query_assessments(db, user_id, **f), f


def compare(db, user_id, id_a, id_b):
    a, b = M.get_assessment(db, id_a, user_id), M.get_assessment(db, id_b, user_id)
    if a is None or b is None:
        return None
    fields = [("Location", "location"), ("District", "district"), ("Date", "assessment_date"), ("Time", "assessment_time"),
              ("Geospatial risk (Rg)", "geospatial_risk"), ("Temporal risk (Tc)", "temporal_risk"), ("Threat score", "threat_score"),
              ("Threat level", "threat_level"), ("Emergency priority", "priority_level"), ("SVM", "svm_prediction"), ("Random Forest", "random_forest_prediction"),
              ("XGBoost", "xgboost_prediction"), ("ANN", "ann_prediction"), ("LSTM", "lstm_prediction")]
    rows = []
    for label, key in fields:
        va, vb = a.get(key), b.get(key)
        diff = round(vb - va, 3) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None
        rows.append({"label": label, "a": va, "b": vb, "diff": diff})
    return {"a": a, "b": b, "rows": rows}


HEADERS = ["assessment_id", "location", "district", "state", "latitude", "longitude", "assessment_date", "assessment_time", "travel_context",
           "geospatial_risk", "temporal_risk", "threat_score", "threat_level", "priority_level", "created_at"]


def export_csv(records):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(HEADERS)
    for r in records:
        w.writerow([r["id"]] + [r.get(h) for h in HEADERS[1:]])
    return buf.getvalue()
