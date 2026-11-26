"""report_service.py - PDF, CSV and JSON reports built from the stored (real) results only."""
import csv
import io
import json
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import models as M
from algorithms import geospatial_intelligence as GEO
from algorithms import threat_classifier as TC

NAVY = colors.HexColor("#1F2A5C")
LEVEL_COL = {"LOW": "#2E9E5B", "MEDIUM": "#E69A0C", "HIGH": "#C0392B"}


def _chart_models(a):
    preds = {"SVM": a.get("svm_prediction"), "Random Forest": a.get("random_forest_prediction"), "XGBoost": a.get("xgboost_prediction"),
             "ANN": a.get("ann_prediction"), "LSTM": a.get("lstm_prediction"), "Fused": a.get("final_prediction")}
    names = [k for k, v in preds.items() if v is not None]
    vals = [preds[k] for k in names]
    fig, ax = plt.subplots(figsize=(6.2, 2.8), dpi=150)
    cols = ["#5B6FB5"] * (len(names) - 1) + [LEVEL_COL.get(a["threat_level"], "#1F2A5C")]
    bars = ax.bar(names, vals, color=cols)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    dfo = a["decision_fusion_output"]
    for t, lab in ((dfo.get("tau1"), "medium threshold"), (dfo.get("tau2"), "high threshold")):
        if t is not None:
            ax.axhline(t, ls="--", lw=0.8, color="#888"); ax.text(len(names) - 0.5, t + 0.01, lab, fontsize=7, ha="right", color="#555")
    ax.set_ylim(0, min(1.05, max(vals + [0.4]) + 0.15)); ax.set_ylabel("Threat probability"); ax.set_title("Model predictions and fused threat score", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    buf = io.BytesIO(); fig.tight_layout(); fig.savefig(buf, format="png"); plt.close(fig); buf.seek(0)
    return buf


def _chart_risks(a):
    fig, ax = plt.subplots(figsize=(6.2, 1.8), dpi=150)
    labels = ["Geospatial risk (Rg)", "Temporal risk (Tc)", "Threat score"]
    vals = [a["geospatial_risk"], a["temporal_risk"], a["threat_score"]]
    ax.barh(labels[::-1], vals[::-1], color=["#1F2A5C", "#2A9D8F", "#7A4FBF"])
    ax.set_xlim(0, 1)
    for i, v in enumerate(vals[::-1]):
        ax.text(min(v + 0.02, 0.9), i, f"{v:.2f}", va="center", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    buf = io.BytesIO(); fig.tight_layout(); fig.savefig(buf, format="png"); plt.close(fig); buf.seek(0)
    return buf


def assessment_pdf(a, user, path):
    st = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=st["Title"], textColor=NAVY, fontSize=19, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=st["Heading2"], textColor=NAVY, fontSize=12.5, spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("b", parent=st["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=colors.HexColor("#555555"))
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title=f"HI-AWSM Safety Assessment #{a['id']}", author="HI-AWSM")
    S = []
    S.append(Paragraph("HI-AWSM &ndash; Hybrid Intelligence Architecture for Autonomous Women Safety Management", h1))
    S.append(Paragraph(f"Safety Assessment Report &nbsp;|&nbsp; Assessment ID {a['id']} &nbsp;|&nbsp; Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} &nbsp;|&nbsp; User: {user['full_name']}", small))
    S.append(Spacer(1, 6))
    lc = LEVEL_COL.get(a["threat_level"], "#1F2A5C")
    banner = Table([[Paragraph(f"<font color='white'><b>Threat level: {a['threat_level']}</b></font>", body),
                     Paragraph(f"<font color='white'><b>Emergency priority: {a['priority_level']}</b></font>", body),
                     Paragraph(f"<font color='white'><b>Threat score: {a['threat_score']:.3f}</b></font>", body)]], colWidths=[5.8 * cm] * 3)
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(lc)), ("PADDING", (0, 0), (-1, -1), 8)]))
    S.append(banner)
    S.append(Paragraph("1. Location information", h2))
    loc = [["Location", a["location"]], ["District / State", f"{a['district']} / {a.get('state') or '-'}"],
           ["Coordinates", f"{a['latitude']:.5f}, {a['longitude']:.5f}" if a.get("latitude") is not None else "not available"],
           ["Assessment date and time", f"{a['assessment_date']} {a['assessment_time']} ({a['decision_fusion_output'].get('slot_label', '')})"],
           ["Travel context", a.get("travel_context") or "-"]]
    t = Table(loc, colWidths=[5 * cm, 12.4 * cm]); t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey), ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF0F8")), ("FONTSIZE", (0, 0), (-1, -1), 9)]))
    S.append(t)
    S.append(Paragraph("2. Geospatial and temporal analysis", h2))
    S.append(Paragraph(f"Geospatial risk Rg = <b>{a['geospatial_risk']:.3f}</b> ({GEO.risk_zone(a['geospatial_risk'])}); temporal risk Tc = <b>{a['temporal_risk']:.3f}</b>. "
                       "Rg is the district's severity-weighted historical crime scaled to 0-1; Tc is the usual crime intensity of the month and 3-hour interval scaled to 0-1.", body))
    S.append(Image(_chart_risks(a), width=15 * cm, height=4.4 * cm))
    S.append(Paragraph("3. Model predictions and decision fusion", h2))
    dfo = a["decision_fusion_output"]
    rows = [["Model", "Prediction", "Fusion weight used"]]
    for n, k in (("SVM", "svm_prediction"), ("Random Forest", "random_forest_prediction"), ("XGBoost", "xgboost_prediction"), ("ANN", "ann_prediction"), ("LSTM", "lstm_prediction")):
        v = a.get(k)
        rows.append([n, f"{v:.3f}" if v is not None else "not available", f"{dfo.get('weights_used', {}).get(n, 0):.3f}"])
    rows.append(["Adaptive decision fusion", f"{a['threat_score']:.3f}", "1.000"])
    t = Table(rows, colWidths=[6 * cm, 5 * cm, 6.4 * cm]); t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey), ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 9)]))
    S.append(t); S.append(Spacer(1, 4))
    S.append(Image(_chart_models(a), width=15 * cm, height=6.7 * cm))
    S.append(Paragraph(f"Thresholds: medium &ge; {dfo.get('tau1', 0):.3f}, high &ge; {dfo.get('tau2', 0):.3f}. Weights are derived from validation ROC-AUC only.", small))
    S.append(Paragraph("4. Why this level was assigned", h2))
    for line in (a.get("explanation") or {}).get("summary", []):
        S.append(Paragraph("&bull; " + line, body))
    S.append(Paragraph("5. Emergency priority and recommended actions", h2))
    pi = TC.priority_info(a["priority_level"])
    if pi:
        S.append(Paragraph(f"<b>{pi['priority']}</b> ({pi['rule']}): {pi['meaning']}.<br/>Suggested response: {pi['response']}.", body))
    for r in a.get("recommendations", []):
        S.append(Paragraph("&bull; " + r, body))
    S.append(Paragraph("6. Nearest police stations (from the loaded station dataset)", h2))
    stations = a.get("police_stations") or []
    if stations:
        rows = [["Station", "District", "Distance (km)", "Phone"]] + [[s["name"], s.get("district") or "-", f"{s['distance_km']:.2f}", s.get("phone") or "-"] for s in stations]
        t = Table(rows, colWidths=[7 * cm, 3.6 * cm, 2.8 * cm, 4 * cm]); t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey), ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 8.5)]))
        S.append(t)
    else:
        S.append(Paragraph("No verified police-station dataset was loaded when this assessment was made, so no stations are listed.", body))
    S.append(Spacer(1, 10))
    S.append(Paragraph("<b>Important:</b> " + TC.DISCLAIMER, small))
    doc.build(S)
    return path


def assessment_json(a):
    return json.dumps(a, indent=2, default=str)


def records_csv(records):
    from services.history_service import export_csv
    return export_csv(records)


def predictions_csv(db, user_id):
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["assessment_id", "svm_prediction", "random_forest_prediction", "xgboost_prediction", "ann_prediction", "lstm_prediction", "final_prediction"])
    for r in db.execute("""SELECT p.* FROM assessment_predictions p JOIN safety_assessments a ON a.id = p.assessment_id WHERE a.user_id = ? ORDER BY a.id DESC""", (user_id,)):
        w.writerow([r["assessment_id"], r["svm_prediction"], r["random_forest_prediction"], r["xgboost_prediction"], r["ann_prediction"], r["lstm_prediction"], r["final_prediction"]])
    return buf.getvalue()


def metrics_csv(db):
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["model", "version", "split", "accuracy", "precision", "recall", "f1", "roc_auc", "training_time_s", "testing_time_s"])
    for m in M.current_models(db):
        v, t = m["validation_metrics"], m.get("test_metrics") or {}
        if "accuracy" in v:
            w.writerow([m["model_name"], m["model_version"], "validation", v.get("accuracy"), v.get("precision"), v.get("recall"), v.get("f1"), v.get("roc_auc"), "", ""])
        if t:
            w.writerow([m["model_name"], m["model_version"], "test", t.get("accuracy"), t.get("precision"), t.get("recall"), t.get("f1"), t.get("roc_auc"), t.get("training_time_s", ""), t.get("testing_time_s", "")])
    return buf.getvalue()
