"""AI prediction models, hybrid feature fusion, adaptive decision fusion and threat classification pages."""
import time

from flask import Blueprint, current_app, flash, g, jsonify, redirect, render_template, request, url_for

import config as C
import models as M
import security as SEC
from algorithms import feature_fusion as FF
from services import analytics_service as AN
from services import assessment_service as AS
from services import training_service as TR

bp = Blueprint("ml", __name__)


@bp.route("/models")
@SEC.login_required
def model_comparison():
    art = TR.load_artifacts()
    db = M.get_db()
    return render_template("model_comparison.html", art=art, metrics=art["metrics"] if art else None, status=TR.status(), datasets=[d for d in M.list_datasets(db) if d["status"] == "processed"],
                           active=M.get_active_dataset(db), model_names=C.MODEL_NAMES)


@bp.route("/models/train", methods=["POST"])
@SEC.login_required
def train():
    db = M.get_db()
    ds = M.get_active_dataset(db)
    if ds is None or ds["status"] != "processed":
        flash("Activate a preprocessed dataset first (Dataset Management).", "danger")
        return redirect(url_for("ml.model_comparison"))
    if not TR.start_background(current_app._get_current_object(), ds["id"], fast=bool(request.form.get("fast"))):
        flash("A training run is already in progress.", "warning")
    return redirect(url_for("ml.model_comparison"))


@bp.route("/api/training/status")
@SEC.login_required
def training_status():
    s = TR.status()
    s["elapsed"] = round((s["finished_at"] or time.time()) - s["started_at"], 1) if s["started_at"] else 0
    return jsonify(s)


@bp.route("/feature-fusion")
@SEC.login_required
def feature_fusion():
    db = M.get_db()
    art, ctx = TR.load_artifacts(), AN.active_context(db)
    imp = (art["metrics"].get("feature_importance") if art else None) or {}
    cols = art["meta"]["columns"] if art else FF.feature_columns(ctx["districts"]) if ctx else []
    features = [{"name": c, "group": FF.group_of(c), "description": FF.DESCRIPTIONS.get(c, c), "importance": imp.get(c)} for c in cols]
    vector = None
    sel = {"district_id": request.args.get("district_id", type=int), "month": request.args.get("month", 11, type=int), "hour": request.args.get("hour", 22, type=int)}
    districts = []
    if ctx:
        districts = ctx["districts"].sort_values("district")[["district_id", "district"]].to_dict("records")
        if sel["district_id"] is None and districts:
            sel["district_id"] = int(ctx["rg"].idxmax())
    if art and ctx and sel["district_id"] is not None and 1 <= sel["month"] <= 12 and 0 <= sel["hour"] <= 23 and sel["district_id"] in art["meta"]["rg"]:
        seq = AS.feature_sequence(art["meta"], sel["district_id"], sel["month"], sel["hour"] // 3)
        xs = art["meta"]["scaler"].transform(seq)
        vector = [{"feature": c, "group": FF.group_of(c), "raw": float(seq[-1][i]), "scaled": float(xs[-1][i])} for i, c in enumerate(art["meta"]["columns"])]
    geo = AN.geo_payload(ctx) if ctx else None
    tc_summary = [{"month": m, "slot": C.SLOT_LABELS[s], "tc": round(float(v), 3)} for (m, s), v in sorted(ctx["tc"].items(), key=lambda kv: -kv[1])[:5]] if ctx else []
    return render_template("feature_fusion.html", features=features, groups=FF.GROUPS, vector=vector, sel=sel, districts=districts, art=art, ctx=ctx, geo=geo, tc_summary=tc_summary)


@bp.route("/decision-fusion")
@SEC.login_required
def decision_fusion():
    db = M.get_db()
    art = TR.load_artifacts()
    latest = M.query_assessments(db, g.user["id"], limit=1)
    example = AS.view_model(M.get_assessment(db, latest[0]["id"], g.user["id"])) if latest else None
    return render_template("decision_fusion.html", art=art, fusion=art["metrics"]["fusion"] if art else None, example=example, kappa=C.FUSION_KAPPA)


@bp.route("/threat-classification")
@SEC.login_required
def threat_classification():
    db = M.get_db()
    art = TR.load_artifacts()
    stats = M.assessment_stats(db, g.user["id"])
    latest = M.query_assessments(db, g.user["id"], limit=1)
    example = AS.view_model(M.get_assessment(db, latest[0]["id"], g.user["id"])) if latest else None
    return render_template("threat_classification.html", art=art, fusion=art["metrics"]["fusion"] if art else None, stats=stats, example=example, bands=C.RISK_ZONE_BANDS)
