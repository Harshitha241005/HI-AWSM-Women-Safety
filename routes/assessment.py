"""Safety Assessment module: the form, the prediction workflow and the result."""
from datetime import datetime

from flask import Blueprint, flash, g, jsonify, redirect, render_template, request, url_for

import config as C
import models as M
import security as SEC
from algorithms import geospatial_intelligence as GEO
from services import analytics_service as AN
from services import assessment_service as AS
from services import training_service as TR

bp = Blueprint("assessment", __name__)

TRAVEL = ["", "Walking", "Public transport", "Cab / auto", "Private vehicle", "Staying at the location"]


@bp.route("/assessment", methods=["GET", "POST"])
@SEC.login_required
def assess():
    db = M.get_db()
    form = {"assessment_date": datetime.now().strftime("%Y-%m-%d"), "assessment_time": datetime.now().strftime("%H:%M")}
    if request.method == "POST":
        form = request.form.to_dict()
        try:
            rec = AS.run_assessment(db, g.user["id"], request.form)
            flash("Safety assessment completed and saved to your history.", "success")
            return redirect(url_for("assessment.assess", result=rec["id"]) + "#result")
        except AS.AssessmentError as e:
            flash(str(e), "danger")
    result = None
    rid = request.args.get("result", type=int)
    if rid:
        a = M.get_assessment(db, rid, g.user["id"])
        result = AS.view_model(a) if a else None
    ctx = AN.active_context(db)
    districts = ctx["districts"].sort_values("district")[["district_id", "district", "state", "lat", "lon"]].to_dict("records") if ctx else []
    return render_template("assessment.html", form=form, result=result, districts=districts, travel=TRAVEL, has_models=TR.load_artifacts() is not None,
                           ctx_ok=ctx is not None)


@bp.route("/api/locate")
@SEC.login_required
def locate():
    ctx = AN.active_context(M.get_db())
    lat, lon = request.args.get("lat", type=float), request.args.get("lon", type=float)
    if ctx is None or lat is None or lon is None:
        return jsonify({"error": "No dataset or coordinates"}), 400
    did, km = GEO.nearest_district(lat, lon, ctx["districts"])
    if did is None:
        return jsonify({"error": "Dataset has no district coordinates"}), 400
    r = ctx["districts"][ctx["districts"]["district_id"] == did].iloc[0]
    rg = float(ctx["rg"].get(did, 0.0))
    return jsonify({"district_id": did, "district": r["district"], "state": r["state"], "distance_km": round(km, 1), "within_coverage": km <= C.MAX_DISTRICT_DISTANCE_KM,
                    "rg": round(rg, 3), "zone": GEO.risk_zone(rg)})
