"""Reports and analytics: PDF per assessment, CSV (history / predictions / model metrics) and JSON."""
from flask import Blueprint, Response, abort, g, render_template, send_file

import models as M
import security as SEC
from config import Config
from services import report_service as R

bp = Blueprint("reports", __name__)


@bp.route("/reports")
@SEC.login_required
def reports():
    db = M.get_db()
    recs = M.query_assessments(db, g.user["id"], limit=1000)
    by_month = {}
    for r in recs:
        k = r["assessment_date"][:7]
        by_month[k] = by_month.get(k, 0) + 1
    avg = {}
    for lvl in ("LOW", "MEDIUM", "HIGH"):
        xs = [r["threat_score"] for r in recs if r["threat_level"] == lvl]
        avg[lvl] = round(sum(xs) / len(xs), 3) if xs else None
    return render_template("reports.html", recent=recs[:10], stats=M.assessment_stats(db, g.user["id"]), months=dict(sorted(by_month.items())), avg=avg, models=M.current_models(db))


@bp.route("/reports/pdf/<int:aid>")
@SEC.login_required
def pdf(aid):
    a = M.get_assessment(M.get_db(), aid, g.user["id"])
    if a is None:
        abort(404)
    path = Config.REPORT_DIR / f"HI-AWSM_assessment_{aid}_user{g.user['id']}.pdf"
    R.assessment_pdf(a, g.user, path)
    return send_file(path, mimetype="application/pdf", as_attachment=True, download_name=f"HI-AWSM_assessment_{aid}.pdf")


@bp.route("/reports/json/<int:aid>")
@SEC.login_required
def json_report(aid):
    a = M.get_assessment(M.get_db(), aid, g.user["id"])
    if a is None:
        abort(404)
    return Response(R.assessment_json(a), mimetype="application/json", headers={"Content-Disposition": f"attachment; filename=assessment_{aid}.json"})


@bp.route("/reports/csv/<kind>")
@SEC.login_required
def csv_report(kind):
    db = M.get_db()
    if kind == "history":
        body = R.records_csv(M.query_assessments(db, g.user["id"], limit=100000))
    elif kind == "predictions":
        body = R.predictions_csv(db, g.user["id"])
    elif kind == "metrics":
        body = R.metrics_csv(db)
    else:
        abort(404)
    return Response(body, mimetype="text/csv", headers={"Content-Disposition": f"attachment; filename=hi_awsm_{kind}.csv"})
