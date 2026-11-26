"""Historical records: filters, detail, comparison and export (each user sees only their own records)."""
from flask import Blueprint, Response, abort, flash, g, redirect, render_template, request, url_for

import models as M
import security as SEC
from services import assessment_service as AS
from services import history_service as H

bp = Blueprint("history", __name__)


@bp.route("/history")
@SEC.login_required
def history():
    records, f = H.list_history(M.get_db(), g.user["id"], request.args)
    return render_template("history.html", records=records, f=f)


@bp.route("/history/<int:aid>")
@SEC.login_required
def detail(aid):
    a = M.get_assessment(M.get_db(), aid, g.user["id"])
    if a is None:
        abort(404)
    return render_template("assessment_details.html", result=AS.view_model(a))


@bp.route("/history/compare")
@SEC.login_required
def compare():
    a, b = request.args.get("a", type=int), request.args.get("b", type=int)
    if not a or not b or a == b:
        flash("Select two different records to compare.", "warning")
        return redirect(url_for("history.history"))
    c = H.compare(M.get_db(), g.user["id"], a, b)
    if c is None:
        abort(404)
    return render_template("compare.html", c=c)


@bp.route("/history/export.csv")
@SEC.login_required
def export():
    records, _ = H.list_history(M.get_db(), g.user["id"], request.args)
    return Response(H.export_csv(records), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=hi_awsm_history.csv"})
