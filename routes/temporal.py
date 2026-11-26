"""Temporal Crime Analysis: monthly, three-hour and heat-map views."""
from flask import Blueprint, render_template, request

import config as C
import models as M
import security as SEC
from services import analytics_service as AN

bp = Blueprint("temporal", __name__)


@bp.route("/temporal")
@SEC.login_required
def temporal():
    ctx = AN.active_context(M.get_db())
    if ctx is None:
        return render_template("temporal.html", data=None)
    did = request.args.get("district_id", type=int)
    if did is not None and did not in set(ctx["districts"]["district_id"]):
        did = None
    data = AN.temporal_payload(ctx, did)
    districts = ctx["districts"].sort_values("district")[["district_id", "district"]].to_dict("records")
    return render_template("temporal.html", data=data, ctx=ctx, districts=districts, selected=did, slot_labels=C.SLOT_LABELS,
                           months=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
