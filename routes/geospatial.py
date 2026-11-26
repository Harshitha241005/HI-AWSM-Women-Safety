"""Geospatial Crime Intelligence: district-level risk map and statistics."""
from flask import Blueprint, g, render_template, request

import models as M
import security as SEC
from services import analytics_service as AN
from services import police_station_service as PS

bp = Blueprint("geospatial", __name__)


@bp.route("/geospatial")
@SEC.login_required
def geospatial():
    db = M.get_db()
    ctx = AN.active_context(db)
    if ctx is None:
        return render_template("geospatial.html", data=None, selected=None, stations=[])
    data = AN.geo_payload(ctx)
    selected = None
    aid = request.args.get("assessment", type=int)
    if aid:
        a = M.get_assessment(db, aid, g.user["id"])
        if a and a.get("latitude") is not None:
            selected = {"lat": a["latitude"], "lon": a["longitude"], "label": f"Assessment #{a['id']}: {a['location']} ({a['threat_level']})"}
    stations = PS.nearest(db, selected["lat"], selected["lon"], 5) if selected else []
    return render_template("geospatial.html", data=data, selected=selected, stations=stations, ctx=ctx)
