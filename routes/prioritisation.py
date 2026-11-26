"""Emergency Prioritisation: the documented policy and the user's priority distribution."""
from flask import Blueprint, g, render_template

import models as M
import security as SEC
from algorithms import threat_classifier as TC

bp = Blueprint("prioritisation", __name__)


@bp.route("/prioritisation")
@SEC.login_required
def prioritisation():
    db = M.get_db()
    counts = M.priority_counts(db, g.user["id"])
    dist = [counts.get(p[0], 0) for p in TC.PRIORITY_POLICY]
    urgent = [r for r in M.query_assessments(db, g.user["id"], limit=200) if r["priority_level"].startswith(("P1", "P2"))][:10]
    return render_template("prioritisation.html", policy=TC.PRIORITY_POLICY, rules=TC.LEVEL_RULES, dist=dist, urgent=urgent, disclaimer=TC.DISCLAIMER, numbers=TC.EMERGENCY_NUMBERS)
