"""Landing page and the main dashboard."""
from flask import Blueprint, g, render_template

import models as M
import security as SEC
from services import analytics_service as AN

bp = Blueprint("dashboard", __name__)


@bp.route("/")
def index():
    return render_template("index.html")


@bp.route("/dashboard")
@SEC.login_required
def dashboard():
    data = AN.dashboard_payload(M.get_db(), g.user["id"])
    return render_template("dashboard.html", d=data)
