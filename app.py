"""app.py - HI-AWSM Flask application factory and entry point."""
from pathlib import Path

import numpy as np
from flask import Flask, g, jsonify, render_template, request
from flask.json.provider import DefaultJSONProvider

import config as C
import models as M
import security as SEC


class NumpyJSONProvider(DefaultJSONProvider):
    """Lets jsonify / |tojson serialise numpy numbers and arrays."""
    @staticmethod
    def default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return DefaultJSONProvider.default(o)


NAV = [
    ("dashboard.dashboard", "Dashboard", "fa-gauge-high"), ("datasets.datasets", "Dataset Management", "fa-database"),
    ("assessment.assess", "Safety Assessment", "fa-shield-heart"), ("geospatial.geospatial", "Geospatial Crime Intelligence", "fa-map-location-dot"),
    ("temporal.temporal", "Temporal Analysis", "fa-clock"), ("ml.feature_fusion", "Hybrid Feature Fusion", "fa-diagram-project"),
    ("ml.model_comparison", "AI Prediction Models", "fa-brain"), ("ml.decision_fusion", "Adaptive Decision Fusion", "fa-scale-balanced"),
    ("ml.threat_classification", "Threat Classification", "fa-triangle-exclamation"), ("prioritisation.prioritisation", "Emergency Prioritisation", "fa-truck-medical"),
    ("police.police_stations", "Nearby Police Stations", "fa-building-shield"), ("history.history", "Historical Records", "fa-clock-rotate-left"),
    ("reports.reports", "Reports and Analytics", "fa-file-lines"), ("auth.profile", "Profile", "fa-user"),
]


def create_app(overrides=None):
    app = Flask(__name__)
    app.config.from_object(C.Config)
    app.json = NumpyJSONProvider(app)
    if overrides:
        app.config.update(overrides)
    for key in ("UPLOAD_DIR", "REPORT_DIR", "MODEL_DIR", "DATA_DIR"):
        Path(app.config[key]).mkdir(parents=True, exist_ok=True)
    Path(app.config["DATABASE"]).parent.mkdir(parents=True, exist_ok=True)
    # services read directories from Config; keep them in sync when tests override paths
    for key in ("UPLOAD_DIR", "REPORT_DIR", "MODEL_DIR", "DATA_DIR"):
        setattr(C.Config, key, Path(app.config[key]))
    C.Config.DATABASE = app.config["DATABASE"]
    M.init_db(app.config["DATABASE"])
    app.teardown_appcontext(M.close_db)
    app.before_request(SEC.load_user)
    app.before_request(SEC.csrf_protect)

    @app.context_processor
    def inject():
        active = None
        if g.get("user") is not None:
            try:
                active = M.get_active_dataset(M.get_db())
            except Exception:
                active = None
        return {"csrf_token": SEC.csrf_token, "app_name": C.Config.APP_NAME, "tagline": C.Config.TAGLINE, "nav_items": NAV, "active_dataset": active,
                "current_user": g.get("user")}

    @app.after_request
    def headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        if request.endpoint and request.endpoint != "static":
            resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    from routes import auth, dashboard, assessment, geospatial, temporal, models as ml, prioritisation, police_stations, history, reports, datasets
    for bp in (auth.bp, dashboard.bp, assessment.bp, geospatial.bp, temporal.bp, ml.bp, prioritisation.bp, police_stations.bp, history.bp, reports.bp, datasets.bp):
        app.register_blueprint(bp)

    def err(code, title, text):
        if request.path.startswith("/api/"):
            return jsonify({"error": text}), code
        return render_template("error.html", code=code, title=title, text=text), code

    @app.errorhandler(400)
    def e400(e): return err(400, "Bad request", getattr(e, "description", "The request could not be processed."))

    @app.errorhandler(403)
    def e403(e): return err(403, "Forbidden", "You do not have access to this resource.")

    @app.errorhandler(404)
    def e404(e): return err(404, "Page not found", "The page you are looking for does not exist.")

    @app.errorhandler(413)
    def e413(e): return err(413, "File too large", "The uploaded file exceeds the 20 MB limit.")

    @app.errorhandler(500)
    def e500(e): return err(500, "Something went wrong", "An unexpected error occurred. Please try again; if it persists check the console window.")

    # first-run preparation: register the clearly-labelled synthetic demonstration dataset
    if not overrides or overrides.get("SKIP_DEMO_DATA") is not True:
        from services import dataset_service as DS
        conn = M.connect(app.config["DATABASE"])
        try:
            DS.ensure_demo_dataset(conn)
        finally:
            conn.close()
    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host=C.Config.HOST, port=C.Config.PORT, debug=C.Config.DEBUG, use_reloader=False)
