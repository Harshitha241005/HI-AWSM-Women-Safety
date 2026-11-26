"""Nearby police stations: verified CSV dataset, optional OpenStreetMap import, nearest-station search."""
import tempfile
from pathlib import Path

from flask import Blueprint, Response, flash, g, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

import models as M
import security as SEC
from services import police_station_service as PS

bp = Blueprint("police", __name__)


@bp.route("/police-stations")
@SEC.login_required
def police_stations():
    db = M.get_db()
    lat, lon = request.args.get("lat", type=float), request.args.get("lon", type=float)
    label = None
    aid = request.args.get("assessment", type=int)
    if aid:
        a = M.get_assessment(db, aid, g.user["id"])
        if a and a.get("latitude") is not None:
            lat, lon, label = a["latitude"], a["longitude"], f"Assessment #{a['id']}: {a['location']}"
    nearest = PS.nearest(db, lat, lon, 8) if lat is not None and lon is not None else []
    stations = M.all_stations(db)
    sources = sorted({s["source"] for s in stations})
    return render_template("police_stations.html", stations=stations, nearest=nearest, point={"lat": lat, "lon": lon, "label": label} if lat is not None and lon is not None else None,
                           sources=sources, total=len(stations))


@bp.route("/police-stations/upload", methods=["POST"])
@SEC.login_required
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        flash("Choose a CSV file first.", "danger")
        return redirect(url_for("police.police_stations"))
    if not f.filename.lower().endswith(".csv"):
        flash("Only .csv files are accepted.", "danger")
        return redirect(url_for("police.police_stations"))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / secure_filename(f.filename)
        f.save(p)
        try:
            n, skipped = PS.import_csv(M.get_db(), p, secure_filename(f.filename))
            flash(f"Imported {n} police stations from {f.filename}." + (f" Skipped {len(skipped)} invalid row(s): " + "; ".join(skipped[:3]) if skipped else ""), "success")
        except Exception as e:
            flash(f"Could not import the file: {e}", "danger")
    return redirect(url_for("police.police_stations"))


@bp.route("/police-stations/import-osm", methods=["POST"])
@SEC.login_required
def import_osm():
    try:
        lat, lon, radius = float(request.form["lat"]), float(request.form["lon"]), float(request.form.get("radius", 15))
        if not (-90 <= lat <= 90 and -180 <= lon <= 180) or not (1 <= radius <= 50):
            raise ValueError("Latitude, longitude or radius (1-50 km) is out of range.")
        n, dup, unnamed = PS.import_osm(M.get_db(), lat, lon, radius)
        flash(f"OpenStreetMap: imported {n} new station(s), {dup} already present, {unnamed} unnamed feature(s) skipped. OSM data is community-maintained: verify before relying on it.", "success" if n else "info")
    except Exception as e:
        flash(f"OpenStreetMap import failed ({e}). This feature needs an internet connection.", "danger")
    return redirect(url_for("police.police_stations", lat=request.form.get("lat"), lon=request.form.get("lon")))


@bp.route("/police-stations/clear", methods=["POST"])
@SEC.login_required
def clear():
    src = request.form.get("source") or None
    M.clear_stations(M.get_db(), src)
    flash("Police-station records removed." if not src else f"Removed stations from source: {src}", "info")
    return redirect(url_for("police.police_stations"))


@bp.route("/police-stations/template.csv")
@SEC.login_required
def template():
    return Response(",".join(PS.CSV_COLUMNS) + "\n", mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=police_stations_template.csv"})


@bp.route("/api/police/nearest")
@SEC.login_required
def api_nearest():
    lat, lon = request.args.get("lat", type=float), request.args.get("lon", type=float)
    if lat is None or lon is None:
        return jsonify({"error": "lat and lon are required"}), 400
    return jsonify({"stations": PS.nearest(M.get_db(), lat, lon, request.args.get("k", 5, type=int))})
