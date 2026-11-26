"""Dataset management: upload, validate, preview, preprocess and activate datasets."""
import json

from flask import Blueprint, Response, abort, flash, g, redirect, render_template, request, url_for

import models as M
import security as SEC
from services import dataset_service as DS

bp = Blueprint("datasets", __name__)


@bp.route("/datasets", methods=["GET", "POST"])
@SEC.login_required
def datasets():
    db = M.get_db()
    if request.method == "POST":
        f = request.files.get("file")
        if not f or not f.filename:
            flash("Choose a CSV file to upload.", "danger")
        else:
            try:
                did, report = DS.register_upload(db, f, (request.form.get("name") or "").strip(), request.form.get("origin", "custom"), g.user["id"])
                flash("File uploaded and validated. Review the report, then press 'Preprocess'.", "success")
                return redirect(url_for("datasets.detail", did=did))
            except ValueError as e:
                flash(str(e), "danger")
            except Exception as e:
                flash(f"The file could not be read: {e}", "danger")
    return render_template("datasets.html", datasets=M.list_datasets(db), type_labels=DS.TYPE_LABELS)


@bp.route("/datasets/<int:did>")
@SEC.login_required
def detail(did):
    db = M.get_db()
    ds = M.get_dataset(db, did)
    if ds is None:
        abort(404)
    report = json.loads(ds["report_json"]) if ds["report_json"] else {}
    try:
        prev = DS.preview(ds)
    except Exception:
        prev = None
    return render_template("dataset_detail.html", ds=ds, report=report, prev=prev, type_labels=DS.TYPE_LABELS, synth_label=DS.SYNTH_LABEL)


@bp.route("/datasets/<int:did>/preprocess", methods=["POST"])
@SEC.login_required
def preprocess(did):
    try:
        rep = DS.preprocess_dataset(M.get_db(), did)
        flash(f"Dataset preprocessed: {rep['processed_rows']:,} records, {rep['processed_districts']} districts.", "success")
    except ValueError as e:
        flash(f"Preprocessing failed: {e}", "danger")
    except Exception as e:
        flash(f"Preprocessing failed unexpectedly: {e}", "danger")
    return redirect(url_for("datasets.detail", did=did))


@bp.route("/datasets/<int:did>/activate", methods=["POST"])
@SEC.login_required
def activate(did):
    db = M.get_db()
    ds = M.get_dataset(db, did)
    if ds is None:
        abort(404)
    if ds["status"] != "processed":
        flash("Preprocess the dataset before activating it.", "warning")
    else:
        M.set_active_dataset(db, did)
        flash("Dataset activated. Retrain the models (AI Prediction Models) so that predictions use this data.", "success")
    return redirect(url_for("datasets.detail", did=did))


@bp.route("/datasets/template.csv")
@SEC.login_required
def template():
    return Response(DS.template_csv(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=dataset_template.csv"})
