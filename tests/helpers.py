"""Shared test environment: a small synthetic dataset, quickly trained models and a Flask test client."""
import io
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import models as M
from app import create_app
from services import dataset_service as DS
from services import preprocessing_service as P
from services import training_service as TR

_ENV = {}


def get_env():
    """Builds (once per test process) an isolated app + trained models."""
    if _ENV:
        return _ENV
    t = tempfile.mkdtemp(prefix="hiawsm_test_")
    app = create_app({"DATABASE": t + "/t.db", "UPLOAD_DIR": t + "/u", "REPORT_DIR": t + "/r", "MODEL_DIR": t + "/m", "DATA_DIR": t + "/d",
                      "TESTING": True, "SKIP_DEMO_DATA": True})
    crime, districts = DS.generate_synthetic(n_districts=12, years=range(2012, 2019))
    path = os.path.join(t, "u", "synthetic_demo_dataset.csv")
    DS.to_long_csv(crime, districts, path)
    conn = M.connect(t + "/t.db")
    c2, d2, rep = P.preprocess(P.read_csv_safely(path))
    did = M.add_dataset(conn, "Synthetic demo", "synthetic_demo_dataset.csv", "synthetic_demo", len(c2), None, rep, "processed")
    DS.save_processed(did, c2, d2, rep)
    M.set_active_dataset(conn, did)
    TR.train_all(c2, d2, did, t + "/t.db", t + "/m", fast=True)
    conn.close()
    _ENV.update(app=app, tmp=t, db_path=t + "/t.db", dataset_id=did, districts=d2, crime=c2)
    return _ENV


def csrf(client, url="/"):
    html = client.get(url).get_data(as_text=True)
    return re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)


def register_and_login(app, username, password="Passw0rd!"):
    c = app.test_client()
    tok = csrf(c)
    c.post("/register", data={"csrf_token": tok, "full_name": f"User {username}", "username": username, "email": f"{username}@example.com",
                              "password": password, "confirm_password": password})
    c.post("/login", data={"csrf_token": tok, "identifier": username, "password": password})
    return c


def assessment_form(env, token, district_idx=5, time="22:30", **extra):
    d = env["districts"].iloc[district_idx]
    f = {"csrf_token": token, "location": "Test place", "district_id": str(int(d.district_id)), "latitude": str(d.lat), "longitude": str(d.lon),
         "assessment_date": "2026-11-19", "assessment_time": time, "travel_context": "Walking", "recent_counts": ""}
    f.update(extra)
    return f
