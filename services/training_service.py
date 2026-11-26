"""
training_service.py - trains the five models, derives the adaptive-fusion weights and the threat thresholds from the
VALIDATION years, evaluates on the unseen TEST years and stores everything in trained_models/.

Run from the command line (used by setup.bat):   python -m services.training_service --bootstrap [--fast]
"""
import argparse
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

import config as C
import models as M
from algorithms import adaptive_decision_fusion as FUS
from algorithms import feature_fusion as FF
from algorithms import geospatial_intelligence as GEO
from algorithms import temporal_analysis as TEMP
from algorithms import threat_classifier as TC
from algorithms.ann_model import ANNModel
from algorithms.lstm_model import LSTMModel
from algorithms.random_forest import RandomForestModel
from algorithms.svm_model import SVMModel
from algorithms.xgboost_model import XGBoostModel

MODEL_CLASSES = {"SVM": SVMModel, "Random Forest": RandomForestModel, "XGBoost": XGBoostModel, "ANN": ANNModel, "LSTM": LSTMModel}
CURVE_KEYS = ("roc_fpr", "roc_tpr")          # bulky curve points are kept only in metrics.json, not in the database
SLUG = {"SVM": "svm", "Random Forest": "random_forest", "XGBoost": "xgboost", "ANN": "ann", "LSTM": "lstm"}

STATE = {"running": False, "progress": 0, "message": "Idle", "error": None, "started_at": None, "finished_at": None}
_LOCK = threading.Lock()
_CACHE = {"stamp": None, "data": None}


def _set(progress=None, message=None, **kw):
    with _LOCK:
        if progress is not None:
            STATE["progress"] = int(progress)
        if message is not None:
            STATE["message"] = message
        STATE.update(kw)


def status():
    with _LOCK:
        return dict(STATE)


def _metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y, p)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 60).astype(int))
    return {"accuracy": float(accuracy_score(y, pred)), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "roc_auc": float(roc_auc_score(y, p)), "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]], "threshold": float(thr),
            "roc_fpr": [float(x) for x in fpr[keep]], "roc_tpr": [float(x) for x in tpr[keep]]}


def train_all(crime, districts, dataset_id, db_path, model_dir, fast=False, progress=None):
    progress = progress or (lambda p, m: None)
    model_dir = Path(model_dir); model_dir.mkdir(parents=True, exist_ok=True)
    progress(3, "Splitting the dataset by year (train / validation / test)")
    train_y, val_y, test_y = FF.split_years(crime["year"].unique())
    crime = GEO.add_totals(crime)
    rg = GEO.compute_rg(crime, train_y)
    tc = TEMP.compute_tc(crime, train_y)
    sev = GEO.severe_share(crime, train_y)
    progress(8, "Computing geospatial risk, temporal intensity and hybrid features")
    df = FF.build_frame(crime, districts, rg, tc, sev, train_y)
    cols = FF.feature_columns(districts)
    sp = FF.make_splits(df, cols, train_y, val_y, test_y)
    for part in ("train", "val", "test"):
        if len(set(sp[part]["y"])) < 2:
            raise ValueError(f"The {part} split contains only one class (no variation between high- and low-threat slots); the dataset is not suitable for training.")
    results, fitted, val_p, test_p, errors = {}, {}, {}, {}, {}
    names = list(MODEL_CLASSES)
    for i, name in enumerate(names):
        progress(12 + int(60 * i / len(names)), f"Training {name} ...")
        try:
            m = MODEL_CLASSES[name](fast=fast)
            t0 = time.perf_counter(); m.fit(sp["train"]["X"], sp["train"]["Xseq"], sp["train"]["y"]); t_train = time.perf_counter() - t0
            pv = m.proba(sp["val"]["X"], sp["val"]["Xseq"])
            t0 = time.perf_counter(); pt = m.proba(sp["test"]["X"], sp["test"]["Xseq"]); t_test = time.perf_counter() - t0
            thr = TC.best_f1_threshold(sp["val"]["y"], pv)
            vm = _metrics(sp["val"]["y"], pv, thr); tm = _metrics(sp["test"]["y"], pt, thr)
            tm["training_time_s"], tm["testing_time_s"], tm["backend"] = float(t_train), float(t_test), m.backend
            fitted[name], val_p[name], test_p[name] = m, pv, pt
            results[name] = {"validation": {k: vm[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}, "test": tm, "status": "trained"}
        except Exception as e:                                       # a failing model must not stop the others
            errors[name] = str(e)
            results[name] = {"status": "failed", "error": str(e)}
    if not fitted:
        raise RuntimeError("All models failed to train: " + json.dumps(errors))
    progress(78, "Adaptive decision fusion: weights from validation AUC")
    val_auc = {n: (results[n]["validation"]["roc_auc"] if n in fitted else None) for n in names}
    weights = FUS.adaptive_weights(val_auc)
    P_val = {n: val_p[n] for n in fitted}; P_test = {n: test_p[n] for n in fitted}
    fv = sum(weights[n] * P_val[n] for n in fitted) / sum(weights[n] for n in fitted)
    ft = sum(weights[n] * P_test[n] for n in fitted) / sum(weights[n] for n in fitted)
    tau1, tau2 = TC.choose_thresholds(sp["val"]["y"], fv)
    fusion_test = _metrics(sp["test"]["y"], ft, tau2); fusion_val = _metrics(sp["val"]["y"], fv, tau2)
    lvl = np.where(ft >= tau2, "HIGH", np.where(ft >= tau1, "MEDIUM", "LOW"))
    reliability = {k: {"count": int((lvl == k).sum()), "observed_high_rate": float(sp["test"]["y"][lvl == k].mean()) if (lvl == k).any() else None} for k in ("LOW", "MEDIUM", "HIGH")}
    progress(86, "Saving models")
    importance = None
    if "Random Forest" in fitted:
        importance = {c: float(v) for c, v in zip(cols, fitted["Random Forest"].feature_importances())}
    # typical (training-year) incident counts per district / month / slot, for inference
    tr = crime[crime["year"].isin(train_y)]
    n_d = int(districts["district_id"].max()) + 1
    typical = np.zeros((n_d, 13, C.N_SLOTS))
    g = tr.groupby(["district_id", "month", "slot"])["total"].mean()
    for (d, mo, sl), v in g.items():
        typical[int(d), int(mo), int(sl)] = v
    sev_ratio = (tr.groupby("district_id")["weighted"].sum() / tr.groupby("district_id")["total"].sum().clip(lower=1)).reindex(range(n_d)).fillna(1.0).to_numpy()
    for name, m in fitted.items():
        joblib.dump(m.state() if name == "LSTM" else m, model_dir / f"model_{SLUG[name]}.joblib", compress=3)
    meta = {"columns": cols, "scaler": sp["scaler"], "rg": {int(k): float(v) for k, v in rg.items()}, "tc": {(int(a), int(b)): float(v) for (a, b), v in tc.items()},
            "severe_share": {int(k): float(v) for k, v in sev.items()}, "districts": districts, "typical": typical, "sev_ratio": sev_ratio,
            "threshold_count": sp["threshold_count"], "train_years": train_y, "val_years": val_y, "test_years": test_y, "dataset_id": dataset_id,
            "feature_importance": importance, "fitted": list(fitted), "trained_at": datetime.now().isoformat(timespec="seconds"),
            "split_sizes": {k: int(len(sp[k]["y"])) for k in ("train", "val", "test")},
            "prevalence": {k: float(sp[k]["y"].mean()) for k in ("train", "val", "test")}}
    joblib.dump(meta, model_dir / "meta.joblib", compress=3)
    FUS.save_config(model_dir / "fusion_config.json", weights, C.FUSION_KAPPA, val_auc, tau1, tau2)
    summary = {"models": results, "fusion": {"validation": {k: fusion_val[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}, "test": fusion_test,
               "weights": weights, "tau1": tau1, "tau2": tau2, "reliability": reliability}, "errors": errors, "feature_importance": importance,
               "split": {"train_years": train_y, "val_years": val_y, "test_years": test_y, "sizes": meta["split_sizes"], "prevalence": meta["prevalence"],
                         "high_threat_incident_threshold": sp["threshold_count"]}, "dataset_id": dataset_id, "trained_at": meta["trained_at"], "columns": cols}
    (model_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    progress(94, "Recording models in the database")
    conn = M.connect(db_path)
    try:
        ver = datetime.now().strftime("%Y%m%d-%H%M%S")
        entries = []
        for n in names:
            r = results[n]
            entries.append({"model_name": n, "model_version": ver, "validation_metrics": r.get("validation") or {"status": "failed", "error": r.get("error")},
                            "test_metrics": {k: v for k, v in (r.get("test") or {}).items() if k not in CURVE_KEYS} or None,
                            "model_path": str(model_dir / (f"model_{SLUG[n]}.joblib")), "dataset_id": dataset_id})
        entries.append({"model_name": "Adaptive Decision Fusion", "model_version": ver, "validation_metrics": {k: fusion_val[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")},
                        "test_metrics": {k: v for k, v in fusion_test.items() if k not in CURVE_KEYS}, "model_path": str(model_dir / "fusion_config.json"), "dataset_id": dataset_id})
        M.replace_current_models(conn, entries)
    finally:
        conn.close()
    _CACHE["stamp"] = None
    progress(100, "Training complete")
    return summary


def load_artifacts(model_dir=None):
    """Loads (and caches) the trained system.  Returns None when no model has been trained yet."""
    model_dir = Path(model_dir or C.Config.MODEL_DIR)
    cfg = model_dir / "fusion_config.json"
    if not cfg.exists() or not (model_dir / "meta.joblib").exists():
        return None
    stamp = (cfg.stat().st_mtime, str(model_dir))
    if _CACHE["stamp"] == stamp and _CACHE["data"] is not None:
        return _CACHE["data"]
    meta = joblib.load(model_dir / "meta.joblib")
    fusion = FUS.load_config(cfg)
    mods = {}
    for name in meta["fitted"]:
        obj = joblib.load(model_dir / f"model_{SLUG[name]}.joblib")
        mods[name] = LSTMModel.from_state(obj) if name == "LSTM" else obj
    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    data = {"meta": meta, "fusion": fusion, "models": mods, "metrics": metrics}
    _CACHE.update(stamp=stamp, data=data)
    return data


def start_background(app, dataset_id, fast=False):
    """Starts training in a background thread.  Returns False if a training run is already active."""
    with _LOCK:
        if STATE["running"]:
            return False
        STATE.update(running=True, progress=0, message="Starting ...", error=None, started_at=time.time(), finished_at=None)
    cfg = {"db": app.config["DATABASE"], "model_dir": app.config["MODEL_DIR"]}

    def work():
        from services import dataset_service as DS
        try:
            crime, districts, _ = DS.load_processed(dataset_id)
            train_all(crime, districts, dataset_id, cfg["db"], cfg["model_dir"], fast=fast, progress=lambda p, m: _set(p, m))
            _set(100, "Training complete", running=False, finished_at=time.time())
        except Exception as e:
            _set(message="Training failed", error=str(e), running=False, finished_at=time.time())
    threading.Thread(target=work, daemon=True).start()
    return True


def bootstrap(fast=False):
    """First-run preparation: database, demonstration dataset, trained models."""
    from services import dataset_service as DS
    Path(C.Config.DATABASE).parent.mkdir(parents=True, exist_ok=True)
    M.init_db(C.Config.DATABASE)
    conn = M.connect(C.Config.DATABASE)
    try:
        DS.ensure_demo_dataset(conn)
        active = M.get_active_dataset(conn)
    finally:
        conn.close()
    crime, districts, _ = DS.load_processed(active["id"])
    t0 = time.time()
    train_all(crime, districts, active["id"], C.Config.DATABASE, C.Config.MODEL_DIR, fast=fast, progress=lambda p, m: print(f"  [{p:3d}%] {m}"))
    print(f"Training finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", action="store_true"); ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    if a.bootstrap:
        bootstrap(fast=a.fast)
