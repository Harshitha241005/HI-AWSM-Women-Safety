"""adaptive_decision_fusion.py - weighted decision fusion (Eq. 6): alpha_j = softmax(kappa * validation AUC_j).
Weights are derived from VALIDATION performance only (never from the test set)."""
import json

import numpy as np

import config as C


def adaptive_weights(val_auc, kappa=C.FUSION_KAPPA):
    """val_auc: dict model -> validation AUC (None / NaN for failed models gets weight 0)."""
    names = list(val_auc)
    a = np.array([v if v is not None and np.isfinite(v) else np.nan for v in val_auc.values()], dtype=float)
    ok = np.isfinite(a)
    if not ok.any():
        raise ValueError("No model has a valid validation AUC.")
    w = np.zeros(len(a))
    w[ok] = np.exp(kappa * (a[ok] - a[ok].max()))
    w /= w.sum()
    return dict(zip(names, map(float, w)))


def fuse(predictions, weights):
    """predictions: dict model -> probability or None (failed model).  Missing models are skipped and the
    remaining weights are re-normalised.  Returns (fused_probability, used_weights)."""
    used = {k: weights.get(k, 0.0) for k, v in predictions.items() if v is not None and np.isfinite(v) and weights.get(k, 0.0) > 0}
    if not used:
        raise ValueError("No valid model prediction is available for fusion.")
    s = sum(used.values())
    used = {k: v / s for k, v in used.items()}
    return float(sum(used[k] * predictions[k] for k in used)), used


def save_config(path, weights, kappa, val_auc, tau1, tau2):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"weights": weights, "kappa": kappa, "validation_auc": val_auc, "tau1": tau1, "tau2": tau2,
                   "rule": "alpha_j = softmax(kappa * validation AUC_j); P_th = sum_j alpha_j * P_j"}, f, indent=2)


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
