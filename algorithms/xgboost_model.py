"""xgboost_model.py - gradient-boosted trees.  Uses the real XGBoost library when it is installed; otherwise
scikit-learn's HistGradientBoostingClassifier (same algorithm family) and the backend label says so."""
from sklearn.ensemble import HistGradientBoostingClassifier


class XGBoostModel:
    name = "XGBoost"
    uses_sequence = False

    def __init__(self, fast=False, seed=42):
        try:
            from xgboost import XGBClassifier
            self.clf = XGBClassifier(n_estimators=150 if fast else 300, max_depth=5, learning_rate=0.08, subsample=0.9,
                                     eval_metric="logloss", random_state=seed, n_jobs=-1)
            self.backend = "xgboost library (XGBClassifier)"
        except Exception:
            self.clf = HistGradientBoostingClassifier(max_iter=150 if fast else 300, learning_rate=0.08, max_depth=5, random_state=seed)
            self.backend = "scikit-learn HistGradientBoostingClassifier (xgboost package not installed)"

    def fit(self, X, Xseq, y):
        self.clf.fit(X, y); return self

    def proba(self, X, Xseq):
        return self.clf.predict_proba(X)[:, 1]
