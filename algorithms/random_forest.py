"""random_forest.py - Random Forest classifier."""
from sklearn.ensemble import RandomForestClassifier


class RandomForestModel:
    name = "Random Forest"
    uses_sequence = False
    backend = "scikit-learn RandomForestClassifier (200 trees, depth 14)"

    def __init__(self, fast=False, seed=42):
        self.clf = RandomForestClassifier(n_estimators=80 if fast else 200, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=seed)

    def fit(self, X, Xseq, y):
        self.clf.fit(X, y); return self

    def proba(self, X, Xseq):
        return self.clf.predict_proba(X)[:, 1]

    def feature_importances(self):
        return self.clf.feature_importances_
