"""svm_model.py - Support Vector Machine (RBF kernel) trained on a stratified-size subsample (O(n^2) training cost)."""
import warnings

import numpy as np
from sklearn.svm import SVC


class SVMModel:
    name = "SVM"
    uses_sequence = False
    backend = "scikit-learn SVC (RBF kernel, C=2, probability outputs)"

    def __init__(self, fast=False, seed=42, max_train=6000):
        self.seed = seed
        self.max_n = 2500 if fast else max_train
        self.clf = SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=seed)

    def fit(self, X, Xseq, y):
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(X), size=min(self.max_n, len(X)), replace=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)      # scikit-learn >= 1.9 announces a future change of SVC(probability=True)
            self.clf.fit(X[idx], y[idx])
        return self

    def proba(self, X, Xseq):
        return self.clf.predict_proba(X)[:, 1]
