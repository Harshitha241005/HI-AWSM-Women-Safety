"""ann_model.py - Artificial Neural Network (multi-layer perceptron, scikit-learn)."""
from sklearn.neural_network import MLPClassifier


class ANNModel:
    name = "ANN"
    uses_sequence = False
    backend = "scikit-learn MLPClassifier (64-32, ReLU, early stopping)"

    def __init__(self, fast=False, seed=42):
        self.clf = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3, max_iter=60 if fast else 150,
                                 early_stopping=True, n_iter_no_change=8, random_state=seed)

    def fit(self, X, Xseq, y):
        self.clf.fit(X, y); return self

    def proba(self, X, Xseq):
        return self.clf.predict_proba(X)[:, 1]
