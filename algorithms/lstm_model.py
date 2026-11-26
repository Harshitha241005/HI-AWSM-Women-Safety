"""lstm_model.py - Long Short-Term Memory network over the last 6 three-hour slots (hand-written NumPy implementation with
back-propagation through time and Adam; gradients are verified against finite differences in the unit tests)."""
import numpy as np

from algorithms.lstm_numpy import NumpyLSTMClassifier


class LSTMModel:
    name = "LSTM"
    uses_sequence = True
    backend = "NumPy LSTM (24 hidden units, Adam, BPTT) - no deep-learning framework required"

    def __init__(self, fast=False, seed=42):
        self.net = NumpyLSTMClassifier(hidden=24, epochs=5 if fast else 12, lr=0.01, seed=seed)

    def fit(self, X, Xseq, y):
        self.net.fit(Xseq, y); return self

    def proba(self, X, Xseq):
        return self.net.predict_proba_1d(Xseq)

    # persistence without pickling a custom class
    def state(self):
        return {"hidden": self.net.hidden, "params": self.net.params}

    @classmethod
    def from_state(cls, state):
        m = cls(); m.net.hidden = int(state["hidden"]); m.net.params = {k: np.asarray(v) for k, v in state["params"].items()}
        return m
