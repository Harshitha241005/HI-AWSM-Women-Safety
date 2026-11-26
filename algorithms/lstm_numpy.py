"""
lstm_numpy.py - a small LSTM classifier written with NumPy only (forward + back-propagation through time + Adam).

Why NumPy?  It runs everywhere without installing TensorFlow/PyTorch and every line can be explained in a viva.
It implements Eq.(5) of the paper (hidden state H_t is a gated, recurrent function of the input F_h and H_{t-1}).
A Keras version with the same interface is provided in models.py (LSTM_BACKEND = "keras").
"""
import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class NumpyLSTMClassifier:
    def __init__(self, hidden=24, epochs=12, lr=0.01, batch_size=256, seed=42, verbose=False):
        self.hidden, self.epochs, self.lr = hidden, epochs, lr
        self.batch_size, self.seed, self.verbose = batch_size, seed, verbose
        self.params = None

    # ------------------------------------------------------------------ parameters
    def _init(self, d):
        rng = np.random.default_rng(self.seed)
        h = self.hidden
        W = rng.normal(0, 1.0 / np.sqrt(d + h), (d + h, 4 * h))
        b = np.zeros(4 * h)
        b[h:2 * h] = 1.0                       # forget-gate bias = 1 (standard trick)
        Wo = rng.normal(0, 1.0 / np.sqrt(h), (h, 1))
        self.params = {"W": W, "b": b, "Wo": Wo, "bo": np.zeros(1)}

    # ------------------------------------------------------------------ forward
    def _forward(self, X, keep_cache=False):
        B, T, D = X.shape
        H = self.hidden
        W, b = self.params["W"], self.params["b"]
        h = np.zeros((B, H))
        c = np.zeros((B, H))
        cache = []
        for t in range(T):
            z_in = np.concatenate([X[:, t, :], h], axis=1)
            z = z_in @ W + b
            i = _sigmoid(z[:, :H]); f = _sigmoid(z[:, H:2 * H])
            g = np.tanh(z[:, 2 * H:3 * H]); o = _sigmoid(z[:, 3 * H:])
            c_new = f * c + i * g
            tc = np.tanh(c_new)
            h_new = o * tc
            if keep_cache:
                cache.append((z_in, i, f, g, o, c, tc))
            h, c = h_new, c_new
        logit = h @ self.params["Wo"] + self.params["bo"]
        return _sigmoid(logit).ravel(), h, cache

    # ------------------------------------------------------------------ backward (BPTT)
    def _loss_and_grads(self, X, y):
        B, T, D = X.shape
        H = self.hidden
        p, h_last, cache = self._forward(X, keep_cache=True)
        eps = 1e-9
        loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
        dlogit = ((p - y) / B)[:, None]
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        grads["Wo"] = h_last.T @ dlogit
        grads["bo"] = dlogit.sum(axis=0)
        dh = dlogit @ self.params["Wo"].T
        dc = np.zeros((B, H))
        for t in reversed(range(T)):
            z_in, i, f, g, o, c_prev, tc = cache[t]
            do = dh * tc * o * (1 - o)
            dct = dc + dh * o * (1 - tc ** 2)
            di = dct * g * i * (1 - i)
            df = dct * c_prev * f * (1 - f)
            dg = dct * i * (1 - g ** 2)
            dc = dct * f
            dz = np.concatenate([di, df, dg, do], axis=1)
            grads["W"] += z_in.T @ dz
            grads["b"] += dz.sum(axis=0)
            dh = (dz @ self.params["W"].T)[:, D:]
        return loss, grads

    # ------------------------------------------------------------------ training (Adam)
    def fit(self, X, y):
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
        self._init(X.shape[2])
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(p) for k, p in self.params.items()}
        rng = np.random.default_rng(self.seed)
        step, b1, b2 = 0, 0.9, 0.999
        for ep in range(self.epochs):
            order = rng.permutation(len(X))
            tot = 0.0
            for s in range(0, len(X), self.batch_size):
                idx = order[s:s + self.batch_size]
                loss, grads = self._loss_and_grads(X[idx], y[idx])
                tot += loss * len(idx)
                step += 1
                for k in self.params:
                    g = np.clip(grads[k], -5, 5)
                    m[k] = b1 * m[k] + (1 - b1) * g
                    v[k] = b2 * v[k] + (1 - b2) * g * g
                    mh = m[k] / (1 - b1 ** step); vh = v[k] / (1 - b2 ** step)
                    self.params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)
            if self.verbose:
                print(f"    LSTM epoch {ep + 1}/{self.epochs}  loss={tot / len(X):.4f}")
        return self

    def predict_proba_1d(self, X):
        out = []
        for s in range(0, len(X), 4096):
            out.append(self._forward(np.asarray(X[s:s + 4096], dtype=float))[0])
        return np.concatenate(out)


def gradient_check(seed=0, eps=1e-5):
    """Compares analytic BPTT gradients with finite differences (used by the unit tests)."""
    rng = np.random.default_rng(seed)
    net = NumpyLSTMClassifier(hidden=4, seed=seed)
    X = rng.normal(size=(5, 3, 3)); y = rng.integers(0, 2, 5).astype(float)
    net._init(3)
    _, grads = net._loss_and_grads(X, y)
    worst = 0.0
    for key in ["W", "b", "Wo", "bo"]:
        flat = net.params[key].ravel()
        for j in rng.choice(flat.size, size=min(6, flat.size), replace=False):
            old = flat[j]
            flat[j] = old + eps; lp, _ = net._loss_and_grads(X, y)
            flat[j] = old - eps; lm, _ = net._loss_and_grads(X, y)
            flat[j] = old
            num = (lp - lm) / (2 * eps)
            ana = grads[key].ravel()[j]
            worst = max(worst, abs(num - ana) / (abs(num) + abs(ana) + 1e-8))
    return worst


if __name__ == "__main__":
    print("max relative gradient error:", gradient_check())
