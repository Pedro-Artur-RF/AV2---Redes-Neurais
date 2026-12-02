"""Estágio 03: Perceptron probabilístico em NumPy puro, com interface scikit-learn."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

VARIANTS = ("smoothed_sigmoid_perceptron", "classic_rosenblatt_calibrated")


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class ProbabilisticPerceptron(BaseEstimator, ClassifierMixin):
    def __init__(self, variant="smoothed_sigmoid_perceptron", learning_rate=0.01, max_epochs=300,
                 l2_alpha=0.001, class_weight="balanced", early_stopping_patience=20,
                 batch_size=64, lr_decay=0.01, calibrate=True, threshold=0.5, random_state=42):
        self.variant = variant
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.l2_alpha = l2_alpha
        self.class_weight = class_weight
        self.early_stopping_patience = early_stopping_patience
        self.batch_size = batch_size
        self.lr_decay = lr_decay
        self.calibrate = calibrate
        self.threshold = threshold
        self.random_state = random_state

    # ---------- helpers ----------
    def _effective_weights(self, y, sw):
        if self.class_weight == "balanced":
            cw = np.ones(2)
            for c in (0, 1):
                s = sw[y == c].sum()
                cw[c] = sw.sum() / (2.0 * s) if s > 0 else 1.0
            return sw * cw[y]
        if isinstance(self.class_weight, dict):
            return sw * np.array([self.class_weight.get(int(c), 1.0) for c in y])
        return sw

    def _monitor(self, X, y, sw, w, b, use_ap):
        z = X @ w + b
        if use_ap:                                   # métrica de ranking: serve às duas variantes
            return average_precision_score(y, z)
        if self.variant == "smoothed_sigmoid_perceptron":
            p = np.clip(sigmoid(z), 1e-12, 1 - 1e-12)
            return -np.sum(sw * -(y * np.log(p) + (1 - y) * np.log(1 - p))) / sw.sum()
        return -np.sum(sw * (y != (z > 0))) / sw.sum()

    # ---------- API sklearn ----------
    def fit(self, X, y, sample_weight=None, X_val=None, y_val=None):
        if self.variant not in VARIANTS:
            raise ValueError(f"variant deve ser um de {VARIANTS}")
        X = np.asarray(X, float)
        y = np.asarray(y).astype(int)
        sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        ew = self._effective_weights(y, sw)
        rng = np.random.RandomState(self.random_state)
        n, d = X.shape
        w, b = np.zeros(d), 0.0
        has_val = X_val is not None and len(np.unique(y_val)) == 2
        if has_val:
            X_val, y_val = np.asarray(X_val, float), np.asarray(y_val).astype(int)

        best = (-np.inf, w.copy(), b, 0)
        wait, self.history_ = 0, []
        for epoch in range(self.max_epochs):
            lr = self.learning_rate / (1.0 + self.lr_decay * epoch)
            idx = rng.permutation(n)
            if self.variant == "smoothed_sigmoid_perceptron":
                for s in range(0, n, self.batch_size):
                    j = idx[s:s + self.batch_size]
                    err = ew[j] * (sigmoid(X[j] @ w + b) - y[j])
                    w -= lr * (X[j].T @ err / len(j) + self.l2_alpha * w)
                    b -= lr * err.mean()
            else:                                    # Rosenblatt clássico, atualização online
                for i in idx:
                    if ew[i] == 0:
                        continue
                    yhat = 1.0 if X[i] @ w + b > 0 else 0.0
                    w += lr * ew[i] * (y[i] - yhat) * X[i]
                    b += lr * ew[i] * (y[i] - yhat)
            score = (self._monitor(X_val, y_val, None, w, b, True) if has_val
                     else self._monitor(X, y, ew, w, b, False))
            self.history_.append(score)
            if score > best[0] + 1e-6:
                best, wait = (score, w.copy(), b, epoch), 0
            else:
                wait += 1
                if wait >= self.early_stopping_patience:
                    break
        _, self.coef_, self.intercept_, self.best_epoch_ = best
        self.n_iter_ = len(self.history_)
        self.classes_ = np.array([0, 1])

        # Platt scaling (necessário p/ Rosenblatt; corrige o viés do class_weight no sigmoide)
        self.calibrator_ = None
        if self.calibrate:
            Xc, yc = (X_val, y_val) if has_val else (X, y)
            if len(np.unique(yc)) == 2:
                self.calibrator_ = LogisticRegression(C=1e6, max_iter=1000).fit(self.decision_function(Xc)[:, None], yc)
        return self

    def decision_function(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        z = self.decision_function(X)
        p1 = self.calibrator_.predict_proba(z[:, None])[:, 1] if self.calibrator_ is not None else sigmoid(z)
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)
