"""
models.py

Scores pings with a model saved by wc-plumestats-detect. It also holds the
two pieces of that pipeline a saved model may refer to (the RUSBoost model
and the squared inverse distance weights of nearest neighbors), so every
model file can be opened without the pipeline. Used by apply_model.py.

Model families (config["model"] in the model file):
    tree, rf, rusboost, iforest, knn, logistic

Ramon Kalski, 2026. MIT License (see LICENSE).
"""

import numpy as np


def score_model(model, m, X):
    """Returns the score of every ping in X (higher = more plume-like)."""
    if model == "iforest":
        return -m.score_samples(X)
    if model == "rusboost":
        return m.decision_function(X)
    if True not in list(m.classes_):  # trained on one class only
        return np.zeros(len(X))
    s = m.predict_proba(X)[:, list(m.classes_).index(True)]
    if model == "knn" and getattr(m, "prior_fix", None):
        pos, neg = m.prior_fix  # same chance for both classes
        s = (s / pos) / (s / pos + (1 - s) / neg + 1e-12)
    return s


def _inv_sq(d):
    """Squared inverse distance weights (nearest neighbors)."""
    return 1.0 / np.maximum(d, 1e-12) ** 2


class RUSBoost:
    """Boosted small trees with random undersampling (scoring only)."""

    def decision_function(self, X):
        if not self.trees:
            return np.zeros(len(X))
        votes = sum(a * np.where(t.predict(X), 1.0, -1.0) for t, a in zip(self.trees, self.alphas))
        return votes / sum(self.alphas)
