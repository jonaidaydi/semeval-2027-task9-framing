"""Importable model bundle for frozen embeddings and one-vs-rest RBF SVC."""

import numpy as np
from scipy.special import expit
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC


def scaled_gamma(x):
    variance = x.var()
    return 1.0 / (x.shape[1] * variance) if variance else 1.0


def prepare_kernel(x_train, x_eval):
    gamma = scaled_gamma(x_train)
    return rbf_kernel(x_train, gamma=gamma), rbf_kernel(x_eval, x_train, gamma=gamma)


class FrozenRBFClassifier:
    """OVR SVC using cached Gram matrices and uncalibrated sigmoid scores.

    The sigmoid is a monotonic score transformation for threshold search; these
    scores must not be interpreted as calibrated class probabilities. Gamma is
    computed on each fitting subset only, matching SVC(gamma='scale').
    """

    def __init__(self, c, balanced):
        self.c = c
        self.balanced = balanced

    def fit(self, x, y, gram=None):
        self.training_embeddings_ = np.asarray(x)
        self.gamma_ = scaled_gamma(x)
        self.constant_columns_ = {int(i): float(y[0, i]) for i in range(y.shape[1])
                                  if np.all(y[:, i] == y[0, i])}
        self.classifier_ = OneVsRestClassifier(SVC(
            C=self.c, class_weight="balanced" if self.balanced else None,
            kernel="precomputed", random_state=42), n_jobs=1)
        if gram is None:
            gram = rbf_kernel(x, gamma=self.gamma_)
        self.classifier_.fit(gram, y)
        return self

    def predict_scores(self, x, gram=None):
        if gram is None:
            gram = rbf_kernel(x, self.training_embeddings_, gamma=self.gamma_)
        scores = expit(self.classifier_.decision_function(gram))
        for column, value in self.constant_columns_.items():
            scores[:, column] = value
        return scores
