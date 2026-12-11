"""
AeroCast :: Model Zoo
=====================
Six architectures benchmarked on day-ahead PM2.5 emission forecasting,
plus a constrained stacking ensemble.

THE CENTRAL MODELLING PROBLEM
-----------------------------
The target is a fire-driven emission inventory: PM2.5 is exactly zero on
~93% of district-days (no detected burning) and heavy-tailed on the rest.
A single regressor trained under squared loss on this mixture is dominated
by the zero mass and collapses toward predicting ~0 everywhere. It then
scores a deceptively high R-squared on the pooled series while having no
skill on the episodes that matter.

The HurdleGBM below models the process as what it physically is: a
Bernoulli occurrence process (does burning occur at t+1?) multiplied by a
strictly positive intensity process (how much, given that it occurs?).
Both stages see the same leak-free feature matrix; only the second is
trained on the non-zero subset, in log space to tame the tail.
"""

from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor,
    HistGradientBoostingRegressor, HistGradientBoostingClassifier,
)
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from scipy.optimize import nnls

SEED = 42


# ==========================================================================
# Novel estimator: two-stage hurdle
# ==========================================================================
class HurdleGBM(BaseEstimator, RegressorMixin):
    """Zero-inflated day-ahead emission forecaster.

        E[y | x] = P(y > 0 | x) * E[y | y > 0, x]

    Stage 1 (occurrence): gradient-boosted classifier -> p(x)
    Stage 2 (intensity):  gradient-boosted regressor on log1p(y), fit on
                          the y>0 subset only -> m(x)

    Prediction composes the two. A decision threshold learned on the
    validation partition gates hard zeros, which keeps the forecast sparse
    in the same way the physical process is sparse rather than smearing a
    small positive value across every quiescent day.
    """

    def __init__(self, threshold=0.5, clf_iter=400, reg_iter=400,
                 learning_rate=0.06, max_depth=None, min_samples_leaf=40,
                 l2=1.0, seed=SEED):
        self.threshold = threshold
        self.clf_iter = clf_iter
        self.reg_iter = reg_iter
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2 = l2
        self.seed = seed

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64)
        occ = (y > 0).astype(int)

        self.clf_ = HistGradientBoostingClassifier(
            max_iter=self.clf_iter, learning_rate=self.learning_rate,
            max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2, early_stopping=True,
            validation_fraction=0.12, n_iter_no_change=25,
            random_state=self.seed,
        ).fit(X, occ, sample_weight=sample_weight)

        pos = occ == 1
        reg_weight = sample_weight[pos] if sample_weight is not None else None
        
        # If very few positive samples in training
        if pos.sum() < 5:
            self.reg_ = None
            self.n_positive_ = int(pos.sum())
            return self

        self.reg_ = HistGradientBoostingRegressor(
            max_iter=self.reg_iter, learning_rate=self.learning_rate,
            max_depth=self.max_depth, min_samples_leaf=min(15, max(2, int(pos.sum() // 5))),
            l2_regularization=self.l2, early_stopping=True,
            validation_fraction=0.12, n_iter_no_change=25,
            loss="absolute_error",  # robust to the heavy right tail
            random_state=self.seed,
        ).fit(X[pos], np.log1p(y[pos]), sample_weight=reg_weight)

        self.n_positive_ = int(pos.sum())
        return self

    def predict_proba_occurrence(self, X):
        return self.clf_.predict_proba(np.asarray(X, dtype=np.float32))[:, 1]

    def predict_intensity(self, X):
        """E[y | y > 0, x] on the original scale."""
        if self.reg_ is None:
            return np.zeros(len(X), dtype=np.float64)
        return np.expm1(self.reg_.predict(np.asarray(X, dtype=np.float32)))

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        p = self.predict_proba_occurrence(X)
        m = np.clip(self.predict_intensity(X), 0, None)
        out = p * m
        out[p < self.threshold] = 0.0
        return np.clip(out, 0, None)

    def tune_threshold(self, X, y, grid=None):
        """Select the occurrence gate on a held-out partition by maximising Critical Success Index (CSI)."""
        grid = grid if grid is not None else np.arange(0.01, 0.50, 0.005)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64)
        occ = (y > 0).astype(int)
        p = self.predict_proba_occurrence(X)

        n_pos = int(np.sum(occ))
        if n_pos == 0:
            self.threshold = 0.50
            return self.threshold

        best_t = 0.10
        best_csi = -1.0
        for t in grid:
            pred_occ = (p >= t).astype(int)
            h = int(np.sum((occ == 1) & (pred_occ == 1)))
            m = int(np.sum((occ == 1) & (pred_occ == 0)))
            fa = int(np.sum((occ == 0) & (pred_occ == 1)))
            denom = h + m + fa
            csi = h / denom if denom > 0 else 0.0
            if csi > best_csi:
                best_csi = csi
                best_t = float(t)
            elif abs(csi - best_csi) < 1e-6 and h > 0 and t < best_t:
                best_t = float(t)

        self.threshold = float(best_t)
        return self.threshold


# ==========================================================================
# Constrained stacking ensemble
# ==========================================================================
class ConstrainedStack(BaseEstimator, RegressorMixin):
    """Non-negative least-squares blend of base-model predictions.

    Weights are solved on the VALIDATION partition only and constrained to
    be non-negative and sum to one, so the blend is a convex combination.
    This cannot manufacture skill that no base model has, which is exactly
    the property we want from an honest ensemble.
    """

    def __init__(self):
        self.weights_ = None
        self.names_ = None

    def fit(self, P_val: np.ndarray, y_val: np.ndarray, names=None):
        w, _ = nnls(P_val, y_val)
        if w.sum() <= 0:
            w = np.ones(P_val.shape[1]) / P_val.shape[1]
        else:
            w = w / w.sum()
        self.weights_ = w
        self.names_ = names
        return self

    def predict(self, P: np.ndarray):
        return np.clip(P @ self.weights_, 0, None)


# ==========================================================================
# Registry
# ==========================================================================
def _imp(est):
    """Median-impute then fit. Trees tolerate NaN; linear/MLP do not."""
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("est", est)])


def _scaled(est):
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()), ("est", est)])


def build_models(fast: bool = False) -> dict:
    """The six benchmarked architectures.

    `fast` shrinks estimator counts for smoke tests; the reported results
    are produced with fast=False.
    """
    n_rf = 60 if fast else 100
    n_it = 150 if fast else 300

    return {
        "Hurdle_GBM": HurdleGBM(
            clf_iter=n_it, reg_iter=n_it, learning_rate=0.06,
            min_samples_leaf=40, l2=1.0),

        "HistGradientBoosting": _imp(HistGradientBoostingRegressor(
            max_iter=n_it, learning_rate=0.06, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.12, n_iter_no_change=25,
            random_state=SEED)),

        "Random_Forest": _imp(RandomForestRegressor(
            n_estimators=n_rf, max_depth=18, min_samples_leaf=4,
            max_features=0.3, n_jobs=-1, random_state=SEED)),

        "Extra_Trees": _imp(ExtraTreesRegressor(
            n_estimators=n_rf, max_depth=22, min_samples_leaf=4,
            max_features=0.3, n_jobs=-1, random_state=SEED)),

        "MLP_Regressor": _scaled(MLPRegressor(
            hidden_layer_sizes=(128, 64), activation="relu",
            alpha=1e-3, learning_rate_init=1e-3,
            max_iter=60 if fast else 150, early_stopping=True,
            n_iter_no_change=12, random_state=SEED)),

        "Ridge_Linear": _scaled(Ridge(alpha=10.0, random_state=SEED)),
    }
