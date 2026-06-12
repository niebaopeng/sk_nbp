import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

try:
    from category_encoders import (
        CatBoostEncoder,
        GLMMEncoder,
        LeaveOneOutEncoder,
        MEstimateEncoder,
        TargetEncoder,
    )

    CE_AVAILABLE = True
except ImportError:
    CE_AVAILABLE = False
    CatBoostEncoder = None
    GLMMEncoder = None
    LeaveOneOutEncoder = None
    MEstimateEncoder = None
    TargetEncoder = None


class CategoryTE(TransformerMixin, BaseEstimator):
    def __init__(
        self,
        strategy="builtin",
        smoothing=1.0,
        min_samples_leaf=1,
        handle_unknown="value",
        handle_missing="value",
    ):
        self.strategy = strategy
        self.smoothing = smoothing
        self.min_samples_leaf = min_samples_leaf
        self.handle_unknown = handle_unknown
        self.handle_missing = handle_missing

    def _validate_parameters(self):
        valid_strategies = {"builtin", "catboost", "glmm", "leave_one_out", "m_estimate"}
        if self.strategy not in valid_strategies:
            raise ValueError("strategy must be one of: builtin, catboost, glmm, leave_one_out, m_estimate")
        if self.smoothing <= 0:
            raise ValueError("smoothing must be positive")
        if self.min_samples_leaf <= 0:
            raise ValueError("min_samples_leaf must be positive")
        if self.strategy != "builtin" and not CE_AVAILABLE:
            raise ImportError("category_encoders is required for this CategoryTE strategy")

    def _as_frame(self, X):
        return pd.DataFrame(X, columns=self.feature_names_in_, dtype=object)

    def _make_external_encoder(self):
        cols = self.feature_names_in_.tolist()
        if self.strategy == "catboost":
            return CatBoostEncoder(cols=cols, sigma=self.smoothing)
        if self.strategy == "glmm":
            return GLMMEncoder(cols=cols)
        if self.strategy == "leave_one_out":
            return LeaveOneOutEncoder(cols=cols, sigma=self.smoothing)
        if self.strategy == "m_estimate":
            return MEstimateEncoder(cols=cols, m=self.smoothing)
        return TargetEncoder(
            cols=cols,
            smoothing=self.smoothing,
            min_samples_leaf=self.min_samples_leaf,
        )

    def fit(self, X, y):
        self._validate_parameters()
        X, y = check_X_y(X, y, dtype=None)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        X_frame = self._as_frame(X)
        y_series = pd.Series(y, index=X_frame.index, dtype=float)
        self.global_mean_ = float(y_series.mean())
        self.encoder_ = None

        if self.strategy == "builtin":
            self.target_map_ = {}
            for col in self.feature_names_in_:
                grouped = y_series.groupby(X_frame[col])
                means = grouped.mean()
                counts = grouped.count()
                weight = 1.0 / (1.0 + np.exp((counts - self.min_samples_leaf) / self.smoothing))
                self.target_map_[col] = (1.0 - weight) * means + weight * self.global_mean_
        else:
            self.encoder_ = self._make_external_encoder()
            self.encoder_.fit(X_frame, y_series)
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = check_array(X, dtype=None)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but CategoryTE expects {self.n_features_in_}"
            )
        X_frame = self._as_frame(X)
        if self.strategy != "builtin":
            return self.encoder_.transform(X_frame).to_numpy()

        transformed = pd.DataFrame(index=X_frame.index)
        for col in self.feature_names_in_:
            transformed[col] = X_frame[col].map(self.target_map_[col]).fillna(self.global_mean_)
        return transformed.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        if input_features is None:
            input_features = self.feature_names_in_
        return np.array([f"te_{feature}" for feature in input_features], dtype=object)
