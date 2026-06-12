import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import train_test_split
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

from .ensemble_utils import (
    REGRESSION_METRICS,
    normalize_weights,
    regression_score,
    validate_metric,
    weighted_regression_prediction,
)


class GreedyEnsembleRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        candidate_models,
        max_models=None,
        metric="r2",
        weight_strategy="equal",
        validation_size=0.2,
        random_state=None,
        tolerance=1e-4,
    ):
        self.candidate_models = candidate_models
        self.max_models = max_models
        self.metric = metric
        self.weight_strategy = weight_strategy
        self.validation_size = validation_size
        self.random_state = random_state
        self.tolerance = tolerance

    def _validate_parameters(self):
        if not self.candidate_models:
            raise ValueError("candidate_models cannot be empty")
        validate_metric(self.metric, REGRESSION_METRICS, "regression")
        if self.weight_strategy not in {"equal", "performance"}:
            raise ValueError("weight_strategy must be 'equal' or 'performance'")
        if not 0 < self.validation_size < 1:
            raise ValueError("validation_size must be between 0 and 1")
        if self.max_models is not None and self.max_models <= 0:
            raise ValueError("max_models must be positive or None")
        for name, model in self.candidate_models:
            if not hasattr(model, "fit") or not hasattr(model, "predict"):
                raise ValueError(f"model {name} must implement fit and predict")

    def _evaluate_names(self, model_names, weights=None):
        predictions = np.asarray(
            [self.trained_models_[name].predict(self.X_val_) for name in model_names],
            dtype=float,
        )
        if weights is None:
            weights = np.ones(len(model_names), dtype=float) / len(model_names)
        pred = weighted_regression_prediction(predictions, weights)
        return regression_score(self.metric, self.y_val_, pred)

    def _calculate_weights(self, model_names):
        if self.weight_strategy == "equal":
            return [1.0 / len(model_names)] * len(model_names)
        scores = [
            regression_score(
                self.metric,
                self.y_val_,
                self.trained_models_[name].predict(self.X_val_),
            )
            for name in model_names
        ]
        return normalize_weights(scores).tolist()

    def fit(self, X, y):
        self._validate_parameters()
        X, y = check_X_y(X, y, y_numeric=True)
        random_state = check_random_state(self.random_state)
        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=self.validation_size,
            random_state=random_state,
        )
        self.X_val_ = X_val
        self.y_val_ = y_val
        self.trained_models_ = {}
        model_scores = {}

        for name, model in self.candidate_models:
            trained = clone(model)
            trained.fit(X_train, y_train)
            self.trained_models_[name] = trained
            model_scores[name] = regression_score(self.metric, y_val, trained.predict(X_val))

        self.selected_models_ = []
        current_best = -np.inf
        max_models = self.max_models or len(self.candidate_models)

        for name, _score in sorted(model_scores.items(), key=lambda item: item[1], reverse=True):
            if len(self.selected_models_) >= max_models:
                break
            candidate = self.selected_models_ + [name]
            score = self._evaluate_names(candidate)
            if score > current_best + self.tolerance:
                self.selected_models_.append(name)
                current_best = score

        self.model_weights_ = self._calculate_weights(self.selected_models_)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = check_array(X)
        predictions = np.asarray(
            [self.trained_models_[name].predict(X) for name in self.selected_models_],
            dtype=float,
        )
        return weighted_regression_prediction(predictions, self.model_weights_)
