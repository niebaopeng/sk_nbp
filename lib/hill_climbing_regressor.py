import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import train_test_split
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

from .ensemble_utils import (
    REGRESSION_METRICS,
    regression_score,
    validate_metric,
    weighted_regression_prediction,
)


class HillClimbingEnsembleRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        candidate_models,
        max_iterations=100,
        learning_rate=0.1,
        tolerance=1e-4,
        n_restarts=1,
        validation_size=0.2,
        random_state=None,
        metric="r2",
    ):
        self.candidate_models = candidate_models
        self.max_iterations = max_iterations
        self.learning_rate = learning_rate
        self.tolerance = tolerance
        self.n_restarts = n_restarts
        self.validation_size = validation_size
        self.random_state = random_state
        self.metric = metric

    def _validate_parameters(self):
        if not self.candidate_models:
            raise ValueError("candidate_models cannot be empty")
        validate_metric(self.metric, REGRESSION_METRICS, "regression")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.n_restarts < 1:
            raise ValueError("n_restarts must be at least 1")
        if not 0 < self.validation_size < 1:
            raise ValueError("validation_size must be between 0 and 1")
        for name, model in self.candidate_models:
            if not hasattr(model, "fit") or not hasattr(model, "predict"):
                raise ValueError(f"model {name} must implement fit and predict")

    def _evaluate_weights(self, weights):
        pred = weighted_regression_prediction(self.val_predictions_, weights)
        return regression_score(self.metric, self.y_val_, pred)

    def _hill_climb(self, initial_weights):
        current_weights = initial_weights.copy()
        current_score = self._evaluate_weights(current_weights)
        n_models = len(current_weights)

        for iteration in range(self.max_iterations):
            improved = False
            for idx in range(n_models):
                for direction in [-1.0, 1.0]:
                    trial = current_weights.copy()
                    trial[idx] += direction * self.learning_rate * max(trial[idx], 1e-8)
                    trial = np.maximum(trial, 0.0)
                    if trial.sum() <= 0.0:
                        continue
                    trial = trial / trial.sum()
                    score = self._evaluate_weights(trial)
                    if score > current_score + self.tolerance:
                        current_weights = trial
                        current_score = score
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                return current_weights, current_score, iteration + 1
        return current_weights, current_score, self.max_iterations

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
        self.y_val_ = y_val
        self.trained_models_ = {}
        val_predictions = []

        for name, model in self.candidate_models:
            trained = clone(model)
            trained.fit(X_train, y_train)
            self.trained_models_[name] = trained
            val_predictions.append(trained.predict(X_val))

        self.val_predictions_ = np.asarray(val_predictions, dtype=float)
        n_models = len(self.candidate_models)
        best_weights = np.ones(n_models, dtype=float) / n_models
        best_score = self._evaluate_weights(best_weights)
        iterations_used = 0

        for _restart in range(self.n_restarts):
            initial = random_state.random(n_models)
            initial = initial / initial.sum()
            weights, score, iterations = self._hill_climb(initial)
            if score > best_score:
                best_weights = weights
                best_score = score
                iterations_used = iterations

        self.optimal_weights_ = best_weights
        self.best_score_ = float(best_score)
        self.iterations_used_ = iterations_used
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = check_array(X)
        predictions = np.asarray(
            [model.predict(X) for model in self.trained_models_.values()],
            dtype=float,
        )
        return weighted_regression_prediction(predictions, self.optimal_weights_)

    def get_optimization_info(self):
        check_is_fitted(self)
        names = [name for name, _model in self.candidate_models]
        return {
            "optimal_weights": dict(zip(names, self.optimal_weights_)),
            "best_score": self.best_score_,
            "iterations_used": self.iterations_used_,
        }
