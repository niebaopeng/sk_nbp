import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import KFold
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

from .ensemble_utils import (
    REGRESSION_METRICS,
    collect_regression_predictions,
    median_regression_prediction,
    normalize_weights,
    regression_score,
    validate_metric,
    weighted_regression_prediction,
)


class AGBaggingRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        base_estimator,
        n_folds=5,
        voting="mean",
        random_state=None,
        use_weights=False,
        metric="r2",
    ):
        self.base_estimator = base_estimator
        self.n_folds = n_folds
        self.voting = voting
        self.random_state = random_state
        self.use_weights = use_weights
        self.metric = metric

    def _validate_parameters(self):
        if self.n_folds < 2:
            raise ValueError("n_folds must be at least 2")
        if self.voting not in {"mean", "median"}:
            raise ValueError("voting must be 'mean' or 'median'")
        validate_metric(self.metric, REGRESSION_METRICS, "regression")
        if not hasattr(self.base_estimator, "fit"):
            raise ValueError("base_estimator must implement fit")
        if not hasattr(self.base_estimator, "predict"):
            raise ValueError("base_estimator must implement predict")

    def fit(self, X, y):
        self._validate_parameters()
        X, y = check_X_y(X, y, y_numeric=True)

        splitter = KFold(
            n_splits=self.n_folds,
            shuffle=True,
            random_state=self.random_state,
        )
        fold_models = []
        fold_scores = []

        for train_idx, val_idx in splitter.split(X, y):
            model = clone(self.base_estimator)
            model.fit(X[train_idx], y[train_idx])
            fold_models.append(model)
            if self.use_weights:
                pred = model.predict(X[val_idx])
                fold_scores.append(regression_score(self.metric, y[val_idx], pred))

        self.fold_models_ = fold_models
        if self.use_weights:
            self.fold_weights_ = normalize_weights(fold_scores)
        else:
            self.fold_weights_ = np.ones(len(fold_models), dtype=float) / len(fold_models)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = check_array(X)
        predictions = collect_regression_predictions(self.fold_models_, X)
        if self.voting == "median":
            return median_regression_prediction(predictions)
        return weighted_regression_prediction(predictions, self.fold_weights_)

    def get_fold_scores(self, X, y):
        check_is_fitted(self)
        X = check_array(X)
        scores = []
        for model in self.fold_models_:
            scores.append(regression_score(self.metric, y, model.predict(X)))
        return np.asarray(scores, dtype=float)
