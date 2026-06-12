from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class CalibratedEnsembleClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator, method="sigmoid", cv=5):
        self.estimator = estimator
        self.method = method
        self.cv = cv

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.calibrated_model_ = CalibratedClassifierCV(
            estimator=clone(self.estimator),
            method=self.method,
            cv=self.cv,
        )
        self.calibrated_model_.fit(X, y)
        self.classes_ = self.calibrated_model_.classes_
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = check_array(X)
        return self.calibrated_model_.predict_proba(X)

    def predict(self, X):
        check_is_fitted(self)
        X = check_array(X)
        return self.calibrated_model_.predict(X)
