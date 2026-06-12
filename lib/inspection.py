from sklearn.base import BaseEstimator, clone
from sklearn.inspection import permutation_importance
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class PermutationImportance(BaseEstimator):
    def __init__(
        self,
        estimator,
        scoring=None,
        n_repeats=5,
        random_state=None,
        n_jobs=None,
    ):
        self.estimator = estimator
        self.scoring = scoring
        self.n_repeats = n_repeats
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        result = permutation_importance(
            self.estimator_,
            X,
            y,
            scoring=self.scoring,
            n_repeats=self.n_repeats,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.importances_ = result.importances
        self.importances_mean_ = result.importances_mean
        self.importances_std_ = result.importances_std
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        return check_array(X)
