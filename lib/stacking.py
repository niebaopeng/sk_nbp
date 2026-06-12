import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

from .ensemble_utils import estimator_proba_or_onehot


class StackingClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, base_models, meta_estimator=None, n_folds=5, random_state=None):
        self.base_models = base_models
        self.meta_estimator = meta_estimator
        self.n_folds = n_folds
        self.random_state = random_state

    def _validate_parameters(self):
        if not self.base_models:
            raise ValueError("base_models cannot be empty")
        if self.n_folds < 2:
            raise ValueError("n_folds must be at least 2")

    def _meta_block(self, model, X):
        proba = estimator_proba_or_onehot(model, X, np.arange(len(self.classes_)))
        if proba.shape[1] == 2:
            return proba[:, [1]]
        return proba

    def fit(self, X, y):
        self._validate_parameters()
        X, y = check_X_y(X, y)
        check_classification_targets(y)
        self.label_encoder_ = LabelEncoder()
        y_encoded = self.label_encoder_.fit_transform(y)
        self.classes_ = self.label_encoder_.classes_
        splitter = StratifiedKFold(self.n_folds, shuffle=True, random_state=self.random_state)
        blocks = []
        self.base_models_ = []

        for _name, estimator in self.base_models:
            oof = None
            for train_idx, val_idx in splitter.split(X, y_encoded):
                model = clone(estimator)
                model.fit(X[train_idx], y_encoded[train_idx])
                block = self._meta_block(model, X[val_idx])
                if oof is None:
                    oof = np.zeros((X.shape[0], block.shape[1]), dtype=float)
                oof[val_idx] = block
            final_model = clone(estimator)
            final_model.fit(X, y_encoded)
            self.base_models_.append(final_model)
            blocks.append(oof)

        self.meta_features_ = np.hstack(blocks)
        self.meta_estimator_ = clone(self.meta_estimator or LogisticRegression(max_iter=1000))
        self.meta_estimator_.fit(self.meta_features_, y_encoded)
        self.n_features_in_ = X.shape[1]
        return self

    def _transform_meta_features(self, X):
        return np.hstack([self._meta_block(model, X) for model in self.base_models_])

    def predict_proba(self, X):
        check_is_fitted(self)
        X = check_array(X)
        return self.meta_estimator_.predict_proba(self._transform_meta_features(X))

    def predict(self, X):
        proba = self.predict_proba(X)
        encoded = np.argmax(proba, axis=1)
        return self.label_encoder_.inverse_transform(encoded)


class StackingRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, base_models, meta_estimator=None, n_folds=5, random_state=None):
        self.base_models = base_models
        self.meta_estimator = meta_estimator
        self.n_folds = n_folds
        self.random_state = random_state

    def fit(self, X, y):
        if not self.base_models:
            raise ValueError("base_models cannot be empty")
        if self.n_folds < 2:
            raise ValueError("n_folds must be at least 2")
        X, y = check_X_y(X, y, y_numeric=True)
        splitter = KFold(self.n_folds, shuffle=True, random_state=self.random_state)
        self.base_models_ = []
        meta_features = np.zeros((X.shape[0], len(self.base_models)), dtype=float)

        for model_idx, (_name, estimator) in enumerate(self.base_models):
            for train_idx, val_idx in splitter.split(X, y):
                model = clone(estimator)
                model.fit(X[train_idx], y[train_idx])
                meta_features[val_idx, model_idx] = model.predict(X[val_idx])
            final_model = clone(estimator)
            final_model.fit(X, y)
            self.base_models_.append(final_model)

        self.meta_features_ = meta_features
        self.meta_estimator_ = clone(self.meta_estimator or RidgeCV())
        self.meta_estimator_.fit(meta_features, y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = check_array(X)
        features = np.column_stack([model.predict(X) for model in self.base_models_])
        return self.meta_estimator_.predict(features)


class BlendingClassifier(StackingClassifier):
    def __init__(
        self,
        base_models,
        meta_estimator=None,
        validation_size=0.2,
        random_state=None,
        refit_full=True,
    ):
        self.base_models = base_models
        self.meta_estimator = meta_estimator
        self.validation_size = validation_size
        self.random_state = random_state
        self.refit_full = refit_full

    def fit(self, X, y):
        if not 0 < self.validation_size < 1:
            raise ValueError("validation_size must be between 0 and 1")
        X, y = check_X_y(X, y)
        check_classification_targets(y)
        self.label_encoder_ = LabelEncoder()
        y_encoded = self.label_encoder_.fit_transform(y)
        self.classes_ = self.label_encoder_.classes_
        random_state = check_random_state(self.random_state)
        split = train_test_split(
            X,
            y_encoded,
            test_size=self.validation_size,
            random_state=random_state,
            stratify=y_encoded,
        )
        X_train, X_val, y_train, y_val = split
        val_blocks = []
        self.base_models_ = []

        for _name, estimator in self.base_models:
            model = clone(estimator)
            model.fit(X_train, y_train)
            val_blocks.append(self._meta_block(model, X_val))
            if self.refit_full:
                model = clone(estimator)
                model.fit(X, y_encoded)
            self.base_models_.append(model)

        self.meta_features_ = np.hstack(val_blocks)
        self.meta_estimator_ = clone(self.meta_estimator or LogisticRegression(max_iter=1000))
        self.meta_estimator_.fit(self.meta_features_, y_val)
        self.n_features_in_ = X.shape[1]
        return self


class BlendingRegressor(StackingRegressor):
    def __init__(
        self,
        base_models,
        meta_estimator=None,
        validation_size=0.2,
        random_state=None,
        refit_full=True,
    ):
        self.base_models = base_models
        self.meta_estimator = meta_estimator
        self.validation_size = validation_size
        self.random_state = random_state
        self.refit_full = refit_full

    def fit(self, X, y):
        if not 0 < self.validation_size < 1:
            raise ValueError("validation_size must be between 0 and 1")
        X, y = check_X_y(X, y, y_numeric=True)
        random_state = check_random_state(self.random_state)
        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=self.validation_size,
            random_state=random_state,
        )
        self.base_models_ = []
        meta_features = []
        for _name, estimator in self.base_models:
            model = clone(estimator)
            model.fit(X_train, y_train)
            meta_features.append(model.predict(X_val))
            if self.refit_full:
                model = clone(estimator)
                model.fit(X, y)
            self.base_models_.append(model)
        self.meta_features_ = np.column_stack(meta_features)
        self.meta_estimator_ = clone(self.meta_estimator or RidgeCV())
        self.meta_estimator_.fit(self.meta_features_, y_val)
        self.n_features_in_ = X.shape[1]
        return self
