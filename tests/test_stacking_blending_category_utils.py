import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from sk_nbp import (
    BlendingClassifier,
    BlendingRegressor,
    CategoryTE,
    EnsembleDiagnostics,
    GreedyEnsembleClassifier,
    PermutationImportance,
    StackingClassifier,
    StackingRegressor,
)


def test_category_te_builtin_encodes_unknown_as_global_mean():
    X = np.array([["a"], ["a"], ["b"], ["b"], ["c"], ["c"]], dtype=object)
    y = np.array([0, 0, 1, 1, 0, 1], dtype=float)

    encoder = CategoryTE()
    encoder.fit(X, y)
    transformed = encoder.transform(np.array([["a"], ["b"], ["z"]], dtype=object))

    assert transformed.shape == (3, 1)
    assert transformed[0, 0] < transformed[1, 0]
    assert np.isclose(transformed[2, 0], y.mean())
    assert encoder.get_feature_names_out(["cat"]).tolist() == ["te_cat"]


def test_stacking_classifier_uses_oof_meta_features():
    X, y = make_classification(
        n_samples=90,
        n_features=5,
        n_informative=3,
        random_state=42,
    )
    base_models = [
        ("lr", LogisticRegression(max_iter=1000)),
        ("tree", DecisionTreeClassifier(max_depth=3, random_state=42)),
    ]

    model = StackingClassifier(base_models=base_models, n_folds=3, random_state=42)
    model.fit(X, y)

    proba = model.predict_proba(X[:4])
    assert model.meta_features_.shape == (90, 2)
    assert proba.shape == (4, 2)
    assert model.predict(X[:4]).shape == (4,)


def test_stacking_regressor_uses_oof_meta_features():
    X, y = make_regression(n_samples=90, n_features=5, noise=0.1, random_state=42)
    base_models = [
        ("linear", LinearRegression()),
        ("tree", DecisionTreeRegressor(max_depth=3, random_state=42)),
    ]

    model = StackingRegressor(base_models=base_models, n_folds=3, random_state=42)
    model.fit(X, y)

    assert model.meta_features_.shape == (90, 2)
    assert model.predict(X[:6]).shape == (6,)


def test_blending_classifier_and_regressor_predict():
    Xc, yc = make_classification(
        n_samples=80,
        n_features=5,
        n_informative=3,
        random_state=42,
    )
    clf = BlendingClassifier(
        base_models=[
            ("lr", LogisticRegression(max_iter=1000)),
            ("tree", DecisionTreeClassifier(max_depth=2, random_state=42)),
        ],
        validation_size=0.25,
        random_state=42,
    )
    clf.fit(Xc, yc)
    assert clf.predict_proba(Xc[:3]).shape == (3, 2)

    Xr, yr = make_regression(n_samples=80, n_features=5, noise=0.1, random_state=42)
    reg = BlendingRegressor(
        base_models=[
            ("linear", LinearRegression()),
            ("ridge", Ridge()),
        ],
        validation_size=0.25,
        random_state=42,
    )
    reg.fit(Xr, yr)
    assert reg.predict(Xr[:3]).shape == (3,)


def test_diagnostics_and_permutation_importance_report_expected_shapes():
    X, y = make_classification(
        n_samples=80,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        random_state=42,
    )
    ensemble = GreedyEnsembleClassifier(
        candidate_models=[
            ("lr", LogisticRegression(max_iter=1000)),
            ("tree", DecisionTreeClassifier(max_depth=3, random_state=42)),
        ],
        random_state=42,
    )
    ensemble.fit(X, y)

    diagnostics = EnsembleDiagnostics(ensemble).analyze(X, y)
    assert "ensemble_score" in diagnostics
    assert "weights" in diagnostics

    importance = PermutationImportance(
        estimator=LogisticRegression(max_iter=1000),
        n_repeats=2,
        random_state=42,
    )
    importance.fit(X, y)
    assert importance.importances_mean_.shape == (X.shape[1],)


def test_invalid_category_te_strategy_raises():
    X = np.array([["a"], ["b"]], dtype=object)
    y = np.array([0, 1])

    with pytest.raises(ValueError, match="strategy"):
        CategoryTE(strategy="unknown").fit(X, y)
