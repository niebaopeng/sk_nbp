import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from sk_nbp import (
    AGBaggingRegressor,
    GreedyEnsembleRegressor,
    HillClimbingEnsembleRegressor,
)


@pytest.fixture
def regression_data():
    X, y = make_regression(
        n_samples=120,
        n_features=6,
        n_informative=4,
        noise=0.2,
        random_state=42,
    )
    return X, y


def test_ag_bagging_regressor_predicts_with_mean_and_median(regression_data):
    X, y = regression_data

    for voting in ["mean", "median"]:
        model = AGBaggingRegressor(
            LinearRegression(),
            n_folds=3,
            voting=voting,
            random_state=42,
        )
        model.fit(X, y)

        pred = model.predict(X[:5])
        assert pred.shape == (5,)
        assert len(model.fold_models_) == 3
        assert np.isfinite(model.score(X, y))


def test_ag_bagging_regressor_rejects_invalid_voting(regression_data):
    X, y = regression_data

    with pytest.raises(ValueError, match="voting"):
        AGBaggingRegressor(LinearRegression(), voting="hard").fit(X, y)


def test_greedy_regressor_selects_models_with_supported_metrics(regression_data):
    X, y = regression_data
    models = [
        ("linear", LinearRegression()),
        ("ridge", Ridge(alpha=1.0)),
        ("tree", DecisionTreeRegressor(max_depth=3, random_state=42)),
    ]

    for metric in [
        "r2",
        "neg_mean_squared_error",
        "neg_mean_absolute_error",
        "neg_root_mean_squared_error",
    ]:
        ensemble = GreedyEnsembleRegressor(
            candidate_models=models,
            metric=metric,
            random_state=42,
            max_models=2,
        )
        ensemble.fit(X, y)

        pred = ensemble.predict(X[:7])
        assert pred.shape == (7,)
        assert len(ensemble.selected_models_) >= 1
        assert np.isclose(sum(ensemble.model_weights_), 1.0)


def test_hill_climbing_regressor_optimizes_normalized_weights(regression_data):
    X, y = regression_data
    models = [
        ("linear", LinearRegression()),
        ("ridge", Ridge(alpha=0.5)),
        ("tree", DecisionTreeRegressor(max_depth=3, random_state=42)),
    ]

    ensemble = HillClimbingEnsembleRegressor(
        candidate_models=models,
        metric="r2",
        max_iterations=20,
        random_state=42,
    )
    ensemble.fit(X, y)

    pred = ensemble.predict(X[:9])
    assert pred.shape == (9,)
    assert len(ensemble.optimal_weights_) == len(models)
    assert np.isclose(float(np.sum(ensemble.optimal_weights_)), 1.0)
    assert isinstance(ensemble.get_optimization_info()["best_score"], float)


def test_regression_ensembles_are_cloneable(regression_data):
    X, y = regression_data
    ensemble = GreedyEnsembleRegressor(
        candidate_models=[("ridge", Ridge())],
        metric="r2",
        random_state=42,
    )

    cloned = clone(ensemble)
    cloned.fit(X, y)
    assert cloned.predict(X[:3]).shape == (3,)
