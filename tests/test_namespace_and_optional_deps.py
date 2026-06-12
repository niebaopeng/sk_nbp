import importlib.util

import pytest
from sklearn.linear_model import LogisticRegression


def test_sk_nbp_namespace_exports_core_estimators():
    import sk_nbp

    assert sk_nbp.AGBaggingClassifier is not None
    assert sk_nbp.AGBaggingRegressor is not None
    assert sk_nbp.GreedyEnsembleClassifier is not None
    assert sk_nbp.HillClimbingEnsembleRegressor is not None
    assert sk_nbp.CategoryTE is not None


def test_legacy_lib_namespace_still_exports_new_estimators():
    from lib import AGBaggingRegressor, CategoryTE, GreedyEnsembleRegressor

    assert AGBaggingRegressor is not None
    assert CategoryTE is not None
    assert GreedyEnsembleRegressor is not None


def test_bart_invalid_parameters_do_not_require_bartz():
    from lib.bart_wrapper import BARTClassifier, BARTRegressor

    with pytest.raises(ValueError):
        BARTRegressor(n_trees=0).fit([[0.0], [1.0]], [0.0, 1.0])

    with pytest.raises(ValueError):
        BARTClassifier(n_trees=0).fit([[0.0], [1.0]], [0, 1])


def test_bart_missing_dependency_error_for_valid_fit():
    if importlib.util.find_spec("bartz") is not None:
        pytest.skip("bartz is installed in this environment")

    from lib.bart_wrapper import BARTRegressor

    with pytest.raises(ImportError, match="bartz library is not installed"):
        BARTRegressor(n_trees=2, n_samples=2).fit([[0.0], [1.0]], [0.0, 1.0])


def test_calibrated_classifier_wraps_probability_estimator():
    from sk_nbp import CalibratedEnsembleClassifier

    X = [[0.0], [0.1], [1.0], [1.1], [2.0], [2.1], [3.0], [3.1]]
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    estimator = LogisticRegression()

    calibrated = CalibratedEnsembleClassifier(estimator=estimator, cv=2)
    calibrated.fit(X, y)

    proba = calibrated.predict_proba([[0.2], [2.9]])
    assert proba.shape == (2, 2)
    assert calibrated.predict([[0.2], [2.9]]).shape == (2,)
