from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sk_nbp import GreedyEnsembleClassifier, HillClimbingEnsembleClassifier


def test_greedy_classifier_accepts_extended_metrics():
    X, y = make_classification(
        n_samples=100,
        n_features=6,
        n_informative=4,
        random_state=42,
    )
    models = [
        ("lr", LogisticRegression(max_iter=1000)),
        ("tree", DecisionTreeClassifier(max_depth=3, random_state=42)),
    ]

    for metric in ["f1", "precision", "recall", "roc_auc", "average_precision"]:
        ensemble = GreedyEnsembleClassifier(
            candidate_models=models,
            metric=metric,
            random_state=42,
        )
        ensemble.fit(X, y)
        assert ensemble.predict(X[:3]).shape == (3,)


def test_hill_climbing_classifier_accepts_extended_metrics():
    X, y = make_classification(
        n_samples=100,
        n_features=6,
        n_informative=4,
        random_state=42,
    )
    models = [
        ("lr", LogisticRegression(max_iter=1000)),
        ("tree", DecisionTreeClassifier(max_depth=3, random_state=42)),
    ]

    ensemble = HillClimbingEnsembleClassifier(
        candidate_models=models,
        metric="roc_auc",
        max_iterations=5,
        random_state=42,
    )
    ensemble.fit(X, y)
    assert ensemble.predict_proba(X[:4]).shape == (4, 2)
