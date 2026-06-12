import numpy as np

from .ensemble_utils import (
    CLASSIFICATION_METRICS,
    classification_score,
    estimator_proba_or_onehot,
    validate_metric,
    weighted_classification_proba,
)
from .greedy_ensemble import GreedyEnsemble


class GreedyEnsembleClassifier(GreedyEnsemble):
    def _validate_parameters(self):
        if not self.candidate_models:
            raise ValueError("candidate_models不能为空")

        if self.weight_strategy not in ["equal", "performance", "adaptive"]:
            raise ValueError("weight_strategy必须是'equal', 'performance'或'adaptive'")

        validate_metric(self.metric, CLASSIFICATION_METRICS, "classification")

        if not 0 < self.validation_size < 1:
            raise ValueError("validation_size必须在0和1之间")

        if self.max_models is not None and self.max_models <= 0:
            raise ValueError("max_models必须大于0或为None")

        for name, model in self.candidate_models:
            if not hasattr(model, "fit"):
                raise ValueError(f"模型{name}必须实现fit方法")
            if not hasattr(model, "predict"):
                raise ValueError(f"模型{name}必须实现predict方法")

    def _evaluate_model(self, model, X_val, y_val):
        y_pred = model.predict(X_val)
        y_proba = estimator_proba_or_onehot(model, X_val, np.arange(len(self.classes_)))
        return classification_score(self.metric, y_val, y_pred, y_proba, np.arange(len(self.classes_)))

    def _evaluate_ensemble(self, X_val, y_val, model_names, model_weights=None):
        if not model_names:
            return 0.0

        probabilities = np.asarray(
            [
                estimator_proba_or_onehot(
                    self.trained_models_[name],
                    X_val,
                    np.arange(len(self.classes_)),
                )
                for name in model_names
            ],
            dtype=float,
        )
        if model_weights is None:
            weights = np.ones(len(model_names), dtype=float) / len(model_names)
        else:
            weights = np.asarray(model_weights, dtype=float)
        y_proba = weighted_classification_proba(probabilities, weights)
        y_pred = np.argmax(y_proba, axis=1)
        return classification_score(self.metric, y_val, y_pred, y_proba, np.arange(len(self.classes_)))
