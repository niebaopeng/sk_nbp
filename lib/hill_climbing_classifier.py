import numpy as np

from .ensemble_utils import (
    CLASSIFICATION_METRICS,
    classification_score,
    estimator_proba_or_onehot,
    validate_metric,
    weighted_classification_proba,
)
from .hill_climbing import HillClimbingEnsemble


class HillClimbingEnsembleClassifier(HillClimbingEnsemble):
    def _validate_parameters(self):
        if not self.candidate_models:
            raise ValueError("candidate_models不能为空")

        validate_metric(self.metric, CLASSIFICATION_METRICS, "classification")

        if not 0 < self.validation_size < 1:
            raise ValueError("validation_size必须在0和1之间")

        if self.max_iterations <= 0:
            raise ValueError("max_iterations必须大于0")

        if self.learning_rate <= 0:
            raise ValueError("learning_rate必须大于0")

        if self.n_restarts < 1:
            raise ValueError("n_restarts必须大于等于1")

        for name, model in self.candidate_models:
            if not hasattr(model, "fit"):
                raise ValueError(f"模型{name}必须实现fit方法")
            if not hasattr(model, "predict"):
                raise ValueError(f"模型{name}必须实现predict方法")

    def _evaluate_weights(self, weights, X_val, y_val):
        if not self.trained_models_:
            return 0.0

        probabilities = np.asarray(
            [
                estimator_proba_or_onehot(model, X_val, np.arange(len(self.classes_)))
                for model in self.trained_models_.values()
            ],
            dtype=float,
        )
        y_proba = weighted_classification_proba(probabilities, weights)
        y_pred = np.argmax(y_proba, axis=1)
        return classification_score(self.metric, y_val, y_pred, y_proba, np.arange(len(self.classes_)))
