import numpy as np
from sklearn.utils.validation import check_X_y


class EnsembleDiagnostics:
    def __init__(self, ensemble):
        self.ensemble = ensemble

    def _weights(self):
        for attr in ("model_weights_", "optimal_weights_", "fold_weights_"):
            if hasattr(self.ensemble, attr):
                return np.asarray(getattr(self.ensemble, attr), dtype=float)
        return np.array([], dtype=float)

    def _models(self):
        if hasattr(self.ensemble, "selected_models_") and hasattr(self.ensemble, "trained_models_"):
            return {
                name: self.ensemble.trained_models_[name]
                for name in self.ensemble.selected_models_
            }
        if hasattr(self.ensemble, "trained_models_"):
            return self.ensemble.trained_models_
        if hasattr(self.ensemble, "fold_models_"):
            return {f"fold_{idx}": model for idx, model in enumerate(self.ensemble.fold_models_)}
        return {}

    def analyze(self, X, y):
        X, y = check_X_y(X, y, dtype=None)
        weights = self._weights()
        individual_scores = {}
        predictions = []

        for name, model in self._models().items():
            if hasattr(model, "score"):
                individual_scores[name] = float(model.score(X, y))
            if hasattr(model, "predict"):
                predictions.append(model.predict(X))

        diversity = 0.0
        if len(predictions) > 1:
            disagreements = []
            for left_idx in range(len(predictions)):
                for right_idx in range(left_idx + 1, len(predictions)):
                    disagreements.append(float(np.mean(predictions[left_idx] != predictions[right_idx])))
            diversity = float(np.mean(disagreements))

        return {
            "ensemble_score": float(self.ensemble.score(X, y)),
            "individual_scores": individual_scores,
            "diversity": diversity,
            "weights": weights,
            "weight_entropy": float(-np.sum(weights * np.log(weights + 1e-15))) if len(weights) else 0.0,
        }
