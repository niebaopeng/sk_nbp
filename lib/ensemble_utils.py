import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


CLASSIFICATION_METRICS = {
    "accuracy",
    "balanced_accuracy",
    "roc_auc",
    "roc_auc_ovr",
    "f1",
    "f1_macro",
    "precision",
    "precision_macro",
    "recall",
    "recall_macro",
    "average_precision",
    "log_loss",
    "neg_log_loss",
}

REGRESSION_METRICS = {
    "r2",
    "neg_mean_squared_error",
    "neg_mean_absolute_error",
    "neg_root_mean_squared_error",
}


def validate_metric(metric, supported_metrics, task_name):
    if metric not in supported_metrics:
        supported = ", ".join(sorted(supported_metrics))
        raise ValueError(f"{task_name} metric must be one of: {supported}")


def normalize_weights(scores):
    weights = np.asarray(scores, dtype=float)
    weights = np.maximum(weights, 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return np.ones(len(weights), dtype=float) / len(weights)
    return weights / total


def regression_score(metric, y_true, y_pred):
    validate_metric(metric, REGRESSION_METRICS, "regression")
    if metric == "r2":
        return float(r2_score(y_true, y_pred))
    if metric == "neg_mean_squared_error":
        return -float(mean_squared_error(y_true, y_pred))
    if metric == "neg_mean_absolute_error":
        return -float(mean_absolute_error(y_true, y_pred))
    if metric == "neg_root_mean_squared_error":
        return -float(np.sqrt(mean_squared_error(y_true, y_pred)))
    raise ValueError(f"Unsupported regression metric: {metric}")


def classification_score(metric, y_true, y_pred, y_proba, classes):
    validate_metric(metric, CLASSIFICATION_METRICS, "classification")
    if metric == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(y_true, y_pred))
    if metric == "f1":
        return float(f1_score(y_true, y_pred, average="binary"))
    if metric == "f1_macro":
        return float(f1_score(y_true, y_pred, average="macro"))
    if metric == "precision":
        return float(precision_score(y_true, y_pred, average="binary", zero_division=0))
    if metric == "precision_macro":
        return float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    if metric == "recall":
        return float(recall_score(y_true, y_pred, average="binary", zero_division=0))
    if metric == "recall_macro":
        return float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    if metric in {"log_loss", "neg_log_loss"}:
        value = log_loss(y_true, y_proba, labels=classes)
        return -float(value)
    if metric in {"roc_auc", "roc_auc_ovr"}:
        if y_proba.shape[1] == 2:
            return float(roc_auc_score(y_true, y_proba[:, 1]))
        return float(roc_auc_score(y_true, y_proba, multi_class="ovr"))
    if metric == "average_precision":
        if y_proba.shape[1] == 2:
            return float(average_precision_score(y_true, y_proba[:, 1]))
        y_binary = label_binarize(y_true, classes=classes)
        return float(average_precision_score(y_binary, y_proba, average="macro"))
    raise ValueError(f"Unsupported classification metric: {metric}")


def collect_regression_predictions(models, X):
    return np.asarray([model.predict(X) for model in models], dtype=float)


def weighted_regression_prediction(predictions, weights):
    return np.average(predictions, axis=0, weights=np.asarray(weights, dtype=float))


def median_regression_prediction(predictions):
    return np.median(predictions, axis=0)


def estimator_proba_or_onehot(model, X, classes):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)

    labels = model.predict(X)
    output = np.zeros((len(labels), len(classes)), dtype=float)
    class_index = {label: idx for idx, label in enumerate(classes)}
    for row_idx, label in enumerate(labels):
        output[row_idx, class_index[label]] = 1.0
    return output


def collect_classification_probabilities(models, X, classes):
    return np.asarray(
        [estimator_proba_or_onehot(model, X, classes) for model in models],
        dtype=float,
    )


def weighted_classification_proba(probabilities, weights):
    proba = np.average(probabilities, axis=0, weights=np.asarray(weights, dtype=float))
    row_sums = proba.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    return proba / row_sums
