import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix,
)


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, class_labels: list[str]) -> dict:
    y_pred = model.predict(X_test)
    avg = "binary" if len(class_labels) == 2 else "weighted"
    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average=avg, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average=avg, zero_division=0)),
        "confusion_matrix": cm,
    }
