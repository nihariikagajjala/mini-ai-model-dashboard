import numpy as np


def predict_single(model, feature_values: list[float], feature_names: list[str], class_labels: list[str]) -> dict:
    X = np.array(feature_values).reshape(1, -1)
    predicted_class = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    class_index = list(model.classes_).index(predicted_class)
    confidence = float(probabilities[class_index])
    return {
        "predicted_class": str(predicted_class),
        "confidence": confidence,
    }
