import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def train_model(X: np.ndarray, y: np.ndarray):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline, X_test, y_test


def simulate_history(final_accuracy: float, epochs: int = 20) -> list[dict]:
    rng = np.random.default_rng(42)
    history = []
    for i in range(1, epochs + 1):
        t = i / epochs
        acc = final_accuracy * (1 - np.exp(-4 * t)) + rng.normal(0, 0.008)
        acc = float(np.clip(acc, 0.0, 1.0))
        loss = 1.0 * np.exp(-3 * t) + rng.normal(0, 0.015)
        loss = float(max(loss, 0.01))
        history.append({"epoch": i, "accuracy": round(acc, 4), "loss": round(loss, 4)})
    return history
