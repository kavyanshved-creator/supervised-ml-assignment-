"""ML workflow pipeline for college fest attendance prediction (no scikit-learn)."""

import json
import numpy as np
import pandas as pd


class ThresholdModel:
    """Single-feature threshold classifier learned via grid search over 100 cut-offs."""

    def __init__(self):
        self.threshold = None
        self.direction = None
        self.train_accuracy = None

    def fit(self, X, y):
        """Learn the best threshold and direction ('le' or 'ge') from 1D feature X and binary y."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        thresholds = np.linspace(X.min(), X.max(), 100)

        best_acc = -1.0
        for t in thresholds:
            for direction in ("le", "ge"):
                preds = (X <= t).astype(int) if direction == "le" else (X >= t).astype(int)
                acc = float(np.mean(preds == y))
                if acc > best_acc:
                    best_acc = acc
                    self.threshold = float(t)
                    self.direction = direction
                    self.train_accuracy = best_acc
        return self

    def predict(self, X):
        """Predict binary labels (0 or 1) using the learned threshold and direction."""
        X = np.asarray(X, dtype=float)
        if self.direction == "le":
            return (X <= self.threshold).astype(int)
        return (X >= self.threshold).astype(int)


def load_data(filepath="fest_registrations.csv"):
    """Load the registrations CSV into a DataFrame."""
    return pd.read_csv(filepath)


def preprocess(df, train_size=210):
    """Split into training (first 210 rows) and test (last 90 rows) feature/target dicts."""
    train_df = df.iloc[:train_size].copy()
    test_df = df.iloc[train_size:].copy()
    return train_df, test_df


def train(train_df, feature_cols=("hostel_distance_km", "reg_days_before"), target_col="attended"):
    """Fit a ThresholdModel for each candidate feature and return a dict of fitted models."""
    y_train = train_df[target_col].values
    models = {}
    for col in feature_cols:
        model = ThresholdModel().fit(train_df[col].values, y_train)
        models[col] = model
    return models


def evaluate(models, test_df, target_col="attended"):
    """Evaluate all fitted models on the test set and return the best model metadata."""
    y_test = test_df[target_col].values
    best_feature = None
    best_model = None
    best_acc = -1.0

    for col, model in models.items():
        preds = model.predict(test_df[col].values)
        acc = float(np.mean(preds == y_test))
        print(f"Feature '{col}': threshold={model.threshold:.2f}, direction={model.direction}, test_accuracy={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_feature = col
            best_model = model

    return {
        "feature": best_feature,
        "threshold": best_model.threshold,
        "direction": best_model.direction,
        "train_accuracy": best_model.train_accuracy,
        "test_accuracy": best_acc,
    }


def save_model(model_info, filepath="fest_model.json"):
    """Serialize the best model parameters to a JSON file."""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(model_info, f, indent=2)
    print(f"Saved best model to '{filepath}': {model_info}")


def main():
    df = load_data("fest_registrations.csv")
    train_df, test_df = preprocess(df)
    models = train(train_df)
    best_model_info = evaluate(models, test_df)
    save_model(best_model_info, "fest_model.json")


if __name__ == "__main__":
    main()
