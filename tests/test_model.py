"""
tests/test_model.py
-------------------
Unit tests for the trained ML model.
These run during the CI pipeline (Build_Test job).
"""

import os
import pickle
import pytest
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


MODEL_PATH = "dist/model.pkl"
MIN_ACCURACY = 0.85  # The model must achieve at least 85% accuracy


@pytest.fixture(scope="module")
def model_and_data():
    """Load the trained model and prepare test data."""
    assert os.path.exists(MODEL_PATH), "Trained model not found at {}".format(MODEL_PATH)

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    iris = load_iris()
    X, y = iris.data, iris.target
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    return model, X_test, y_test


def test_model_file_exists():
    """Check that the model artifact was created."""
    assert os.path.exists(MODEL_PATH), "Model file is missing"


def test_model_accuracy(model_and_data):
    """Model accuracy must be above the minimum threshold."""
    model, X_test, y_test = model_and_data
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print("\nModel accuracy: {:.2f}%".format(accuracy * 100))
    assert accuracy >= MIN_ACCURACY, "Accuracy {:.2f} is below threshold {}".format(
        accuracy, MIN_ACCURACY
    )


def test_model_output_shape(model_and_data):
    """Model predictions must have the correct shape."""
    model, X_test, y_test = model_and_data
    predictions = model.predict(X_test)
    assert predictions.shape == y_test.shape, "Prediction shape mismatch"


def test_model_classes(model_and_data):
    """Model must predict valid class labels (0, 1, 2)."""
    model, X_test, _ = model_and_data
    predictions = model.predict(X_test)
    valid_classes = {0, 1, 2}
    assert set(predictions).issubset(valid_classes), "Unexpected class labels in predictions"


def test_model_single_prediction(model_and_data):
    """Model must handle a single sample input without errors."""
    model, X_test, _ = model_and_data
    single_sample = X_test[0].reshape(1, -1)
    result = model.predict(single_sample)
    assert len(result) == 1, "Expected exactly one prediction for one sample"
