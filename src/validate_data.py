"""
validate_data.py
----------------
Loads the Iris dataset and performs basic quality checks.
Runs as the first step in the CI pipeline to ensure
the data is valid before training begins.
"""

import sys
import numpy as np
from sklearn.datasets import load_iris


def validate_dataset():
    print("Validating dataset...")
    iris = load_iris()
    X, y = iris.data, iris.target

    assert X.shape[1] == 4, "ERROR: Expected 4 features, got {}".format(X.shape[1])
    assert len(set(y)) == 3, "ERROR: Expected 3 classes, got {}".format(len(set(y)))
    assert X.shape[0] == y.shape[0], "ERROR: Sample count mismatch between X and y"
    assert not np.isnan(X).any(), "ERROR: Dataset contains NaN values"
    assert X.shape[0] >= 100, "ERROR: Dataset is too small for training"

    print("  Samples  : {}".format(X.shape[0]))
    print("  Features : {}".format(X.shape[1]))
    print("  Classes  : {}".format(list(iris.target_names)))
    print("Dataset validation passed.")


if __name__ == "__main__":
    validate_dataset()
