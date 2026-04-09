"""
train_model.py
--------------
Trains a Random Forest classifier on the Iris dataset.
Supports two modes:
  --mode ci   : Quick training for CI validation (fewer estimators)
  --mode cd   : Full training for production deployment
"""

import argparse
import os
import pickle
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def train(mode: str):
    print("Starting model training in '{}' mode...".format(mode))

    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    n_estimators = 10 if mode == "ci" else 100
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    clf.fit(X_train, y_train)

    predictions = clf.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("  Mode        : {}".format(mode))
    print("  Estimators  : {}".format(n_estimators))
    print("  Accuracy    : {:.2f}%".format(accuracy * 100))

    os.makedirs("dist", exist_ok=True)
    with open("dist/model.pkl", "wb") as f:
        pickle.dump(clf, f)

    # Save metadata
    with open("dist/model_meta.txt", "w") as f:
        f.write("mode={}\n".format(mode))
        f.write("accuracy={:.4f}\n".format(accuracy))
        f.write("estimators={}\n".format(n_estimators))

    print("Model saved to dist/model.pkl")
    return accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ci", "cd"], default="ci")
    args = parser.parse_args()
    train(args.mode)
