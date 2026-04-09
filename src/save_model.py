"""
save_model.py
-------------
Packages the trained model and metadata into the dist/ folder,
simulating a production-ready model artifact for deployment.
"""

import os
import shutil
from datetime import datetime


def package_model():
    print("Packaging model for deployment...")

    os.makedirs("dist", exist_ok=True)

    assert os.path.exists("dist/model.pkl"), "ERROR: Trained model not found. Run train_model.py first."

    # Write a deployment manifest
    with open("dist/deployment_manifest.txt", "w") as f:
        f.write("ML Model Deployment Manifest\n")
        f.write("=" * 40 + "\n")
        f.write("Package     : intelligent-classifier\n")
        f.write("Version     : 1.0.0\n")
        f.write("Built at    : {}\n".format(datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")))
        f.write("Files       : model.pkl, model_meta.txt\n")
        f.write("Status      : READY FOR DEPLOYMENT\n")

    contents = os.listdir("dist")
    print("dist/ contents: {}".format(contents))
    print("Model packaged successfully.")


if __name__ == "__main__":
    package_model()
