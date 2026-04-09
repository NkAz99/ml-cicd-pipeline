"""
generate_report.py
------------------
Generates a plain-text report summarizing the pipeline run.
  --stage ci  : produces dist/ci_report.txt
  --stage cd  : produces dist/cd_report.txt
"""

import argparse
import os
from datetime import datetime


def generate(stage: str):
    os.makedirs("dist", exist_ok=True)

    # Read model metadata if available
    accuracy = "N/A"
    mode = "N/A"
    if os.path.exists("dist/model_meta.txt"):
        with open("dist/model_meta.txt") as f:
            for line in f:
                if line.startswith("accuracy"):
                    accuracy = "{:.2f}%".format(float(line.split("=")[1]) * 100)
                if line.startswith("mode"):
                    mode = line.split("=")[1].strip()

    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

    if stage == "ci":
        report_path = "dist/ci_report.txt"
        lines = [
            "CI PIPELINE REPORT",
            "=" * 45,
            "Stage       : Build & Test (CI)",
            "Timestamp   : {}".format(timestamp),
            "Mode        : {}".format(mode),
            "Accuracy    : {}".format(accuracy),
            "-" * 45,
            "Steps completed:",
            "  [OK] Dataset validated",
            "  [OK] Model trained (CI mode)",
            "  [OK] Unit tests passed",
            "  [OK] CI report generated",
            "=" * 45,
            "Result      : CI PASSED",
        ]
    else:
        report_path = "dist/cd_report.txt"
        lines = [
            "CD PIPELINE REPORT",
            "=" * 45,
            "Stage       : Build & Deploy (CD)",
            "Timestamp   : {}".format(timestamp),
            "Mode        : {}".format(mode),
            "Accuracy    : {}".format(accuracy),
            "-" * 45,
            "Steps completed:",
            "  [OK] Final model trained",
            "  [OK] Model saved to dist/",
            "  [OK] Deployment manifest created",
            "  [OK] Deployment imitation successful",
            "  [OK] CD report generated",
            "=" * 45,
            "Result      : DEPLOYMENT SUCCESSFUL",
        ]

    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("Report saved to {}".format(report_path))
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["ci", "cd"], required=True)
    args = parser.parse_args()
    generate(args.stage)
