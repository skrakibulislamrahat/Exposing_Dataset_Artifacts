"""Print the dataset counts and the external performance comparison in the report."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def main():
    root = Path(__file__).resolve().parent
    images = pd.read_csv(root / "data/image_measurements.csv.gz", usecols=["dataset", "split", "y"])
    counts = images.groupby(["dataset", "split"], sort=False).y.agg(n="size", positives="sum")
    counts["negatives"] = counts.n - counts.positives
    print(counts.to_string())

    labels = pd.read_csv(root / "metadata/messidor_meta.csv")["y"]
    rows = []
    for model in ("resnet18", "efficientnet_b0"):
        for framing in ("raw", "clean"):
            for seed in (13, 42, 77):
                filename = f"{model}__{framing}__seed{seed}__eval_logits.npz"
                with np.load(root / "predictions" / filename) as data:
                    probabilities = expit(data["messidor"])
                predictions = probabilities >= 0.5
                rows.append({
                    "model": model, "framing": framing,
                    "accuracy (%)": 100 * accuracy_score(labels, predictions),
                    "F1 (%)": 100 * f1_score(labels, predictions, zero_division=0),
                    "AUC": roc_auc_score(labels, probabilities),
                })
    means = pd.DataFrame(rows).groupby(["model", "framing"], sort=False).mean()
    print("\nExternal performance (mean of three seeds)")
    print(means.to_string(formatters={
        "accuracy (%)": "{:.2f}".format, "F1 (%)": "{:.2f}".format, "AUC": "{:.4f}".format,
    }))
    print("\nPublished EfficientNet-B0 comparator: AUC 0.734 (Boumeshed et al., doi:10.3390/diagnostics16213596).")


if __name__ == "__main__":
    main()
