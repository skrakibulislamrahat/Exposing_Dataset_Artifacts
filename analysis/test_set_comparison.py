"""Compare discrimination after duplicate exclusion and across Messidor-2 grades."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from image_audit import development_matches


ROOT = Path(__file__).resolve().parent
MODELS = {"resnet18": "ResNet-18", "efficientnet_b0": "EfficientNet-B0"}


def compare():
    images = pd.read_csv(ROOT / "data/image_measurements.csv.gz", dtype={"image_id": str, "phash_hex": str})
    aptos = images.loc[images.dataset.eq("APTOS")].set_index("image_id", verify_integrity=True)
    test = pd.read_csv(ROOT / "metadata/aptos_test_meta.csv", dtype={"image_id": str})
    external = pd.read_csv(ROOT / "metadata/messidor_meta.csv", dtype={"image_id": str})
    for cohort, source in ((test, aptos.loc[aptos.split.eq("test")]),
                           (external, images.loc[images.dataset.eq("Messidor-2")].set_index("image_id"))):
        if not cohort.image_id.is_unique or set(cohort.image_id) != set(source.index):
            raise ValueError("The evaluation IDs differ from the image measurement records.")
        np.testing.assert_array_equal(cohort[["grade", "y"]], source.loc[cohort.image_id, ["grade", "y"]])
    matches = development_matches(aptos).loc[test.image_id]
    subsets = {
        "All APTOS": np.ones(len(test), dtype=bool),
        "No exact match": ~matches.exact.to_numpy(),
        "pHash > 4": matches.phash_distance.gt(4).to_numpy(),
    }
    internal_rows, external_rows = [], []
    for arch, name in MODELS.items():
        for framing in ("raw", "clean"):
            for seed in (13, 42, 77):
                with np.load(ROOT / "predictions" / f"{arch}__{framing}__seed{seed}__eval_logits.npz") as saved:
                    p_test = expit(saved[f"test_{framing}"])
                    p_external = expit(saved["messidor"])
                internal = {label: roc_auc_score(test.y[keep], p_test[keep]) for label, keep in subsets.items()}
                internal["Messidor-2"] = roc_auc_score(external.y, p_external)
                internal_rows.append(dict(model=name, framing=framing, seed=seed, **internal))
                by_grade = []
                for grade in (1, 2, 3, 4):
                    keep = external.grade.isin([0, grade])
                    auc = roc_auc_score(external.y[keep], p_external[keep])
                    by_grade.append(auc)
                    external_rows.append(dict(model=name, framing=framing, seed=seed, grade=grade, auc=auc))
                # Each grade is compared with the same controls. Weighting by the number
                # of positive images in each grade recovers the overall binary AUC.
                weights = external.grade.value_counts().reindex([1, 2, 3, 4]).to_numpy()
                np.testing.assert_allclose(np.average(by_grade, weights=weights), internal["Messidor-2"], atol=1e-12, rtol=0)
    counts = external.grade.value_counts()
    print("Test subset sizes:", {label: int(keep.sum()) for label, keep in subsets.items()})
    return pd.DataFrame(internal_rows), pd.DataFrame(external_rows), counts


def plot_grades(results, counts, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.7), sharex=True, sharey=True, layout="constrained")
    y = np.arange(1, 5)
    for ax, model in zip(axes, MODELS.values()):
        for framing, offset, color, marker, label in (
            ("raw", -0.12, "#23618a", "o", "Original"),
            ("clean", 0.12, "#a44827", "s", "Cropped"),
        ):
            values = results.loc[results.model.eq(model) & results.framing.eq(framing)]
            means = values.groupby("grade").auc.mean().reindex(y)
            ax.scatter(means, y + offset, s=31, color=color, marker=marker, label=label, zorder=3)
        ax.axvline(0.5, lw=0.9, ls="--", color="0.47", zorder=1)
        ax.set(xlim=(0.45, 1.0), xticks=[0.5, 0.7, 0.9], title=model)
        ax.set_title(model, fontsize=11)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", color="0.9", lw=0.8)
    axes[0].set_yticks(y, [f"Grade {g} ({counts[g]})" for g in y])
    axes[0].set_ylim(4.55, 0.55)
    axes[1].legend(loc="lower right", bbox_to_anchor=(1.02, 1.16), ncol=2, frameon=False,
                   fontsize=9, handlelength=0.8, columnspacing=1.2)
    fig.supxlabel("ROC-AUC versus grade 0", fontsize=10)
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, help="Save the grade comparison as a figure.")
    args = parser.parse_args()
    internal, external, counts = compare()
    print(internal.drop(columns="seed").groupby(["model", "framing"], sort=False).mean().round(4))
    print(f"External comparisons reuse {counts[0]} grade-0 images.")
    print(external.pivot_table(index=["model", "framing"], columns="grade", values="auc").round(4))
    if args.figure:
        plot_grades(external, counts, args.figure)
