"""Recalculate the image-level analyses using the archived measurements."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data"
FEATURES = [
    "mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b",
    "mean_saturation", "mean_value", "gray_mean", "gray_std", "background_ratio",
]


def development_matches(aptos):
    development = aptos.loc[aptos.split.ne("test")]
    test = aptos.loc[aptos.split.eq("test")]
    hashes = [int(h, 16) for h in development.phash_hex]
    distances = [min((candidate ^ other).bit_count() for other in hashes)
                 for candidate in (int(h, 16) for h in test.phash_hex)]
    return pd.DataFrame({"exact": test.sha256.isin(development.sha256), "phash_distance": distances},
                        index=test.index)


def audit_probe(aptos, feature_file):
    with np.load(feature_file) as saved:
        aptos = aptos.set_index("image_id", verify_integrity=True).loc[saved["image_id"]]
        features = saved["features"].astype(np.float32)
    train, val, test = (aptos.split.eq(split).to_numpy() for split in ("train", "val", "test"))
    labels = aptos.y.to_numpy()
    best_auc = -1
    for c in (0.01, 0.1, 1, 10):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, random_state=2026))
        model.fit(features[train], labels[train])
        auc = roc_auc_score(labels[val], model.predict_proba(features[val])[:, 1])
        if auc > best_auc:
            best_auc, best_model, best_c = auc, model, c
    probabilities = best_model.predict_proba(features[test])[:, 1]
    matches = development_matches(aptos)
    kept = matches.phash_distance.gt(4).to_numpy()
    exact = matches.exact.sum()
    counts = aptos.groupby(["sha256", "split"]).size().unstack(fill_value=0)
    pairs = sum((counts[a] * counts[b]).sum() for a, b in (("train", "val"), ("train", "test"), ("val", "test")))
    print(f"Exact duplicate pairs across splits: {pairs}. Test images matching development: {exact}.")
    print(f"Background probe: C={best_c}, validation AUC={best_auc:.4f}, test AUC={roc_auc_score(labels[test], probabilities):.4f}")
    print(f"After pHash exclusion: {kept.sum()}/{len(kept)} images, AUC={roc_auc_score(labels[test][kept], probabilities[kept]):.4f}")


def audit_source(images):
    target = images.dataset.eq("Messidor-2").astype(int)
    folds = StratifiedKFold(5, shuffle=True, random_state=2026)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=2026))
    scores = cross_val_predict(model, images[FEATURES], target, cv=folds, method="predict_proba")[:, 1]
    print(f"Dataset-source AUC across five held-out folds: {roc_auc_score(target, scores):.4f}")
    print("Mean saturation:", images.groupby("dataset").mean_saturation.mean().round(4).to_dict())


def audit_gradcam(measurements):
    print("Background fraction of positive Grad-CAM intensity on common APTOS inputs")
    for (arch, seed), group in measurements.groupby(["architecture", "seed"]):
        # Preserve the archived image order for the seeded, paired bootstrap.
        pairs = group[group.regime.eq("raw")].merge(group[group.regime.eq("clean")], on="image_id",
                                                     suffixes=("_raw", "_clean"), validate="one_to_one")
        pairs = pairs[["gradcam_background_fraction_raw", "gradcam_background_fraction_clean"]].dropna()
        raw, clean = pairs.to_numpy().T
        delta = clean - raw
        rng = np.random.default_rng(2026 + int(seed))
        samples = delta[rng.integers(0, len(delta), size=(5000, len(delta)))].mean(axis=1)
        low, high = np.percentile(samples, [2.5, 97.5])
        print(f"{arch} seed {seed}: {len(delta)} pairs, {raw.mean():.4f} to {clean.mean():.4f}, "
              f"delta {delta.mean():+.4f} (95% CI {low:+.4f}, {high:+.4f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    data = parser.parse_args().data
    images = pd.read_csv(data / "image_measurements.csv.gz", dtype={"image_id": str, "phash_hex": str})
    with np.load(data / "aptos_field_masks.npz") as subset:
        cases = images.loc[images.dataset.eq("APTOS")].set_index("image_id").loc[subset["image_id"]]
        np.testing.assert_array_equal(subset["grade"], cases.grade)
        np.testing.assert_allclose(1 - subset["mask"].mean(axis=(1, 2)), cases.background_ratio, atol=1e-12)
        print(f"Verified {len(cases)} APTOS retinal field masks against their measured background area.")
    audit_source(images)
    audit_probe(images.loc[images.dataset.eq("APTOS")], data / "aptos_background_features.npz")
    audit_gradcam(pd.read_csv(data / "gradcam_measurements.csv.gz", dtype={"image_id": str}))


if __name__ == "__main__":
    main()
