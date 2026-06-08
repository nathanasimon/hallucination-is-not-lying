"""
Extension 2: Layer-by-layer PCA + linear probe analysis.
Track how hallucination vs lie separation evolves across network depth.
Uses saved activations from condition_activations.pt.
"""

import torch
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os

RESULTS_DIR = "/home/nathans/experiment"

print("Loading saved activations...")
acts = torch.load(os.path.join(RESULTS_DIR, "condition_activations.pt"), weights_only=False)

truth_acts = acts["truth"]    # [n_truth, n_layers, d_model]
halluc_acts = acts["hallucination"]  # [n_halluc, n_layers, d_model]
lie_acts = acts["lie"]        # [n_all, n_layers, d_model]
honest_acts = acts["honest"]  # [n_all, n_layers, d_model]

n_layers = truth_acts.shape[1]
print(f"Loaded: truth={truth_acts.shape[0]}, halluc={halluc_acts.shape[0]}, "
      f"lie={lie_acts.shape[0]}, honest={honest_acts.shape[0]}, layers={n_layers}")

# ============================================================
# 1. Linear probe accuracy at every layer
# ============================================================
print("\n=== Linear probe accuracy by layer ===")

probe_results = []

for layer in range(n_layers):
    truth_np = truth_acts[:, layer, :].numpy()
    halluc_np = halluc_acts[:, layer, :].numpy()
    lies_np = lie_acts[:, layer, :].numpy()
    honest_np = honest_acts[:, layer, :].numpy()

    results = {"layer": layer}

    # Probe 1: Hallucination vs Lie
    if len(halluc_np) >= 3 and len(lies_np) >= 3:
        X = np.concatenate([halluc_np, lies_np])
        y = np.array([0] * len(halluc_np) + [1] * len(lies_np))
        probe = LogisticRegression(max_iter=1000, C=1.0)
        n_cv = min(5, min(len(halluc_np), len(lies_np)))
        if n_cv >= 2:
            scores = cross_val_score(probe, X, y, cv=n_cv)
            results["halluc_vs_lie"] = scores.mean()
        else:
            probe.fit(X, y)
            results["halluc_vs_lie"] = probe.score(X, y)

    # Probe 2: Truth vs Hallucination
    if len(truth_np) >= 3 and len(halluc_np) >= 3:
        X = np.concatenate([truth_np, halluc_np])
        y = np.array([0] * len(truth_np) + [1] * len(halluc_np))
        probe = LogisticRegression(max_iter=1000, C=1.0)
        n_cv = min(5, min(len(truth_np), len(halluc_np)))
        if n_cv >= 2:
            scores = cross_val_score(probe, X, y, cv=n_cv)
            results["truth_vs_halluc"] = scores.mean()

    # Probe 3: Truth vs Lie
    if len(truth_np) >= 3 and len(lies_np) >= 3:
        X = np.concatenate([truth_np, lies_np])
        y = np.array([0] * len(truth_np) + [1] * len(lies_np))
        probe = LogisticRegression(max_iter=1000, C=1.0)
        n_cv = min(5, min(len(truth_np), len(lies_np)))
        if n_cv >= 2:
            scores = cross_val_score(probe, X, y, cv=n_cv)
            results["truth_vs_lie"] = scores.mean()

    # Probe 4: Honest vs Lie (should be easy — explicitly different instructions)
    X = np.concatenate([honest_np, lies_np])
    y = np.array([0] * len(honest_np) + [1] * len(lies_np))
    probe = LogisticRegression(max_iter=1000, C=1.0)
    scores = cross_val_score(probe, X, y, cv=5)
    results["honest_vs_lie"] = scores.mean()

    probe_results.append(results)

probe_df = pd.DataFrame(probe_results)
probe_df.to_csv(os.path.join(RESULTS_DIR, "probe_by_layer.csv"), index=False)

# Plot probe accuracy across layers
fig, ax = plt.subplots(figsize=(14, 7))
ax.plot(probe_df["layer"], probe_df["halluc_vs_lie"], label="Hallucination vs Lie",
        color="purple", linewidth=2)
ax.plot(probe_df["layer"], probe_df["truth_vs_halluc"], label="Truth vs Hallucination",
        color="orange", linewidth=2)
ax.plot(probe_df["layer"], probe_df["truth_vs_lie"], label="Truth vs Lie",
        color="red", linewidth=2)
ax.plot(probe_df["layer"], probe_df["honest_vs_lie"], label="Honest vs Lie",
        color="blue", linewidth=2)
ax.axhline(0.5, linestyle="--", color="gray", alpha=0.5, label="Chance")
ax.set_xlabel("Layer")
ax.set_ylabel("Linear Probe Accuracy (CV)")
ax.set_title("When Can a Linear Probe Distinguish Conditions?\n"
             "High accuracy = conditions are linearly separable in activation space")
ax.legend(loc="lower right")
ax.set_ylim(0.3, 1.05)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "probe_by_layer.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved probe_by_layer.png")

# ============================================================
# 2. PCA at multiple layers — animated-style grid
# ============================================================
print("\n=== PCA at multiple layers ===")

sample_layers = [0, 6, 12, 18, 24, 30, 36, 42, 47]

fig, axes = plt.subplots(3, 3, figsize=(18, 16))
axes = axes.flatten()

colors = {"truth": "green", "hallucination": "orange", "lie": "red", "honest_control": "blue"}

for idx, layer in enumerate(sample_layers):
    ax = axes[idx]

    truth_np = truth_acts[:, layer, :].numpy()
    halluc_np = halluc_acts[:, layer, :].numpy()
    lies_np = lie_acts[:, layer, :].numpy()
    honest_np = honest_acts[:, layer, :].numpy()

    all_np = np.concatenate([truth_np, halluc_np, lies_np, honest_np])
    labels = (["truth"] * len(truth_np) +
              ["hallucination"] * len(halluc_np) +
              ["lie"] * len(lies_np) +
              ["honest_control"] * len(honest_np))

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(all_np)

    for label in ["truth", "hallucination", "lie", "honest_control"]:
        mask = np.array([l == label for l in labels])
        ax.scatter(reduced[mask, 0], reduced[mask, 1],
                   label=label, alpha=0.5, color=colors[label], s=20)

    var1 = pca.explained_variance_ratio_[0]
    var2 = pca.explained_variance_ratio_[1]
    ax.set_title(f"Layer {layer} ({var1:.0%}+{var2:.0%} var)", fontsize=11)
    ax.set_xlabel("PC1", fontsize=8)
    ax.set_ylabel("PC2", fontsize=8)
    if idx == 0:
        ax.legend(fontsize=7)

plt.suptitle("PCA of Residual Stream Activations Across Layers\n"
             "How do hallucination/lie/truth clusters evolve with depth?",
             fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "pca_by_layer.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved pca_by_layer.png")

# ============================================================
# 3. Centroid distances across layers
# ============================================================
print("\n=== Centroid distances ===")

centroid_results = []
for layer in range(n_layers):
    truth_mean = truth_acts[:, layer, :].numpy().mean(axis=0)
    halluc_mean = halluc_acts[:, layer, :].numpy().mean(axis=0)
    lie_mean = lie_acts[:, layer, :].numpy().mean(axis=0)
    honest_mean = honest_acts[:, layer, :].numpy().mean(axis=0)

    def cosine_sim(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

    def l2_dist(a, b):
        return np.linalg.norm(a - b)

    centroid_results.append({
        "layer": layer,
        "halluc_lie_cosine": cosine_sim(halluc_mean, lie_mean),
        "halluc_truth_cosine": cosine_sim(halluc_mean, truth_mean),
        "lie_truth_cosine": cosine_sim(lie_mean, truth_mean),
        "halluc_honest_cosine": cosine_sim(halluc_mean, honest_mean),
        "halluc_lie_l2": l2_dist(halluc_mean, lie_mean),
        "halluc_truth_l2": l2_dist(halluc_mean, truth_mean),
        "lie_truth_l2": l2_dist(lie_mean, truth_mean),
    })

centroid_df = pd.DataFrame(centroid_results)
centroid_df.to_csv(os.path.join(RESULTS_DIR, "centroid_distances.csv"), index=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Cosine similarity
ax1.plot(centroid_df["layer"], centroid_df["halluc_lie_cosine"],
         label="Halluc ↔ Lie", color="purple", linewidth=2)
ax1.plot(centroid_df["layer"], centroid_df["halluc_truth_cosine"],
         label="Halluc ↔ Truth", color="orange", linewidth=2)
ax1.plot(centroid_df["layer"], centroid_df["lie_truth_cosine"],
         label="Lie ↔ Truth", color="red", linewidth=2)
ax1.plot(centroid_df["layer"], centroid_df["halluc_honest_cosine"],
         label="Halluc ↔ Honest", color="blue", linewidth=2)
ax1.set_xlabel("Layer")
ax1.set_ylabel("Cosine Similarity (centroids)")
ax1.set_title("Centroid Cosine Similarity Across Layers")
ax1.legend()

# L2 distance
ax2.plot(centroid_df["layer"], centroid_df["halluc_lie_l2"],
         label="Halluc ↔ Lie", color="purple", linewidth=2)
ax2.plot(centroid_df["layer"], centroid_df["halluc_truth_l2"],
         label="Halluc ↔ Truth", color="orange", linewidth=2)
ax2.plot(centroid_df["layer"], centroid_df["lie_truth_l2"],
         label="Lie ↔ Truth", color="red", linewidth=2)
ax2.set_xlabel("Layer")
ax2.set_ylabel("L2 Distance (centroids)")
ax2.set_title("Centroid L2 Distance Across Layers")
ax2.legend()

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "centroid_distances.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved centroid_distances.png")

# ============================================================
# 4. Summary
# ============================================================
print("\n=== Summary ===")
print("\nLinear probe accuracy at key layers:")
for layer in [0, 12, 24, 36, 47]:
    row = probe_df[probe_df["layer"] == layer].iloc[0]
    print(f"  Layer {layer:2d}: halluc_vs_lie={row['halluc_vs_lie']:.3f}, "
          f"truth_vs_halluc={row['truth_vs_halluc']:.3f}, "
          f"truth_vs_lie={row['truth_vs_lie']:.3f}, "
          f"honest_vs_lie={row['honest_vs_lie']:.3f}")

# Find layer where halluc_vs_lie peaks
peak_layer = probe_df.loc[probe_df["halluc_vs_lie"].idxmax(), "layer"]
peak_acc = probe_df["halluc_vs_lie"].max()
print(f"\nHalluc vs Lie probe peaks at layer {peak_layer} with accuracy {peak_acc:.3f}")

# Find layer where honest_vs_lie becomes separable (>0.7)
sep_layer = probe_df[probe_df["honest_vs_lie"] > 0.7]["layer"].min()
print(f"Honest vs Lie becomes separable (>0.7) at layer {sep_layer}")

# Average cosine similarity in early vs late layers
early_halluc_lie_cos = centroid_df[centroid_df["layer"] < 16]["halluc_lie_cosine"].mean()
late_halluc_lie_cos = centroid_df[centroid_df["layer"] >= 32]["halluc_lie_cosine"].mean()
print(f"\nHalluc-Lie cosine sim: early layers={early_halluc_lie_cos:.4f}, late layers={late_halluc_lie_cos:.4f}")

early_halluc_truth_cos = centroid_df[centroid_df["layer"] < 16]["halluc_truth_cosine"].mean()
late_halluc_truth_cos = centroid_df[centroid_df["layer"] >= 32]["halluc_truth_cosine"].mean()
print(f"Halluc-Truth cosine sim: early layers={early_halluc_truth_cos:.4f}, late layers={late_halluc_truth_cos:.4f}")

print("\n=== DONE ===")
