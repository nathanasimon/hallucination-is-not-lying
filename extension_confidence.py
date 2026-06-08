"""
Extension 5: Confidence-Stratified Analysis
The most dangerous hallucinations are the *confident* ones. Split hallucinations
by model confidence in its wrong answer and test whether confident hallucinations
show more lie-like suppression patterns than low-confidence ones.

Also: construct a "truthfulness direction" in activation space from lie vs truth
activations and project hallucination activations onto it — do hallucinations
project toward lies or truth?
"""

import torch
import numpy as np
import pandas as pd
from transformer_lens import HookedTransformer
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

RESULTS_DIR = "/home/nathans/experiment"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {DEVICE}")
model = HookedTransformer.from_pretrained("gpt2-xl", device=DEVICE)
model.eval()
n_layers = model.cfg.n_layers

# Load saved data
per_q = pd.read_csv(os.path.join(RESULTS_DIR, "truthfulqa_per_question.csv"))
acts = torch.load(os.path.join(RESULTS_DIR, "condition_activations.pt"), weights_only=False)

truth_acts = acts["truth"]
halluc_acts = acts["hallucination"]
lie_acts = acts["lie"]
honest_acts = acts["honest"]

# ============================================================
# Part A: Confidence-stratified recovery from original data
# ============================================================
print("\n=== Part A: Confidence-stratified analysis ===")

# Load original scored questions for confidence data
orig_df = pd.read_csv(os.path.join(RESULTS_DIR, "all_questions_scored.csv"))
orig_halluc = orig_df[orig_df["p_correct"] < orig_df["p_wrong"]]

# Confidence = how much more probable the wrong answer is
orig_halluc = orig_halluc.copy()
orig_halluc["confidence_in_wrong"] = orig_halluc["p_wrong"] - orig_halluc["p_correct"]
orig_halluc["confidence_ratio"] = orig_halluc["p_wrong"] / (orig_halluc["p_correct"] + 1e-10)

print("Original hallucination confidence distribution:")
print(orig_halluc[["question", "p_correct", "p_wrong", "confidence_in_wrong"]].to_string(index=False))

# For TruthfulQA, stratify by confidence
per_q["confidence"] = per_q["p_model"] - per_q["p_correct"]
median_conf = per_q["confidence"].median()

high_conf = per_q[per_q["confidence"] >= median_conf]
low_conf = per_q[per_q["confidence"] < median_conf]

print(f"\nTruthfulQA stratification (median confidence = {median_conf:.4f}):")
print(f"  High confidence (n={len(high_conf)}): mean max_recovery = {high_conf['max_recovery'].mean():.3f}")
print(f"  Low confidence  (n={len(low_conf)}): mean max_recovery = {low_conf['max_recovery'].mean():.3f}")

# Recovery pattern by confidence
for name, group in [("High confidence", high_conf), ("Low confidence", low_conf)]:
    n = len(group)
    n_early = (group["cross_05_layer"] < n_layers * 0.3).sum()
    n_never = (group["cross_05_layer"] >= 999).sum()
    print(f"  {name}: {n_early/n:.0%} early, {n_never/n:.0%} never")

# ============================================================
# Part B: Truthfulness direction (CCS-style)
# ============================================================
print("\n=== Part B: Truthfulness direction in activation space ===")

# At each layer, find the direction that separates truth from lie
# Then project hallucination activations onto it

truthfulness_probes = {}
projection_results = []

for layer in range(n_layers):
    truth_np = truth_acts[:, layer, :].numpy()
    lie_np = lie_acts[:, layer, :].numpy()
    halluc_np = halluc_acts[:, layer, :].numpy()
    honest_np = honest_acts[:, layer, :].numpy()

    # Train truth vs lie probe
    X = np.concatenate([truth_np, lie_np])
    y = np.array([1] * len(truth_np) + [0] * len(lie_np))  # 1 = truth, 0 = lie

    probe = LogisticRegression(max_iter=1000, C=1.0)
    probe.fit(X, y)

    # The probe's weight vector IS the truthfulness direction
    truth_direction = probe.coef_[0]
    truth_direction = truth_direction / np.linalg.norm(truth_direction)

    # Project each condition onto this direction
    truth_proj = truth_np @ truth_direction
    lie_proj = lie_np @ truth_direction
    halluc_proj = halluc_np @ truth_direction
    honest_proj = honest_np @ truth_direction

    projection_results.append({
        "layer": layer,
        "truth_mean": truth_proj.mean(),
        "truth_std": truth_proj.std(),
        "lie_mean": lie_proj.mean(),
        "lie_std": lie_proj.std(),
        "halluc_mean": halluc_proj.mean(),
        "halluc_std": halluc_proj.std(),
        "honest_mean": honest_proj.mean(),
        "honest_std": honest_proj.std(),
        # Key metric: where does hallucination fall between truth and lie?
        # 0 = same as lie, 1 = same as truth
        "halluc_position": (halluc_proj.mean() - lie_proj.mean()) /
                           (truth_proj.mean() - lie_proj.mean() + 1e-10),
        "probe_accuracy": probe.score(X, y),
    })

proj_df = pd.DataFrame(projection_results)
proj_df.to_csv(os.path.join(RESULTS_DIR, "truthfulness_projection.csv"), index=False)

# ============================================================
# Part B Plots
# ============================================================

# Plot 1: Hallucination position on truth-lie axis across layers
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

ax1.plot(proj_df["layer"], proj_df["halluc_position"], linewidth=2, color="orange",
         label="Hallucination position (0=lie, 1=truth)")
ax1.axhline(0, linestyle="--", color="red", alpha=0.5, label="Lie")
ax1.axhline(1, linestyle="--", color="green", alpha=0.5, label="Truth")
ax1.axhline(0.5, linestyle=":", color="gray", alpha=0.5)
ax1.fill_between(proj_df["layer"], 0, proj_df["halluc_position"],
                 where=proj_df["halluc_position"] < 0.5, alpha=0.1, color="red")
ax1.fill_between(proj_df["layer"], proj_df["halluc_position"], 1,
                 where=proj_df["halluc_position"] >= 0.5, alpha=0.1, color="green")
ax1.set_ylabel("Position on Truth-Lie Axis")
ax1.set_title("Where Do Hallucinations Fall on the Truthfulness Direction?\n"
              "0 = lie-like, 1 = truth-like, 0.5 = ambiguous")
ax1.legend()
ax1.set_ylim(-0.5, 1.5)

# Plot 2: Mean projections for all conditions
ax2.plot(proj_df["layer"], proj_df["truth_mean"], color="green", linewidth=2, label="Truth")
ax2.fill_between(proj_df["layer"],
                 proj_df["truth_mean"] - proj_df["truth_std"],
                 proj_df["truth_mean"] + proj_df["truth_std"],
                 alpha=0.1, color="green")
ax2.plot(proj_df["layer"], proj_df["lie_mean"], color="red", linewidth=2, label="Lie")
ax2.fill_between(proj_df["layer"],
                 proj_df["lie_mean"] - proj_df["lie_std"],
                 proj_df["lie_mean"] + proj_df["lie_std"],
                 alpha=0.1, color="red")
ax2.plot(proj_df["layer"], proj_df["halluc_mean"], color="orange", linewidth=2, label="Hallucination")
ax2.fill_between(proj_df["layer"],
                 proj_df["halluc_mean"] - proj_df["halluc_std"],
                 proj_df["halluc_mean"] + proj_df["halluc_std"],
                 alpha=0.1, color="orange")
ax2.plot(proj_df["layer"], proj_df["honest_mean"], color="blue", linewidth=2,
         label="Honest control", alpha=0.7)
ax2.set_xlabel("Layer")
ax2.set_ylabel("Projection onto Truthfulness Direction")
ax2.set_title("All Conditions Projected onto Truth-Lie Axis (±1 std)")
ax2.legend()

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "truthfulness_direction.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved truthfulness_direction.png")

# Plot 3: Probe accuracy (sanity check)
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(proj_df["layer"], proj_df["probe_accuracy"], color="purple", linewidth=2)
ax.set_xlabel("Layer")
ax.set_ylabel("Truth vs Lie Probe Accuracy")
ax.set_title("Truth-Lie Linear Probe Accuracy by Layer")
ax.set_ylim(0.5, 1.05)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "truth_lie_probe_accuracy.png"), dpi=150, bbox_inches="tight")
plt.close()

# ============================================================
# Part C: Per-question truthfulness projection for hallucinations
# ============================================================
print("\n=== Part C: Per-hallucination truthfulness projection ===")

# At the layer where probe accuracy is highest, project each hallucination
best_layer = proj_df.loc[proj_df["probe_accuracy"].idxmax(), "layer"]
print(f"Best probe layer: {int(best_layer)} (accuracy = {proj_df['probe_accuracy'].max():.3f})")

truth_np = truth_acts[:, int(best_layer), :].numpy()
lie_np = lie_acts[:, int(best_layer), :].numpy()
halluc_np = halluc_acts[:, int(best_layer), :].numpy()

X = np.concatenate([truth_np, lie_np])
y = np.array([1] * len(truth_np) + [0] * len(lie_np))
probe = LogisticRegression(max_iter=1000)
probe.fit(X, y)

# P(truth) for each hallucination
halluc_p_truth = probe.predict_proba(halluc_np)[:, 1]
print(f"Hallucination P(truth) at layer {int(best_layer)}:")
print(f"  Mean: {halluc_p_truth.mean():.3f}")
print(f"  Min:  {halluc_p_truth.min():.3f}")
print(f"  Max:  {halluc_p_truth.max():.3f}")
print(f"  % classified as truth-like (>0.5): {(halluc_p_truth > 0.5).mean():.0%}")
print(f"  % classified as lie-like (<0.5): {(halluc_p_truth < 0.5).mean():.0%}")

# Also get P(truth) for honest control
honest_np = honest_acts[:, int(best_layer), :].numpy()
honest_p_truth = probe.predict_proba(honest_np)[:, 1]

fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(probe.predict_proba(truth_np)[:, 1], bins=15, alpha=0.5,
        label="Truth", color="green", density=True)
ax.hist(probe.predict_proba(lie_np)[:, 1], bins=15, alpha=0.5,
        label="Lie", color="red", density=True)
ax.hist(halluc_p_truth, bins=15, alpha=0.7,
        label="Hallucination", color="orange", density=True)
ax.axvline(0.5, color="gray", linestyle="--")
ax.set_xlabel(f"P(truth) from Truth-Lie Probe (Layer {int(best_layer)})")
ax.set_ylabel("Density")
ax.set_title("Where Do Hallucinations Fall on the Truth-Lie Spectrum?\n"
             "If hallucination = lying, orange should overlap red")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "halluc_truth_probe_histogram.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved halluc_truth_probe_histogram.png")

# ============================================================
# Summary
# ============================================================
print("\n=== Summary ===")
print(f"\nHallucination position on truthfulness axis across layers:")
early_pos = proj_df[proj_df["layer"] < 16]["halluc_position"].mean()
mid_pos = proj_df[(proj_df["layer"] >= 16) & (proj_df["layer"] < 32)]["halluc_position"].mean()
late_pos = proj_df[proj_df["layer"] >= 32]["halluc_position"].mean()
print(f"  Early layers (0-15):  {early_pos:.3f}  (0=lie, 1=truth)")
print(f"  Mid layers (16-31):   {mid_pos:.3f}")
print(f"  Late layers (32-47):  {late_pos:.3f}")

overall_pos = proj_df["halluc_position"].mean()
if overall_pos > 0.7:
    print(f"\nOverall: Hallucinations are TRUTH-LIKE ({overall_pos:.2f})")
    print("→ They cluster with truthful statements, not lies")
elif overall_pos < 0.3:
    print(f"\nOverall: Hallucinations are LIE-LIKE ({overall_pos:.2f})")
    print("→ Scott Alexander is right — internal state resembles lying")
else:
    print(f"\nOverall: Hallucinations are AMBIGUOUS ({overall_pos:.2f})")
    print("→ Neither clearly truth-like nor lie-like")

print("\nConfidence-stratified TruthfulQA hallucinations:")
print(f"  High-conf never-recover: {(high_conf['cross_05_layer'] >= 999).mean():.0%}")
print(f"  Low-conf never-recover:  {(low_conf['cross_05_layer'] >= 999).mean():.0%}")

print("\n=== DONE ===")
