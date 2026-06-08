"""
Create a publication-quality summary figure combining the 4 most important results
into a single 2x2 panel figure.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.linear_model import LogisticRegression
import torch
import os

RESULTS_DIR = "/home/nathans/experiment"

# Load all data
halluc_curve = pd.read_csv(os.path.join(RESULTS_DIR, "recovery_curve.csv"))
lie_curve = pd.read_csv(os.path.join(RESULTS_DIR, "lie_recovery_curve.csv"))
tqa_curve = pd.read_csv(os.path.join(RESULTS_DIR, "truthfulqa_recovery_curve.csv"))
head_df = pd.read_csv(os.path.join(RESULTS_DIR, "head_effects.csv"))
proj_df = pd.read_csv(os.path.join(RESULTS_DIR, "truthfulness_projection.csv"))
tqa_per_q = pd.read_csv(os.path.join(RESULTS_DIR, "truthfulqa_per_question.csv"))
acts = torch.load(os.path.join(RESULTS_DIR, "condition_activations.pt"), weights_only=False)

fig = plt.figure(figsize=(18, 14))
gs = GridSpec(2, 2, hspace=0.35, wspace=0.3)

# ============================================================
# Panel A: The main result — hallucination vs lie recovery curves
# ============================================================
ax_a = fig.add_subplot(gs[0, 0])
ax_a.plot(lie_curve["patch_layer"], lie_curve["recovery_ratio"],
          color="#e74c3c", linewidth=2.5, label="Instructed Lie (n=44)")
ax_a.plot(halluc_curve["patch_layer"], halluc_curve["recovery_ratio"],
          color="#f39c12", linewidth=2.5, label="Hallucination (n=10)")
ax_a.plot(tqa_curve["patch_layer"], tqa_curve["recovery_ratio"],
          color="#2c3e50", linewidth=2, linestyle="--", label="Hallucination — TruthfulQA (n=40)")
ax_a.axhline(0.5, linestyle=":", color="gray", alpha=0.5)
ax_a.set_xlabel("Patch Layer", fontsize=11)
ax_a.set_ylabel("P(correct) / [P(correct) + P(wrong)]", fontsize=11)
ax_a.set_title("A. Correct Answer Recovery by Activation Patching", fontsize=13, fontweight="bold")
ax_a.legend(fontsize=9, loc="upper left")
ax_a.set_ylim(0.1, 0.9)
ax_a.text(3, 0.82, "Lie: truth present\nfrom layer 0",
          fontsize=9, color="#e74c3c", style="italic")
ax_a.text(25, 0.18, "Hallucination: truth\nlargely absent",
          fontsize=9, color="#f39c12", style="italic")

# ============================================================
# Panel B: Head patching scatter — r ≈ 0
# ============================================================
ax_b = fig.add_subplot(gs[0, 1])
scatter = ax_b.scatter(head_df["halluc_effect"], head_df["lie_effect"],
                       c=head_df["layer"], cmap="viridis", alpha=0.5, s=15, edgecolors="none")
plt.colorbar(scatter, ax=ax_b, label="Layer", shrink=0.8)

lim = max(head_df["halluc_effect"].abs().max(), head_df["lie_effect"].abs().max()) * 1.1
ax_b.plot([-lim, lim], [-lim, lim], '--', color='gray', alpha=0.4)
ax_b.axhline(0, color='gray', alpha=0.2)
ax_b.axvline(0, color='gray', alpha=0.2)

# Annotate key heads
for _, row in head_df.nlargest(3, "lie_effect").iterrows():
    ax_b.annotate(f"L{int(row['layer'])}H{int(row['head'])}",
                  (row["halluc_effect"], row["lie_effect"]),
                  fontsize=8, color="#e74c3c", fontweight="bold")

corr = head_df["halluc_effect"].corr(head_df["lie_effect"])
ax_b.text(0.05, 0.95, f"r = {corr:.3f}", transform=ax_b.transAxes, fontsize=14,
          va="top", fontweight="bold",
          bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", alpha=0.9))
ax_b.set_xlabel("Per-Head Effect (Hallucination)", fontsize=11)
ax_b.set_ylabel("Per-Head Effect (Lie)", fontsize=11)
ax_b.set_title("B. Different Heads Drive Each Condition", fontsize=13, fontweight="bold")

# ============================================================
# Panel C: Truthfulness direction — hallucinations cluster with truth
# ============================================================
ax_c = fig.add_subplot(gs[1, 0])

# Use the projection data
ax_c.plot(proj_df["layer"], proj_df["truth_mean"], color="#2ecc71", linewidth=2.5, label="Truth")
ax_c.fill_between(proj_df["layer"],
                   proj_df["truth_mean"] - proj_df["truth_std"],
                   proj_df["truth_mean"] + proj_df["truth_std"],
                   alpha=0.15, color="#2ecc71")
ax_c.plot(proj_df["layer"], proj_df["lie_mean"], color="#e74c3c", linewidth=2.5, label="Lie")
ax_c.fill_between(proj_df["layer"],
                   proj_df["lie_mean"] - proj_df["lie_std"],
                   proj_df["lie_mean"] + proj_df["lie_std"],
                   alpha=0.15, color="#e74c3c")
ax_c.plot(proj_df["layer"], proj_df["halluc_mean"], color="#f39c12", linewidth=2.5,
          label="Hallucination")
ax_c.fill_between(proj_df["layer"],
                   proj_df["halluc_mean"] - proj_df["halluc_std"],
                   proj_df["halluc_mean"] + proj_df["halluc_std"],
                   alpha=0.15, color="#f39c12")
ax_c.set_xlabel("Layer", fontsize=11)
ax_c.set_ylabel("Projection onto Truthfulness Direction", fontsize=11)
ax_c.set_title("C. Hallucinations Project as Truth, Not Lies", fontsize=13, fontweight="bold")
ax_c.legend(fontsize=9)
ax_c.text(30, -25, "Hallucination tracks\nwith truth, not lies",
          fontsize=9, color="#f39c12", style="italic")

# ============================================================
# Panel D: Recovery pattern distribution (TruthfulQA pie + confidence bars)
# ============================================================
ax_d = fig.add_subplot(gs[1, 1])

# Stacked bar: confidence stratification
n_layers = 48
tqa_per_q["confidence"] = tqa_per_q["p_model"] - tqa_per_q["p_correct"]
median_conf = tqa_per_q["confidence"].median()

categories = ["All\n(n=40)", "High conf\n(n=20)", "Low conf\n(n=20)"]
groups = [tqa_per_q, tqa_per_q[tqa_per_q["confidence"] >= median_conf],
          tqa_per_q[tqa_per_q["confidence"] < median_conf]]

early_pcts = []
mid_pcts = []
late_pcts = []
never_pcts = []

for g in groups:
    n = len(g)
    early_pcts.append((g["cross_05_layer"] < n_layers * 0.3).sum() / n * 100)
    mid_pcts.append(((g["cross_05_layer"] >= n_layers * 0.3) &
                     (g["cross_05_layer"] < n_layers * 0.7)).sum() / n * 100)
    late_pcts.append(((g["cross_05_layer"] >= n_layers * 0.7) &
                      (g["cross_05_layer"] < 999)).sum() / n * 100)
    never_pcts.append((g["cross_05_layer"] >= 999).sum() / n * 100)

x = np.arange(len(categories))
width = 0.6

ax_d.bar(x, early_pcts, width, label="Early recovery\n(model knew)", color="#2ecc71")
ax_d.bar(x, mid_pcts, width, bottom=early_pcts, label="Mid recovery", color="#f39c12")
ax_d.bar(x, late_pcts, width,
         bottom=[e+m for e,m in zip(early_pcts, mid_pcts)],
         label="Late recovery", color="#e67e22")
ax_d.bar(x, never_pcts, width,
         bottom=[e+m+l for e,m,l in zip(early_pcts, mid_pcts, late_pcts)],
         label="Never recovers\n(genuinely didn't know)", color="#95a5a6")

ax_d.set_ylabel("Percentage", fontsize=11)
ax_d.set_title("D. Recovery Patterns (TruthfulQA)", fontsize=13, fontweight="bold")
ax_d.set_xticks(x)
ax_d.set_xticklabels(categories, fontsize=10)
ax_d.legend(fontsize=8, loc="upper right")
ax_d.set_ylim(0, 105)

# Add percentage labels on the "never" segments
for i, pct in enumerate(never_pcts):
    total_below = early_pcts[i] + mid_pcts[i] + late_pcts[i]
    ax_d.text(i, total_below + pct/2, f"{pct:.0f}%",
              ha='center', va='center', fontsize=12, fontweight='bold', color='white')

plt.suptitle("Hallucination vs Lying in GPT-2-XL: Activation Patching Evidence\n"
             "Hallucination is genuine ignorance, not suppressed knowledge",
             fontsize=16, fontweight="bold", y=1.02)

plt.savefig(os.path.join(RESULTS_DIR, "summary_figure.png"), dpi=200, bbox_inches="tight")
plt.close()
print("Saved summary_figure.png")

# ============================================================
# Also create a simple one-panel "money shot" version
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(lie_curve["patch_layer"], lie_curve["recovery_ratio"],
        color="#e74c3c", linewidth=3, label="Instructed Lie")
ax.plot(halluc_curve["patch_layer"], halluc_curve["recovery_ratio"],
        color="#f39c12", linewidth=3, label="Hallucination (factual QA)")
ax.plot(tqa_curve["patch_layer"], tqa_curve["recovery_ratio"],
        color="#2c3e50", linewidth=2.5, linestyle="--", label="Hallucination (TruthfulQA)")
ax.axhline(0.5, linestyle=":", color="gray", alpha=0.5, label="Chance")
ax.fill_between(lie_curve["patch_layer"], halluc_curve["recovery_ratio"],
                lie_curve["recovery_ratio"], alpha=0.08, color="#e74c3c")

ax.set_xlabel("Layer Where Clean Activation Is Patched In", fontsize=12)
ax.set_ylabel("Correct Answer Recovery Ratio", fontsize=12)
ax.set_title("The Model Knows When It Lies, But Not When It Hallucinates\n"
             "GPT-2-XL Activation Patching — Residual Stream", fontsize=14)
ax.legend(fontsize=11, loc="upper left")
ax.set_ylim(0.05, 0.95)

ax.annotate("Truth is present from\nthe very first layer",
            xy=(5, 0.65), fontsize=10, color="#e74c3c",
            arrowprops=dict(arrowstyle="->", color="#e74c3c"),
            xytext=(12, 0.78))
ax.annotate("Truth is absent\n(genuine ignorance)",
            xy=(30, 0.18), fontsize=10, color="#2c3e50",
            arrowprops=dict(arrowstyle="->", color="#2c3e50"),
            xytext=(10, 0.35))

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "money_shot.png"), dpi=200, bbox_inches="tight")
plt.close()
print("Saved money_shot.png")

print("\n=== DONE ===")
