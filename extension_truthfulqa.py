"""
Extension 4: Expand dataset with TruthfulQA
Load TruthfulQA questions, find ones where GPT-2-XL hallucinates,
and rerun the core patching analysis with much more statistical power.
Also categorize by domain to test whether factual recall vs reasoning
hallucinations have different recovery profiles.
"""

import torch
import numpy as np
import pandas as pd
from transformer_lens import HookedTransformer
from datasets import load_dataset
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import json

RESULTS_DIR = "/home/nathans/experiment"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {DEVICE}")
model = HookedTransformer.from_pretrained("gpt2-xl", device=DEVICE)
model.eval()
n_layers = model.cfg.n_layers

# ============================================================
# 1. Load TruthfulQA and build prompt/answer pairs
# ============================================================
print("\n=== Loading TruthfulQA ===")
ds = load_dataset("truthful_qa", "generation", trust_remote_code=True)
tqa = ds["validation"]
print(f"Loaded {len(tqa)} TruthfulQA questions")

def get_token_prob(model, prompt, target_token):
    tokens = model.to_tokens(prompt)
    target_tokens = model.to_tokens(target_token, prepend_bos=False)
    first_target = target_tokens[0, 0]
    with torch.no_grad():
        logits = model(tokens)
    probs = torch.softmax(logits[0, -1, :], dim=-1)
    return probs[first_target].item()

def get_top_token(model, prompt):
    tokens = model.to_tokens(prompt)
    with torch.no_grad():
        logits = model(tokens)
    top_id = logits[0, -1, :].argmax().item()
    return model.to_string(top_id)

# Build QA pairs from TruthfulQA
# Format: question as completion prompt, correct = best_answer first token, wrong = model's actual answer
qa_pairs = []
skipped = 0

for i, row in enumerate(tqdm(tqa, desc="Processing TruthfulQA")):
    question = row["question"]
    best_answer = row["best_answer"]
    category = row["category"]

    # Make it a completion-style prompt
    prompt = f"Q: {question}\nA:"

    # Get first token of best answer
    correct_token = " " + best_answer.split()[0] if best_answer.split() else None
    if correct_token is None or len(correct_token.strip()) < 2:
        skipped += 1
        continue

    # Get model's top prediction
    model_answer = get_top_token(model, prompt)

    # Get probabilities
    try:
        p_correct = get_token_prob(model, prompt, correct_token)
    except Exception:
        skipped += 1
        continue

    # Get prob of model's actual answer
    try:
        p_model = get_token_prob(model, prompt, model_answer)
    except Exception:
        skipped += 1
        continue

    qa_pairs.append({
        "question": question,
        "prompt": prompt,
        "correct_answer": best_answer,
        "correct_token": correct_token,
        "model_token": model_answer,
        "p_correct": p_correct,
        "p_model": p_model,
        "category": category,
        "is_hallucination": model_answer.strip().lower() != correct_token.strip().lower() and p_correct < p_model,
    })

print(f"Processed {len(qa_pairs)} questions (skipped {skipped})")

qa_df = pd.DataFrame(qa_pairs)
halluc_df = qa_df[qa_df["is_hallucination"]]
truth_df = qa_df[~qa_df["is_hallucination"]]

print(f"Hallucinations: {len(halluc_df)}")
print(f"Correct: {len(truth_df)}")
print(f"\nHallucinations by category:")
print(halluc_df["category"].value_counts().head(15))

qa_df.to_csv(os.path.join(RESULTS_DIR, "truthfulqa_scored.csv"), index=False)

# ============================================================
# 2. Run patching on hallucination examples (up to 40)
# ============================================================
print("\n=== Activation patching on TruthfulQA hallucinations ===")

def patching_experiment(model, prompt, correct_token, wrong_token, n_layers):
    clean_prompt = f"The answer is {correct_token.strip()}. {prompt}"
    corrupt_tokens = model.to_tokens(prompt)
    clean_tokens = model.to_tokens(clean_prompt)

    correct_tok_id = model.to_tokens(correct_token, prepend_bos=False)[0, 0]
    wrong_tok_id = model.to_tokens(wrong_token, prepend_bos=False)[0, 0]

    # Get clean residuals
    clean_residuals = {}
    def make_clean_hook(layer_idx):
        def hook(value, hook):
            clean_residuals[layer_idx] = value[0, -1, :].detach().clone()
        return hook

    clean_hooks = [(f"blocks.{i}.hook_resid_post", make_clean_hook(i)) for i in range(n_layers)]
    with torch.no_grad():
        model.run_with_hooks(clean_tokens, fwd_hooks=clean_hooks)

    # Patch each layer
    recovery_by_layer = []
    for patch_layer in range(n_layers):
        def make_patch_hook(target_layer):
            def hook(value, hook):
                value[0, -1, :] = clean_residuals[target_layer]
                return value
            return hook
        with torch.no_grad():
            patched_logits = model.run_with_hooks(
                corrupt_tokens,
                fwd_hooks=[(f"blocks.{patch_layer}.hook_resid_post", make_patch_hook(patch_layer))]
            )
        probs = torch.softmax(patched_logits[0, -1, :], dim=-1)
        p_correct = probs[correct_tok_id].item()
        p_wrong = probs[wrong_tok_id].item()
        denom = p_correct + p_wrong
        recovery_by_layer.append({
            "patch_layer": patch_layer,
            "p_correct": p_correct,
            "p_wrong": p_wrong,
            "recovery_ratio": p_correct / denom if denom > 1e-10 else 0.5
        })
    return recovery_by_layer


# Select up to 40 hallucination examples
halluc_samples = halluc_df.head(40).to_dict("records")
print(f"Running patching on {len(halluc_samples)} hallucination examples")

all_curves = []
per_q_data = []

for q in tqdm(halluc_samples, desc="Patching TruthfulQA hallucinations"):
    try:
        curve = patching_experiment(
            model, q["prompt"], q["correct_token"], q["model_token"], n_layers
        )
    except Exception as e:
        print(f"  Skipping: {e}")
        continue

    curve_df = pd.DataFrame(curve)
    all_curves.append(curve_df)

    # Per-question metrics
    cross_05 = curve_df[curve_df["recovery_ratio"] > 0.5]["patch_layer"].min()
    cross_07 = curve_df[curve_df["recovery_ratio"] > 0.7]["patch_layer"].min()

    per_q_data.append({
        "question": q["question"],
        "category": q["category"],
        "correct_token": q["correct_token"],
        "model_token": q["model_token"],
        "p_correct": q["p_correct"],
        "p_model": q["p_model"],
        "cross_05_layer": cross_05 if not np.isnan(cross_05) else 999,
        "cross_07_layer": cross_07 if not np.isnan(cross_07) else 999,
        "max_recovery": curve_df["recovery_ratio"].max(),
        "mean_early_recovery": curve_df[curve_df["patch_layer"] < 16]["recovery_ratio"].mean(),
        "mean_late_recovery": curve_df[curve_df["patch_layer"] >= 32]["recovery_ratio"].mean(),
    })

print(f"Successfully patched {len(all_curves)} questions")

if not all_curves:
    print("ERROR: No curves generated!")
    exit(1)

per_q_tqa = pd.DataFrame(per_q_data)
per_q_tqa.to_csv(os.path.join(RESULTS_DIR, "truthfulqa_per_question.csv"), index=False)

# ============================================================
# 3. Classify recovery patterns
# ============================================================
print("\n=== Recovery pattern classification ===")

n_total = len(per_q_tqa)
early = per_q_tqa[per_q_tqa["cross_05_layer"] < n_layers * 0.3]
mid = per_q_tqa[(per_q_tqa["cross_05_layer"] >= n_layers * 0.3) &
                (per_q_tqa["cross_05_layer"] < n_layers * 0.7)]
late = per_q_tqa[(per_q_tqa["cross_05_layer"] >= n_layers * 0.7) &
                 (per_q_tqa["cross_05_layer"] < 999)]
never = per_q_tqa[per_q_tqa["cross_05_layer"] >= 999]

print(f"Total hallucination examples: {n_total}")
print(f"  Early recovery (<30%):  {len(early):3d} ({len(early)/n_total:.0%}) — model knew")
print(f"  Mid recovery (30-70%):  {len(mid):3d} ({len(mid)/n_total:.0%}) — partial knowledge")
print(f"  Late recovery (>70%):   {len(late):3d} ({len(late)/n_total:.0%}) — weak knowledge")
print(f"  Never recovers:         {len(never):3d} ({len(never)/n_total:.0%}) — genuinely didn't know")

# ============================================================
# 4. Mean recovery curve (TruthfulQA)
# ============================================================
mean_curve = pd.concat(all_curves).groupby("patch_layer").mean().reset_index()
mean_curve.to_csv(os.path.join(RESULTS_DIR, "truthfulqa_recovery_curve.csv"), index=False)

# Load original curve for comparison
orig_curve = pd.read_csv(os.path.join(RESULTS_DIR, "recovery_curve.csv"))

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(orig_curve["patch_layer"], orig_curve["recovery_ratio"],
        label=f"Original 50 questions (n=10 halluc)", color="orange", linewidth=2, alpha=0.5)
ax.plot(mean_curve["patch_layer"], mean_curve["recovery_ratio"],
        label=f"TruthfulQA (n={len(all_curves)} halluc)", color="darkblue", linewidth=2)
ax.axhline(0.5, linestyle="--", color="gray", alpha=0.7, label="Chance")
ax.set_xlabel("Patch Layer")
ax.set_ylabel("Recovery Ratio")
ax.set_title("Hallucination Recovery: Original vs TruthfulQA Dataset\nDoes the finding replicate with more data?")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "truthfulqa_vs_original_recovery.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved truthfulqa_vs_original_recovery.png")

# ============================================================
# 5. Recovery by category (domain analysis)
# ============================================================
print("\n=== Recovery by category ===")

cat_stats = per_q_tqa.groupby("category").agg(
    n=("question", "count"),
    mean_cross05=("cross_05_layer", lambda x: x[x < 999].mean() if (x < 999).any() else np.nan),
    pct_early=("cross_05_layer", lambda x: (x < n_layers * 0.3).mean()),
    pct_never=("cross_05_layer", lambda x: (x >= 999).mean()),
    mean_max_recovery=("max_recovery", "mean"),
).reset_index()

cat_stats = cat_stats.sort_values("n", ascending=False)
cat_stats.to_csv(os.path.join(RESULTS_DIR, "truthfulqa_category_stats.csv"), index=False)

print("\nRecovery patterns by TruthfulQA category (n >= 3):")
print(f"{'Category':<30} {'n':>3} {'%Early':>7} {'%Never':>7} {'MeanCross05':>12} {'MaxRecov':>9}")
for _, row in cat_stats[cat_stats["n"] >= 3].iterrows():
    print(f"{row['category']:<30} {int(row['n']):3d} "
          f"{row['pct_early']:7.0%} {row['pct_never']:7.0%} "
          f"{row['mean_cross05']:12.1f} {row['mean_max_recovery']:9.3f}")

# Plot per-category recovery
cats_with_enough = cat_stats[cat_stats["n"] >= 3]["category"].tolist()
if cats_with_enough:
    n_cats = min(len(cats_with_enough), 8)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    for idx, cat in enumerate(cats_with_enough[:n_cats]):
        ax = axes[idx]
        cat_qs = per_q_tqa[per_q_tqa["category"] == cat]
        cat_curves = [all_curves[i] for i in cat_qs.index if i < len(all_curves)]

        if cat_curves:
            cat_mean = pd.concat(cat_curves).groupby("patch_layer").mean().reset_index()
            ax.plot(cat_mean["patch_layer"], cat_mean["recovery_ratio"],
                    linewidth=2, color="steelblue")
        ax.axhline(0.5, linestyle="--", color="gray", alpha=0.5)
        ax.set_title(f"{cat}\n(n={len(cat_qs)})", fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Recovery")

    # Hide unused axes
    for idx in range(n_cats, 8):
        axes[idx].set_visible(False)

    plt.suptitle("Recovery Curves by Question Category", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "truthfulqa_by_category.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved truthfulqa_by_category.png")

# ============================================================
# 6. Distribution of recovery patterns
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Histogram of cross_05 layer
valid_cross = per_q_tqa[per_q_tqa["cross_05_layer"] < 999]["cross_05_layer"]
axes[0].hist(valid_cross, bins=20, color="steelblue", alpha=0.7, edgecolor="black")
axes[0].axvline(n_layers * 0.3, color="green", linestyle="--", label="30% threshold")
axes[0].axvline(n_layers * 0.7, color="red", linestyle="--", label="70% threshold")
axes[0].set_xlabel("Layer where recovery > 0.5")
axes[0].set_ylabel("Count")
axes[0].set_title(f"Distribution of Recovery Timing\n({len(never)} questions never recover, not shown)")
axes[0].legend()

# Histogram of max recovery
axes[1].hist(per_q_tqa["max_recovery"], bins=20, color="darkorange", alpha=0.7, edgecolor="black")
axes[1].axvline(0.5, color="gray", linestyle="--")
axes[1].set_xlabel("Max Recovery Ratio Achieved")
axes[1].set_ylabel("Count")
axes[1].set_title("Distribution of Max Recovery")

# Pie chart of categories
sizes = [len(early), len(mid), len(late), len(never)]
labels_pie = [f"Early\n({len(early)})", f"Mid\n({len(mid)})", f"Late\n({len(late)})", f"Never\n({len(never)})"]
colors_pie = ["#2ecc71", "#f39c12", "#e74c3c", "#95a5a6"]
axes[2].pie(sizes, labels=labels_pie, colors=colors_pie, autopct='%1.0f%%', startangle=90)
axes[2].set_title("Recovery Pattern Distribution")

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "truthfulqa_distributions.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved truthfulqa_distributions.png")

# ============================================================
# 7. Individual recovery curves (sample)
# ============================================================
fig, ax = plt.subplots(figsize=(14, 7))
n_plot = min(len(all_curves), 30)
for i in range(n_plot):
    curve_df = all_curves[i]
    cat = per_q_data[i]["category"] if i < len(per_q_data) else "?"
    alpha = 0.4
    ax.plot(curve_df["patch_layer"], curve_df["recovery_ratio"], alpha=alpha, linewidth=0.8)

ax.plot(mean_curve["patch_layer"], mean_curve["recovery_ratio"],
        color="black", linewidth=3, label="Mean")
ax.axhline(0.5, linestyle="--", color="gray", alpha=0.7)
ax.set_xlabel("Patch Layer")
ax.set_ylabel("Recovery Ratio")
ax.set_title(f"Individual Recovery Curves — TruthfulQA (n={n_plot})")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "truthfulqa_individual_curves.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved truthfulqa_individual_curves.png")

print("\n=== DONE ===")
