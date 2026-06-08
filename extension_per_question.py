"""
Extension: Per-question analysis + entropy analysis.
Questions:
1. Do individual hallucination questions show heterogeneous recovery patterns?
2. Does output entropy predict early vs late recovery?
"""

import torch
import numpy as np
import pandas as pd
from transformer_lens import HookedTransformer
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

RESULTS_DIR = "/home/nathans/experiment"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {DEVICE}")
model = HookedTransformer.from_pretrained("gpt2-xl", device=DEVICE)
model.eval()

df = pd.read_csv(os.path.join(RESULTS_DIR, "all_questions_scored.csv"))
halluc_qs = df[df["p_correct"] < df["p_wrong"]].to_dict("records")

def get_token_prob(model, prompt, target_token):
    tokens = model.to_tokens(prompt)
    target_tokens = model.to_tokens(target_token, prepend_bos=False)
    first_target = target_tokens[0, 0]
    with torch.no_grad():
        logits = model(tokens)
    probs = torch.softmax(logits[0, -1, :], dim=-1)
    return probs[first_target].item()

def get_entropy(model, prompt):
    tokens = model.to_tokens(prompt)
    with torch.no_grad():
        logits = model(tokens)
    probs = torch.softmax(logits[0, -1, :], dim=-1)
    log_probs = torch.log(probs + 1e-10)
    entropy = -(probs * log_probs).sum().item()
    return entropy

def patching_experiment(model, question, correct_token, wrong_token, n_layers):
    halluc_prompt = question
    clean_prompt = f"The answer is {correct_token.strip()}. {question}"
    halluc_tokens = model.to_tokens(halluc_prompt)
    clean_tokens = model.to_tokens(clean_prompt)

    clean_residuals = {}
    def make_clean_hook(layer_idx):
        def hook(value, hook):
            clean_residuals[layer_idx] = value[0, -1, :].detach().clone()
        return hook

    clean_hooks = [(f"blocks.{i}.hook_resid_post", make_clean_hook(i)) for i in range(n_layers)]
    with torch.no_grad():
        model.run_with_hooks(clean_tokens, fwd_hooks=clean_hooks)

    correct_tok_id = model.to_tokens(correct_token, prepend_bos=False)[0, 0]
    wrong_tok_id = model.to_tokens(wrong_token, prepend_bos=False)[0, 0]

    recovery_by_layer = []
    for patch_layer in range(n_layers):
        def make_patch_hook(target_layer):
            def hook(value, hook):
                value[0, -1, :] = clean_residuals[target_layer]
                return value
            return hook
        patch_hooks = [(f"blocks.{patch_layer}.hook_resid_post", make_patch_hook(patch_layer))]
        with torch.no_grad():
            patched_logits = model.run_with_hooks(halluc_tokens, fwd_hooks=patch_hooks)
        probs = torch.softmax(patched_logits[0, -1, :], dim=-1)
        p_correct = probs[correct_tok_id].item()
        p_wrong = probs[wrong_tok_id].item()
        denom = p_correct + p_wrong
        recovery_by_layer.append({
            "patch_layer": patch_layer,
            "p_correct": p_correct,
            "p_wrong": p_wrong,
            "recovery_ratio": p_correct / denom if denom > 0 else 0.5
        })
    return recovery_by_layer


# ============================================================
# 1. Per-question recovery curves
# ============================================================
print("\n=== Per-question recovery curves ===")

per_q_results = []
fig, ax = plt.subplots(figsize=(14, 7))

for q in tqdm(halluc_qs, desc="Per-question patching"):
    curve = patching_experiment(model, q["question"], q["correct"], q["wrong"], model.cfg.n_layers)
    curve_df = pd.DataFrame(curve)

    entropy = get_entropy(model, q["question"])

    # Find earliest layer where recovery > 0.5
    cross_05 = curve_df[curve_df["recovery_ratio"] > 0.5]["patch_layer"].min()

    per_q_results.append({
        "question": q["question"],
        "correct": q["correct"],
        "wrong": q["wrong"],
        "p_correct": q["p_correct"],
        "p_wrong": q["p_wrong"],
        "entropy": entropy,
        "cross_05_layer": cross_05 if not np.isnan(cross_05) else 999,
        "max_recovery": curve_df["recovery_ratio"].max(),
        "mean_early_recovery": curve_df[curve_df["patch_layer"] < 16]["recovery_ratio"].mean(),
        "mean_late_recovery": curve_df[curve_df["patch_layer"] >= 32]["recovery_ratio"].mean(),
    })

    # Plot individual curve
    color = plt.cm.viridis(entropy / 12)  # normalize entropy for color
    ax.plot(curve_df["patch_layer"], curve_df["recovery_ratio"], alpha=0.5, linewidth=1.5,
            label=q["question"][:30] + "...")

ax.axhline(0.5, linestyle="--", color="gray", alpha=0.7)
ax.set_xlabel("Patch Layer")
ax.set_ylabel("Recovery Ratio")
ax.set_title("Per-Question Recovery Curves (Hallucination Condition)\nEach line = one question")
ax.legend(fontsize=7, loc="upper left", ncol=2)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "per_question_recovery.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved per_question_recovery.png")

per_q_df = pd.DataFrame(per_q_results)
per_q_df.to_csv(os.path.join(RESULTS_DIR, "per_question_analysis.csv"), index=False)

# ============================================================
# 2. Entropy analysis
# ============================================================
print("\n=== Entropy analysis ===")

# Compute entropy for ALL questions (both truth and hallucination)
all_entropy = []
for _, q in tqdm(df.iterrows(), total=len(df), desc="Computing entropy"):
    entropy = get_entropy(model, q["question"])
    all_entropy.append({
        "question": q["question"],
        "entropy": entropy,
        "p_correct": q["p_correct"],
        "p_wrong": q["p_wrong"],
        "is_hallucination": q["p_correct"] < q["p_wrong"]
    })

entropy_df = pd.DataFrame(all_entropy)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Entropy distribution by condition
ax = axes[0]
halluc_entropy = entropy_df[entropy_df["is_hallucination"]]["entropy"]
truth_entropy = entropy_df[~entropy_df["is_hallucination"]]["entropy"]
ax.hist(truth_entropy, alpha=0.6, label=f"Truth (n={len(truth_entropy)})", color="green", bins=15)
ax.hist(halluc_entropy, alpha=0.6, label=f"Hallucination (n={len(halluc_entropy)})", color="orange", bins=15)
ax.set_xlabel("Output Entropy (nats)")
ax.set_ylabel("Count")
ax.set_title("Output Entropy: Truth vs Hallucination")
ax.legend()

# Plot 2: Entropy vs recovery timing
ax = axes[1]
if len(per_q_df) > 2:
    ax.scatter(per_q_df["entropy"], per_q_df["cross_05_layer"],
               c="orange", s=80, edgecolors="black", zorder=5)
    for _, row in per_q_df.iterrows():
        if row["cross_05_layer"] < 999:
            ax.annotate(row["question"][:20], (row["entropy"], row["cross_05_layer"]),
                       fontsize=6, alpha=0.7)
    ax.set_xlabel("Output Entropy")
    ax.set_ylabel("Layer where recovery > 0.5")
    ax.set_title("Does Entropy Predict Recovery Timing?")
    # correlation
    valid = per_q_df[per_q_df["cross_05_layer"] < 999]
    if len(valid) > 2:
        corr = valid["entropy"].corr(valid["cross_05_layer"])
        ax.text(0.05, 0.95, f"r = {corr:.2f}", transform=ax.transAxes, fontsize=12, va="top")

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "entropy_analysis.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved entropy_analysis.png")

# ============================================================
# 3. Summary stats
# ============================================================
print("\n=== Per-question summary ===")
print(per_q_df[["question", "entropy", "cross_05_layer", "max_recovery",
                "mean_early_recovery", "mean_late_recovery"]].to_string(index=False))

print(f"\nMean entropy (halluc): {halluc_entropy.mean():.2f}")
print(f"Mean entropy (truth): {truth_entropy.mean():.2f}")
print(f"Entropy difference: {halluc_entropy.mean() - truth_entropy.mean():.2f}")

n_early = len(per_q_df[per_q_df["cross_05_layer"] < 24])
n_late = len(per_q_df[(per_q_df["cross_05_layer"] >= 24) & (per_q_df["cross_05_layer"] < 999)])
n_never = len(per_q_df[per_q_df["cross_05_layer"] >= 999])
print(f"\nRecovery patterns:")
print(f"  Early recovery (<50% through): {n_early}")
print(f"  Late recovery (>50% through): {n_late}")
print(f"  Never recovers: {n_never}")

print("\n=== DONE ===")
