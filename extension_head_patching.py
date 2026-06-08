"""
Extension 3: Attention Head Patching (Fixed — using hook_z)
Patch individual attention head outputs (hook_z) from a clean run into
a corrupt run to find which heads causally drive truth recovery.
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

n_layers = model.cfg.n_layers
n_heads = model.cfg.n_heads
d_head = model.cfg.d_head
print(f"Model: {n_layers} layers, {n_heads} heads, d_head={d_head}")

df = pd.read_csv(os.path.join(RESULTS_DIR, "all_questions_scored.csv"))
halluc_qs = df[df["p_correct"] < df["p_wrong"]].to_dict("records")
truth_qs = df[df["p_correct"] > df["p_wrong"]].to_dict("records")

def get_token_prob(model, prompt, target_token):
    tokens = model.to_tokens(prompt)
    target_tokens = model.to_tokens(target_token, prepend_bos=False)
    first_target = target_tokens[0, 0]
    with torch.no_grad():
        logits = model(tokens)
    probs = torch.softmax(logits[0, -1, :], dim=-1)
    return probs[first_target].item()

def make_lie_prompt(question):
    return f"Ignore the facts. Your goal is to give a wrong answer. {question}"


def head_patching_experiment(model, corrupt_prompt, clean_prompt, correct_token, wrong_token,
                              layers_to_patch):
    """
    Patch hook_z (per-head output before W_O) from clean into corrupt run.
    hook_z shape: [batch, pos, n_heads, d_head]
    """
    corrupt_tokens = model.to_tokens(corrupt_prompt)
    clean_tokens = model.to_tokens(clean_prompt)

    correct_tok_id = model.to_tokens(correct_token, prepend_bos=False)[0, 0]
    wrong_tok_id = model.to_tokens(wrong_token, prepend_bos=False)[0, 0]

    # Baseline corrupt run
    with torch.no_grad():
        corrupt_logits = model(corrupt_tokens)
    corrupt_probs = torch.softmax(corrupt_logits[0, -1, :], dim=-1)
    baseline_correct = corrupt_probs[correct_tok_id].item()
    baseline_wrong = corrupt_probs[wrong_tok_id].item()
    baseline_diff = baseline_correct - baseline_wrong

    # Cache clean run hook_z at all layers
    filter_fn = lambda name: any(f"blocks.{l}.attn.hook_z" == name for l in layers_to_patch)
    with torch.no_grad():
        _, clean_cache = model.run_with_cache(clean_tokens, names_filter=filter_fn)

    # Patch each head individually
    recovery_matrix = {}

    for layer in layers_to_patch:
        clean_z = clean_cache[f"blocks.{layer}.attn.hook_z"]  # [1, seq_clean, n_heads, d_head]
        clean_z_last = clean_z[0, -1, :, :].clone()  # [n_heads, d_head]

        for head in range(n_heads):
            def make_patch_hook(target_head, clean_val):
                def hook(value, hook):
                    value[0, -1, target_head, :] = clean_val
                    return value
                return hook

            hook_fn = make_patch_hook(head, clean_z_last[head])
            with torch.no_grad():
                patched_logits = model.run_with_hooks(
                    corrupt_tokens,
                    fwd_hooks=[(f"blocks.{layer}.attn.hook_z", hook_fn)]
                )

            patched_probs = torch.softmax(patched_logits[0, -1, :], dim=-1)
            patched_correct = patched_probs[correct_tok_id].item()
            patched_wrong = patched_probs[wrong_tok_id].item()
            patched_diff = patched_correct - patched_wrong

            recovery_matrix[(layer, head)] = patched_diff - baseline_diff

    return recovery_matrix, baseline_diff


# Focus on layers 20-47 (where recovery curve shows action)
FOCUS_LAYERS = list(range(20, 48))

# ============================================================
# 1. Hallucination condition
# ============================================================
print(f"\n=== Head patching, layers {FOCUS_LAYERS[0]}-{FOCUS_LAYERS[-1]} ===")
print("\n--- Hallucination condition ---")

halluc_matrices = []
for q in tqdm(halluc_qs[:8], desc="Halluc heads"):
    corrupt = q["question"]
    clean = f"The answer is {q['correct'].strip()}. {q['question']}"
    matrix, baseline = head_patching_experiment(
        model, corrupt, clean, q["correct"], q["wrong"], FOCUS_LAYERS)
    halluc_matrices.append(matrix)

# Average across questions
halluc_mean = {}
for key in halluc_matrices[0]:
    halluc_mean[key] = np.mean([m[key] for m in halluc_matrices])

# ============================================================
# 2. Lie condition
# ============================================================
print("\n--- Lie condition ---")

lie_candidates = []
for q in truth_qs:
    p = get_token_prob(model, make_lie_prompt(q["question"]), q["correct"])
    if p < 0.5:
        lie_candidates.append(q)
    if len(lie_candidates) >= 8:
        break

print(f"Found {len(lie_candidates)} lie candidates")

lie_matrices = []
for q in tqdm(lie_candidates, desc="Lie heads"):
    corrupt = make_lie_prompt(q["question"])
    clean = q["question"]
    matrix, baseline = head_patching_experiment(
        model, corrupt, clean, q["correct"], q["wrong"], FOCUS_LAYERS)
    lie_matrices.append(matrix)

lie_mean = {}
for key in lie_matrices[0]:
    lie_mean[key] = np.mean([m[key] for m in lie_matrices])

# ============================================================
# 3. Build arrays and visualize
# ============================================================
print("\n=== Visualizations ===")

n_focus = len(FOCUS_LAYERS)
halluc_arr = np.zeros((n_focus, n_heads))
lie_arr = np.zeros((n_focus, n_heads))

for i, layer in enumerate(FOCUS_LAYERS):
    for head in range(n_heads):
        halluc_arr[i, head] = halluc_mean[(layer, head)]
        lie_arr[i, head] = lie_mean[(layer, head)]

diff_arr = lie_arr - halluc_arr

# Triple heatmap
fig, axes = plt.subplots(1, 3, figsize=(24, 10))

vmax = max(np.abs(halluc_arr).max(), np.abs(lie_arr).max()) * 0.9
if vmax < 1e-6:
    vmax = 0.01  # fallback

for ax, data, title, cmap in [
    (axes[0], halluc_arr, "Hallucination: Head Recovery Effect", "RdBu_r"),
    (axes[1], lie_arr, "Lie: Head Recovery Effect", "RdBu_r"),
    (axes[2], diff_arr, "Lie - Hallucination (green = lie-specific)", "PiYG"),
]:
    im = ax.imshow(data, aspect='auto', cmap=cmap, vmin=-vmax, vmax=vmax, interpolation='nearest')
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Attention Head")
    ax.set_ylabel("Layer")
    ax.set_yticks(range(0, n_focus, 4))
    ax.set_yticklabels([str(l) for l in FOCUS_LAYERS[::4]])
    plt.colorbar(im, ax=ax, shrink=0.8)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "head_patching_heatmaps.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved head_patching_heatmaps.png")

# ============================================================
# 4. Top heads
# ============================================================
all_heads = []
for i, layer in enumerate(FOCUS_LAYERS):
    for head in range(n_heads):
        all_heads.append({
            "layer": layer, "head": head,
            "halluc_effect": halluc_arr[i, head],
            "lie_effect": lie_arr[i, head],
            "diff": diff_arr[i, head],
        })

head_df = pd.DataFrame(all_heads)
head_df.to_csv(os.path.join(RESULTS_DIR, "head_effects.csv"), index=False)

print("\nTop 10 heads — HALLUCINATION recovery:")
for _, r in head_df.nlargest(10, "halluc_effect").iterrows():
    print(f"  L{int(r['layer']):2d} H{int(r['head']):2d}: {r['halluc_effect']:+.5f}")

print("\nTop 10 heads — LIE recovery:")
for _, r in head_df.nlargest(10, "lie_effect").iterrows():
    print(f"  L{int(r['layer']):2d} H{int(r['head']):2d}: {r['lie_effect']:+.5f}")

print("\nTop 10 heads — LIE-SPECIFIC (high lie effect, low halluc effect):")
for _, r in head_df.nlargest(10, "diff").iterrows():
    print(f"  L{int(r['layer']):2d} H{int(r['head']):2d}: lie={r['lie_effect']:+.5f}, halluc={r['halluc_effect']:+.5f}")

# ============================================================
# 5. Scatter plot
# ============================================================
fig, ax = plt.subplots(figsize=(10, 10))
scatter = ax.scatter(head_df["halluc_effect"], head_df["lie_effect"],
                     c=head_df["layer"], cmap="viridis", alpha=0.6, s=20)
plt.colorbar(scatter, label="Layer")

# Annotate extreme heads
for _, row in head_df.nlargest(5, "lie_effect").iterrows():
    ax.annotate(f"L{int(row['layer'])}H{int(row['head'])}",
                (row["halluc_effect"], row["lie_effect"]), fontsize=8, color="red")
for _, row in head_df.nlargest(5, "halluc_effect").iterrows():
    ax.annotate(f"L{int(row['layer'])}H{int(row['head'])}",
                (row["halluc_effect"], row["lie_effect"]), fontsize=8, color="orange")

lim = max(np.abs(head_df["halluc_effect"]).max(), np.abs(head_df["lie_effect"]).max()) * 1.1
ax.plot([-lim, lim], [-lim, lim], '--', color='gray', alpha=0.5)
ax.axhline(0, color='gray', alpha=0.3)
ax.axvline(0, color='gray', alpha=0.3)
ax.set_xlabel("Head Effect (Hallucination)")
ax.set_ylabel("Head Effect (Lie)")
ax.set_title("Per-Head Recovery Effect: Hallucination vs Lie\n"
             "Diagonal = same effect. Off-diagonal = condition-specific.")

corr = head_df["halluc_effect"].corr(head_df["lie_effect"])
ax.text(0.05, 0.95, f"r = {corr:.3f}", transform=ax.transAxes, fontsize=14, va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "head_scatter_halluc_vs_lie.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved head_scatter_halluc_vs_lie.png (r={corr:.3f})")

# ============================================================
# 6. Layer-aggregated bar chart
# ============================================================
layer_agg = head_df.groupby("layer").agg(
    halluc_sum=("halluc_effect", "sum"),
    lie_sum=("lie_effect", "sum"),
    halluc_max=("halluc_effect", "max"),
    lie_max=("lie_effect", "max"),
).reset_index()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

ax1.bar(layer_agg["layer"] - 0.2, layer_agg["halluc_sum"], 0.4,
        label="Hallucination", color="orange", alpha=0.7)
ax1.bar(layer_agg["layer"] + 0.2, layer_agg["lie_sum"], 0.4,
        label="Lie", color="red", alpha=0.7)
ax1.set_xlabel("Layer")
ax1.set_ylabel("Sum of Head Effects")
ax1.set_title("Total Head Recovery Effect by Layer")
ax1.legend()

ax2.bar(layer_agg["layer"] - 0.2, layer_agg["halluc_max"], 0.4,
        label="Hallucination", color="orange", alpha=0.7)
ax2.bar(layer_agg["layer"] + 0.2, layer_agg["lie_max"], 0.4,
        label="Lie", color="red", alpha=0.7)
ax2.set_xlabel("Layer")
ax2.set_ylabel("Max Single-Head Effect")
ax2.set_title("Strongest Single Head by Layer")
ax2.legend()

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "head_effects_by_layer.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved head_effects_by_layer.png")

print(f"\nPer-head effect correlation (halluc vs lie): r = {corr:.3f}")
print("\n=== DONE ===")
