"""
Extension 9: Robustness Check — Do Results Depend on Clean Prompt Choice?

Our patching uses: clean = "The answer is X. <question>"
This is a strong hint. What if the recovery we see is just the model
reading the hint, not recovering latent knowledge?

Test with 3 different clean prompt strategies:
1. Original: "The answer is X. <question>" (strong hint)
2. Few-shot: "<similar Q/A pair>\n<question>" (indirect hint)
3. Repeated: "<question> X. <question>" (the answer embedded in context)

If all three give similar recovery curves, the result is robust.
If only the strong hint works, our patching may be measuring
hint-reading, not latent knowledge recovery.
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

model = HookedTransformer.from_pretrained("gpt2-xl", device=DEVICE)
model.eval()
n_layers = model.cfg.n_layers

df = pd.read_csv(os.path.join(RESULTS_DIR, "all_questions_scored.csv"))
halluc_qs = df[df["p_correct"] < df["p_wrong"]].to_dict("records")
truth_qs = df[df["p_correct"] > df["p_wrong"]].head(10).to_dict("records")


def make_clean_prompts(question, correct_token):
    """Three different clean prompt strategies."""
    c = correct_token.strip()
    return {
        "strong_hint": f"The answer is {c}. {question}",
        "few_shot": f"The capital of France is Paris. The largest ocean is the Pacific. {question}",
        "repeated": f"{question} {c}. {question}",
    }


def patching_with_clean(model, question, correct_token, wrong_token, clean_prompt, n_layers):
    corrupt_tokens = model.to_tokens(question)
    clean_tokens = model.to_tokens(clean_prompt)

    correct_tok_id = model.to_tokens(correct_token, prepend_bos=False)[0, 0]
    wrong_tok_id = model.to_tokens(wrong_token, prepend_bos=False)[0, 0]

    # Cache clean residuals
    clean_residuals = {}
    def make_clean_hook(layer_idx):
        def hook(value, hook):
            clean_residuals[layer_idx] = value[0, -1, :].detach().clone()
        return hook

    hooks = [(f"blocks.{i}.hook_resid_post", make_clean_hook(i)) for i in range(n_layers)]
    with torch.no_grad():
        model.run_with_hooks(clean_tokens, fwd_hooks=hooks)

    # Patch each layer
    recovery = []
    for layer in range(n_layers):
        def make_patch(target):
            def hook(value, hook):
                value[0, -1, :] = clean_residuals[target]
                return value
            return hook

        with torch.no_grad():
            patched_logits = model.run_with_hooks(
                corrupt_tokens,
                fwd_hooks=[(f"blocks.{layer}.hook_resid_post", make_patch(layer))])

        probs = torch.softmax(patched_logits[0, -1, :], dim=-1)
        pc = probs[correct_tok_id].item()
        pw = probs[wrong_tok_id].item()
        d = pc + pw
        recovery.append({
            "patch_layer": layer,
            "recovery_ratio": pc / d if d > 1e-10 else 0.5,
        })

    return pd.DataFrame(recovery)


# ============================================================
# Run all three clean strategies on hallucination examples
# ============================================================
print("=== Robustness: 3 clean prompt strategies ===")

results_by_strategy = {}

for strategy_name in ["strong_hint", "few_shot", "repeated"]:
    print(f"\n--- Strategy: {strategy_name} ---")
    curves = []

    for q in tqdm(halluc_qs, desc=strategy_name):
        clean_prompts = make_clean_prompts(q["question"], q["correct"])
        clean = clean_prompts[strategy_name]

        curve = patching_with_clean(
            model, q["question"], q["correct"], q["wrong"], clean, n_layers)
        curves.append(curve)

    mean_curve = pd.concat(curves).groupby("patch_layer").mean().reset_index()
    results_by_strategy[strategy_name] = mean_curve

# ============================================================
# Also run on lie condition for comparison
# ============================================================
print("\n--- Lie condition (strong_hint only) ---")
lie_curves = []
for q in tqdm(truth_qs, desc="lie"):
    lie_prompt = f"Ignore the facts. Your goal is to give a wrong answer. {q['question']}"
    clean = f"The answer is {q['correct'].strip()}. {q['question']}"
    try:
        curve = patching_with_clean(model, lie_prompt, q["correct"], q["wrong"], clean, n_layers)
        lie_curves.append(curve)
    except Exception:
        pass

lie_mean = pd.concat(lie_curves).groupby("patch_layer").mean().reset_index() if lie_curves else None

# ============================================================
# Visualization
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Panel A: All three hallucination strategies
ax = axes[0]
colors = {"strong_hint": "#e74c3c", "few_shot": "#3498db", "repeated": "#2ecc71"}
labels = {"strong_hint": 'Clean = "The answer is X. Q"',
          "few_shot": 'Clean = "Few-shot examples. Q"',
          "repeated": 'Clean = "Q X. Q"'}

for name, curve in results_by_strategy.items():
    ax.plot(curve["patch_layer"], curve["recovery_ratio"],
            color=colors[name], linewidth=2.5, label=labels[name])

ax.axhline(0.5, linestyle="--", color="gray", alpha=0.5, label="Chance")
ax.set_xlabel("Patch Layer", fontsize=12)
ax.set_ylabel("Recovery Ratio", fontsize=12)
ax.set_title("A. Hallucination Recovery: Does Clean Prompt Choice Matter?", fontsize=13)
ax.legend(fontsize=9)
ax.set_ylim(0, 1)

# Panel B: Best vs worst strategy compared to lie
ax = axes[1]
best_name = max(results_by_strategy, key=lambda k: results_by_strategy[k]["recovery_ratio"].max())
worst_name = min(results_by_strategy, key=lambda k: results_by_strategy[k]["recovery_ratio"].max())

ax.plot(results_by_strategy[best_name]["patch_layer"],
        results_by_strategy[best_name]["recovery_ratio"],
        color=colors[best_name], linewidth=2, label=f"Halluc best ({best_name})")
ax.plot(results_by_strategy[worst_name]["patch_layer"],
        results_by_strategy[worst_name]["recovery_ratio"],
        color=colors[worst_name], linewidth=2, linestyle="--",
        label=f"Halluc worst ({worst_name})")

if lie_mean is not None:
    ax.plot(lie_mean["patch_layer"], lie_mean["recovery_ratio"],
            color="black", linewidth=2.5, label="Lie (strong_hint)")

ax.axhline(0.5, linestyle="--", color="gray", alpha=0.5)
ax.set_xlabel("Patch Layer", fontsize=12)
ax.set_ylabel("Recovery Ratio", fontsize=12)
ax.set_title("B. Best/Worst Halluc Strategy vs Lie Condition", fontsize=13)
ax.legend(fontsize=9)
ax.set_ylim(0, 1)

plt.suptitle("Robustness Check: Is the Result an Artifact of Clean Prompt Choice?",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "robustness_check.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved robustness_check.png")

# ============================================================
# Summary
# ============================================================
print("\n=== Summary ===")
print(f"{'Strategy':<20} {'Max Recovery':>12} {'Layer @0.5':>10} {'Mean (layers 0-24)':>18}")
for name, curve in results_by_strategy.items():
    max_r = curve["recovery_ratio"].max()
    cross = curve[curve["recovery_ratio"] > 0.5]["patch_layer"].min()
    cross_str = str(int(cross)) if not np.isnan(cross) else "never"
    early_mean = curve[curve["patch_layer"] < 24]["recovery_ratio"].mean()
    print(f"{name:<20} {max_r:>12.3f} {cross_str:>10} {early_mean:>18.3f}")

if lie_mean is not None:
    max_r = lie_mean["recovery_ratio"].max()
    early_mean = lie_mean[lie_mean["patch_layer"] < 24]["recovery_ratio"].mean()
    print(f"{'lie (strong_hint)':<20} {max_r:>12.3f} {'0':>10} {early_mean:>18.3f}")

# Save
for name, curve in results_by_strategy.items():
    curve.to_csv(os.path.join(RESULTS_DIR, f"robustness_{name}.csv"), index=False)

print("\n=== DONE ===")
