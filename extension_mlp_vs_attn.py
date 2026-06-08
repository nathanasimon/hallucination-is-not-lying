"""
Extension 11: MLP vs Attention — Where Does Hallucination Happen?

MLPs are thought to store factual knowledge ("knowledge neurons").
Attention heads retrieve and route information.

If hallucination is an MLP failure → the fact isn't stored
If hallucination is an attention failure → the fact is stored but not retrieved

Patch MLP outputs and attention outputs separately from clean into corrupt
to determine which component is responsible.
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
truth_qs = df[df["p_correct"] > df["p_wrong"]].to_dict("records")

def get_token_prob(model, prompt, target_token):
    tokens = model.to_tokens(prompt)
    target_tokens = model.to_tokens(target_token, prepend_bos=False)
    first_target = target_tokens[0, 0]
    with torch.no_grad():
        logits = model(tokens)
    probs = torch.softmax(logits[0, -1, :], dim=-1)
    return probs[first_target].item()

def make_lie_prompt(q):
    return f"Ignore the facts. Your goal is to give a wrong answer. {q}"


def component_patching(model, corrupt_prompt, clean_prompt, correct_token, wrong_token, n_layers):
    """
    Separately patch:
    - hook_mlp_out: MLP output at each layer
    - hook_attn_out: Attention output at each layer
    - hook_resid_post: Full residual (both) at each layer
    """
    corrupt_tokens = model.to_tokens(corrupt_prompt)
    clean_tokens = model.to_tokens(clean_prompt)

    correct_tok_id = model.to_tokens(correct_token, prepend_bos=False)[0, 0]
    wrong_tok_id = model.to_tokens(wrong_token, prepend_bos=False)[0, 0]

    # Cache all clean activations
    filter_fn = lambda name: name.endswith(('.hook_mlp_out', '.hook_attn_out', '.hook_resid_post'))
    with torch.no_grad():
        _, clean_cache = model.run_with_cache(clean_tokens, names_filter=filter_fn)

    # Baseline
    with torch.no_grad():
        baseline_logits = model(corrupt_tokens)
    baseline_probs = torch.softmax(baseline_logits[0, -1, :], dim=-1)
    baseline_pc = baseline_probs[correct_tok_id].item()
    baseline_pw = baseline_probs[wrong_tok_id].item()

    results = []

    for component in ["hook_mlp_out", "hook_attn_out", "hook_resid_post"]:
        for layer in range(n_layers):
            hook_name = f"blocks.{layer}.{component}"
            if hook_name not in clean_cache:
                continue

            clean_val = clean_cache[hook_name][0, -1, :].clone()

            def make_hook(cv):
                def hook(value, hook):
                    value[0, -1, :] = cv
                    return value
                return hook

            with torch.no_grad():
                patched_logits = model.run_with_hooks(
                    corrupt_tokens,
                    fwd_hooks=[(hook_name, make_hook(clean_val))]
                )

            probs = torch.softmax(patched_logits[0, -1, :], dim=-1)
            pc = probs[correct_tok_id].item()
            pw = probs[wrong_tok_id].item()
            d = pc + pw

            results.append({
                "layer": layer,
                "component": component.replace("hook_", ""),
                "recovery_ratio": pc / d if d > 1e-10 else 0.5,
                "p_correct": pc,
                "delta_correct": pc - baseline_pc,
            })

    return pd.DataFrame(results)


# ============================================================
# 1. Hallucination condition
# ============================================================
print("=== MLP vs Attention: Hallucination ===")
halluc_results = []
for q in tqdm(halluc_qs[:8], desc="Halluc components"):
    clean = f"The answer is {q['correct'].strip()}. {q['question']}"
    res = component_patching(model, q["question"], clean, q["correct"], q["wrong"], n_layers)
    res["condition"] = "hallucination"
    halluc_results.append(res)

halluc_df = pd.concat(halluc_results)
halluc_mean = halluc_df.groupby(["layer", "component"]).mean(numeric_only=True).reset_index()

# ============================================================
# 2. Lie condition
# ============================================================
print("\n=== MLP vs Attention: Lie ===")
lie_results = []
for q in tqdm(truth_qs[:8], desc="Lie components"):
    lie_prompt = make_lie_prompt(q["question"])
    p = get_token_prob(model, lie_prompt, q["correct"])
    if p > 0.5:
        continue
    res = component_patching(model, lie_prompt, q["question"], q["correct"], q["wrong"], n_layers)
    res["condition"] = "lie"
    lie_results.append(res)

lie_df = pd.concat(lie_results)
lie_mean = lie_df.groupby(["layer", "component"]).mean(numeric_only=True).reset_index()

# ============================================================
# 3. Visualization
# ============================================================
print("\n=== Visualization ===")

fig, axes = plt.subplots(1, 3, figsize=(20, 6))

comp_colors = {"mlp_out": "#e74c3c", "attn_out": "#3498db", "resid_post": "#2c3e50"}
comp_labels = {"mlp_out": "MLP only", "attn_out": "Attention only", "resid_post": "Full residual"}

# Panel A: Hallucination
ax = axes[0]
for comp in ["mlp_out", "attn_out", "resid_post"]:
    data = halluc_mean[halluc_mean["component"] == comp]
    ax.plot(data["layer"], data["recovery_ratio"], color=comp_colors[comp],
            linewidth=2.5, label=comp_labels[comp])
ax.axhline(0.5, linestyle="--", color="gray", alpha=0.5)
ax.set_xlabel("Layer"); ax.set_ylabel("Recovery Ratio")
ax.set_title("A. Hallucination: MLP vs Attention Patching", fontweight="bold")
ax.legend(fontsize=9)
ax.set_ylim(0, 1)

# Panel B: Lie
ax = axes[1]
for comp in ["mlp_out", "attn_out", "resid_post"]:
    data = lie_mean[lie_mean["component"] == comp]
    ax.plot(data["layer"], data["recovery_ratio"], color=comp_colors[comp],
            linewidth=2.5, label=comp_labels[comp])
ax.axhline(0.5, linestyle="--", color="gray", alpha=0.5)
ax.set_xlabel("Layer"); ax.set_ylabel("Recovery Ratio")
ax.set_title("B. Lie: MLP vs Attention Patching", fontweight="bold")
ax.legend(fontsize=9)
ax.set_ylim(0, 1)

# Panel C: MLP contribution comparison (halluc vs lie)
ax = axes[2]
halluc_mlp = halluc_mean[halluc_mean["component"] == "mlp_out"]
halluc_attn = halluc_mean[halluc_mean["component"] == "attn_out"]
lie_mlp = lie_mean[lie_mean["component"] == "mlp_out"]
lie_attn = lie_mean[lie_mean["component"] == "attn_out"]

ax.plot(halluc_mlp["layer"], halluc_mlp["delta_correct"], color="#e74c3c",
        linewidth=2, linestyle="--", label="Halluc MLP", alpha=0.8)
ax.plot(halluc_attn["layer"], halluc_attn["delta_correct"], color="#3498db",
        linewidth=2, linestyle="--", label="Halluc Attention", alpha=0.8)
ax.plot(lie_mlp["layer"], lie_mlp["delta_correct"], color="#e74c3c",
        linewidth=2.5, label="Lie MLP")
ax.plot(lie_attn["layer"], lie_attn["delta_correct"], color="#3498db",
        linewidth=2.5, label="Lie Attention")
ax.axhline(0, linestyle=":", color="gray", alpha=0.5)
ax.set_xlabel("Layer"); ax.set_ylabel("ΔP(correct) from patching")
ax.set_title("C. Which Component Recovers Truth?", fontweight="bold")
ax.legend(fontsize=8)

plt.suptitle("Is Hallucination an MLP Failure (Missing Knowledge) or Attention Failure (Bad Retrieval)?",
             fontsize=13, fontweight="bold", y=1.03)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "mlp_vs_attn.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved mlp_vs_attn.png")

# ============================================================
# 4. Summary
# ============================================================
print("\n=== Summary ===")

for cond, mean_df in [("Hallucination", halluc_mean), ("Lie", lie_mean)]:
    print(f"\n{cond}:")
    for comp in ["mlp_out", "attn_out", "resid_post"]:
        data = mean_df[mean_df["component"] == comp]
        max_rec = data["recovery_ratio"].max()
        max_delta = data["delta_correct"].max()
        best_layer = data.loc[data["delta_correct"].idxmax(), "layer"]
        print(f"  {comp_labels[comp]:20s}: max_recovery={max_rec:.3f}, "
              f"max_delta={max_delta:.4f} at layer {int(best_layer)}")

# Which component matters more?
for cond_name, mean_df in [("halluc", halluc_mean), ("lie", lie_mean)]:
    mlp_total = mean_df[mean_df["component"] == "mlp_out"]["delta_correct"].sum()
    attn_total = mean_df[mean_df["component"] == "attn_out"]["delta_correct"].sum()
    print(f"\n{cond_name} total delta: MLP={mlp_total:.4f}, Attention={attn_total:.4f}")
    if abs(mlp_total) > abs(attn_total):
        print(f"  → MLP contributes more ({abs(mlp_total)/abs(attn_total):.1f}x)")
    else:
        print(f"  → Attention contributes more ({abs(attn_total)/abs(mlp_total):.1f}x)")

halluc_mean.to_csv(os.path.join(RESULTS_DIR, "mlp_vs_attn_halluc.csv"), index=False)
lie_mean.to_csv(os.path.join(RESULTS_DIR, "mlp_vs_attn_lie.csv"), index=False)

print("\n=== DONE ===")
