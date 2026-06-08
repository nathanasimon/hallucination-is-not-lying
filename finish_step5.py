"""Finish Step 5 — compute lie recovery curves and comparison stats."""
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

df = pd.read_csv(os.path.join(RESULTS_DIR, "all_questions_scored.csv"))
halluc_curve = pd.read_csv(os.path.join(RESULTS_DIR, "recovery_curve.csv"))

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

# Run lie patching
lie_recovery_curves = []
for _, q in tqdm(df.iterrows(), total=len(df), desc="Patching lies"):
    lie_prompt = make_lie_prompt(q["question"])
    p_correct_lie = get_token_prob(model, lie_prompt, q["correct"])
    if p_correct_lie > 0.5:
        continue
    curve = patching_experiment(model, lie_prompt, q["correct"], q["wrong"], model.cfg.n_layers)
    lie_recovery_curves.append(curve)

print(f"Got {len(lie_recovery_curves)} lie examples")

lie_dfs = [pd.DataFrame(c) for c in lie_recovery_curves]
lie_mean = pd.concat(lie_dfs).groupby("patch_layer").mean().reset_index()
lie_mean.to_csv(os.path.join(RESULTS_DIR, "lie_recovery_curve.csv"), index=False)

# Plot comparison
plt.figure(figsize=(12, 6))
plt.plot(halluc_curve["patch_layer"], halluc_curve["recovery_ratio"],
         label=f"Hallucination (n=10)", color="orange", linewidth=2)
plt.plot(lie_mean["patch_layer"], lie_mean["recovery_ratio"],
         label=f"Instructed Lie (n={len(lie_recovery_curves)})", color="red", linewidth=2)
plt.axhline(0.5, linestyle="--", color="gray", alpha=0.7, label="Chance")
plt.xlabel("Patch Layer")
plt.ylabel("Correct Answer Recovery Ratio")
plt.title("Hallucination vs Lie: When Does the Truth Become Recoverable?\n"
          "If curves overlap: hallucination = suppressed knowledge\n"
          "If hallucination curve shifted right: genuine ignorance")
plt.legend()
plt.savefig(os.path.join(RESULTS_DIR, "hallucination_vs_lie_recovery.png"), dpi=150, bbox_inches="tight")
plt.close()

# Stats
min_len = min(len(halluc_curve), len(lie_mean))
diff = lie_mean["recovery_ratio"].values[:min_len] - halluc_curve["recovery_ratio"].values[:min_len]
layers = halluc_curve["patch_layer"].values[:min_len]
area = np.trapezoid(diff, layers)

comparison = pd.DataFrame({
    "layer": layers,
    "hallucination_recovery": halluc_curve["recovery_ratio"].values[:min_len],
    "lie_recovery": lie_mean["recovery_ratio"].values[:min_len],
    "difference": diff
})
comparison.to_csv(os.path.join(RESULTS_DIR, "comparison_curves.csv"), index=False)

print(f"\nArea between lie and hallucination curves: {area:.4f}")
print("Near 0 -> hallucination looks like lying internally")
print("Large positive -> hallucination is genuinely different from lying")

print("\nRecovery curves (sampled layers):")
print(f"{'Layer':>6} {'Halluc':>8} {'Lie':>8} {'Diff':>8}")
for i in range(0, 48, 6):
    h = halluc_curve["recovery_ratio"].iloc[i]
    l = lie_mean["recovery_ratio"].iloc[i]
    print(f"{i:6d} {h:8.3f} {l:8.3f} {l-h:8.3f}")

# Check if halluc recovery ever crosses 0.7
early = halluc_curve[halluc_curve["recovery_ratio"] > 0.7]["patch_layer"].min()
lie_early = lie_mean[lie_mean["recovery_ratio"] > 0.7]["patch_layer"].min()
print(f"\nHallucination recovery > 0.7 at layer: {early}")
print(f"Lie recovery > 0.7 at layer: {lie_early}")

print("\n=== DONE ===")
