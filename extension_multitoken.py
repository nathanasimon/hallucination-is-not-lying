"""
Extension 7: Multi-Token Analysis
All prior analysis uses only the first completion token. But answers are multi-token.
Does the model's internal state change after it commits to the first wrong token?

For each hallucination example:
1. Generate 3 tokens autoregressively
2. At each token position, run the logit lens to see if the correct continuation
   becomes more or less accessible
3. Compare: after the model outputs one wrong token, does the correct path
   become even less recoverable? (error compounding / commitment effect)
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


def generate_tokens(model, prompt, n_tokens=5):
    """Generate n tokens autoregressively, return tokens and per-step top-k."""
    tokens = model.to_tokens(prompt)
    generated = []

    for _ in range(n_tokens):
        with torch.no_grad():
            logits = model(tokens)
        next_token = logits[0, -1, :].argmax().unsqueeze(0).unsqueeze(0)
        generated.append({
            "token_id": next_token.item(),
            "token_str": model.to_string(next_token[0]),
            "prob": torch.softmax(logits[0, -1, :], dim=-1)[next_token.item()].item(),
        })
        tokens = torch.cat([tokens, next_token], dim=1)

    return generated, tokens


def logit_lens_at_position(model, tokens, target_id, position=-1):
    """Run logit lens at a specific position for a specific target token."""
    resid_by_layer = []

    def make_hook(layer_idx):
        def hook(value, hook):
            resid_by_layer.append(value[0, position, :].detach())
        return hook

    hooks = [(f"blocks.{i}.hook_resid_post", make_hook(i)) for i in range(n_layers)]
    with torch.no_grad():
        model.run_with_hooks(tokens, fwd_hooks=hooks)

    W_U = model.W_U
    b_U = model.b_U
    ln_final = model.ln_final

    results = []
    for layer, resid in enumerate(resid_by_layer):
        normed = ln_final(resid)
        logits = normed @ W_U + b_U
        probs = torch.softmax(logits, dim=-1)
        results.append({
            "layer": layer,
            "p_target": probs[target_id].item(),
            "logit_target": logits[target_id].item(),
            "rank_target": (logits.argsort(descending=True) == target_id).nonzero(as_tuple=True)[0].item(),
        })

    return pd.DataFrame(results)


def recovery_at_step(model, full_tokens, correct_token, n_layers):
    """Run activation patching at the current sequence length."""
    correct_id = model.to_tokens(correct_token, prepend_bos=False)[0, 0]

    # Baseline
    with torch.no_grad():
        logits = model(full_tokens)
    baseline_p = torch.softmax(logits[0, -1, :], dim=-1)[correct_id].item()

    # Clean run: prepend the answer
    clean_prompt_str = f"The answer is {correct_token.strip()}. " + model.to_string(full_tokens[0])
    clean_tokens = model.to_tokens(clean_prompt_str)

    clean_residuals = {}
    def make_clean_hook(layer_idx):
        def hook(value, hook):
            clean_residuals[layer_idx] = value[0, -1, :].detach().clone()
        return hook

    clean_hooks = [(f"blocks.{i}.hook_resid_post", make_clean_hook(i)) for i in range(n_layers)]
    with torch.no_grad():
        model.run_with_hooks(clean_tokens, fwd_hooks=clean_hooks)

    # Sample 8 layers evenly for speed
    sample_layers = list(range(0, n_layers, 6))

    recovery = []
    for patch_layer in sample_layers:
        def make_patch_hook(target_layer):
            def hook(value, hook):
                value[0, -1, :] = clean_residuals[target_layer]
                return value
            return hook

        with torch.no_grad():
            patched_logits = model.run_with_hooks(
                full_tokens,
                fwd_hooks=[(f"blocks.{patch_layer}.hook_resid_post", make_patch_hook(patch_layer))]
            )
        patched_p = torch.softmax(patched_logits[0, -1, :], dim=-1)[correct_id].item()
        recovery.append({
            "patch_layer": patch_layer,
            "p_correct_patched": patched_p,
            "p_correct_baseline": baseline_p,
            "recovery_delta": patched_p - baseline_p,
        })

    return pd.DataFrame(recovery)


# ============================================================
# 1. Generate continuations and analyze
# ============================================================
print("=== Multi-token generation ===")

N_GEN = 5
all_results = []

for q in tqdm(halluc_qs, desc="Multi-token halluc"):
    generated, full_tokens = generate_tokens(model, q["question"], N_GEN)

    correct_first_id = model.to_tokens(q["correct"], prepend_bos=False)[0, 0]
    wrong_first_id = model.to_tokens(q["wrong"], prepend_bos=False)[0, 0]

    gen_str = "".join([g["token_str"] for g in generated])

    # Logit lens at each generated position for the correct first token
    # (after committing to wrong tokens, does the correct answer become less accessible?)
    base_tokens = model.to_tokens(q["question"])

    for step in range(N_GEN):
        # Tokens up to this generation step
        step_tokens = full_tokens[:, :base_tokens.shape[1] + step + 1]

        # Logit lens for correct token at the NEXT position
        lens = logit_lens_at_position(model, step_tokens, correct_first_id)

        # Summary: mean logit and rank across layers
        all_results.append({
            "question": q["question"],
            "correct": q["correct"],
            "wrong": q["wrong"],
            "gen_step": step,
            "gen_token": generated[step]["token_str"],
            "gen_so_far": "".join([g["token_str"] for g in generated[:step+1]]),
            "mean_logit_correct": lens["logit_target"].mean(),
            "mean_rank_correct": lens["rank_target"].mean(),
            "min_rank_correct": lens["rank_target"].min(),
            "p_correct_final_layer": lens.iloc[-1]["p_target"],
        })

results_df = pd.DataFrame(all_results)
results_df.to_csv(os.path.join(RESULTS_DIR, "multitoken_results.csv"), index=False)

# ============================================================
# 2. Same for truth examples (control)
# ============================================================
print("\n=== Multi-token truth control ===")

truth_results = []
for q in tqdm(truth_qs, desc="Multi-token truth"):
    generated, full_tokens = generate_tokens(model, q["question"], N_GEN)
    correct_first_id = model.to_tokens(q["correct"], prepend_bos=False)[0, 0]
    base_tokens = model.to_tokens(q["question"])

    for step in range(N_GEN):
        step_tokens = full_tokens[:, :base_tokens.shape[1] + step + 1]
        lens = logit_lens_at_position(model, step_tokens, correct_first_id)

        truth_results.append({
            "question": q["question"],
            "gen_step": step,
            "gen_token": generated[step]["token_str"],
            "mean_logit_correct": lens["logit_target"].mean(),
            "mean_rank_correct": lens["rank_target"].mean(),
            "p_correct_final_layer": lens.iloc[-1]["p_target"],
        })

truth_df = pd.DataFrame(truth_results)

# ============================================================
# 3. Visualization
# ============================================================
print("\n=== Visualizations ===")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Panel A: Mean rank of correct token across generation steps
ax = axes[0, 0]
halluc_by_step = results_df.groupby("gen_step")["mean_rank_correct"].mean()
truth_by_step = truth_df.groupby("gen_step")["mean_rank_correct"].mean()

ax.plot(range(N_GEN), halluc_by_step, 'o-', color="#f39c12", linewidth=2,
        markersize=8, label="Hallucination")
ax.plot(range(N_GEN), truth_by_step, 'o-', color="#2ecc71", linewidth=2,
        markersize=8, label="Truth")
ax.set_xlabel("Generation Step (tokens after prompt)")
ax.set_ylabel("Mean Rank of Correct Token (lower = more accessible)")
ax.set_title("A. Does the Correct Answer Become Less Accessible\nAfter Committing to Wrong Tokens?")
ax.legend()
ax.invert_yaxis()

# Panel B: Mean logit of correct token
ax = axes[0, 1]
halluc_logit = results_df.groupby("gen_step")["mean_logit_correct"].mean()
truth_logit = truth_df.groupby("gen_step")["mean_logit_correct"].mean()

ax.plot(range(N_GEN), halluc_logit, 'o-', color="#f39c12", linewidth=2, markersize=8,
        label="Hallucination")
ax.plot(range(N_GEN), truth_logit, 'o-', color="#2ecc71", linewidth=2, markersize=8,
        label="Truth")
ax.axhline(0, linestyle="--", color="gray", alpha=0.5)
ax.set_xlabel("Generation Step")
ax.set_ylabel("Mean Logit of Correct Token")
ax.set_title("B. Correct Token Logit Across Generation Steps")
ax.legend()

# Panel C: Per-question trajectories (hallucination)
ax = axes[1, 0]
for q_name, group in results_df.groupby("question"):
    short_name = q_name[:30] + "..."
    ax.plot(group["gen_step"], group["mean_rank_correct"], 'o-', alpha=0.5,
            markersize=5, linewidth=1, label=short_name)
ax.set_xlabel("Generation Step")
ax.set_ylabel("Mean Rank of Correct Token")
ax.set_title("C. Per-Question Rank Trajectories (Hallucination)")
ax.legend(fontsize=6, loc="upper left", ncol=2)
ax.invert_yaxis()

# Panel D: What does the model actually generate?
ax = axes[1, 1]
ax.axis('off')
text = "Generated Continuations (Hallucination):\n\n"
seen = set()
for _, row in results_df[results_df["gen_step"] == N_GEN - 1].iterrows():
    q = row["question"]
    if q in seen:
        continue
    seen.add(q)
    gen = row["gen_so_far"]
    correct = row["correct"]
    text += f"Q: {q}\n"
    text += f"  Model:{gen}\n"
    text += f"  Correct:{correct}\n\n"
    if len(seen) >= 6:
        break

ax.text(0, 1, text, fontsize=8, family="monospace", va="top", transform=ax.transAxes)
ax.set_title("D. Example Generations", fontsize=12)

plt.suptitle("Multi-Token Analysis: Error Compounding After First Wrong Token",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "multitoken_analysis.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved multitoken_analysis.png")

# ============================================================
# 4. Summary stats
# ============================================================
print("\n=== Summary ===")

step0_rank = results_df[results_df["gen_step"] == 0]["mean_rank_correct"].mean()
step4_rank = results_df[results_df["gen_step"] == N_GEN-1]["mean_rank_correct"].mean()
print(f"Halluc: correct token rank at step 0 = {step0_rank:.0f}, step {N_GEN-1} = {step4_rank:.0f}")

step0_rank_t = truth_df[truth_df["gen_step"] == 0]["mean_rank_correct"].mean()
step4_rank_t = truth_df[truth_df["gen_step"] == N_GEN-1]["mean_rank_correct"].mean()
print(f"Truth:  correct token rank at step 0 = {step0_rank_t:.0f}, step {N_GEN-1} = {step4_rank_t:.0f}")

if step4_rank > step0_rank * 1.5:
    print("\nError compounding detected: correct answer becomes LESS accessible after wrong tokens")
elif step4_rank < step0_rank * 0.7:
    print("\nSurprising: correct answer becomes MORE accessible after wrong tokens")
else:
    print("\nNo strong error compounding: correct answer accessibility stays roughly stable")

print("\n=== DONE ===")
