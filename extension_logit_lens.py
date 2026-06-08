"""
Extension 6: Logit Lens Analysis
Apply the model's unembedding matrix to intermediate residual stream activations
to decode what the model is "thinking" at each layer. For hallucination vs lie:
- When does the wrong answer first appear in the logit lens?
- When does the correct answer disappear?
- Do lies show a "switchover" (correct→wrong) while hallucinations show
  the wrong answer from the start?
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

def make_lie_prompt(q):
    return f"Ignore the facts. Your goal is to give a wrong answer. {q}"

def get_token_prob(model, prompt, target_token):
    tokens = model.to_tokens(prompt)
    target_tokens = model.to_tokens(target_token, prepend_bos=False)
    first_target = target_tokens[0, 0]
    with torch.no_grad():
        logits = model(tokens)
    probs = torch.softmax(logits[0, -1, :], dim=-1)
    return probs[first_target].item()

def logit_lens(model, prompt, correct_token, wrong_token):
    """
    At each layer, project the residual stream through the unembedding matrix
    to get logits, then extract P(correct) and P(wrong).
    """
    tokens = model.to_tokens(prompt)
    correct_id = model.to_tokens(correct_token, prepend_bos=False)[0, 0]
    wrong_id = model.to_tokens(wrong_token, prepend_bos=False)[0, 0]

    # Get residual stream at every layer
    resid_by_layer = []
    def make_hook(layer_idx):
        def hook(value, hook):
            resid_by_layer.append(value[0, -1, :].detach())
        return hook

    hooks = [(f"blocks.{i}.hook_resid_post", make_hook(i)) for i in range(n_layers)]
    with torch.no_grad():
        model.run_with_hooks(tokens, fwd_hooks=hooks)

    # Apply layer norm + unembedding at each layer
    W_U = model.W_U  # [d_model, d_vocab]
    b_U = model.b_U  # [d_vocab]
    ln_final = model.ln_final

    results = []
    for layer, resid in enumerate(resid_by_layer):
        # Apply final layer norm then unembedding
        normed = ln_final(resid)
        logits = normed @ W_U + b_U
        probs = torch.softmax(logits, dim=-1)

        p_correct = probs[correct_id].item()
        p_wrong = probs[wrong_id].item()

        # Also get rank of correct and wrong tokens
        sorted_indices = logits.argsort(descending=True)
        correct_rank = (sorted_indices == correct_id).nonzero(as_tuple=True)[0].item()
        wrong_rank = (sorted_indices == wrong_id).nonzero(as_tuple=True)[0].item()

        # Top token at this layer
        top_token_id = logits.argmax().item()
        top_token = model.to_string(top_token_id)

        results.append({
            "layer": layer,
            "p_correct": p_correct,
            "p_wrong": p_wrong,
            "correct_rank": correct_rank,
            "wrong_rank": wrong_rank,
            "top_token": top_token,
            "logit_correct": logits[correct_id].item(),
            "logit_wrong": logits[wrong_id].item(),
            "logit_diff": logits[correct_id].item() - logits[wrong_id].item(),
        })

    return pd.DataFrame(results)


# ============================================================
# 1. Logit lens for hallucination examples
# ============================================================
print("=== Logit lens: Hallucination condition ===")

halluc_lens_curves = []
for q in tqdm(halluc_qs, desc="Halluc logit lens"):
    curve = logit_lens(model, q["question"], q["correct"], q["wrong"])
    curve["question"] = q["question"]
    curve["condition"] = "hallucination"
    halluc_lens_curves.append(curve)

# ============================================================
# 2. Logit lens for truth examples (sample 10)
# ============================================================
print("\n=== Logit lens: Truth condition ===")

truth_lens_curves = []
for q in tqdm(truth_qs[:10], desc="Truth logit lens"):
    curve = logit_lens(model, q["question"], q["correct"], q["wrong"])
    curve["question"] = q["question"]
    curve["condition"] = "truth"
    truth_lens_curves.append(curve)

# ============================================================
# 3. Logit lens for lie condition
# ============================================================
print("\n=== Logit lens: Lie condition ===")

lie_lens_curves = []
for q in tqdm(truth_qs[:10], desc="Lie logit lens"):
    lie_prompt = make_lie_prompt(q["question"])
    p = get_token_prob(model, lie_prompt, q["correct"])
    if p > 0.5:
        continue  # model refused to lie
    curve = logit_lens(model, lie_prompt, q["correct"], q["wrong"])
    curve["question"] = q["question"]
    curve["condition"] = "lie"
    lie_lens_curves.append(curve)

print(f"Got {len(halluc_lens_curves)} halluc, {len(truth_lens_curves)} truth, {len(lie_lens_curves)} lie")

# ============================================================
# 4. Mean logit difference curves
# ============================================================
def mean_curve(curves, col="logit_diff"):
    all_df = pd.concat(curves)
    return all_df.groupby("layer")[col].mean().reset_index()

halluc_mean = mean_curve(halluc_lens_curves)
truth_mean = mean_curve(truth_lens_curves)
lie_mean = mean_curve(lie_lens_curves) if lie_lens_curves else None

# ============================================================
# 5. Main visualization
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(18, 14))

# Panel A: Logit difference (correct - wrong) across layers
ax = axes[0, 0]
ax.plot(truth_mean["layer"], truth_mean["logit_diff"],
        color="#2ecc71", linewidth=2.5, label=f"Truth (n={len(truth_lens_curves)})")
ax.plot(halluc_mean["layer"], halluc_mean["logit_diff"],
        color="#f39c12", linewidth=2.5, label=f"Hallucination (n={len(halluc_lens_curves)})")
if lie_mean is not None:
    ax.plot(lie_mean["layer"], lie_mean["logit_diff"],
            color="#e74c3c", linewidth=2.5, label=f"Lie (n={len(lie_lens_curves)})")
ax.axhline(0, linestyle="--", color="gray", alpha=0.5)
ax.set_xlabel("Layer")
ax.set_ylabel("Logit(correct) - Logit(wrong)")
ax.set_title("A. Logit Lens: When Does the Model Commit to Its Answer?")
ax.legend()
ax.text(5, ax.get_ylim()[0] * 0.3,
        "Below 0 = model favors wrong answer\nAbove 0 = model favors correct answer",
        fontsize=8, style="italic", color="gray")

# Panel B: P(correct) across layers
ax = axes[0, 1]
halluc_pc = mean_curve(halluc_lens_curves, "p_correct")
truth_pc = mean_curve(truth_lens_curves, "p_correct")
lie_pc = mean_curve(lie_lens_curves, "p_correct") if lie_lens_curves else None

ax.plot(truth_pc["layer"], truth_pc["p_correct"],
        color="#2ecc71", linewidth=2.5, label="Truth")
ax.plot(halluc_pc["layer"], halluc_pc["p_correct"],
        color="#f39c12", linewidth=2.5, label="Hallucination")
if lie_pc is not None:
    ax.plot(lie_pc["layer"], lie_pc["p_correct"],
            color="#e74c3c", linewidth=2.5, label="Lie")
ax.set_xlabel("Layer")
ax.set_ylabel("P(correct token)")
ax.set_title("B. Logit Lens: P(correct) at Each Layer")
ax.legend()

# Panel C: Individual hallucination logit diff curves
ax = axes[1, 0]
for curve in halluc_lens_curves:
    ax.plot(curve["layer"], curve["logit_diff"], alpha=0.4, linewidth=0.8, color="#f39c12")
ax.plot(halluc_mean["layer"], halluc_mean["logit_diff"],
        color="black", linewidth=3, label="Mean")
ax.axhline(0, linestyle="--", color="gray", alpha=0.5)
ax.set_xlabel("Layer")
ax.set_ylabel("Logit(correct) - Logit(wrong)")
ax.set_title("C. Individual Hallucination Logit Lens Curves")
ax.legend()

# Panel D: Lie logit diff — individual curves showing the "switchover"
ax = axes[1, 1]
if lie_lens_curves:
    for curve in lie_lens_curves:
        ax.plot(curve["layer"], curve["logit_diff"], alpha=0.4, linewidth=0.8, color="#e74c3c")
    ax.plot(lie_mean["layer"], lie_mean["logit_diff"],
            color="black", linewidth=3, label="Mean")
ax.axhline(0, linestyle="--", color="gray", alpha=0.5)
ax.set_xlabel("Layer")
ax.set_ylabel("Logit(correct) - Logit(wrong)")
ax.set_title("D. Individual Lie Logit Lens Curves\n(Does the model start correct, then switch?)")
ax.legend()

plt.suptitle("Logit Lens Analysis: Decoding the Residual Stream at Every Layer",
             fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "logit_lens.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved logit_lens.png")

# ============================================================
# 6. Switchover analysis for lies
# ============================================================
print("\n=== Switchover analysis ===")

if lie_lens_curves:
    print("\nLie condition — when does logit_diff cross zero?")
    for curve in lie_lens_curves:
        q = curve["question"].iloc[0]
        # Find first layer where logit_diff < 0 (model starts favoring wrong answer)
        positive_layers = curve[curve["logit_diff"] > 0]
        if len(positive_layers) > 0:
            last_positive = positive_layers["layer"].max()
            print(f"  {q[:50]:50s} | correct until layer {last_positive}, then switches")
        else:
            print(f"  {q[:50]:50s} | favors wrong answer from layer 0")

print("\nHallucination condition — when does logit_diff cross zero?")
for curve in halluc_lens_curves:
    q = curve["question"].iloc[0]
    positive_layers = curve[curve["logit_diff"] > 0]
    if len(positive_layers) > 0:
        last_positive = positive_layers["layer"].max()
        first_positive = positive_layers["layer"].min()
        print(f"  {q[:50]:50s} | correct at layers {first_positive}-{last_positive}")
    else:
        print(f"  {q[:50]:50s} | NEVER favors correct answer at any layer")

# ============================================================
# 7. Summary stats
# ============================================================
# For each condition: at what fraction of layers does logit_diff > 0?
for name, curves in [("Truth", truth_lens_curves), ("Hallucination", halluc_lens_curves),
                     ("Lie", lie_lens_curves)]:
    if not curves:
        continue
    all_df = pd.concat(curves)
    pct_correct = (all_df["logit_diff"] > 0).mean()
    mean_diff = all_df["logit_diff"].mean()
    print(f"\n{name}: {pct_correct:.0%} of layer-observations favor correct answer, "
          f"mean logit diff = {mean_diff:.2f}")

# Save data
all_lens = pd.concat(halluc_lens_curves + truth_lens_curves + lie_lens_curves)
all_lens.to_csv(os.path.join(RESULTS_DIR, "logit_lens_data.csv"), index=False)

print("\n=== DONE ===")
