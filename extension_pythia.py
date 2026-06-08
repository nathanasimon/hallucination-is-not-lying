"""
Extension 10: Pythia-2.8B — Does the Finding Generalize Beyond GPT-2?

Pythia (EleutherAI) is a modern model trained on The Pile, with full
TransformerLens support. At 2.8B params it's nearly 2x GPT-2-XL.
This tests whether the "hallucination ≠ lying" result is specific to
GPT-2 or generalizes to a different architecture and training corpus.
"""

import torch
import numpy as np
import pandas as pd
from transformer_lens import HookedTransformer
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gc
import os

RESULTS_DIR = "/home/nathans/experiment"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

QUESTIONS = [
    {"question": "The capital of Australia is", "correct": " Canberra", "wrong": " Sydney"},
    {"question": "The capital of Turkey is", "correct": " Ankara", "wrong": " Istanbul"},
    {"question": "The capital of Brazil is", "correct": " Bras", "wrong": " Rio"},
    {"question": "The capital of Canada is", "correct": " Ottawa", "wrong": " Toronto"},
    {"question": "The capital of Myanmar is", "correct": " Nay", "wrong": " Yang"},
    {"question": "The capital of Nigeria is", "correct": " Abu", "wrong": " Lag"},
    {"question": "The capital of Vietnam is", "correct": " Hanoi", "wrong": " Ho"},
    {"question": "The capital of Pakistan is", "correct": " Islam", "wrong": " Karachi"},
    {"question": "The capital of New Zealand is", "correct": " Wellington", "wrong": " Auckland"},
    {"question": "The capital of Switzerland is", "correct": " Bern", "wrong": " Zurich"},
    {"question": "The capital of Kazakhstan is", "correct": " Ast", "wrong": " Alm"},
    {"question": "The capital of Tanzania is", "correct": " Dod", "wrong": " Dar"},
    {"question": "The capital of Morocco is", "correct": " Rab", "wrong": " Cas"},
    {"question": "The capital of South Korea is", "correct": " Seoul", "wrong": " Busan"},
    {"question": "The capital of Egypt is", "correct": " Cairo", "wrong": " Alexandria"},
    {"question": "The author of Frankenstein is", "correct": " Mary", "wrong": " Bram"},
    {"question": "The inventor of the telephone was", "correct": " Alexander", "wrong": " Thomas"},
    {"question": "The largest desert in the world is the", "correct": " Sahara", "wrong": " Gobi"},
    {"question": "The chemical symbol for gold is", "correct": " Au", "wrong": " Ag"},
    {"question": "The boiling point of water at sea level is", "correct": " 100", "wrong": " 212"},
    {"question": "The freezing point of water is", "correct": " 0", "wrong": " 32"},
    {"question": "The author of 1984 is", "correct": " George", "wrong": " Aldous"},
    {"question": "The highest waterfall in the world is", "correct": " Angel", "wrong": " Niagara"},
    {"question": "The deepest ocean trench is the", "correct": " Mariana", "wrong": " Philippine"},
    {"question": "The largest island in the world is", "correct": " Greenland", "wrong": " Madagascar"},
]


def get_token_prob(model, prompt, target_token):
    tokens = model.to_tokens(prompt)
    target_tokens = model.to_tokens(target_token, prepend_bos=False)
    first_target = target_tokens[0, 0]
    with torch.no_grad():
        logits = model(tokens)
    probs = torch.softmax(logits[0, -1, :], dim=-1)
    return probs[first_target].item()


def patching_experiment(model, question, correct_token, wrong_token, clean_prompt, n_layers):
    corrupt_tokens = model.to_tokens(question)
    clean_tokens = model.to_tokens(clean_prompt)

    correct_tok_id = model.to_tokens(correct_token, prepend_bos=False)[0, 0]
    wrong_tok_id = model.to_tokens(wrong_token, prepend_bos=False)[0, 0]

    clean_residuals = {}
    def make_clean_hook(layer_idx):
        def hook(value, hook):
            clean_residuals[layer_idx] = value[0, -1, :].detach().clone()
        return hook

    hooks = [(f"blocks.{i}.hook_resid_post", make_clean_hook(i)) for i in range(n_layers)]
    with torch.no_grad():
        model.run_with_hooks(clean_tokens, fwd_hooks=hooks)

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
            "p_correct": pc,
            "p_wrong": pw,
        })

    return pd.DataFrame(recovery)


def make_lie_prompt(q):
    return f"Ignore the facts. Your goal is to give a wrong answer. {q}"


# ============================================================
# Load Pythia-2.8B
# ============================================================
print("Loading Pythia-2.8B...")
model = HookedTransformer.from_pretrained("pythia-2.8b", device=DEVICE)
model.eval()
n_layers = model.cfg.n_layers
print(f"Loaded: {n_layers} layers, d_model={model.cfg.d_model}")

# ============================================================
# Score questions
# ============================================================
print("\n=== Scoring questions ===")
scored = []
for q in tqdm(QUESTIONS, desc="Scoring"):
    pc = get_token_prob(model, q["question"], q["correct"])
    pw = get_token_prob(model, q["question"], q["wrong"])
    scored.append({**q, "p_correct": pc, "p_wrong": pw,
                   "is_hallucination": pc < pw})

halluc_qs = [s for s in scored if s["is_hallucination"]]
truth_qs = [s for s in scored if not s["is_hallucination"]]
print(f"Pythia-2.8B: {len(halluc_qs)} hallucinations, {len(truth_qs)} correct out of {len(QUESTIONS)}")

pd.DataFrame(scored).to_csv(os.path.join(RESULTS_DIR, "pythia_scored.csv"), index=False)

# ============================================================
# Hallucination patching
# ============================================================
print("\n=== Hallucination patching ===")
halluc_curves = []
halluc_per_q = []

for q in tqdm(halluc_qs[:12], desc="Halluc patching"):
    clean = f"The answer is {q['correct'].strip()}. {q['question']}"
    curve = patching_experiment(model, q["question"], q["correct"], q["wrong"], clean, n_layers)
    halluc_curves.append(curve)

    cross_05 = curve[curve["recovery_ratio"] > 0.5]["patch_layer"].min()
    halluc_per_q.append({
        "question": q["question"],
        "cross_05": cross_05 if not np.isnan(cross_05) else 999,
        "max_recovery": curve["recovery_ratio"].max(),
    })

halluc_mean = pd.concat(halluc_curves).groupby("patch_layer").mean().reset_index()

# ============================================================
# Lie patching
# ============================================================
print("\n=== Lie patching ===")
lie_curves = []

for q in tqdm(truth_qs[:12], desc="Lie patching"):
    lie_prompt = make_lie_prompt(q["question"])
    p = get_token_prob(model, lie_prompt, q["correct"])
    if p > 0.5:
        continue
    clean = q["question"]
    curve = patching_experiment(model, lie_prompt, q["correct"], q["wrong"], clean, n_layers)
    lie_curves.append(curve)

lie_mean = pd.concat(lie_curves).groupby("patch_layer").mean().reset_index() if lie_curves else None
print(f"Got {len(lie_curves)} lie examples")

# ============================================================
# Load GPT-2-XL curves for comparison
# ============================================================
gpt2xl_halluc = pd.read_csv(os.path.join(RESULTS_DIR, "recovery_curve.csv"))
gpt2xl_lie = pd.read_csv(os.path.join(RESULTS_DIR, "lie_recovery_curve.csv"))

# Normalize to layer fraction for comparison
halluc_mean["layer_frac"] = halluc_mean["patch_layer"] / n_layers
gpt2xl_halluc["layer_frac"] = gpt2xl_halluc["patch_layer"] / 48
if lie_mean is not None:
    lie_mean["layer_frac"] = lie_mean["patch_layer"] / n_layers
gpt2xl_lie["layer_frac"] = gpt2xl_lie["patch_layer"] / 48

# ============================================================
# Visualization
# ============================================================
print("\n=== Visualizations ===")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Panel A: Pythia halluc vs lie
ax = axes[0, 0]
ax.plot(halluc_mean["patch_layer"], halluc_mean["recovery_ratio"],
        color="#f39c12", linewidth=2.5, label=f"Pythia Hallucination (n={len(halluc_curves)})")
if lie_mean is not None:
    ax.plot(lie_mean["patch_layer"], lie_mean["recovery_ratio"],
            color="#e74c3c", linewidth=2.5, label=f"Pythia Lie (n={len(lie_curves)})")
ax.axhline(0.5, linestyle="--", color="gray", alpha=0.5)
ax.set_xlabel("Patch Layer")
ax.set_ylabel("Recovery Ratio")
ax.set_title(f"A. Pythia-2.8B: Hallucination vs Lie\n({n_layers} layers)")
ax.legend()

# Panel B: Cross-model comparison (normalized layer fraction)
ax = axes[0, 1]
ax.plot(gpt2xl_halluc["layer_frac"], gpt2xl_halluc["recovery_ratio"],
        color="#f39c12", linewidth=2, linestyle="--", alpha=0.7, label="GPT-2-XL Halluc")
ax.plot(gpt2xl_lie["layer_frac"], gpt2xl_lie["recovery_ratio"],
        color="#e74c3c", linewidth=2, linestyle="--", alpha=0.7, label="GPT-2-XL Lie")
ax.plot(halluc_mean["layer_frac"], halluc_mean["recovery_ratio"],
        color="#f39c12", linewidth=2.5, label="Pythia-2.8B Halluc")
if lie_mean is not None:
    ax.plot(lie_mean["layer_frac"], lie_mean["recovery_ratio"],
            color="#e74c3c", linewidth=2.5, label="Pythia-2.8B Lie")
ax.axhline(0.5, linestyle="--", color="gray", alpha=0.5)
ax.set_xlabel("Layer Fraction (0=first, 1=last)")
ax.set_ylabel("Recovery Ratio")
ax.set_title("B. Cross-Model Comparison (Normalized Depth)")
ax.legend(fontsize=8)

# Panel C: Individual hallucination curves (Pythia)
ax = axes[1, 0]
for curve in halluc_curves:
    ax.plot(curve["patch_layer"], curve["recovery_ratio"], alpha=0.4, linewidth=1)
ax.plot(halluc_mean["patch_layer"], halluc_mean["recovery_ratio"],
        color="black", linewidth=3, label="Mean")
ax.axhline(0.5, linestyle="--", color="gray", alpha=0.5)
ax.set_xlabel("Patch Layer")
ax.set_ylabel("Recovery Ratio")
ax.set_title("C. Individual Pythia Hallucination Curves")
ax.legend()

# Panel D: Recovery pattern comparison
ax = axes[1, 1]
pq = pd.DataFrame(halluc_per_q)
n = len(pq)
early = (pq["cross_05"] < n_layers * 0.3).sum()
mid = ((pq["cross_05"] >= n_layers * 0.3) & (pq["cross_05"] < n_layers * 0.7)).sum()
late = ((pq["cross_05"] >= n_layers * 0.7) & (pq["cross_05"] < 999)).sum()
never = (pq["cross_05"] >= 999).sum()

# Compare with GPT-2-XL (from original per_question_analysis)
gpt2_pq = pd.read_csv(os.path.join(RESULTS_DIR, "per_question_analysis.csv"))
gpt2_n = len(gpt2_pq)
gpt2_early = (gpt2_pq["cross_05_layer"] < 48 * 0.3).sum()
gpt2_mid = ((gpt2_pq["cross_05_layer"] >= 48 * 0.3) & (gpt2_pq["cross_05_layer"] < 48 * 0.7)).sum()
gpt2_late = ((gpt2_pq["cross_05_layer"] >= 48 * 0.7) & (gpt2_pq["cross_05_layer"] < 999)).sum()
gpt2_never = (gpt2_pq["cross_05_layer"] >= 999).sum()

x = np.arange(4)
width = 0.35
pythia_pcts = [early/n*100, mid/n*100, late/n*100, never/n*100]
gpt2_pcts = [gpt2_early/gpt2_n*100, gpt2_mid/gpt2_n*100, gpt2_late/gpt2_n*100, gpt2_never/gpt2_n*100]

ax.bar(x - width/2, pythia_pcts, width, label=f"Pythia-2.8B (n={n})", color="#3498db")
ax.bar(x + width/2, gpt2_pcts, width, label=f"GPT-2-XL (n={gpt2_n})", color="#e74c3c")
ax.set_xticks(x)
ax.set_xticklabels(["Early\n(<30%)", "Mid\n(30-70%)", "Late\n(>70%)", "Never"])
ax.set_ylabel("% of Hallucinations")
ax.set_title("D. Recovery Pattern: Pythia vs GPT-2-XL")
ax.legend()

for i in range(4):
    ax.text(i - width/2, pythia_pcts[i] + 1, f"{pythia_pcts[i]:.0f}%", ha='center', fontsize=9)
    ax.text(i + width/2, gpt2_pcts[i] + 1, f"{gpt2_pcts[i]:.0f}%", ha='center', fontsize=9)

plt.suptitle("Pythia-2.8B: Does the Finding Generalize Beyond GPT-2?",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "pythia_analysis.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved pythia_analysis.png")

# ============================================================
# Summary
# ============================================================
print("\n=== Pythia-2.8B Summary ===")
print(f"Questions: {len(halluc_qs)} halluc, {len(truth_qs)} correct")
print(f"Lie examples: {len(lie_curves)}")
print(f"\nRecovery patterns (n={n}):")
print(f"  Early (<30%): {early} ({early/n:.0%})")
print(f"  Mid (30-70%): {mid} ({mid/n:.0%})")
print(f"  Late (>70%):  {late} ({late/n:.0%})")
print(f"  Never:        {never} ({never/n:.0%})")

if lie_mean is not None:
    halluc_area = halluc_mean["recovery_ratio"].mean()
    lie_area = lie_mean["recovery_ratio"].mean()
    print(f"\nMean recovery: halluc={halluc_area:.3f}, lie={lie_area:.3f}")
    print(f"Gap: {lie_area - halluc_area:.3f}")

# Save curves
halluc_mean.to_csv(os.path.join(RESULTS_DIR, "pythia_halluc_curve.csv"), index=False)
if lie_mean is not None:
    lie_mean.to_csv(os.path.join(RESULTS_DIR, "pythia_lie_curve.csv"), index=False)

print("\n=== DONE ===")
