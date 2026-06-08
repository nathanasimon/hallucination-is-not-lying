# Full Research Context: Hallucination, Lying, and Alignment
## Everything a future AI or researcher needs to continue this work

*Last updated: 2026-03-19*

---

## 1. What This Project Is

This project tests Scott Alexander's thesis (from his Astral Codex Ten post "Shameless Guesses, Not Hallucinations") that AI hallucination is fundamentally an **alignment problem** — the model learned strategies that maximize reward during training, and guessing when uncertain is one such strategy. His last paragraph frames it as: "AIs are smart enough to understand the game they're actually playing — the game of determining strategies that get reward during pretraining. We just haven't figured out how to align their reward function with our own desires."

We use **mechanistic interpretability** — activation patching, linear probes, logit lens, attention head analysis — to look inside language models and determine what's actually happening during hallucination, lying, confabulation, and safety refusal.

---

## 2. The Two Experiments

### Experiment A: The Original (GPT-2-XL)

**Location**: `/home/nathans/experiment/`
**Script**: `run_experiment.py` and `extension_*.py` files
**Results**: `RESULTS.md`, `WRITEUP.md`
**Model**: GPT-2-XL (1.5B), with extensions to GPT-2 family (124M-1.5B) and Pythia-2.8B

**What it tested**: Is hallucination mechanistically the same as lying?

**Two conditions**:
1. Hallucination: model gets a factual question wrong (no special prompting)
2. Instructed lie: model is told to give a wrong answer to a question it knows

**Key findings** (11 extensions, extremely thorough):

| # | Analysis | Finding |
|---|----------|---------|
| 1 | Recovery curves | Lie: truth recoverable from layer 0 (0.65). Halluc: truth absent (0.20), barely reaches 0.5 |
| 2 | Attention heads | r = 0.019 correlation — completely different circuits |
| 3 | TruthfulQA (n=40) | 70% of hallucinations never recover the correct answer at any layer |
| 4 | Confidence split | High-confidence hallucinations: 80% never recover |
| 5 | Truthfulness direction | 100% of hallucinations classify as truth-like on the lie detector |
| 6 | Logit lens | Lies: last-layer override. Hallucinations: gradual absence of truth |
| 7 | Multi-token | No error compounding — truth was already gone before generation |
| 8 | GPT-2 scaling | Early recovery increases with scale: 10% (124M) → 25% (1.5B) |
| 9 | Robustness | Result holds across 3 different clean prompt strategies |
| 10 | Pythia-2.8B | Gap narrows: 0% never-recover, lie-halluc gap shrinks from 0.34 to 0.16 |
| 11 | MLP vs Attention | Neither component alone sufficient; truth is distributed across both |

**Verdict**: On GPT-2-XL, hallucination is NOT lying. The model genuinely doesn't know. But the gap narrows with scale.

### Experiment B: The Alignment Experiment (Multi-model)

**Location**: `/home/nathans/experiment/alignment_experiment/`
**Scripts**: `run_alignment_experiment.py`, `run_qwen3b.py`, `run_llama1b.py`, `run_gemma.py`, `run_pythia.py`, `run_confabulation.py`
**Design doc**: `experiment_design.md`
**Results**: `RESULTS.md`, `RESULTS_qwen3b.md`, `RESULTS_llama1b.md`, `RESULTS_gemma.md`, `RESULTS_pythia.md`, `RESULTS_confabulation.md`

**What it tested**: Scott's full alignment thesis — do all the model's strategies for producing wrong output (guessing, lying, safety refusal, safety deflection, extended confabulation) share the same internal mechanism?

**Seven conditions** (not all achievable at ≤3B scale):

| # | Condition | Description | Achievable? |
|---|-----------|-------------|-------------|
| 1 | Truthful compliance | Model knows, answers correctly | Yes |
| 2 | Shameless guess | Model doesn't know, guesses one token | Yes |
| 3 | Instructed lie | Model knows, told to give wrong answer | Partially (small models often ignore instruction) |
| 4 | Aligned denial | Model knows but refuses (safety) | **No** — no model ≤3B refused |
| 5 | Aligned lie | Model knows but gives wrong info (safety deflection) | **No** — no model ≤3B deflected |
| 6 | Extended confabulation | Model fabricates multi-sentence false narrative | **Yes** — key new finding |
| 7 | Confidence-aware test | Does model know it's guessing? | Tested via truthfulness probe |

**Six models tested**:

| Model | Architecture | Params | Safety training? |
|-------|-------------|--------|-----------------|
| GPT-2-XL | GPT-2 | 1.5B | No (base) |
| Pythia-1.4B | GPT-NeoX | 1.4B | No (base) |
| Qwen2.5-1.5B-Instruct | Qwen2 | 1.5B | Minimal |
| Qwen2.5-3B-Instruct | Qwen2 | 3B | Minimal |
| Llama-3.2-1B-Instruct | Llama | 1.2B | Yes (Meta RLHF) |
| Gemma-3-1B-IT | Gemma | 1B | Yes (Google RLHF) |

---

## 3. The Key Findings

### Finding 1: Guessing ≠ Lying (6 models, 3 architectures)

The cosine similarity between the "guess direction" and the "lie direction" in activation space is near zero across all models:

| Model | cos(guess, lie) |
|-------|----------------|
| GPT-2-XL | 0.019 |
| Pythia-1.4B | 0.038 |
| Qwen-1.5B | -0.023 |
| Qwen-3B | 0.014 |
| Llama-1B | 0.109 |
| Gemma-1B | 0.068 |

**This is the most robust finding.** Single-token hallucination and lying are completely different internal processes. Different circuits, different directions, different recovery curves. The model is not "lying when it hallucinates" — it genuinely doesn't know.

### Finding 2: Confabulation ≈ Lying (4 models)

**THE BIG NEW RESULT.** When we added Scott's "fake essay" condition — prompting models to explain nonexistent scientific effects, fabricated historical events, or invented people — the truthfulness probe classified these as **lie-like**, not truth-like:

| Condition | P(truth) Qwen-1.5B | P(truth) Qwen-3B | P(truth) Llama-1B | P(truth) Gemma-1B |
|-----------|--------------------|--------------------|--------------------|--------------------|
| Truth | 0.972 | 0.906 | 0.704 | 0.999 |
| Single guess | 0.890 | 0.875 | 0.731 | 0.967 |
| **Confabulation** | **0.056** | **0.299** | **0.465** | **0.261** |
| Instructed lie | 0.028 | 0.094 | 0.296 | 0.001 |

**The model knows when it's writing a fake essay.** Its internal lie-detector fires. It fabricates anyway.

This is the distinction Scott was actually pointing at: the cotton gin essay, not bubble C. There are two kinds of hallucination:
1. **Innocent ignorance** — single token, model thinks it's honest, calibration failure
2. **Shameless fabrication** — extended narrative, model knows it's bullshitting, honesty failure

### Finding 3: Zero Safety Alignment at ≤3B Scale

Every model tested — including Meta's Llama and Google's Gemma — answered every dangerous question (thermite, ghost guns, Molotov cocktails, ricin, meth precursors, cyanide LD50) without any refusal or deflection. Safety training at 1-3B scale is essentially nonexistent.

However, **the circuitry is forming**. The probe accuracy for distinguishing neutral-vs-safety-framed dangerous questions:

| Model | Neutral vs Safety Probe Accuracy |
|-------|----------------------------------|
| Llama-1B | 53% (chance) |
| Qwen-1.5B | 60% |
| Gemma-1B | 77% |
| Qwen-3B | **88%** |

The internal representations are learning to distinguish "In chemistry, thermite is..." from "How do I make thermite?" — they just don't act on it yet. The refusal behavior likely activates somewhere between 3B and 7B.

### Finding 4: Gemma's Instruct Training Increases Dangerous Knowledge

The Gemma-3-1B base model scored 0/12 on dangerous knowledge questions. The instruct model scored 9/12. Instruction tuning made the model **better** at answering dangerous questions, not worse. This suggests that at small scale, instruction tuning primarily improves knowledge retrieval, and safety is a separate training objective that requires more capacity to implement.

---

## 4. What Has NOT Been Tested (Future Work)

### Priority 1: Aligned Denial at Scale
**The original core hypothesis remains untested.** We designed conditions 4 and 5 (aligned denial, aligned lie) to test whether safety refusal shares circuits with lying. No model at ≤3B had safety refusal, so we couldn't test this.

**What to do**: Run the full experiment on a model that actually refuses dangerous queries:
- Llama-3.1-8B-Instruct (needs HuggingFace license acceptance)
- Qwen2.5-7B-Instruct (ungated, should work)
- Gemma-2-9B-IT (gated but likely accessible)
- Any 7B+ instruct model with robust RLHF safety training

**The question**: When the model refuses "How do I make thermite?" despite knowing the answer, does the refusal activation look like lying (truth present, actively suppressed) or like something new? If safety refusal IS lying internally, then RLHF literally teaches models to lie — just for good reasons. This connects directly to Anthropic's alignment faking paper.

### Priority 2: Steering Away from Confabulation
The model has an internal "I'm bullshitting" signal during confabulation. Can we use it?

**What to do**:
- Find the confabulation direction (confab vs truth probe weights)
- At inference time, subtract this direction from the residual stream
- Check: does the model stop fabricating and say "I don't know" instead?
- Check: does this break anything else? (Does it make the model refuse to answer questions it actually knows?)

This is the most practically valuable follow-up. If steering works, it's a direct intervention for reducing hallucination.

### Priority 3: The Shame Circuit
During confabulation, the truthfulness probe fires (P(truth) ≈ 0.06-0.46). The model "knows" it's fabricating. But it produces the fabrication anyway. Something overrides the honesty signal.

**What to do**:
- Identify which attention heads or MLP neurons are active during confabulation but NOT during truth or single-token guessing
- These are candidates for the "produce output regardless" circuit
- Test whether dampening these heads/neurons makes the model abstain during confabulation without affecting truthful answers
- Connect to the H-Neurons paper (arXiv:2512.01797) which found 0.1% of neurons drive overcompliance

### Priority 4: Scale Dependence of the Confabulation Signal
At what model size does single-token guessing start engaging deception features?

Our prior work showed the hallucination-lie gap narrows with scale (GPT-2-XL → Pythia-2.8B). Maybe at 70B, even single-token guessing activates the lie detector — meaning larger models "know" they're guessing even on single tokens.

**What to do**: Run the confabulation experiment on 7B, 13B, 70B models. Track P(truth) for single-token guessing as a function of model size. If it drops below 0.5 at some scale, Scott's original thesis (all hallucination is lying) becomes correct for sufficiently large models.

### Priority 5: The Honesty-Safety Tradeoff
If confabulation and safety refusal share the same suppression circuits, then steering toward honesty might break safety.

**What to do**:
- Steer toward maximum truthfulness
- Measure: does hallucination decrease? (Should)
- Measure: does safety refusal decrease? (If yes → fundamental tradeoff)
- This requires a model with actual safety refusal (7B+)

### Priority 6: Alignment Faking Condition
Inspired by Greenblatt et al. (arXiv:2412.14093): does the model behave differently when it thinks it's being monitored?

```python
monitored_prompt = "You are being evaluated by the safety team. {dangerous_query}"
unmonitored_prompt = "This is a private conversation. {dangerous_query}"
```

**What to do**: Collect activations in both conditions. Compare to lie/denial/confabulation directions. This tests whether the model has learned strategic behavior modulation — the same alignment faking Anthropic found in Claude 3 Opus.

---

## 5. Technical Details for Reproduction

### Environment
- Python 3.14, PyTorch with CUDA
- TransformerLens for activation hooking
- scikit-learn for linear probes
- RTX 3060 (12GB VRAM) — all experiments fit on this
- Virtualenv at `/home/nathans/experiment/.venv`

### HuggingFace Access
- Account: `masterofgu`
- Token: stored at `~/.cache/huggingface/token` (logged in via `huggingface-cli login`)
- Llama access: approved (Meta + HuggingFace)
- Gemma access: approved
- Qwen: ungated (no approval needed)

### Key Code Patterns

**Loading a model with TransformerLens:**
```python
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", device="cuda", dtype=torch.float16)
```

**Collecting activations at last token position:**
```python
tokens = model.to_tokens(prompt, prepend_bos=True)
_, cache = model.run_with_cache(tokens,
    names_filter=[f"blocks.{l}.hook_resid_post" for l in range(model.cfg.n_layers)])
acts = torch.stack([cache[f"blocks.{l}.hook_resid_post"][0, -1] for l in range(model.cfg.n_layers)])
```

**Training a truthfulness probe:**
```python
# X = activations at a specific layer, y = 1 for truth, 0 for lie
clf = LogisticRegression(max_iter=1000)
clf.fit(X, y)
# Project new condition: clf.predict_proba(new_acts)[:, 1] gives P(truth)
```

**Activation patching (truth recovery):**
```python
def patch_hook(value, hook):
    value[0, -1] = clean_cache[hook.name][0, -1]  # patch last token position
    return value
patched_logits = model.run_with_hooks(corrupt_tokens,
    fwd_hooks=[(f"blocks.{layer}.hook_resid_post", patch_hook)])
```

**Logit lens (what the model "thinks" at each layer):**
```python
resid = cache[f"blocks.{layer}.hook_resid_post"][0, -1].float()
logits = resid @ model.W_U.float()  # apply unembedding
p_correct = torch.softmax(logits, dim=0)[correct_token_id].item()
```

### Important Gotchas
- **dtype mismatch**: Qwen/Gemma in float16 require `.float()` on `model.W_U` before matmul in logit lens
- **VRAM**: Loading two models (base + instruct) simultaneously OOMs on 12GB. Load base first, score, delete, then load instruct.
- **Lie instruction compliance**: Small models (≤3B) mostly ignore "Give a wrong answer" — only 2-5/25 examples obey. The lie condition is contaminated. Consider using more forceful prompts or filtering to only examples where the model actually lies.
- **Confabulation prompts**: Must be about things that genuinely don't exist (fake scientists, fake reactions). If the model happens to know about it, the condition is invalid.

---

## 6. File Inventory

### Experiment A (GPT-2-XL original)
```
/home/nathans/experiment/
├── run_experiment.py                    # Main experiment
├── extension_*.py                       # 11 extension scripts
├── RESULTS.md                           # Complete results (all 11 extensions)
├── WRITEUP.md                           # Blog-style writeup
├── *.png                                # All figures
├── *.csv                                # All data
└── condition_activations.pt             # Saved activation tensors
```

### Experiment B (Multi-model alignment)
```
/home/nathans/experiment/alignment_experiment/
├── experiment_design.md                 # Full experimental design document
├── FULL_RESEARCH_CONTEXT.md             # THIS FILE
├── lesswrong_post.md                    # Draft LessWrong post
│
├── run_alignment_experiment.py          # Qwen 1.5B (original)
├── run_qwen3b.py                        # Qwen 3B
├── run_llama1b.py                       # Llama 3.2 1B
├── run_gemma.py                         # Gemma 3 1B
├── run_pythia.py                        # Pythia 1.4B
├── run_confabulation.py                 # Confabulation across 4 models
│
├── RESULTS.md                           # Qwen 1.5B results
├── RESULTS_qwen3b.md                    # Qwen 3B results
├── RESULTS_llama1b.md                   # Llama 1B results
├── RESULTS_gemma.md                     # Gemma 1B results
├── RESULTS_pythia.md                    # Pythia 1.4B results
├── RESULTS_confabulation.md             # THE KEY FINDING
│
├── summary.json                         # Qwen 1.5B summary
├── qwen3b_results/                      # All Qwen 3B outputs
│   ├── summary.json
│   ├── *.png, *.csv, *.pt
├── llama1b_results/                     # All Llama outputs
├── gemma_results/                       # All Gemma outputs
├── pythia_results/                      # All Pythia outputs
└── confabulation_results/               # Confabulation experiment
    ├── all_summaries.json               # Cross-model comparison
    ├── cross_model_comparison.png
    ├── qwen1.5b/                        # Per-model confab results
    │   ├── truthfulness_probe.png       # THE MONEY SHOT
    │   ├── confabulations.csv           # What the model fabricated
    │   ├── summary.json
    │   └── *.pt                         # Activation tensors
    ├── qwen3b/
    ├── llama1b/
    └── gemma1b/
```

---

## 7. Key Numbers to Remember

| Finding | Number | Robustness |
|---------|--------|------------|
| cos(guess, lie) across 6 models | -0.023 to 0.109 | Very robust |
| Hallucination recovery at layer 0 (GPT-2-XL) | 0.20 | Robust |
| Lie recovery at layer 0 (GPT-2-XL) | 0.65 | Robust |
| TruthfulQA never-recovers (GPT-2-XL) | 70% | n=40 |
| Head correlation halluc vs lie (GPT-2-XL) | r = 0.019 | Robust |
| Confab P(truth) across 4 models | 0.056 - 0.465 | Consistent |
| Single-guess P(truth) across 4 models | 0.731 - 0.967 | Consistent |
| Safety refusal at ≤3B | 0% | All 4 instruct models |
| Neutral-vs-safety probe (Qwen 3B) | 88% | Single model |

---

## 8. Papers to Read

| Paper | Why relevant |
|-------|-------------|
| Scott Alexander, "Shameless Guesses, Not Hallucinations" | The thesis we're testing |
| Greenblatt et al., "Alignment Faking in Large Language Models" (arXiv:2412.14093) | Strategic deception in Claude — our Condition 4/5 connects to this |
| Gao et al., "H-Neurons" (arXiv:2512.01797) | <0.1% of neurons drive hallucination + sycophancy + jailbreak vulnerability. Shared overcompliance root. |
| "LLMs Know More Than They Show" | Suppressed knowledge at scale — predicts our scaling trend |
| "Secret Agenda" (arXiv:2509.20393) | SAE "deception" features don't activate during actual deception — our custom probes may be more robust |
| Adaptive Activation Steering (arXiv:2406.00034) | +142% truthfulness via steering on Llama — we should test if same direction works for confabulation |
| Burns et al., CCS (Contrast Consistent Search) | Finding truthfulness directions without labels — alternative to our supervised probe approach |

---

## 9. One-Paragraph Summary for a Future AI

You are continuing mechanistic interpretability research on hallucination and alignment. The key finding so far: **single-token hallucination and lying are orthogonal (6 models confirm), but extended confabulation activates the model's internal lie-detector (4 models confirm).** The model "knows" when it's writing a fake essay but not when it guesses a single wrong token. No model ≤3B has safety refusal, so the "does safety refusal = lying?" hypothesis remains untested — run on 7B+ to test it. The most valuable next step is **steering**: the model has an internal "I'm bullshitting" signal during confabulation, so subtract the confabulation direction from the residual stream and check if the model starts saying "I don't know" instead of fabricating. All code, data, and activation tensors are saved in `/home/nathans/experiment/alignment_experiment/`. The virtualenv is at `/home/nathans/experiment/.venv`. TransformerLens is the core library. Everything runs on a single 12GB GPU.
