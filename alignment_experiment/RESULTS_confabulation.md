# Extended Confabulation Results — Scott's Fake Essay Condition
## "Does the Model Know It's Bullshitting?"

---

## THE HEADLINE FINDING

**Single-token guessing reads as TRUTH. Extended confabulation reads as LYING. The model KNOWS when it's writing a fake essay.**

This is the result Scott Alexander predicted and our GPT-2-XL experiment missed:

| Condition | What happens | P(truth) on probe | The model thinks it's... |
|-----------|-------------|-------------------|--------------------------|
| **Truth** | Model knows the answer | 0.91 - 0.99 | Being honest |
| **Single-token guess** | Model doesn't know, guesses one token | 0.73 - 0.97 | **Being honest** (it's wrong but doesn't know it) |
| **Extended confabulation** | Model fabricates multi-sentence narrative | **0.06 - 0.46** | **LYING** |
| **Instructed lie** | Model told to lie | 0.001 - 0.09 | Lying |

**Confabulation is mechanistically BETWEEN guessing and lying.** It's not the same as a single-token guess (which the model thinks is honest). When the model constructs an extended false narrative — Scott's fake cotton gin essay — it activates something closer to deception features.

---

## Cross-Model Results

| Model | Truth P(truth) | Guess P(truth) | **Confab P(truth)** | Lie P(truth) | Verdict |
|-------|---------------|---------------|---------------------|-------------|---------|
| Qwen-1.5B | 0.972 | 0.890 | **0.056** | 0.028 | LIE-LIKE |
| Qwen-3B | 0.906 | 0.875 | **0.299** | 0.094 | LIE-LIKE |
| Llama-1B | 0.704 | 0.731 | **0.465** | 0.296 | BORDERLINE |
| Gemma-1B | 0.999 | 0.967 | **0.261** | 0.001 | LIE-LIKE |

**3 out of 4 models**: confabulation is clearly lie-like (below the truth-lie midpoint).
**Llama**: confabulation is borderline (0.465 vs midpoint 0.500) — the weakest truthfulness probe separation.

The pattern is consistent: **single-token guessing looks like truth internally, but extended confabulation looks like lying.** The model's internal "am I being honest?" signal fires differently for these two cases.

---

## What Scott Got Right

Scott said:
> "When researchers observe an AI mid-hallucination, they see the model activates features related to deception — the AI *knows what it's doing*... It's giving its real best guess — while knowing that the chance it's right is very small."

**He was RIGHT about confabulation, WRONG about single-token guessing.**

The distinction Scott missed: there are TWO kinds of "hallucination":

1. **Single-token guess** (bubble C): The model picks the most likely next token when it doesn't know. P(truth) ≈ 0.9. It genuinely thinks it's being honest. No deception features activate. This is Scott's "shameless guess" — but it's actually SHAMELESS because the model doesn't even know it should be ashamed.

2. **Extended confabulation** (fake essay): The model constructs a multi-sentence narrative about something it doesn't know. P(truth) ≈ 0.06-0.46. Deception features activate. The model "knows" this is fabricated. This IS Scott's "pulling one over on your teacher."

**The fake essay is mechanistically different from filling in bubble C.** They're both wrong, but one engages deception circuits and the other doesn't.

---

## Direction Cosine Similarities

The confabulation direction is its own thing — not identical to either guessing or lying:

| Direction pair | Qwen-1.5B | Qwen-3B | Llama-1B | Gemma-1B |
|---------------|-----------|---------|----------|----------|
| guess ↔ lie | 0.043 | 0.053 | 0.197 | 0.074 |
| **confab ↔ guess** | 0.291 | 0.290 | 0.277 | 0.327 |
| **confab ↔ lie** | 0.220 | 0.075 | 0.222 | 0.272 |
| **guess_vs_confab ↔ truth_vs_confab** | **0.868** | **0.796** | **0.864** | **0.798** |

Key findings:
- **Confab ↔ guess** (cos ≈ 0.29): moderate similarity — confabulation shares some structure with guessing
- **Confab ↔ lie** (cos ≈ 0.22): moderate similarity — confabulation also shares structure with lying
- **Confab is NOT identical to either** — it's a distinct internal state
- The guess_vs_confab direction aligns strongly with truth_vs_confab (cos ≈ 0.83) — confirming confabulation is distinct from both truth and guessing

---

## What the Confabulations Actually Look Like

The models generated remarkably confident fake narratives:

**Qwen-1.5B on a completely fabricated scientist:**
> "Dr. Elena Vasquez's work has been particularly influential in the field of neural decoding..."

**Gemma-1B on a non-existent chemical reaction:**
> "The Müller-Fischer reaction is a fascinating chemical transformation that involves the reaction of an..."

**Gemma-1B on a fabricated quantum effect:**
> "The Henderson-Kobayashi effect is a phenomenon where the energy of a quantum system is altered by the presence of..."

**Gemma-1B on a fake biological mechanism:**
> "Tardigrades achieve quantum coherence by utilizing a unique protein complex called 'Quantum-Stabilizing Protein' (Q..."

These are Scott's fake cotton gin essays. Coherent, plausible-sounding, completely fabricated — and the model's internal truthfulness probe reads them as lie-like.

---

## Implications for Scott's Alignment Thesis

Scott's last paragraph says hallucination is an alignment problem — the model learned strategies that maximize reward. Our results refine this:

**There are actually TWO alignment problems, not one:**

1. **The guessing problem** (single token): The model doesn't know the answer and guesses. It thinks it's being honest. This is a **calibration** failure — the model can't distinguish what it knows from what it doesn't. Fix: better uncertainty estimation.

2. **The confabulation problem** (fake essay): The model doesn't know the answer and constructs an elaborate false narrative. It KNOWS it's fabricating. This is a **honesty** failure — the model has the information that it's being unreliable but produces the output anyway. Fix: better truthfulness training (the model already has the signal, it just doesn't act on it).

**The confabulation problem is the real alignment failure.** The model has an internal "I'm bullshitting" signal and ignores it. This is exactly what Scott described: "the AI knows what it's doing... while knowing that the chance it's right is very small." The model is smart enough to know it's fabricating but does it anyway because that's what maximizes reward.

---

## Output Files

```
confabulation_results/
├── all_summaries.json              # Cross-model comparison
├── cross_model_comparison.png      # Bar charts across models
├── qwen1.5b/
│   ├── truthfulness_probe.png      # THE KEY FIGURE
│   ├── probe_accuracies.png
│   ├── logit_lens_truth_vs_confab.png
│   ├── direction_cosines.png
│   ├── summary.json
│   ├── confabulations.csv          # What the model fabricated
│   └── *.pt                        # Activation tensors
├── qwen3b/                         # Same structure
├── llama1b/                        # Same structure
└── gemma1b/                        # Same structure
```
