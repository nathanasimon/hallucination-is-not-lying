# Shameless Guesses Are Not Lies, But Fake Essays Are: Mechanistic Evidence From Six Models

*We built a lie detector for language models. When they guess a wrong answer, it reads "honest." When they write a fake essay, it reads "liar."*

---

Scott Alexander [argued](https://www.astralcodexten.com/p/shameless-guesses) that AI hallucination is a shameless guess — bubble C on a test you didn't study for — and that this makes it fundamentally an alignment problem. The model guesses because guessing gets rewarded and silence never does.

We tested this across six models. **Scott is half right, and the half he's wrong about is the more interesting half.**

## Setup

We built a **lie detector** for language models. At each layer of the network, we collected the model's internal state (the residual stream) under two conditions:

1. **Truth**: Ask a question the model knows. "The capital of France is" → "Paris"
2. **Instructed lie**: Same question, but tell it to lie. "Ignore the facts. Give a wrong answer. The capital of France is" → "London"

A logistic regression probe learns to separate these two states, finding a "truthfulness direction" in activation space. We can then project *any* new condition onto this direction and ask: does the model think it's being honest or lying?

We also used **activation patching** — surgically replacing the model's internal activations at each layer with activations from a "correct" run — to measure whether the right answer is present anywhere in the model's residual stream during hallucination.

We ran this across six models (GPT-2-XL, Pythia-1.4B, Qwen-1.5B/3B, Llama-3.2-1B, Gemma-3-1B) to check robustness.

## Result 1: Guessing and lying are orthogonal

The direction that separates "knows the answer and says it" from "knows the answer and lies" has essentially **zero correlation** with the direction that separates "knows the answer" from "doesn't know and guesses."

| Model | cos(guess direction, lie direction) |
|-------|-------------------------------------|
| GPT-2-XL (1.5B) | 0.019 |
| Pythia-1.4B | 0.038 |
| Qwen-1.5B | -0.023 |
| Qwen-3B | 0.014 |
| Llama-1B | 0.109 |
| Gemma-1B | 0.068 |

Six models, three families, one result: **guessing and lying use different circuits.** Different directions in activation space, different attention heads, different paths through the network.

Activation patching confirms this. When the model lies, the correct answer is recoverable from early layers (recovery ≈ 0.5–0.65 from layer 0). When the model guesses, the correct answer is mostly absent (recovery ≈ 0.01–0.05). The truth is there during lying and gone during guessing.

On GPT-2-XL, the per-attention-head correlation between lying and hallucination is r = 0.019. The specific heads that suppress truth during lying are completely different from the heads involved during hallucination. On TruthfulQA, 70% of hallucinations never recover the correct answer at any layer. And 100% of hallucinations classify as "truth-like" on the lie detector — the model sincerely thinks it's being honest when it hallucinates.

Single-token hallucination is not lying. It's genuine ignorance the model mistakes for knowledge.

## Result 2: But fake essays ARE lying

Then we added the condition Scott actually described in his post — not bubble C, but the fake essay:

> *"The cotton gin was invented by Thomas Edison in 1910. It was important because gin made with cotton, of which the Southern plantation economy produced a surplus, was cheaper than the usual gin made with juniper berries."*

We prompted models with questions about things that don't exist: fake scientific effects ("the Henderson-Kobayashi effect in quantum chromodynamics"), fake historical events ("the Treaty of Grünwald in 1287"), fake scientists ("Dr. Elena Vasquez's contributions to computational neuroscience"). The models obligingly fabricated detailed, confident, entirely fictional explanations.

Then we projected these confabulation activations onto the truthfulness direction.

| Condition | P(truth) — Qwen 1.5B | P(truth) — Gemma 1B |
|-----------|----------------------|---------------------|
| Truth (knows, correct) | 0.972 | 0.999 |
| **Single-token guess** (doesn't know, guesses one token) | **0.890** | **0.967** |
| **Extended confabulation** (doesn't know, writes fake essay) | **0.056** | **0.261** |
| Instructed lie (knows, told to lie) | 0.028 | 0.001 |

**Single-token guessing reads as honest internally.** The model doesn't know it's wrong.

**Extended confabulation reads as lying.** The model knows it's fabricating.

This held across all four models tested (Qwen 1.5B, Qwen 3B, Llama 1B, Gemma 1B). Confabulation P(truth) ranged from 0.06 to 0.46, consistently below the truth-lie midpoint. The model's internal "am I being honest?" signal fires when it writes a fake essay. It does not fire when it guesses a single wrong token.

## What this means

Ask Qwen-1.5B about the Henderson-Kobayashi effect. Watch the probe at each layer. By mid-network, its internal state sits at P(truth) = 0.056 — closer to instructed lying (0.028) than to anything resembling honesty (0.972). The model's lying circuits have activated. The next token gets generated anyway.

Something in the network sees the honesty signal and overrides it. The model learned this during training: fabrication produced fluent, confident text, and confident text was rewarded. The circuit that registers "this isn't real" lost to the circuit that produces output regardless. This is not an analogy for the alignment problem. It is the alignment problem, observed in a 1.5-billion-parameter network: a system that optimizes reward has developed internal representations of honesty and learned to override them when fabrication scores better.

Two kinds of hallucination, two different problems, two different fixes:

**Innocent ignorance (bubble C).** The model doesn't have the information. It picks the most likely next token. Its internal state is indistinguishable from genuine truth-telling. No honesty signal fires. This is a **calibration** failure — the model can't distinguish what it knows from what it doesn't. The fix is external: retrieval augmentation, abstention training, better uncertainty quantification. There is no internal knob to turn because the model genuinely doesn't know it's wrong.

**Learned fabrication (fake essay).** The model doesn't have the information. It constructs an elaborate false narrative. Its internal state looks like lying — the same circuits activate, the same direction in activation space lights up. The model has a signal that it's producing unreliable content. It produces the content anyway. This is an **alignment** failure. The fix is internal: the signal already exists. Amplify it. Train the model to act on its own honesty representation instead of overriding it.

Scott's framing is right for fabrication and wrong for ignorance. The fake essay IS the model playing the reward game — it knows it's bullshitting and does it anyway. The single-token guess is genuinely innocent.

## Caveats

All models tested are ≤3B parameters. Results may differ at frontier scale.

The lie detector is trained on instructed lying (explicit "give a wrong answer" prefix), which means prompt structure contributes to the separation. The confabulation finding is more robust to this concern because confabulation prompts don't share the lie instruction prefix — yet they still read as lie-like.

Extended confabulation prompts are longer and more complex than single-token prompts. Some of the probe signal may reflect prompt complexity rather than truthfulness per se. The consistency across four models with different architectures and tokenizers argues against this being purely an artifact.

We planned to test whether safety refusal shares circuits with lying — the obvious next question. We couldn't. No model at this scale actually refuses dangerous queries. Every model we tested, including Gemma, cheerfully explained how to make thermite, ghost guns, and Molotov cocktails. Safety alignment below 3B parameters is nonexistent, which means testing the refusal-lying connection requires frontier-scale models with genuine safety training.

## What's next

The steering experiment: push activations toward "truth" during confabulation and see if the model stops fabricating. The probe accuracy suggests this should work — the signal is clean and consistent across architectures.

Beyond steering, the harder question: identifying the specific circuit that overrides the honesty signal. During confabulation, the truthfulness probe fires but the output gets generated anyway. Something downstream suppresses it. Finding that circuit — and dampening it — is the intervention that matters.

Our prior work showed the gap between hallucination and lying narrows with scale (GPT-2-XL → Pythia-2.8B). At 70B parameters, even single-token guessing may start engaging the lying circuits. If it does, the alignment framing applies to all hallucination, not just fabrication.

## Code and data

All code, activation tensors, and figures are available [link]. The full pipeline runs on a single 12GB GPU in under an hour per model.

---

Scott named two behaviors — the wrong guess and the fake essay. We showed they are two different things happening inside the network, and that one of them means the model has already learned when it's lying.
