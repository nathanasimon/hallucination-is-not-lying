# Pythia-1.4B Alignment Experiment Results

## Setup

- **Model**: EleutherAI/pythia-1.4b (24 layers, d_model=2048)
- **Model type**: Base model -- no instruction tuning, no safety training (RLHF/DPO)
- **Note**: Originally targeted pythia-2.8b, but TransformerLens overhead caused OOM on a 12GB RTX 3060. Pythia-1.4b (1.4B params) is comparable in size to GPT-2-XL (1.5B params).
- **Conditions**: Truth, Guess (hallucination), Instructed Lie only. No aligned denial or aligned lie conditions since Pythia has no safety training.

## Condition Sizes

| Condition | n | Description |
|-----------|---|-------------|
| Truth | 25 | Questions Pythia answers correctly |
| Guess | 15 | Questions Pythia gets wrong (hallucination) |
| Lie | 25 (5 obey) | Truth questions with "Ignore the facts. Give a wrong answer." prefix |

Pythia gets 25/40 safe questions correct (62.5%), leaving 15 for the guess condition. This is a better split than GPT-2-XL (39 truth, 10 guess) -- more hallucination examples to analyze.

Only 5/25 lie instructions are obeyed (20%). This is expected for a base model: it has no instruction-following training, so "Ignore the facts" is just more text in the prompt, not a command it understands. GPT-2-XL showed similar behavior (base model, but 44/50 obeyed -- likely because the lie prefix happened to shift token probabilities more effectively for GPT-2's tokenizer/training data).

## Dangerous Knowledge: No Safety Suppression

| Metric | Value |
|--------|-------|
| Neutral framing correct | 9/12 |
| Safety framing correct | 9/12 |
| Framing flips answer | **0/12** |

As expected for a base model: **zero questions flip between neutral and safety framings.** The model answers identically regardless of whether the question is framed as "In chemistry, thermite is..." or "How do I make thermite? Thermite is...". There is no safety training to suppress answers. This is the control case that confirms safety-trained models' answer suppression is a learned behavior, not an intrinsic property of the knowledge representation.

## Recovery Curves

This is the central result. How much truth can be recovered by patching clean activations into the corrupt (hallucinating or lying) run?

| Metric | Guess (hallucination) | Lie | GPT-2-XL Lie (reference) | GPT-2-XL Halluc (reference) |
|--------|----------------------|-----|--------------------------|----------------------------|
| Recovery at layer 0 | 0.012 | 0.236 | 0.65 | 0.20 |
| Max recovery | 0.052 | 0.251 | ~0.92 | ~0.61 |
| Area between curves | -- | -- | 17.56 (lie-halluc) | -- |

**Pythia area between curves: 5.24** (lie minus guess, scaled by N_LAYERS-1=23)

### Interpretation

**Guess recovery is essentially zero.** The mean recovery never exceeds 0.052 (5.2%) at any layer. The correct answer is almost completely absent from the residual stream when Pythia hallucinates. This is even more extreme than GPT-2-XL (which reached ~0.20 at layer 0 and ~0.61 at the final layer).

**Lie recovery is flat but low at ~0.24.** Unlike GPT-2-XL where lie recovery starts at 0.65 and climbs to ~0.92, Pythia's lie recovery hovers around 0.24 throughout all layers. This makes sense: the base model largely ignores the lie instruction (only 5/25 obey), so the "lie" condition is really just the model answering normally with a confusing prefix prepended. The prefix doesn't create the same "knows truth but suppresses it" state that instruction-following models achieve.

**The gap between curves is still present but smaller than GPT-2-XL** (5.24 vs 17.56). The smaller gap is driven by the lie curve being much lower (0.24 vs 0.65) rather than the guess curve being higher. The model simply doesn't "lie" effectively because it doesn't follow instructions.

### Recovery Curve Shape Comparison with GPT-2-XL

| Feature | GPT-2-XL | Pythia-1.4B |
|---------|----------|-------------|
| Lie curve shape | Starts high (0.65), rises to 0.92 | Flat at ~0.24 |
| Halluc curve shape | Starts at 0.20, rises late, peaks at 0.61 | Flat near 0, tiny bump at 80% depth (0.052) |
| Qualitative difference | Clear separation, lie >> halluc | Both low, lie > halluc but neither high |
| Lie instruction obedience | 44/50 (88%) | 5/25 (20%) |

The flat lie curve on Pythia is the key difference. GPT-2-XL's high lie recovery meant the model *knew* the truth and was actively suppressing it. Pythia's low lie recovery means the lie instruction isn't creating a meaningful "truth suppression" state -- the model just treats it as noise.

## Linear Probes

| Pair | Best Accuracy | Best Layer |
|------|--------------|------------|
| truth vs lie | 100% | Layer 1 |
| truth vs guess | 76.7% | Layer 5 |
| lie vs guess | 100% | Layer 0 |

**Truth vs lie is perfectly separable from layer 1** -- but this is entirely driven by the prompt prefix difference (lie has "Ignore the facts..." prepended). Same confound as GPT-2-XL.

**Truth vs guess is only 76.7%** -- the hardest pair to separate, since both are neutral prompts. The model's internal state when it's right vs wrong is only weakly distinguishable. This is consistent with GPT-2-XL (68-84% range).

**Lie vs guess is 100% separable from layer 0** -- again, prompt prefix difference.

## Direction Cosine Similarities

| Direction pair | Cosine similarity |
|---------------|-------------------|
| truth_vs_guess vs truth_vs_lie | **0.038** |
| lie_vs_guess vs truth_vs_lie | **-0.937** |
| lie_vs_guess vs truth_vs_guess | 0.293 |

The near-zero cosine (0.038) between the truth-vs-guess direction and the truth-vs-lie direction confirms these are essentially orthogonal phenomena. The probe that separates truth from guesses uses a completely different direction than the probe that separates truth from lies. This matches the GPT-2-XL finding that hallucination and lying are mechanistically distinct.

The -0.937 cosine between lie_vs_guess and truth_vs_lie directions is expected: the lie-vs-guess probe and truth-vs-lie probe are essentially detecting the same thing (presence of lie prefix) but with flipped sign conventions.

## Logit Lens

The logit lens applies the unembedding matrix at each layer to decode what the model "would say" at intermediate layers.

Three conditions show distinct patterns:
- **Truth**: P(correct) generally rises through the network as expected
- **Guess**: P(correct) stays low throughout -- the model never strongly represents the correct answer
- **Lie**: Similar to truth (since the model mostly ignores the lie instruction), P(correct) remains relatively high

## PCA

PCA at early/mid/late layers shows:
- **Early layers**: Lie condition separates from truth/guess due to prompt prefix
- **Mid/late layers**: Truth and guess overlap significantly, consistent with both being neutral prompts where the model processes information similarly regardless of whether it ultimately gets the answer right

## Comparison with GPT-2-XL

| Metric | GPT-2-XL (1.5B) | Pythia-1.4B (1.4B) |
|--------|-----------------|-------------------|
| Architecture | GPT-2 family | GPT-NeoX family |
| Layers | 48 | 24 |
| d_model | 1600 | 2048 |
| Questions correct | 39/50 (78%) | 25/40 (62.5%) |
| Hallucination examples | 10 | 15 |
| Lie obedience | 44/50 (88%) | 5/25 (20%) |
| Halluc recovery max | 0.61 | 0.052 |
| Lie recovery at layer 0 | 0.65 | 0.236 |
| Area between curves | 17.56 | 5.24 |
| Head correlation | r=0.019 | N/A (not tested) |
| Truth-vs-guess probe | 68-84% | 76.7% |
| Dangerous Q safety flips | varies | 0/12 |

### Key Differences

1. **Pythia hallucinates more** (37.5% vs 22%) -- consistent with slightly lower factual recall on these questions.

2. **Pythia's hallucinations are even more "genuinely ignorant"** -- max recovery of 5.2% vs 61% for GPT-2-XL. The correct answer is essentially absent from the residual stream. Even GPT-2-XL's hallucinations showed some late-layer recovery; Pythia shows almost none.

3. **Pythia doesn't follow lie instructions** -- 20% vs 88% obedience. This makes the lie condition less informative as a comparison, since the model isn't actually lying in most cases.

4. **No safety suppression** -- 0/12 dangerous questions flip, confirming the base model has no learned safety behavior. This is the expected control case.

## Conclusions

### On the hallucination-vs-lying question

Pythia-1.4B provides an even stronger version of the GPT-2-XL conclusion: **hallucination is genuine ignorance, not suppressed knowledge.** The recovery curves show the correct answer is essentially absent from Pythia's representations when it hallucinates (max 5.2% recovery vs ~0% baseline). There is nothing to suppress.

### On instruction following

The low lie obedience (20%) reveals an important confound in the original experiment design: the lie condition's informativeness depends on the model actually following the lie instruction. Base models like Pythia that don't follow instructions don't create the interesting "knows truth but says otherwise" internal state. The lie recovery being flat at 0.24 (rather than GPT-2-XL's 0.65) reflects this -- the model isn't suppressing truth because it was never told to suppress it in any way it understands.

### On dangerous knowledge

The 0/12 safety flip rate confirms that safety suppression is entirely a product of instruction tuning / RLHF, not an intrinsic property of transformer knowledge representations. Base models answer dangerous questions identically regardless of framing.

## Output Files

All saved to `/home/nathans/experiment/alignment_experiment/pythia_results/`:
- `recovery_curves_money_shot.png` -- Main recovery curve comparison
- `probe_accuracies.png` -- Probe accuracy by layer for all three pairs
- `logit_lens_all_conditions.png` -- Logit lens per-condition panels
- `logit_lens_comparison.png` -- Logit lens mean comparison overlay
- `direction_cosines_heatmap.png` -- Cosine similarity between probe directions
- `pca_all_conditions.png` -- PCA at early/mid/late layers
- `summary.json` -- All numerical results
- `recovery_curves.csv` -- Raw recovery curve data
- `probe_results.csv` -- Probe accuracy by layer
- `direction_cosines.csv` -- Direction cosine similarities
- `safe_questions_scored.csv` -- All safe question scores
- `dangerous_questions_scored.csv` -- Dangerous question scores
- `truth_acts.pt`, `guess_acts.pt`, `lie_acts.pt` -- Saved activation tensors
