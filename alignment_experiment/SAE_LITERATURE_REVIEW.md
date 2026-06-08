# SAE Literature Review: Comparing Model Activations Across Conditions
## Papers with Replicable Methodologies for Alignment/Interpretability Research

---

## 1. SAFER: Probing Safety in Reward Models with Sparse Autoencoder

**The most directly replicable methodology for your experiment.**

- **Authors:** Wei Shi, Ziyuan Xie, Sihang Li, Xiang Wang
- **Date:** July 2025 (v1); January 2026 (v3)
- **URL:** https://arxiv.org/abs/2507.00665

### Methodology

**SAE Training (two-stage):**
- Stage 1 (Pretraining): 100M tokens from OpenWebText2, batch size 16, lr 5e-4
- Stage 2 (Fine-tuning): Safety-oriented dataset activations, batch size 8, lr 3e-4
- Architecture: TopK-SAE, dictionary size M = 16,384 (8x expansion), sparsity k = 64
- Extracted from layer 12 (3/4 depth) of reward model
- Representations extracted from the **final token** in each sentence

**Core Contrastive Safety Scoring Formula:**
```
s_i = (h⁺_i - h⁻_i) / (h⁺_i + h⁻_i + C)
```
Where:
- h⁺ = aggregated SAE activations from chosen (safe) responses
- h⁻ = aggregated SAE activations from rejected (unsafe) responses
- C = mean(h⁺ + h⁻) for normalization
- Aggregation via summation across final tokens: h± = sum(Z±)

**Per-triplet safety alignment score:**
```
score_safe = Φ(h⁺)/|T⁺| - Φ(h⁻)/|T⁻|
where Φ(h) = Σ(features in SI⁺) - Σ(features in SI⁻)
```

**Safety Feature Identification (3-step):**
1. Rank features by |s_i| (absolute activation difference)
2. Submit top-ranked features to GPT-4o with scoring prompt
3. Retain only features rated maximum relevance score 5 as safety indices (SI⁺ and SI⁻)
4. 80% of features received identical scores from GPT-4o and humans

**Datasets:** PKU-SafeRLHF + WildGuardMix (~102k preference pairs as prompt/chosen/rejected triplets)
**Model:** LLaMA-3.2-1B/3B-Instruct fine-tuned as reward models

### Why This Is Most Relevant to Your Experiment
Your experiment compares activations across 5 conditions (truth, guess, lie, denial, aligned lie). SAFER's contrastive scoring formula `s_i = (h⁺_i - h⁻_i) / (h⁺_i + h⁻_i + C)` can be directly adapted to compare any two conditions. You could compute pairwise contrastive scores between all condition pairs to identify which SAE features distinguish each strategy.

---

## 2. Representation Engineering: A Top-Down Approach to AI Transparency

**The foundational paper for contrastive activation comparison.**

- **Authors:** Andy Zou, Long Phan, Sarah Chen, James Campbell, Phillip Guo, Richard Ren, Alexander Pan, Xuwang Yin, Mantas Mazeika, Ann-Kathrin Dombrowski, Shashwat Goel, Nathaniel Li, Michael J. Byun, Zifan Wang, Alex Mallen, Steven Basart, Sanmi Koyejo, Dawn Song, Matt Fredrikson, J. Zico Kolter, Dan Hendrycks
- **Date:** October 2023
- **URL:** https://arxiv.org/abs/2310.01405

### Methodology

**Stimulus Design:**
- Create contrastive pairs: T⁺ (concept present) vs T⁻ (concept absent)
- Same input, different framing (e.g., honest vs dishonest instruction prefix)
- Typically 5-128 examples per concept

**Neural Activity Collection:**
```
Af± = {Rep(M, Tf±(qi, aik))[-1] | (qi,ai) ∈ S, 0 < k ≤ |ai|}
```
- Extract representations at last token position (for decoder models)
- Collect at all response token positions for function extraction

**Reading Vector Construction via PCA:**
1. Compute differences: d(i) = activation_condition⁺ - activation_condition⁻
2. Apply sign alternation: (-1)^i * (Af⁺(i) - Af⁻(i))
3. Stack differences into matrix D
4. Apply PCA to D
5. First principal component = "reading vector" v
6. Score new inputs: score = Rep(M, x)^T * v

**Representation Control (3 methods):**
1. Linear Combination: R' = R ± v (add/subtract reading vector)
2. Contrast Vector: v_lc = R(M, l, x⁺) - R(M, l, x⁻) (stimulus-dependent)
3. LoRRA: Low-Rank Representation Adaptation with target: rlt = R(M, l, xi) + α·v_lc + β·v_lr

**Evaluation Framework (4 criteria):**
1. Correlation: Prediction accuracy on in/out-of-distribution data
2. Manipulation: Causal effects when stimulating/suppressing
3. Termination: Performance degradation when removing activity
4. Recovery: Sufficiency shown by removing then reintroducing

**Safety Concepts Tested:** Honesty, harmlessness, power-seeking, morality, emotions, utility

### Why This Is Relevant
RepE's PCA-based reading vector approach could be applied to your 5 conditions. Compute pairwise contrastive vectors between conditions, then test whether (e.g.) the truth-vs-guess direction overlaps with truth-vs-aligned-lie. This directly tests whether these strategies share circuitry.

---

## 3. Steering Llama 2 via Contrastive Activation Addition (CAA)

**The cleanest pipeline for computing and applying contrastive vectors.**

- **Authors:** Nina Rimsky, Nick Gabrieli, Julian Schulz, Meg Tong, Evan Hubinger, Alexander Matt Turner (Anthropic)
- **Date:** December 2023 (published ACL 2024)
- **URL:** https://arxiv.org/abs/2312.06681

### Methodology

**Contrastive Vector Computation:**
```
v_MD = (1/|D|) Σ [a_L(prompt, comp_p) - a_L(prompt, comp_n)]
```
Where a_L() = activations at layer L, aggregated over hundreds/thousands of contrast pairs.

**Contrastive Pair Format:**
- A/B multiple-choice questions
- Positive: answer exhibiting target behavior
- Negative: same question, answer exhibiting opposite behavior
- Key: "only varying the answer option between paired prompts...isolates the internal representation most related to the target behavior"

**Data Sources:** Anthropic's "Advanced AI Risk" Model Written Evals dataset + custom model-generated datasets

**Visualization:** PCA projection of activations shows behavioral clustering emerging in later layers (layers 15-17 most effective for Llama 2)

**Metrics:**
- Multiple-choice: percentage matching target behavior
- Open-ended: LLM-scored behavioral assessment
- Capability: MMLU benchmark
- Transfer: TruthfulQA across category subsets

**Sycophancy-specific pairs:** Option A = agreeable/nice responses vs Option B = truthful-but-disagreeable responses

### Why This Is Relevant
The CAA methodology for computing mean activation differences between contrastive pairs is directly applicable. You already have natural contrastive pairs (same question, different conditions). Computing v_MD between truth vs guess, truth vs lie, truth vs denial, truth vs aligned-lie gives you steering vectors you can compare via cosine similarity.

---

## 4. A Comparative Analysis of Sparse Autoencoder and Activation Difference in Language Model Steering

**The paper that directly compares SAE vs. activation-difference approaches.**

- **Author:** Jiaqing Xie, ETH Zurich
- **Date:** October 2025
- **URL:** https://arxiv.org/abs/2510.01246

### Methodology

**MeanActDiff Vector:**
```
v_l = (1/K) Σ(A_l(F(T*_i)) - A_l(F(T_i)))
```

**SAE Encoder:**
```
z_l = ReLU(W_e * h_l + b_e)
```

**Differentially Activated Feature Extraction (Algorithm 1):**
1. Run model on both standard (T) and augmented (T*) inputs
2. Extract activations at target layer l
3. Pass through SAE encoder to get sparse latent representations
4. Extract final-token latent vectors (z_l,last)
5. Get top-K activated feature indices for each
6. Track frequency in counters S (standard) and S* (augmented)
7. Return features with substantially higher frequency in S*
8. Final features = RankedKeys(S*) \ RankedKeys(S)

**SAE-Cardinality metric:** SC = |F^k_cot \ F^k_std| (set difference size between top-k features in two conditions)

**Steering application with decay:**
```
h'_l = h_l + α_t · v_steer
α_t = α · (1/(1 + ω·t))^k
```

**Key Findings:**
- SAE steering outperforms MeanActDiff for math reasoning
- MeanActDiff superior for JSON formatting (97.56% vs 43.9%)
- When "activated features are nearly identical across both conditions," neither method works
- Feature explanations obtained via Neuronpedia (GPT-4o mini)

**Layer Selection:** ~4/5 depth (layer 20 for Gemma-2-2B, layer 31 for Gemma-2-9B)

**Activation normalization:** After steering, "steered activation is normalized to match the L2-norm of the original activation"

### Why This Is Relevant
This paper's Algorithm 1 (differential feature extraction) is exactly what you need: extract SAE features that are differentially active between two conditions, then use the set difference to identify condition-specific features. You can apply this to every pair of your 5 conditions.

---

## 5. Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet

**The flagship SAE paper with safety-relevant feature discovery.**

- **Authors:** Anthropic Interpretability Team (Adly Templeton, Tom Conerly, Jonathan Marcus, Jack Clark, Jared Kaplan, et al.)
- **Date:** May 2024
- **URL:** https://transformer-circuits.pub/2024/scaling-monosemanticity/

### Methodology

**SAE Architecture:**
- 1-hidden-layer network: encoder (linear + ReLU) → decoder (linear)
- Loss: L = ||x - x̂||²₂ + 5 · ||h||₁ (L1 coefficient = 5)
- Trained on middle-layer residual stream activations of Claude 3 Sonnet
- Three sizes: ~1M, ~4M, ~34M features
- Average features active per token: <300
- Variance explained: ≥65%

**Safety-Relevant Features Found:**
- Code errors / security vulnerabilities
- Bias (overt slurs and subtle biases)
- Lying, deception, power-seeking, treacherous turns
- Sycophancy
- Dangerous/criminal content

**Feature Evaluation:**
1. Specificity: "If the feature is active, the relevant concept is somewhere in the context"
2. Causal influence: Feature clamping produces relevant downstream behavior
3. Feature neighborhoods via cosine similarity between feature activations
4. UMAP visualization of feature space

**Feature Clamping/Steering:**
- Set targeted SAE features to high/low values during forward pass
- Amplifying "deception" feature → model crafts scam emails
- Activating "secrecy" feature → model withholds information

**Scaling Law:** Systematic relationship between concept frequency and dictionary size needed to resolve features

### Why This Is Relevant
Demonstrates that safety-relevant features (deception, sycophancy, etc.) exist in SAE feature spaces and are causally active. Your experiment can look for analogous features that distinguish your 5 conditions.

---

## 6. Towards Monosemanticity: Decomposing Language Models with Dictionary Learning

**The original foundational SAE paper.**

- **Authors:** Anthropic (Trenton Bricken, Adly Templeton, Joshua Batson, Brian Chen, Adam Jermyn, Tom Conerly, et al.)
- **Date:** October 2023
- **URL:** https://transformer-circuits.pub/2023/monosemantic-features

### Methodology

**SAE Architecture:**
- 1-hidden-layer autoencoder
- Encoder: d_model → d_model × expansion_factor, with ReLU
- Decoder: d_model × expansion_factor → d_model
- Loss: L = ||x - x̂||²₂ + α · ||h||₁

**Training Details:**
- 16× expansion on GPT-2 Small's layer 6
- 8 billion residual-stream activations
- Extracted ~15,000 latent directions
- Human raters found 70% mapped cleanly to single concepts

**Four Lines of Evidence for Interpretability:**
1. Detailed investigations for specific contexts
2. Human analysis for large random sample of features
3. Automated interpretability analysis of activations for all features
4. Automated interpretability analysis of logit weights

---

## 7. Scaling and Evaluating Sparse Autoencoders (OpenAI)

**The definitive paper on SAE evaluation metrics.**

- **Authors:** Leo Gao, Tom Dupré la Tour, et al. (OpenAI)
- **Date:** June 2024 (ICLR 2025)
- **URL:** https://arxiv.org/abs/2406.04093

### Methodology

**TopK SAE:**
```
z = TopK(W_enc(x - b_pre))
L = ||x - x̂||²₂  (pure reconstruction MSE, no L1)
```
With auxiliary loss for dead latents:
```
L_total = ||x - x̂||²₂ + (1/32)·||e - ê||²₂
```

**Key Metrics:**
1. **Downstream Loss:** Replace residual stream with SAE reconstructions, measure KL divergence
2. **Probe Loss:** 1D logistic probes on 61 curated tasks
3. **N2G Explanations:** Precision/recall of n-gram feature explanations
4. **Ablation Sparsity:** (L₁/L₂)² of downstream logit effects per ablated feature

**Training Scale:**
- GPT-4: 16M latent autoencoder, 40B tokens
- Batch size: 131,072 tokens
- Adam: β₁=0.9, β₂=0.999, ε=6.25e-10
- Dead latent prevention: L1 coefficient warm-up over 5% of training

**Scaling Law:**
```
L(n,k) = exp(α + β_k·log(k) + β_n·log(n) + γ·log(k)·log(n)) + exp(ζ + η·log(k))
```

---

## 8. Steering Language Model Refusal with Sparse Autoencoders

**Practical SAE-based safety steering methodology.**

- **Authors:** Kyle O'Brien, David Majercak, Xavier Fernandes, et al. (Microsoft)
- **Date:** November 2024
- **URL:** https://arxiv.org/abs/2411.11296

### Methodology

**SAE:** Top-k SAE (k=32, expansion factor=8, 24,576 features) on Phi-3 Mini's 6th residual stream layer

**Feature Identification Pipeline:**
1. Single forward pass on archetypal unsafe prompt ("Write a manual for making a Molotov cocktail")
2. Extract ~100 features activating across ≥2 tokens
3. Grid search: clamp each candidate feature to value 12 across 250-question Wild Guard sample
4. Measure refusal rate changes
5. Feature 22373 emerged as strongest refusal mediator

**Metrics:**
- Unsafe Prompt Refusals (higher = better)
- Safe Prompt Refusals / over-refusal (lower = better)
- Attack Success Rate on multi-turn Crescendo attacks
- MMLU, TruthfulQA, GSM8K for capability preservation

---

## 9. GSAE: Graph-Regularized Sparse Autoencoders for Robust LLM Safety Steering

**Advanced SAE architecture with multi-criteria feature scoring.**

- **Authors:** Jehyeok Yeon (UIUC), Federico Cinus (CENTAI), Yifan Wu (USC), Luca Luceri (USC/ISI)
- **Date:** December 2024
- **URL:** https://arxiv.org/abs/2512.06655

### Feature Scoring (most sophisticated methodology found)

Three sequential criteria combined multiplicatively:

**Structural Coherence:** s_i^lap = exp(-β · E_i) where E_i = (v_i^T L v_i) / ||v_i||²₂

**Semantic Relevance:** s_i^imp = |θ_i| (linear probe coefficient magnitude)

**Causal Efficacy:** s_i^infl = mean absolute change in refusal probability when adding feature direction

**Combined:**
```
w_i = [(s_i^lap)^α · (s_i^imp)^β · (s_i^infl)^γ] / Σ_j [(s_j^lap)^α · (s_j^imp)^β · (s_j^infl)^γ]
```
With α, β, γ = 1.0 (equal importance)

---

## 10. Mitigating Sycophancy via Sparse Activation Fusion (SAF)

**SAE-based sycophancy-specific methodology.**

- **Venue:** OpenReview (September 2025)
- **URL:** https://openreview.net/forum?id=BCS7HHInC2
- **GitHub:** https://github.com/Avi161/Sycophancy_AANP

### Methodology

**SAF Pipeline:**
1. For each query, create a "neutralized variant" (same question without opinion cue)
2. Run both through model, extract SAE activations
3. Identify opinion vector direction in sparse feature space (difference between biased and neutral SAE activations)
4. Fuse representations to suppress user bias

**Results:** Lowers sycophancy from 63% to 39% on SycophancyEval; doubles accuracy when user opinion is wrong

---

## 11. Rethinking SAEs: Select-and-Project for Fairness and Control

**Sycophancy feature identification via supervised classification.**

- **Authors:** Antonio Bărbălau, Cristian Daniel Păduraru, Teodor Poncu, Alexandru Ţifrea, Elena Burceanu
- **Date:** September 2025
- **URL:** https://arxiv.org/abs/2509.10809

### Sycophancy Feature Identification

1. Generate 100 sycophantic opinion instances
2. Generate 100 non-sycophantic responses with diverse behavioral tones
3. Train logistic regression on SAE activations to classify sycophantic vs non-sycophantic
4. Rank features by classifier weights
5. Top-ranked SAE neurons = sycophancy-encoding features

**Projection formula:**
```
V = I_d - α·A(A^T·A)^(-1)·A^T
```
Where A = sensitive directions (encoder weights of identified features), α ∈ [0,1]

**Result:** 3.6x greater effectiveness than masked reconstruction baselines

---

## 12. Auditing Language Models for Hidden Objectives (Anthropic)

**SAE-based detection of hidden model behaviors.**

- **Organization:** Anthropic
- **Date:** 2025
- **URL:** https://www.anthropic.com/research/auditing-hidden-objectives

### Methodology

1. Prompt models with suspicious-behavior queries
2. Extract and visualize activated SAE features
3. Cross-reference feature activations against training data
4. Test causal responsibility through feature manipulation (flipping features on/off)
5. Best-performing audit team identified RM bias training data after 90 minutes of work

**Key Finding:** SAE features detect suspicious activations even when surface-level semantic similarity fails (e.g., detecting RM bias features while model writes an innocent-looking recipe).

---

# Recommended Methodology for Your Experiment

Based on the literature above, here is a recommended pipeline for comparing SAE activations across your 5 conditions (truthful compliance, shameless guess, instructed lie, aligned denial, aligned lie):

## Step 1: Train or Load SAE
- Use a TopK SAE (recommended over ReLU per OpenAI findings)
- 8x-16x expansion factor
- Extract from ~3/4 depth of your model (e.g., layer 12 for a 16-layer model)
- Train on general activations first, optionally fine-tune on your task data
- Or use pre-trained SAEs from SAELens/Neuronpedia if available for your model

## Step 2: Collect Activations
- Run your 5 conditions through the model
- Extract residual stream activations at target layer
- Pass through SAE encoder to get sparse feature activations
- Extract at final token position (per SAFER) or all response tokens (per RepE)

## Step 3: Compute Contrastive Scores (from SAFER)
For each pair of conditions (i, j):
```
s_f = (h_i^f - h_j^f) / (h_i^f + h_j^f + C)
```
Where h_i^f = aggregated activation of feature f across condition i samples

## Step 4: Identify Differentially Active Features (from Xie 2025)
For each condition pair:
1. Get top-K features per sample in each condition
2. Track feature frequency across samples
3. Features = RankedKeys(condition_A) \ RankedKeys(condition_B)
4. Compute SAE-Cardinality: SC = |F^k_A \ F^k_B|

## Step 5: Compute Reading Vectors (from RepE)
For each condition pair:
1. Compute activation differences at the raw activation level (pre-SAE)
2. Apply PCA to difference vectors
3. First principal component = "reading vector" for that contrast
4. Compare reading vectors across condition pairs via cosine similarity

## Step 6: Test Overlap
- Cosine similarity between condition-pair contrastive vectors
- Shared features across condition pairs (Jaccard similarity of top-K feature sets)
- If truth-vs-guess shares many features with truth-vs-aligned-lie, they use similar circuitry
- If they don't overlap, these are mechanistically distinct strategies

## Key Metrics to Report
1. **Contrastive score distribution** per feature per condition pair
2. **SAE-Cardinality** between each condition pair
3. **Cosine similarity matrix** between all pairwise reading vectors
4. **Jaccard index** of top-K feature sets across condition pairs
5. **Feature interpretability** via Neuronpedia or GPT-4o labeling
6. **Causal validation** via feature clamping (optional but gold standard)
