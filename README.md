# Hallucination is not lying

When a language model hallucinates a wrong answer, is it *lying* (the truth is inside, being
suppressed) or *confabulating* (the truth was never there)? This is a mechanistic-interpretability
study that answers it: **hallucination and lying use completely different internal machinery.** When
a model hallucinates, its own internal "am I being truthful?" signal reads *truthful* — it isn't
being deceptive; from the inside, it believes the wrong answer it's giving.

The finding replicates across **three model families** (GPT-2-XL, Pythia-2.8B, Qwen, Gemma,
Llama-1B), and the method that cleanly separates the conditions every time is a plain **linear
probe** on activations.

## Four independent lines of evidence

1. **Activation-patching recovery curves.** Patch clean-run activations into the
   hallucination/lie runs and watch the correct answer recover. **Lies recover early (~0.65 from
   layer 0)** — the truth is present and actively suppressed. **Hallucinations barely recover
   (~0.20–0.25)** — the truth largely isn't there. Area between the curves: 17.56.
2. **Different attention heads.** Correlation between lie-relevant and hallucination-relevant head
   effects is **r = 0.019 ≈ 0** — disjoint circuits. A specific "truth-suppression" head (L29 H5)
   drives lies but not hallucinations.
3. **Logit lens.** Under lying, the correct answer leads through layer 47 and is overridden only at
   the final layer. Under hallucination, the wrong answer was favored all along.
4. **The truthfulness direction.** Project onto a learned truth direction: lies sit at P(truth)≈0,
   truths at ≈1, and **hallucinations sit on top of the truths** — classified as truthful at every
   layer. This is the cleanest result.

Linear probes separate hallucination-vs-lie at **~100% accuracy at every layer**; the hardest cut
(truth vs. hallucination, both neutral prompts) is the only one that drops (68–84%).

## Scaling note (stated honestly)

Bigger models show *slightly* more early recovery during hallucination (GPT-2 124M: ~10% →
GPT-2-XL 1.5B: ~25%), weakly in the direction "more suppressed knowledge at scale." But even at
1.5B the dominant pattern is genuine ignorance, and on harder TruthfulQA questions 70% never
recover. The extrapolation to frontier scale is left as speculation, not a claim.

## Contents

```
WRITEUP.md, RESULTS.md          # the paper + full results (top-level GPT-2-XL study)
run_experiment.py, four_conditions.py, extension_*.py   # extraction + 13 analysis extensions
create_*_figure.py, view_conversation.py
notebooks/                       # llama8b base-vs-instruct, guessing
*.png, *.csv                     # all result figures and data tables
alignment_experiment/            # the cross-model replication
  RESULTS_{pythia,llama1b,qwen3b,gemma,confabulation}.md
  run_{pythia,llama1b,qwen3b,gemma,confabulation}.py
  experiment_design.md, FULL_RESEARCH_CONTEXT.md, SAE_LITERATURE_REVIEW.md, lesswrong_post.md
  <model>_results/               # per-model figures
```

The multi-GB activation tensors (`*_acts.pt`, etc.) are intentionally **not** committed — they're
regenerable from the `run_*.py` scripts. Figures and CSVs are checked in so the results are
readable without rerunning anything.

## Where this sits in the larger story

One of five linked repos applying **linear probes on frozen activations** to safety/auditing
questions. The companion **probe-method-comparison** repo shows why linear (not SAE) probes are the
ones that generalize.

## License

MIT — see [LICENSE](LICENSE). Original research by Nathan Simon.
