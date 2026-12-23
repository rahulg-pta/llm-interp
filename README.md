# llm-interp

A small GPT trained from scratch on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
(8 layers × 512, 29M parameters, val loss 1.333), used for learning mechanistic interpretability,
and for training cheaper models.

## Branches

### `main`: interpretability

Opens up the trained model with a series of lectures, simplest first (full list in
[roadmap.md](roadmap.md)):

1. the residual stream is a sum
2. logit lens
3. direct logit attribution
4. attention patterns
5. induction heads
6. ablation
7. activation patching
8. linear probes
9. superposition
10. sparse autoencoders
11. capstone

The lectures are notebooks in [src/interp/](src/interp/), with shared code in
[src/interp/hooks.py](src/interp/hooks.py) (load the model, `run_with_cache`, `decompose`).
The model, tokenizer and training code are in [src/gpt.py](src/gpt.py),
[src/tokenizer.py](src/tokenizer.py) and [src/train.py](src/train.py).

### `capabilities`: a cheaper TinyStories model

A speedrun: train a model that reaches the same val loss for less GPU money. The result was
**$0.19 instead of $0.70** (3.7× cheaper) on one H100 on [Modal](https://modal.com), using 2.7×
fewer tokens: Muon, a WSD schedule, ReLU², RoPE, U-net skips and QK-norm.
The write-up, with what helped and what didn't, is `src/speedrun/WRITEUP.md` on that branch.

## Setup

```bash
uv sync
```

This installs the project in editable mode, so `gpt`, `train` and `interp.hooks` import from any
file or notebook. GPU training runs on Modal ([modal_app.py](modal_app.py)).
