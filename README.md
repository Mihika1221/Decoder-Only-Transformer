# LLM from Scratch

A hands-on, end-to-end language-model project built with PyTorch. It starts with raw TinyStories text, converts it into tokens, trains a compact decoder-only Transformer, and generates new text from a prompt. The model, tokenizer, data pipeline, training loop, and decoding logic are implemented as inspectable project code.

## What the project demonstrates

- **Transformer architecture:** causal multi-head self-attention, rotary positional embeddings (RoPE), RMSNorm, SwiGLU feed-forward blocks, residual connections, and tied token-embedding/output weights.
- **Tokenizer:** a byte-level BPE tokenizer with an 8,192-token vocabulary, trained for the TinyStories experiment.
- **Data pipeline:** streams TinyStories, tokenizes examples, writes compact `uint16` token files, and reads training windows through memory-mapped datasets.
- **Pretraining:** AdamW optimization, gradient clipping, linear learning-rate warmup followed by cosine decay, periodic validation, and checkpoint saving.
- **Text generation:** greedy decoding or temperature/top-k sampling. Generation uses a key/value (KV) cache by default so it can reuse attention keys and values from earlier tokens; set `use_cache=False` to compare with recomputation.

The implementation is intentionally small enough to follow from input text through training and generation, while still including the main components used in a modern decoder-only language model.

## Model and experiment

| Setting | Reference run |
| --- | --- |
| Training corpus | TinyStories |
| Training / validation tokens | 5,000,000 / 250,000 |
| Tokenizer | Byte-level BPE, 8,192-token vocabulary |
| Parameters | 13.77 million |
| Transformer | 6 layers, hidden size 384, 6 attention heads, FFN size 1,024 |
| Context length / batch size | 256 / 32 |
| Optimizer | AdamW, weight decay 0.1 |
| Training schedule | 1,500 steps; 100-step warmup; peak LR 3e-4, minimum LR 3e-5 |
| Final validation result | Loss 2.3963; perplexity approximately 10.98 |

These are the recorded results for the included reference run, not a guarantee that a new run will reproduce the exact values. Hardware, software versions, and data preparation can affect results. The detailed metrics are in [`artifacts/results.md`](artifacts/results.md), with example outputs in [`artifacts/generation_samples.md`](artifacts/generation_samples.md).

## Training plots

The plot images below were already included in the downloaded project under `artifacts/figures/`; they were not created by this README edit. The plotting script, [`scripts/plot_training.py`](scripts/plot_training.py), reads `outputs/training_history.json` and writes these image files. That training-history JSON and model checkpoints are generated outputs and are not included in the repository.

- **Training and validation loss:** shows cross-entropy loss logged during optimization and periodic evaluation. Both curves trend down over the reference run.
- **Learning-rate schedule:** shows the initial warmup to the peak learning rate, followed by cosine decay.

<table>
  <tr>
    <td><img src="artifacts/figures/loss_curves.png" alt="Training and validation cross-entropy loss over optimizer steps" width="100%"></td>
    <td><img src="artifacts/figures/learning_rate.png" alt="Learning rate warmup and cosine decay" width="100%"></td>
  </tr>
  <tr>
    <td align="center">Training and validation loss</td>
    <td align="center">Learning-rate schedule</td>
  </tr>
</table>

Individual plots are also available as [`train_loss.png`](artifacts/figures/train_loss.png) and [`validation_loss.png`](artifacts/figures/validation_loss.png).

## Getting started

### Requirements

- Python 3.10 or newer
- PyTorch, NumPy, tqdm, Matplotlib, Hugging Face Datasets, and Tokenizers (installed from `pyproject.toml`)
- A CUDA-enabled PyTorch build for GPU training; the scripts fall back to CPU when CUDA is unavailable

### Install

```powershell
git clone https://github.com/Mihika1221/Decoder-Only-Transformer.git
cd Decoder-Only-Transformer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

For macOS or Linux, activate the environment with `source .venv/bin/activate` instead. For GPU training, install a PyTorch build compatible with your CUDA setup.

## Prepare data and train

The repository includes the trained tokenizer. Prepare the tokenized TinyStories data first:

```bash
python scripts/prepare_data.py
```

This streams the dataset and writes `artifacts/data/train.bin` and `artifacts/data/val.bin`. To train the tokenizer again instead, run:

```bash
python scripts/train_tokenizer.py
```

Then start model pretraining:

```bash
python scripts/train.py
```

The training script saves checkpoints under `outputs/checkpoints/` and writes training history under `outputs/`. Prepared data, history, and checkpoints are generated locally and excluded from Git.

## Generate text

After training has produced `outputs/checkpoints/checkpoint_step_1500.pt`, run:

```bash
python scripts/generate.py
```

The script uses the included tokenizer and demonstrates greedy decoding alongside temperature/top-k sampling. The generation function supports cached and uncached decoding; KV cache is for inference and is not used by the training loop.

## Run the tests

```bash
python -m pytest
```

The tests cover attention, Transformer blocks, the GPT model, RoPE, tokenization, dataset windows, and generation.

## Repository layout

```text
src/llm/
  model/       Transformer, attention, normalization, MLP, and RoPE modules
  data/        BPE tokenizer and memory-mapped dataset
  training/    Pretraining loop and optimizer schedule
  generation.py  Autoregressive decoding with optional KV caching
scripts/       Data preparation, tokenizer training, model training, generation, plots
artifacts/
  figures/     Included training and learning-rate plots
  tokenizer/   Trained TinyStories BPE tokenizer
  results.md   Reference model and training metrics
tests/         Unit tests for model, data, tokenizer, and generation components
```
