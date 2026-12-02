# LLM from Scratch

A small, end-to-end decoder-only Transformer built with PyTorch. The project covers byte-level BPE tokenization, TinyStories data preparation, causal language-model training, and autoregressive text generation.

## Project overview

- **Model:** 13.77M-parameter decoder-only Transformer with 6 layers, hidden size 384, 6 attention heads, and a 1,024-dimensional feed-forward network.
- **Core components:** causal self-attention, RoPE positional embeddings, RMSNorm, SwiGLU MLP blocks, and tied token embeddings/output weights.
- **Tokenizer:** byte-level BPE with an 8,192-token vocabulary.
- **Data pipeline:** streaming TinyStories preparation and memory-mapped token datasets.
- **Generation:** greedy decoding, temperature/top-k sampling, and optional key/value (KV) caching to avoid recomputing earlier tokens.
- **Training:** AdamW with linear warmup and cosine learning-rate decay; CUDA is used when available.

The implementation keeps the model and training steps visible as ordinary PyTorch code, so each part can be inspected and modified.

## Reference training run

The included run trained on 5 million TinyStories tokens, with 250,000 validation tokens, for 1,500 optimizer steps. It reached a validation loss of **2.3963** and an approximate perplexity of **10.98**.

![Training and validation loss](artifacts/figures/loss_curves.png)

![Learning-rate schedule](artifacts/figures/learning_rate.png)

More configuration and checkpoint metrics are in [`artifacts/results.md`](artifacts/results.md). Example generations are in [`artifacts/generation_samples.md`](artifacts/generation_samples.md).

## Setup

Requires Python 3.10 or newer.

```powershell
git clone https://github.com/Mihika1221/Decoder-Only-Transformer.git
cd Decoder-Only-Transformer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`. For GPU training, install a CUDA-enabled PyTorch build that matches your system.

## Train and generate

Prepare the TinyStories token data:

```bash
python scripts/prepare_data.py
```

Optionally retrain the tokenizer, then train the language model:

```bash
python scripts/train_tokenizer.py
python scripts/train.py
```

Generate text from the trained checkpoint:

```bash
python scripts/generate.py
```

Generation uses a KV cache by default and rebuilds it when the context window is full. Pass `use_cache=False` to `generate` to compare against uncached decoding. Prepared datasets and model checkpoints are written under `artifacts/data/` and `outputs/checkpoints/`; these generated files are excluded from Git. The repository includes the tokenizer and training plots, but not the dataset or model checkpoint.

## Repository layout

```text
src/llm/          Model, tokenizer, data, generation, and training modules
scripts/           Data preparation, training, generation, and plotting commands
tests/             Unit tests for model and data components
artifacts/         Training metrics, plots, tokenizer, and sample generations
```
