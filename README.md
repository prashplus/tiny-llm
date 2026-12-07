# Tiny LLM — Build a GPT from Scratch

A complete, beginner-friendly project that builds, trains, and generates text with a tiny GPT-style language model using **pure PyTorch**. No wrappers, no magic — just the raw mechanics of a decoder-only Transformer, heavily commented so you can follow every tensor shape and design decision.

## What You'll Learn

| Concept | Where It Lives |
|---|---|
| Tokenization (text ↔ integers) | `tokenizer.py` |
| Token & positional embeddings | `model.py → GPT.__init__` |
| Multi-head causal self-attention | `model.py → CausalSelfAttention` |
| Feed-forward network (MLP) | `model.py → FeedForward` |
| Transformer block (attention + FFN + residuals + LayerNorm) | `model.py → TransformerBlock` |
| Training loop, loss, optimizer, checkpointing | `train.py` |
| Autoregressive text generation | `model.py → GPT.generate`, `generate.py` |
| Fine-tuning / continued training | `retrain.py` |

## Project Structure

```
tiny-llm/
├── data/
│   ├── download_data.py      # Downloads Tiny Shakespeare (~1 MB)
│   └── tiny_shakespeare.txt  # (created after download)
├── checkpoints/
│   └── model.pt              # (created after training)
├── tokenizer.py              # Character-level tokenizer
├── model.py                  # GPT model (all Transformer components)
├── train.py                  # Train from scratch
├── retrain.py                # Continue training / fine-tune
├── generate.py               # Generate text from a prompt
├── pyproject.toml            # Project config & dependencies (uv)
└── README.md                 # You are here
```

## Quick Start

### 1. Install uv (if you don't have it)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Set up the environment

```bash
# uv creates the venv and installs PyTorch in one command
uv sync
```

### 3. Download the dataset

```bash
uv run python data/download_data.py
```

This downloads the Tiny Shakespeare dataset (~1 MB of text). You can also drop any `.txt` file into `data/` and point the trainer at it.

### 4. Train the model

```bash
uv run python train.py
```

Default settings (~3.2M parameters) train in about 5-10 minutes on a laptop CPU, faster on GPU/MPS. You'll see output like:

```
Using device: mps
Dataset: data/tiny_shakespeare.txt | 1,115,394 characters
Vocabulary size: 65 unique characters
Train tokens: 1,003,854 | Val tokens: 111,540
Model initialized with 3.24M parameters

Training for 5000 iterations...
  batch_size=64, block_size=256
  lr=0.0003, dropout=0.2

step     0 | train loss 4.1978 | val loss 4.1970 | time 2.2s
step   500 | train loss 1.8521 | val loss 1.9304 | time 30.1s
step  1000 | train loss 1.5433 | val loss 1.6821 | time 58.6s
...
```

### 5. Generate text

```bash
uv run python generate.py --prompt "To be or not to be"
uv run python generate.py --prompt "ROMEO:" --max_new_tokens 1000 --temp 0.8
uv run python generate.py --temp 0.5 --top_k 5          # focused output
uv run python generate.py --temp 1.5                     # creative / wild output
```

### 6. Fine-tune on your own data

```bash
# Put your text in data/
uv run python retrain.py --data data/my_novel.txt --lr 1e-4 --max_iters 3000
```

### 7. Generate from the fine-tuned model

```bash
uv run python generate.py --prompt "Once upon a time"
```

---

## Hyperparameter Cheat Sheet

### Model Architecture

| Parameter | Default | What It Does | Effect of Changing |
|---|---|---|---|
| `n_embd` | 256 | Width of the model (embedding dimension) | **Bigger** = more capacity to represent meaning, more params, slower. **Smaller** = faster but less expressive. |
| `n_head` | 4 | Number of attention heads | **More heads** = model can attend to different relationship types simultaneously. Must divide `n_embd` evenly. |
| `n_layer` | 4 | Depth of the model (# transformer blocks) | **More layers** = deeper reasoning, but diminishing returns and slower training. |
| `block_size` | 256 | Maximum context length (how far back the model can "see") | **Bigger** = more context (better long-range coherence), but quadratically more memory for attention. |
| `dropout` | 0.2 | Fraction of neurons randomly zeroed during training | **Higher** = more regularization (fights overfitting). **Lower** = fits training data tighter (risk of memorizing). |

### Training

| Parameter | Default | What It Does | Effect of Changing |
|---|---|---|---|
| `lr` (learning rate) | 3e-4 | Step size for the optimizer | **Higher** = learns faster but may overshoot (unstable). **Lower** = more stable but slower convergence. The "sweet spot" is usually 1e-4 to 1e-3 for small models. |
| `batch_size` | 64 | Number of sequences processed in parallel | **Bigger** = smoother gradients, faster on GPU, more memory. **Smaller** = noisier updates, less memory. |
| `max_iters` | 5000 | Total training steps | **More** = lower loss (up to a point). Watch val loss — if it stops decreasing or rises, you're overfitting. |

### Generation

| Parameter | Default | What It Does | Effect of Changing |
|---|---|---|---|
| `temperature` | 1.0 | Controls randomness of sampling | **< 1.0** = more focused/deterministic (the model doubles down on its best guesses). **> 1.0** = more creative/random (flattens probability distribution). **0.0** would be greedy. |
| `top_k` | None (all) | Only sample from the top-k most likely tokens | **Small k (5-10)** = safer, more coherent text. **Large k or None** = more diverse but potentially less coherent. |
| `max_new_tokens` | 500 | How many tokens to generate | More = longer output. No quality impact — the model generates one token at a time regardless. |

### Rules of Thumb

- **Overfitting?** (val loss rising while train loss drops) → Increase `dropout`, decrease model size, or get more data.
- **Underfitting?** (both losses still high) → Train longer, increase model size, or decrease `dropout`.
- **Output too repetitive?** → Increase `temperature` or `top_k`.
- **Output too chaotic?** → Decrease `temperature` or use a small `top_k`.
- **Training too slow?** → Decrease `block_size`, `n_embd`, or `n_layer`. Or use a GPU.

---

## Using Your Own Dataset

1. Place any `.txt` file in the `data/` folder.
2. Train from scratch:
   ```bash
   uv run python train.py --data data/your_file.txt
   ```
3. Or fine-tune an existing checkpoint:
   ```bash
   uv run python retrain.py --data data/your_file.txt --lr 1e-4
   ```

**Tips for good results:**
- More text = better (aim for 500 KB+ for a character-level model).
- Clean text works best — remove HTML tags, headers, page numbers, etc.
- The model learns whatever patterns are in the data, including formatting, punctuation, and style.

---

## How It All Fits Together

```
  "Hello world"           ← raw text
       │
  ┌────▼─────┐
  │ Tokenizer │  encode() → [23, 14, 27, 27, 30, 1, 36, 30, 33, 27, 13]
  └────┬──────┘
       │
  ┌────▼──────────────────────────┐
  │   Token Embedding  (V → C)    │  each token ID → learned vector
  │ + Position Embedding (T → C)  │  each position → learned vector
  └────┬──────────────────────────┘
       │  shape: (B, T, C)
  ┌────▼──────────────────────────┐
  │   Transformer Block × N       │
  │   ┌──────────────────────┐    │
  │   │ LayerNorm            │    │
  │   │ Causal Self-Attention │───┤  "who should I pay attention to?"
  │   │ + Residual           │    │
  │   ├──────────────────────┤    │
  │   │ LayerNorm            │    │
  │   │ Feed-Forward (MLP)   │───┤  "now think about what I gathered"
  │   │ + Residual           │    │
  │   └──────────────────────┘    │
  └────┬──────────────────────────┘
       │  shape: (B, T, C)
  ┌────▼──────────┐
  │ LayerNorm      │
  │ Linear (C → V) │  → logits: probability of each token being next
  └────┬───────────┘
       │  shape: (B, T, V)
  ┌────▼───────────────┐
  │ Softmax + Sample    │  → pick the next token
  └────┬───────────────┘
       │
  "Hello world!"         ← generated text
```

---

## Device Support

The code auto-detects the best available device:

| Device | When It's Used |
|---|---|
| **CUDA** | NVIDIA GPU detected (`torch.cuda.is_available()`) |
| **MPS** | Apple Silicon Mac (`torch.backends.mps.is_available()`) |
| **CPU** | Fallback — works everywhere, just slower |

No code changes needed — just run and it picks the right one.

---

## Acknowledgments

This project is inspired by [Andrej Karpathy's](https://karpathy.ai/) excellent [nanoGPT](https://github.com/karpathy/nanoGPT) and his ["Let's build GPT"](https://www.youtube.com/watch?v=kCc8FmEb1nY) video. If you want to go deeper, those are the best next steps.
