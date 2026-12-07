"""
train.py — Train the Tiny GPT Model from Scratch
==================================================

This script:
  1. Loads a text dataset (Tiny Shakespeare by default, or any .txt file).
  2. Builds the character-level tokenizer vocabulary.
  3. Creates train/val splits.
  4. Instantiates the GPT model.
  5. Runs the training loop with AdamW, logging train & val loss.
  6. Saves a checkpoint to checkpoints/model.pt.

Run:
    python train.py                        # train on default dataset
    python train.py --data data/myfile.txt # train on your own text
    python train.py --n_layer 4 --n_embd 256  # override hyperparameters

All hyperparameters have sensible defaults and can be overridden via CLI.
"""

import argparse
import os
import time
import torch

from tokenizer import CharTokenizer
from model import GPT, GPTConfig


# ======================================================================
# Device selection — automatically picks the best available hardware
# ======================================================================
def get_device() -> torch.device:
    """Pick CUDA > MPS (Apple Silicon) > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ======================================================================
# Data loading helpers
# ======================================================================
def load_text(path: str) -> str:
    """Read the entire text file into a string."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def get_batch(
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sample a random batch of training examples.

    Each example is a contiguous chunk of `block_size` tokens.
    The *target* is the same chunk shifted right by one position
    (i.e., predict the next token at every position).

    Returns:
        x: (B, T) input token IDs
        y: (B, T) target token IDs (x shifted by 1)
    """
    # Random starting indices (don't go past the end)
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i   : i + block_size]     for i in ix])
    y = torch.stack([data[i + 1: i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
) -> dict[str, float]:
    """
    Estimate train and val loss by averaging over `eval_iters` random batches.
    We call model.eval() to disable dropout, then switch back to train mode.
    """
    model.eval()
    losses = {}
    for split_name, data in [("train", train_data), ("val", val_data)]:
        total = 0.0
        for _ in range(eval_iters):
            xb, yb = get_batch(data, block_size, batch_size, device)
            _, loss = model(xb, yb)
            total += loss.item()
        losses[split_name] = total / eval_iters
    model.train()
    return losses


# ======================================================================
# Main training function
# ======================================================================
def train(args: argparse.Namespace) -> None:
    device = get_device()
    print(f"Using device: {device}")

    # --- 1. Load and tokenize the dataset ---
    text = load_text(args.data)
    print(f"Dataset: {args.data} | {len(text):,} characters")

    tokenizer = CharTokenizer()
    tokenizer.train(text)
    print(f"Vocabulary size: {tokenizer.vocab_size} unique characters")

    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    # --- 2. Train / validation split (90% train, 10% val) ---
    split = int(0.9 * len(data))
    train_data = data[:split]
    val_data   = data[split:]
    print(f"Train tokens: {len(train_data):,} | Val tokens: {len(val_data):,}")

    # --- 3. Create the model ---
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )
    model = GPT(config).to(device)

    # --- 4. Optimizer ---
    # AdamW = Adam with decoupled weight decay.  It's the standard choice
    # for training transformers.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # --- 5. Training loop ---
    print(f"\nTraining for {args.max_iters} iterations...")
    print(f"  batch_size={args.batch_size}, block_size={args.block_size}")
    print(f"  lr={args.lr}, dropout={args.dropout}")
    print()

    best_val_loss = float("inf")
    start_time = time.time()

    for step in range(args.max_iters):
        # Evaluate periodically
        if step % args.eval_interval == 0 or step == args.max_iters - 1:
            losses = estimate_loss(
                model, train_data, val_data,
                args.block_size, args.batch_size,
                args.eval_iters, device,
            )
            elapsed = time.time() - start_time
            print(
                f"step {step:5d} | "
                f"train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | "
                f"time {elapsed:.1f}s"
            )
            # Save best checkpoint
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_checkpoint(model, optimizer, tokenizer, config, step, args)

        # --- Single training step ---
        xb, yb = get_batch(train_data, args.block_size, args.batch_size, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Gradient clipping — prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    elapsed = time.time() - start_time
    print(f"\nTraining complete in {elapsed:.1f}s")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoint saved to: {args.checkpoint}")


def save_checkpoint(
    model: GPT,
    optimizer: torch.optim.Optimizer,
    tokenizer: CharTokenizer,
    config: GPTConfig,
    step: int,
    args: argparse.Namespace,
) -> None:
    """Save everything needed to resume training or generate text."""
    os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": vars(config),
        "tokenizer_stoi": tokenizer.stoi,
        "step": step,
        "args": vars(args),
    }, args.checkpoint)


# ======================================================================
# CLI argument parser
# ======================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Tiny GPT")

    # Data
    p.add_argument("--data", type=str, default="data/tiny_shakespeare.txt",
                   help="Path to training text file")
    p.add_argument("--checkpoint", type=str, default="checkpoints/model.pt",
                   help="Where to save the model checkpoint")

    # Model architecture
    p.add_argument("--block_size", type=int, default=256,
                   help="Context window length (max sequence length)")
    p.add_argument("--n_embd", type=int, default=256,
                   help="Embedding dimension")
    p.add_argument("--n_head", type=int, default=4,
                   help="Number of attention heads")
    p.add_argument("--n_layer", type=int, default=4,
                   help="Number of transformer blocks")
    p.add_argument("--dropout", type=float, default=0.2,
                   help="Dropout rate")

    # Training
    p.add_argument("--batch_size", type=int, default=64,
                   help="Batch size (number of parallel sequences)")
    p.add_argument("--lr", type=float, default=3e-4,
                   help="Learning rate for AdamW")
    p.add_argument("--max_iters", type=int, default=5000,
                   help="Total number of training iterations")
    p.add_argument("--eval_interval", type=int, default=500,
                   help="Evaluate every N steps")
    p.add_argument("--eval_iters", type=int, default=200,
                   help="Number of batches to average for loss estimation")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
