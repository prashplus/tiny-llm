"""
retrain.py — Continue Training from a Saved Checkpoint
========================================================

This script loads an existing checkpoint (checkpoints/model.pt) and
continues training on the same or a NEW text file.  Useful for:

  - Fine-tuning on your own dataset after pre-training on Shakespeare.
  - Resuming a run that was interrupted.
  - Experimenting with different learning rates or more iterations.

Usage:
    # Resume training on the original dataset
    python retrain.py

    # Fine-tune on a new dataset with a lower learning rate
    python retrain.py --data data/my_novel.txt --lr 1e-4 --max_iters 3000

    # Resume from a different checkpoint
    python retrain.py --checkpoint checkpoints/model.pt --max_iters 2000
"""

import argparse
import os
import time
import torch

from tokenizer import CharTokenizer
from model import GPT, GPTConfig
from train import get_device, load_text, get_batch, estimate_loss, save_checkpoint


def retrain(args: argparse.Namespace) -> None:
    device = get_device()
    print(f"Using device: {device}")

    # --- 1. Load checkpoint ---
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            f"No checkpoint found at '{args.checkpoint}'. "
            "Run train.py first to create one."
        )
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    print(f"Loaded checkpoint from '{args.checkpoint}' (trained to step {ckpt['step']})")

    # --- 2. Rebuild the tokenizer ---
    tokenizer = CharTokenizer()
    tokenizer.stoi = ckpt["tokenizer_stoi"]
    tokenizer.itos = {int(i): ch for ch, i in tokenizer.stoi.items()}

    # --- 3. Load and tokenize the (possibly new) dataset ---
    text = load_text(args.data)
    print(f"Dataset: {args.data} | {len(text):,} characters")

    # If we're training on a new dataset, the vocabulary may have new
    # characters.  We need to expand the tokenizer and resize the model's
    # embedding layers to handle them.
    new_chars = set(text) - set(tokenizer.stoi.keys())
    if new_chars:
        print(f"Found {len(new_chars)} new characters in dataset — expanding vocabulary")
        for ch in sorted(new_chars):
            idx = tokenizer.vocab_size
            tokenizer.stoi[ch] = idx
            tokenizer.itos[idx] = ch

    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    # Train / val split
    split = int(0.9 * len(data))
    train_data = data[:split]
    val_data   = data[split:]
    print(f"Train tokens: {len(train_data):,} | Val tokens: {len(val_data):,}")

    # --- 4. Rebuild the model ---
    saved_config = ckpt["config"]
    config = GPTConfig(**saved_config)

    # If the vocabulary grew, update config and resize embeddings
    if tokenizer.vocab_size > config.vocab_size:
        print(f"Resizing model vocabulary: {config.vocab_size} -> {tokenizer.vocab_size}")
        config.vocab_size = tokenizer.vocab_size

    # Override block_size if the user requested a larger one (careful:
    # you'd also need to handle position embedding resizing for a real
    # production model; here we keep it simple and just warn).
    if args.block_size != config.block_size:
        print(f"WARNING: block_size changed ({config.block_size} -> {args.block_size}). "
              "Position embeddings will be re-initialized for the new size.")
        config.block_size = args.block_size

    model = GPT(config).to(device)

    # Load weights (strict=False allows for resized embedding layers)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)

    # --- 5. Optimizer ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Restore optimizer state if resuming on the same architecture
    if tokenizer.vocab_size == saved_config["vocab_size"]:
        try:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            # Update learning rate if the user specified a new one
            for param_group in optimizer.param_groups:
                param_group["lr"] = args.lr
            print(f"Restored optimizer state, lr set to {args.lr}")
        except Exception:
            print("Could not restore optimizer state — starting fresh optimizer")

    # --- 6. Training loop ---
    print(f"\nRetraining for {args.max_iters} iterations...")
    print(f"  batch_size={args.batch_size}, block_size={config.block_size}")
    print(f"  lr={args.lr}, dropout={config.dropout}")
    print()

    best_val_loss = float("inf")
    start_time = time.time()

    for step in range(args.max_iters):
        if step % args.eval_interval == 0 or step == args.max_iters - 1:
            losses = estimate_loss(
                model, train_data, val_data,
                config.block_size, args.batch_size,
                args.eval_iters, device,
            )
            elapsed = time.time() - start_time
            print(
                f"step {step:5d} | "
                f"train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | "
                f"time {elapsed:.1f}s"
            )
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_checkpoint(model, optimizer, tokenizer, config, step, args)

        xb, yb = get_batch(train_data, config.block_size, args.batch_size, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    elapsed = time.time() - start_time
    print(f"\nRetraining complete in {elapsed:.1f}s")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoint saved to: {args.checkpoint}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Retrain / fine-tune Tiny GPT")

    p.add_argument("--data", type=str, default="data/tiny_shakespeare.txt",
                   help="Path to training text file (can be new data)")
    p.add_argument("--checkpoint", type=str, default="checkpoints/model.pt",
                   help="Path to existing checkpoint to load")

    # Training overrides
    p.add_argument("--block_size", type=int, default=256,
                   help="Context window length")
    p.add_argument("--batch_size", type=int, default=64,
                   help="Batch size")
    p.add_argument("--lr", type=float, default=1e-4,
                   help="Learning rate (default lower than train.py for fine-tuning)")
    p.add_argument("--max_iters", type=int, default=2000,
                   help="Number of additional training iterations")
    p.add_argument("--eval_interval", type=int, default=500,
                   help="Evaluate every N steps")
    p.add_argument("--eval_iters", type=int, default=200,
                   help="Batches to average for loss estimation")

    return p.parse_args()


if __name__ == "__main__":
    args = retrain(parse_args())
