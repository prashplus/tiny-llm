"""
generate.py — Generate Text from a Trained Checkpoint
======================================================

Loads a saved checkpoint and generates text autoregressively from a
user-provided prompt.

Usage:
    python generate.py                                 # default prompt
    python generate.py --prompt "To be or not"         # custom prompt
    python generate.py --max_new_tokens 500 --temp 0.8 # longer, less random
    python generate.py --temp 0.2                      # very focused output
    python generate.py --temp 1.5                      # wild and creative
    python generate.py --top_k 10                      # sample from top 10

TEMPERATURE INTUITION:
    temp < 1.0  ->  more deterministic (picks high-probability tokens)
    temp = 1.0  ->  default (sample from the learned distribution)
    temp > 1.0  ->  more random / creative (flattens the distribution)

TOP-K INTUITION:
    top_k = 1   ->  greedy decoding (always pick the most likely token)
    top_k = 10  ->  sample from the 10 most likely tokens
    top_k = None -> sample from the full distribution
"""

import argparse
import torch

from tokenizer import CharTokenizer
from model import GPT, GPTConfig


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def generate(args: argparse.Namespace) -> None:
    device = get_device()
    print(f"Using device: {device}")

    # --- 1. Load checkpoint ---
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    print(f"Loaded checkpoint from '{args.checkpoint}'")

    # --- 2. Rebuild tokenizer ---
    tokenizer = CharTokenizer()
    tokenizer.stoi = ckpt["tokenizer_stoi"]
    tokenizer.itos = {int(i): ch for ch, i in tokenizer.stoi.items()}

    # --- 3. Rebuild model ---
    config = GPTConfig(**ckpt["config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # --- 4. Encode the prompt ---
    if args.prompt:
        # Filter out characters not in the vocabulary (graceful fallback)
        filtered = "".join(ch for ch in args.prompt if ch in tokenizer.stoi)
        if filtered != args.prompt:
            print(f"Note: some characters in your prompt are not in the "
                  f"vocabulary and were removed. Using: '{filtered}'")
        prompt_ids = tokenizer.encode(filtered)
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    else:
        # Start from a newline (blank slate)
        idx = torch.zeros((1, 1), dtype=torch.long, device=device)

    # --- 5. Generate! ---
    print(f"\n{'='*60}")
    print(f"Generating {args.max_new_tokens} tokens "
          f"(temperature={args.temperature}, top_k={args.top_k})")
    print(f"{'='*60}\n")

    generated = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )

    output = tokenizer.decode(generated[0].tolist())
    print(output)
    print(f"\n{'='*60}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate text with Tiny GPT")

    p.add_argument("--checkpoint", type=str, default="checkpoints/model.pt",
                   help="Path to model checkpoint")
    p.add_argument("--prompt", type=str, default="",
                   help="Starting text for generation (leave empty for blank)")
    p.add_argument("--max_new_tokens", type=int, default=500,
                   help="Number of tokens to generate")
    p.add_argument("--temperature", "--temp", type=float, default=1.0,
                   help="Sampling temperature (>1 = more random, <1 = less)")
    p.add_argument("--top_k", type=int, default=None,
                   help="Only sample from the top-k most likely tokens")

    return p.parse_args()


if __name__ == "__main__":
    generate(parse_args())
