"""
model.py — A Tiny Decoder-Only Transformer (GPT-style)
=======================================================

This file defines every building block of a GPT-style language model:

  1. Token + Positional Embeddings
  2. Multi-Head Causal Self-Attention
  3. Position-wise Feed-Forward Network (MLP)
  4. Transformer Block  (Attention + FFN + LayerNorm + Residual connections)
  5. The full GPT model that stacks N blocks

TENSOR SHAPE CONVENTIONS (used throughout the comments):
  B = batch size            (number of independent sequences processed at once)
  T = sequence length       (number of tokens in each sequence, <= block_size)
  C = embedding dimension   (n_embd — the "width" of the model)
  H = number of heads       (n_head)
  hs = head size            (C // H — each head's slice of C)
  V = vocabulary size       (number of unique tokens)

Read top-to-bottom; each class is used by the one below it.
"""

import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass


# ======================================================================
# Hyperparameter container — one place to tweak everything
# ======================================================================
@dataclass
class GPTConfig:
    """
    All model hyperparameters live here so they're easy to change and save.

    Defaults give a ~3.5 M-parameter model that trains fast on a laptop.
    """
    vocab_size: int = 65          # set by tokenizer — overridden at runtime
    block_size: int = 256         # maximum context length (T)
    n_embd:     int = 256         # embedding dimension (C)
    n_head:     int = 4           # number of attention heads (H)
    n_layer:    int = 4           # number of transformer blocks
    dropout:    float = 0.2       # dropout rate (regularisation)


# ======================================================================
# 1.  Causal Self-Attention (one "multi-head" module)
# ======================================================================
class CausalSelfAttention(nn.Module):
    """
    Multi-head causal (masked) self-attention.

    "Causal" means each token can only attend to tokens *before* it (and
    itself).  This is enforced by a triangular mask so the model can't
    cheat by looking at future tokens during training.

    Mechanically:
      1. Project input into Query, Key, Value vectors (one per head).
      2. Compute attention scores  = Q @ K^T / sqrt(head_size).
      3. Mask out future positions (set to -inf so softmax gives 0).
      4. Multiply scores by V to get the weighted combination.
      5. Concatenate heads and project back to C dimensions.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, \
            "n_embd must be divisible by n_head"

        # --- Linear projections for Q, K, V (all heads in one matrix) ---
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # --- Output projection after concatenating heads ---
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_size = config.n_embd // config.n_head  # hs

        # --- Causal mask (lower-triangular) ---
        # Register as a buffer so it moves to GPU with the model but isn't
        # a learnable parameter.
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size))
                 .view(1, 1, config.block_size, config.block_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # (batch, seq_len, embedding_dim)

        # 1. Compute Q, K, V for all heads in one shot
        #    c_attn output shape: (B, T, 3*C)
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)  # each is (B, T, C)

        # 2. Reshape into (B, H, T, hs) so we can do per-head attention
        #    .transpose(1, 2) swaps the head and sequence dimensions
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)  # (B, H, T, hs)
        k = k.view(B, T, self.n_head, self.head_size).transpose(1, 2)  # (B, H, T, hs)
        v = v.view(B, T, self.n_head, self.head_size).transpose(1, 2)  # (B, H, T, hs)

        # 3. Scaled dot-product attention
        #    att = (Q @ K^T) / sqrt(hs)   shape: (B, H, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_size))

        # 4. Apply causal mask: future positions -> -inf -> softmax -> 0
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)         # (B, H, T, T)  — probabilities
        att = self.attn_dropout(att)

        # 5. Weighted sum of values
        #    (B, H, T, T) @ (B, H, T, hs) -> (B, H, T, hs)
        y = att @ v

        # 6. Concatenate heads: (B, H, T, hs) -> (B, T, H*hs) = (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # 7. Final linear projection + dropout
        y = self.resid_dropout(self.c_proj(y))  # (B, T, C)
        return y


# ======================================================================
# 2.  Feed-Forward Network (MLP)
# ======================================================================
class FeedForward(nn.Module):
    """
    A simple two-layer MLP with a GELU activation in between.

    This is the "thinking" step after attention.  Attention figures out
    *what* to pay attention to; the FFN transforms the gathered info.

    Shape: (B, T, C) -> (B, T, 4*C) -> (B, T, C)
    The inner dimension 4*C is a standard GPT convention.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc   = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu   = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)       # (B, T, C) -> (B, T, 4C)
        x = self.gelu(x)       # element-wise activation
        x = self.c_proj(x)     # (B, T, 4C) -> (B, T, C)
        x = self.dropout(x)
        return x


# ======================================================================
# 3.  Transformer Block
# ======================================================================
class TransformerBlock(nn.Module):
    """
    One transformer block = LayerNorm -> Attention -> Residual
                           + LayerNorm -> FFN       -> Residual

    "Pre-norm" layout (norm *before* attention/FFN) is what modern GPTs
    use — it makes training more stable than the original "post-norm".

    Residual connections (x = x + sublayer(x)) let gradients flow
    directly through the network, which is critical for training deep
    models.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.ffn  = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual connection around attention
        x = x + self.attn(self.ln_1(x))   # (B, T, C) -> (B, T, C)
        # Residual connection around feed-forward
        x = x + self.ffn(self.ln_2(x))    # (B, T, C) -> (B, T, C)
        return x


# ======================================================================
# 4.  The Full GPT Model
# ======================================================================
class GPT(nn.Module):
    """
    Decoder-only Transformer language model.

    Architecture (bottom to top):
      Input token IDs  (B, T)
        -> Token Embedding   (B, T, C)   — learned vector per token
        +  Position Embedding (B, T, C)  — learned vector per position
        -> Stack of N TransformerBlocks   — the "thinking" layers
        -> LayerNorm
        -> Linear head       (B, T, V)   — logits over vocabulary

    Training objective: predict the next token at every position
    (cross-entropy loss on the shifted targets).
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # --- Embeddings ---
        # Token embedding: maps each token ID to a C-dimensional vector
        self.tok_emb  = nn.Embedding(config.vocab_size, config.n_embd)
        # Position embedding: maps each position 0..T-1 to a C-dim vector
        self.pos_emb  = nn.Embedding(config.block_size, config.n_embd)
        self.drop     = nn.Dropout(config.dropout)

        # --- Transformer blocks ---
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )

        # --- Final layer norm + output projection ---
        self.ln_f   = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: share weights between token embedding and output head.
        # This is a trick from "Using the Output Embedding to Improve Language
        # Models" (Press & Wolf, 2017) — it reduces parameters and often helps.
        self.tok_emb.weight = self.lm_head.weight

        # Initialize weights
        self.apply(self._init_weights)

        # Report parameter count
        n_params = sum(p.numel() for p in self.parameters())
        print(f"Model initialized with {n_params / 1e6:.2f}M parameters")

    def _init_weights(self, module: nn.Module) -> None:
        """Xavier-style initialization (matches GPT-2)."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Forward pass.

        Args:
            idx:     (B, T) tensor of token IDs
            targets: (B, T) tensor of target token IDs (shifted by 1).
                     If provided, also returns the cross-entropy loss.

        Returns:
            logits: (B, T, V) raw scores for each token in the vocabulary
            loss:   scalar loss if targets are given, else None
        """
        B, T = idx.shape
        assert T <= self.config.block_size, \
            f"Sequence length {T} exceeds block_size {self.config.block_size}"

        # --- 1. Embed tokens + positions ---
        tok = self.tok_emb(idx)                                # (B, T, C)
        pos = self.pos_emb(torch.arange(T, device=idx.device)) # (T, C)
        x = self.drop(tok + pos)                               # (B, T, C)

        # --- 2. Pass through all transformer blocks ---
        for block in self.blocks:
            x = block(x)                                       # (B, T, C)

        # --- 3. Final norm + project to vocabulary ---
        x = self.ln_f(x)                                       # (B, T, C)
        logits = self.lm_head(x)                               # (B, T, V)

        # --- 4. Compute loss if targets provided ---
        loss = None
        if targets is not None:
            # Flatten for cross_entropy: (B*T, V) vs (B*T,)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        return logits, loss

    # ------------------------------------------------------------------
    # Autoregressive generation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """
        Generate tokens one at a time, appending each prediction to the
        sequence and feeding it back in (autoregressive decoding).

        Args:
            idx:            (B, T) starting token IDs (the "prompt")
            max_new_tokens: how many new tokens to generate
            temperature:    >1 = more random, <1 = more deterministic
            top_k:          if set, only sample from the top-k most likely tokens

        Returns:
            (B, T + max_new_tokens) tensor of token IDs
        """
        for _ in range(max_new_tokens):
            # Crop to the last block_size tokens (the model's context window)
            idx_cond = idx[:, -self.config.block_size:]      # (B, T')

            # Forward pass — we only care about the *last* position's logits
            logits, _ = self(idx_cond)                       # (B, T', V)
            logits = logits[:, -1, :]                        # (B, V)

            # Apply temperature scaling
            logits = logits / temperature

            # Optional top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Convert logits to probabilities and sample
            probs = F.softmax(logits, dim=-1)                # (B, V)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # Append sampled token to the running sequence
            idx = torch.cat([idx, idx_next], dim=1)          # (B, T+1)

        return idx
