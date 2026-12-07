"""
tokenizer.py — Character-Level Tokenizer
=========================================

This is the simplest possible tokenizer: it maps every unique character in the
training text to an integer (and back).  Every character is one token.

WHY START HERE?
  Character-level tokenization lets you see *exactly* how text becomes numbers
  and numbers become text, with zero magic.  Once you're comfortable, you can
  swap this for a subword tokenizer (BPE / SentencePiece / tiktoken) that
  groups frequent character sequences into single tokens — which dramatically
  improves quality for the same model size.

KEY VOCABULARY
  encode(text) -> list[int]   "Hello" -> [23, 14, 27, 27, 30]
  decode(ids)  -> str         [23, 14, 27, 27, 30] -> "Hello"
  vocab_size                  total number of unique tokens
"""

import json
import os


class CharTokenizer:
    """
    A dead-simple character-level tokenizer.

    Usage:
        tok = CharTokenizer()
        tok.train("Hello world!")     # build the vocabulary
        ids = tok.encode("Hello")     # text  -> list of ints
        txt = tok.decode(ids)         # ints  -> text
    """

    def __init__(self):
        # stoi = "string to integer" mapping  {'a': 0, 'b': 1, ...}
        self.stoi: dict[str, int] = {}
        # itos = "integer to string" mapping  {0: 'a', 1: 'b', ...}
        self.itos: dict[int, str] = {}

    # ------------------------------------------------------------------
    # Building the vocabulary from a corpus
    # ------------------------------------------------------------------
    def train(self, text: str) -> None:
        """
        Scan *text* and assign a unique integer to every character we see.
        Characters are sorted so the mapping is deterministic.
        """
        chars = sorted(set(text))           # unique characters, sorted
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    @property
    def vocab_size(self) -> int:
        """How many unique tokens (characters) the tokenizer knows about."""
        return len(self.stoi)

    # ------------------------------------------------------------------
    # Encoding and decoding
    # ------------------------------------------------------------------
    def encode(self, text: str) -> list[int]:
        """
        Convert a string into a list of integer token IDs.

        Example:
            >>> tok.encode("hi")
            [45, 48]
        """
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        """
        Convert a list of integer token IDs back into a string.

        Example:
            >>> tok.decode([45, 48])
            'hi'
        """
        return "".join(self.itos[i] for i in ids)

    # ------------------------------------------------------------------
    # Save / load so we can reuse the same vocabulary later
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Save the vocabulary mapping to a JSON file."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({"stoi": self.stoi}, f)

    def load(self, path: str) -> None:
        """Load a previously saved vocabulary mapping."""
        with open(path, "r") as f:
            data = json.load(f)
        self.stoi = data["stoi"]
        self.itos = {int(i): ch for ch, i in self.stoi.items()}


# ======================================================================
# 🔮  NEXT STEPS — Swapping in a Subword Tokenizer
# ======================================================================
#
# Character-level tokenization is great for learning, but real LLMs use
# *subword* tokenizers (BPE, WordPiece, SentencePiece) that merge frequent
# character pairs into single tokens.  For example, "the" becomes one token
# instead of three.  This means:
#   - Shorter sequences -> the model sees more context in the same window.
#   - Much smaller vocabulary than word-level, but much smarter than char-level.
#
# To try it, install `tiktoken` (OpenAI's fast BPE) or `sentencepiece`
# and replace this class with one that wraps their encode/decode methods.
# The rest of the codebase only cares about:
#     .vocab_size,  .encode(text),  .decode(ids)
# so the swap is painless.
# ======================================================================
