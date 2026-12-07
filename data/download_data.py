"""
download_data.py — Download the Tiny Shakespeare Dataset
==========================================================

Downloads ~1 MB of Shakespeare's collected works into data/tiny_shakespeare.txt.
This is the classic tiny dataset used in Andrej Karpathy's tutorials.

Usage:
    python data/download_data.py

You can also add your own .txt files to the data/ folder and point
train.py at them with:
    python train.py --data data/my_custom_text.txt
"""

import os
import urllib.request

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUTPUT = os.path.join(os.path.dirname(__file__), "tiny_shakespeare.txt")


def download() -> None:
    if os.path.exists(OUTPUT):
        size_kb = os.path.getsize(OUTPUT) / 1024
        print(f"Dataset already exists at '{OUTPUT}' ({size_kb:.0f} KB). Skipping download.")
        return

    print(f"Downloading Tiny Shakespeare from:\n  {URL}")
    urllib.request.urlretrieve(URL, OUTPUT)
    size_kb = os.path.getsize(OUTPUT) / 1024
    print(f"Saved to '{OUTPUT}' ({size_kb:.0f} KB)")


if __name__ == "__main__":
    download()
