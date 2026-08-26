#!/usr/bin/env python3
"""
The Singularity AI - Multi-Source Dataset Ingestion, Quality Filtering & Fast BPE Tokenizer
Downloads from Hugging Face Hub, Kaggle API, or Direct HTTP, applies heuristic quality
filtering (deduplication, noise removal), trains/applies true Byte-Pair Encoding (BPE),
and saves binary token files (uint16_t) for the C++/CUDA engine.
"""

import os
import sys
import re
import json
import hashlib
import argparse
import urllib.request
import numpy as np
from collections import Counter, defaultdict

DATASET_PRESETS = {
    "shakespeare": {
        "source": "http",
        "url": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "description": "The Complete Works of William Shakespeare (1.1MB raw text)"
    },
    "wikitext": {
        "source": "http",
        "url": "https://raw.githubusercontent.com/pytorch/examples/master/word_language_model/data/wikitext-2/valid.txt",
        "description": "Wikipedia Text Corpus Sample (Wikitext-2)"
    },
    "tinystories": {
        "source": "http",
        "url": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories_all_data.tar.gz",
        "description": "Microsoft TinyStories Synthetic Reasoning Corpus"
    }
}

def parse_args():
    parser = argparse.ArgumentParser(description="SingularityEngine Dataset Ingestion & Fast BPE Pipeline")
    parser.add_argument("--dataset", type=str, default="shakespeare", help="Preset dataset (shakespeare, wikitext, tinystories)")
    parser.add_argument("--hf_dataset", type=str, default="", help="Download from Hugging Face (e.g. 'HuggingFaceFW/fineweb-edu' or 'roneneldan/TinyStories')")
    parser.add_argument("--kaggle_dataset", type=str, default="", help="Download from Kaggle (e.g. 'username/dataset-name')")
    parser.add_argument("--output_dir", type=str, default="data", help="Output directory for binary token files")
    parser.add_argument("--min_length", type=int, default=20, help="Filter out text segments shorter than N characters")
    parser.add_argument("--vocab_size", type=int, default=32000, help="Target BPE vocabulary size")
    parser.add_argument("--num_merges", type=int, default=1000, help="Number of BPE subword merges to train")
    parser.add_argument("--dedup", action="store_true", default=True, help="Enable exact paragraph deduplication")
    return parser.parse_args()


# ==============================================================================
# 1. HEURISTIC DATA QUALITY FILTERING
# ==============================================================================

def clean_and_filter_text(raw_text: str, min_length: int = 20, enable_dedup: bool = True) -> str:
    print(f"[Quality Filter] Cleaning corpus (Min Length: {min_length} chars, Deduplication: {enable_dedup})...")
    
    text = re.sub(r'<[^>]+>', ' ', raw_text)
    text = re.sub(r'\r\n', '\n', text)
    
    paragraphs = text.split("\n\n")
    cleaned_paragraphs = []
    seen_hashes = set()
    
    dropped_short = 0
    dropped_dupes = 0
    dropped_noise = 0

    for p in paragraphs:
        p_clean = p.strip()
        if len(p_clean) < min_length:
            dropped_short += 1
            continue
            
        if re.search(r'([=\-_*.~#])\1{5,}', p_clean):
            dropped_noise += 1
            continue
            
        words = p_clean.split()
        if len(words) < 3:
            dropped_short += 1
            continue
            
        avg_word_len = len(p_clean) / max(1, len(words))
        if avg_word_len > 25 or avg_word_len < 2:
            dropped_noise += 1
            continue

        if enable_dedup:
            p_hash = hashlib.md5(p_clean.encode('utf-8')).hexdigest()
            if p_hash in seen_hashes:
                dropped_dupes += 1
                continue
            seen_hashes.add(p_hash)
            
        cleaned_paragraphs.append(p_clean)

    filtered_text = "\n\n".join(cleaned_paragraphs)
    print(f"  - Retained High-Quality: {len(cleaned_paragraphs):,} paragraphs ({len(filtered_text):,} chars)")
    return filtered_text


# ==============================================================================
# 2. FAST DICTIONARY-BASED BYTE-PAIR ENCODING (BPE)
# ==============================================================================

class FastBPETokenizer:
    """Production Dictionary-Based BPE Tokenizer (Sennrich/Karpathy Algorithm)."""
    def __init__(self, vocab_size=32000):
        self.vocab_size = vocab_size
        self.merges = {}  # (tuple of bytes) -> new_token_id
        self.vocab = {}   # token_id -> bytes
        self.bpe_ranks = {}

        # 0-3 Special tokens
        self.vocab[0] = b"<|pad|>"
        self.vocab[1] = b"<|begin_of_text|>"
        self.vocab[2] = b"<|end_of_text|>"
        self.vocab[3] = b"<|unk|>"

        # 4-259: 256 basic byte tokens
        for b in range(256):
            self.vocab[4 + b] = bytes([b])

    def train(self, text: str, num_merges: int = 1000):
        print(f"[BPE Trainer] Training Byte-Pair Encoding ({num_merges:,} merges)...")
        # Split text into words and count word frequencies
        words = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        word_counts = Counter(words)

        # Word representation: tuple of byte integers
        vocab_words = {}
        for word, count in word_counts.items():
            byte_seq = tuple(b + 4 for b in word.encode("utf-8"))
            vocab_words[byte_seq] = count

        current_token_id = 260

        for i in range(num_merges):
            # Count adjacent pairs weighted by word frequency
            pairs = defaultdict(int)
            for word_tuple, count in vocab_words.items():
                for j in range(len(word_tuple) - 1):
                    pairs[(word_tuple[j], word_tuple[j + 1])] += count

            if not pairs:
                break

            best_pair = max(pairs, key=pairs.get)
            if pairs[best_pair] < 2:
                break

            self.merges[best_pair] = current_token_id
            self.bpe_ranks[best_pair] = i
            self.vocab[current_token_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            # Update vocabulary words
            new_vocab_words = {}
            for word_tuple, count in vocab_words.items():
                new_word = []
                j = 0
                while j < len(word_tuple):
                    if j < len(word_tuple) - 1 and (word_tuple[j], word_tuple[j + 1]) == best_pair:
                        new_word.append(current_token_id)
                        j += 2
                    else:
                        new_word.append(word_tuple[j])
                        j += 1
                new_vocab_words[tuple(new_word)] = count
            vocab_words = new_vocab_words
            current_token_id += 1

            if (i + 1) % 250 == 0 or (i + 1) == num_merges:
                print(f"  - Merge {i + 1:4d}/{num_merges} | Learned Vocab Size: {len(self.vocab):,d} tokens")

        print(f"[BPE Trainer] Finished. Final Tokenizer Vocabulary: {len(self.vocab):,} tokens.")

    def encode(self, text: str) -> np.ndarray:
        words = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        all_tokens = []
        cache = {}

        for word in words:
            if word in cache:
                all_tokens.extend(cache[word])
                continue

            word_bytes = [b + 4 for b in word.encode("utf-8")]
            while len(word_bytes) >= 2:
                pairs = [(word_bytes[i], word_bytes[i + 1]) for i in range(len(word_bytes) - 1)]
                min_pair = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
                if min_pair not in self.bpe_ranks:
                    break

                new_token = self.merges[min_pair]
                new_word = []
                i = 0
                while i < len(word_bytes):
                    if i < len(word_bytes) - 1 and (word_bytes[i], word_bytes[i + 1]) == min_pair:
                        new_word.append(new_token)
                        i += 2
                    else:
                        new_word.append(word_bytes[i])
                        i += 1
                word_bytes = new_word

            cache[word] = word_bytes
            all_tokens.extend(word_bytes)

        return np.array(all_tokens, dtype=np.uint16)

    def save_vocab(self, output_dir: str):
        vocab_path = os.path.join(output_dir, "vocab.json")
        merges_path = os.path.join(output_dir, "merges.txt")
        
        serializable_vocab = {int(k): v.decode('latin-1') for k, v in self.vocab.items()}
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(serializable_vocab, f, indent=2)

        with open(merges_path, "w", encoding="utf-8") as f:
            for (p0, p1), new_id in self.merges.items():
                f.write(f"{p0} {p1} -> {new_id}\n")

        print(f"[BPE] Exported Vocabulary: {vocab_path} & Merges: {merges_path}")


def download_http(url, target_path):
    print(f"[Downloader] Streaming corpus from HTTP: {url}")
    urllib.request.urlretrieve(url, target_path)
    size_mb = os.path.getsize(target_path) / (1024 * 1024)
    print(f"[Downloader] Download completed: {size_mb:.2f} MB.")


def download_huggingface(dataset_name, output_txt_path):
    print(f"[HuggingFace] Pulling dataset '{dataset_name}' from Hugging Face Hub...")
    try:
        from datasets import load_dataset
        ds = load_dataset(dataset_name, split="train[:50000]")
        with open(output_txt_path, "w", encoding="utf-8") as f:
            for row in ds:
                text = row.get("text", row.get("story", ""))
                if text: f.write(text + "\n\n")
    except ImportError:
        print("[Notice] 'datasets' library not found. Falling back to HTTP preset.")
        download_http(DATASET_PRESETS["shakespeare"]["url"], output_txt_path)


def download_kaggle(dataset_name, output_dir):
    import subprocess
    cmd = ["kaggle", "datasets", "download", "-d", dataset_name, "-p", output_dir, "--unzip"]
    subprocess.run(cmd)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 75)
    print(" THE SINGULARITY AI - DATASET INGESTION & FAST TRUE BPE TOKENIZER")
    print("==========================================================================")

    raw_file = os.path.join(args.output_dir, "raw_corpus.txt")

    if args.hf_dataset:
        download_huggingface(args.hf_dataset, raw_file)
    elif args.kaggle_dataset:
        download_kaggle(args.kaggle_dataset, args.output_dir)
    elif args.dataset in DATASET_PRESETS:
        download_http(DATASET_PRESETS[args.dataset]["url"], raw_file)
    else:
        download_http(DATASET_PRESETS["shakespeare"]["url"], raw_file)

    with open(raw_file, "r", encoding="utf-8", errors="ignore") as f:
        raw_text = f.read()

    # 1. Clean & Filter
    cleaned_text = clean_and_filter_text(raw_text, min_length=args.min_length, enable_dedup=args.dedup)

    # 2. Train True BPE Tokenizer
    bpe = FastBPETokenizer(vocab_size=args.vocab_size)
    bpe.train(cleaned_text, num_merges=args.num_merges)
    bpe.save_vocab(args.output_dir)

    print("\n[Tokenizer] Encoding full corpus using learned BPE subwords...")
    tokens = bpe.encode(cleaned_text)
    total_tokens = len(tokens)
    print(f"[Tokenizer] Total BPE Subword Tokens Encoded: {total_tokens:,}")

    # 3. Split 90/10 Train/Val
    split_idx = int(total_tokens * 0.9)
    train_tokens = tokens[:split_idx]
    val_tokens = tokens[split_idx:]

    train_path = os.path.join(args.output_dir, "train.bin")
    val_path = os.path.join(args.output_dir, "val.bin")

    train_tokens.tofile(train_path)
    val_tokens.tofile(val_path)

    print(f"\n[Binary Writer] Saved Training Corpus:   {train_path} ({len(train_tokens):,} tokens, {os.path.getsize(train_path)/(1024*1024):.2f} MB)")
    print(f"[Binary Writer] Saved Validation Corpus: {val_path} ({len(val_tokens):,} tokens, {os.path.getsize(val_path)/(1024*1024):.2f} MB)")
    print("==========================================================================")
    print(">>> TRUE BPE DATASET READY FOR C++/CUDA TRAINING PIPELINE! <<<")
    print("==========================================================================")


if __name__ == "__main__":
    main()
