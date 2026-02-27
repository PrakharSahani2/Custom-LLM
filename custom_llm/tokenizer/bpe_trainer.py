"""This script will:
read your scenarios.txt
learn BPE merges
build vocabulary
save vocab.json and merges.txt"""

import json
from collections import Counter, defaultdict

# ---------------------------------
# CONFIG
# ---------------------------------
INPUT_FILE = "/Users/mukeshdas/Desktop/custom_llm/custom_llm/data/raw/scenarios.txt"
VOCAB_OUTPUT = "/Users/mukeshdas/Desktop/custom_llm/custom_llm/tokenizer/vocab.json"
MERGES_OUTPUT = "/Users/mukeshdas/Desktop/custom_llm/custom_llm/tokenizer/merges.txt"
SPECIAL_TOKENS_PATH = "/Users/mukeshdas/Desktop/custom_llm/custom_llm/tokenizer/special_tokens.json"

NUM_MERGES = 5000  # you can increase 


# ---------------------------------
# LOAD DATA
# ---------------------------------
def load_corpus():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    return lines


# ---------------------------------
# WORD SPLIT INTO CHARACTERS
# ---------------------------------
def word_to_symbols(word):
    return list(word) + ["</w>"]


# ---------------------------------
# BUILD INITIAL VOCAB (word frequency)
# ---------------------------------
def build_vocab(corpus):
    vocab = Counter()
    for line in corpus:
        words = line.split()
        for word in words:
            vocab[tuple(word_to_symbols(word))] += 1
    return vocab


# ---------------------------------
# GET PAIR FREQUENCIES
# ---------------------------------
def get_pair_frequencies(vocab):
    pairs = Counter()
    for word, freq in vocab.items():
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] += freq
    return pairs


# ---------------------------------
# MERGE BEST PAIR
# ---------------------------------
def merge_vocab(pair, vocab):
    new_vocab = {}
    bigram = pair
    replacement = "".join(pair)

    for word, freq in vocab.items():
        new_word = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == bigram:
                new_word.append(replacement)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        new_vocab[tuple(new_word)] = freq

    return new_vocab


# ---------------------------------
# TRAIN BPE
# ---------------------------------
def train_bpe(corpus, num_merges):
    vocab = build_vocab(corpus)
    merges = []

    for i in range(num_merges):
        pairs = get_pair_frequencies(vocab)

        if not pairs:
            break

        best_pair = max(pairs, key=pairs.get)
        vocab = merge_vocab(best_pair, vocab)
        merges.append(best_pair)

        if i % 100 == 0:
            print(f"Merge {i}: {best_pair}")

    return vocab, merges


# ---------------------------------
# BUILD FINAL TOKEN VOCAB
# ---------------------------------
def extract_tokens(vocab):
    tokens = set()
    for word in vocab:
        for symbol in word:
            tokens.add(symbol)
    return tokens


# ---------------------------------
# SAVE VOCAB.JSON
# ---------------------------------
def save_vocab(tokens):
    # load special tokens
    with open(SPECIAL_TOKENS_PATH, "r") as f:
        special = json.load(f)

    vocab_dict = {}
    current_id = 0

    # add special tokens first
    for tok, idx in special.items():
        vocab_dict[tok] = idx
        current_id = max(current_id, idx + 1)

    # add learned tokens
    for token in sorted(tokens):
        if token not in vocab_dict:
            vocab_dict[token] = current_id
            current_id += 1

    with open(VOCAB_OUTPUT, "w") as f:
        json.dump(vocab_dict, f, indent=2)

    print(f"Saved vocab with {len(vocab_dict)} tokens")


# ---------------------------------
# SAVE MERGES.TXT
# ---------------------------------
def save_merges(merges):
    with open(MERGES_OUTPUT, "w") as f:
        for a, b in merges:
            f.write(f"{a} {b}\n")

    print(f"Saved {len(merges)} merges")


# ---------------------------------
# MAIN
# ---------------------------------
def main():
    print("Loading corpus...")
    corpus = load_corpus()

    print("Training BPE...")
    vocab, merges = train_bpe(corpus, NUM_MERGES)

    print("Extracting tokens...")
    tokens = extract_tokens(vocab)

    print("Saving vocab...")
    save_vocab(tokens)

    print("Saving merges...")
    save_merges(merges)

    print("BPE training complete!")


if __name__ == "__main__":
    main()
