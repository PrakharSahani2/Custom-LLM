import json
import re
from typing import List, Tuple


class BPETokenizer:
    def __init__(
        self,
        vocab_path: str = None,
        merges_path: str = None,
        special_tokens_path: str = None,
    ):
        import os

        BASE_DIR = os.path.dirname(os.path.abspath(__file__))

        # If no path is given, use correct local paths
        if vocab_path is None:
            vocab_path = os.path.join(BASE_DIR, "vocab.json")

        if merges_path is None:
            merges_path = os.path.join(BASE_DIR, "merges.txt")

        if special_tokens_path is None:
            special_tokens_path = os.path.join(BASE_DIR, "special_tokens.json")

        # -------- Load vocab --------
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.token_to_id = json.load(f)

        self.id_to_token = {int(v): k for k, v in self.token_to_id.items()}

        # -------- Load merges --------
        self.bpe_merges = []
        with open(merges_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    a, b = line.strip().split()
                    self.bpe_merges.append((a, b))

        self.bpe_ranks = {pair: i for i, pair in enumerate(self.bpe_merges)}

        # -------- Load special tokens --------
        with open(special_tokens_path, "r", encoding="utf-8") as f:
            self.special_tokens = json.load(f)

        self.pad_token_id = self.special_tokens["<PAD>"]
        self.sos_token_id = self.special_tokens["<SOS>"]
        self.eos_token_id = self.special_tokens["<EOS>"]
        self.unk_token_id = self.special_tokens["<UNK>"]

    # -------------------------
    # BASIC TEXT PREPROCESS
    # -------------------------
    def _preprocess(self, text: str) -> List[str]:
        """
        Split text into words and punctuation
        """
        # lower if you want normalization
        text = text.strip()
        tokens = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        return tokens

    # -------------------------
    # BPE MERGE FUNCTION
    # -------------------------
    def _get_pairs(self, word: List[str]) -> set:
        """Return all adjacent symbol pairs in a word"""
        pairs = set()
        for i in range(len(word) - 1):
            pairs.add((word[i], word[i + 1]))
        return pairs

    def _apply_bpe(self, token: str) -> List[str]:
        """
        Apply BPE merges to a single token
        """
        word = list(token) + ["</w>"]  # end of word token

        pairs = self._get_pairs(word)

        if not pairs:
            return word

        while True:
            # find best pair to merge
            min_rank = float("inf")
            best_pair = None

            for pair in pairs:
                if pair in self.bpe_ranks and self.bpe_ranks[pair] < min_rank:
                    min_rank = self.bpe_ranks[pair]
                    best_pair = pair

            if best_pair is None:
                break

            first, second = best_pair
            new_word = []
            i = 0

            while i < len(word):
                j = -1
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break

                new_word.extend(word[i:j])

                if j < len(word) - 1 and word[j] == first and word[j + 1] == second:
                    new_word.append(first + second)
                    i = j + 2
                else:
                    new_word.append(word[j])
                    i = j + 1

            word = new_word
            pairs = self._get_pairs(word)

        # remove </w>
        if word[-1] == "</w>":
            word = word[:-1]

        return word

    # -------------------------
    # ENCODE
    # -------------------------
    def encode(self, text: str, add_special_tokens: bool = True):
        tokens = []

        words = self._preprocess(text)

        for word in words:
            sub_tokens = self._apply_bpe(word)

            for sub in sub_tokens:
                tokens.append(self.token_to_id.get(sub, self.unk_token_id))

        if add_special_tokens:
            tokens = [self.sos_token_id] + tokens + [self.eos_token_id]

        return tokens



    # -------------------------
    # DECODE
    # -------------------------
    def decode(self, token_ids, skip_special_tokens=True):
        tokens = []

        for idx in token_ids:
            if skip_special_tokens and idx in [
                self.pad_token_id,
                self.sos_token_id,
                self.eos_token_id,
            ]:
                continue

            tokens.append(self.id_to_token.get(idx, "<UNK>"))

        return " ".join(tokens)


    # -------------------------
    # PAD
    # -------------------------
    def pad(self, token_ids: List[int], max_len: int) -> List[int]:
        if len(token_ids) < max_len:
            token_ids = token_ids + [self.pad_token_id] * (max_len - len(token_ids))
        else:
            token_ids = token_ids[:max_len]
        return token_ids

    # -------------------------
    # UTILITY
    # -------------------------
    def vocab_size(self) -> int:
        return len(self.token_to_id)
