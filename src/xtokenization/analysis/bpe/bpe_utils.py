from collections import Counter
from tqdm import tqdm
from typing import Iterable, List, Tuple
import time

def group_tokens(tokens):
    grouped = []
    current = []

    for tok in tokens:
        if tok.startswith("Ġ"):
            if current:
                grouped.append(current)
            current = [tok]
        else:
            current.append(tok)

    if current:
        grouped.append(current)

    return grouped

def merge_pair_in_seqs(seqs: Iterable[List[str]], pair: Tuple[str,str]):
    a, b = pair
    for s in seqs:
        i = 0
        out = []
        while i < len(s):
            if i < len(s)-1 and s[i] == a and s[i+1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(s[i])
                i += 1
        yield out

# Convert a string token into the initial symbol sequence used for BPE.
# For GPT-2 / byte-level BPE we must use bytes-to-unicode mapping. But the fast tokenizer can do this:
def token_to_initial_symbols(backend_tokenizer, token_str):
    """
    Use the pre-tokenizer and model to get the underlying symbol sequence that BPE sees.
    Strategy: encode token_str with the backend tokenizer using the tokenizer's pre-tokenizer,
    then fetch the "raw" tokens before merges by simulating application up to zero merges.
    Simpler approach: use .pre_tokenizer to split into byte-level chunks, then convert bytes -> unicode mapping
    via backend.model.bytes_to_unicode if available.
    """
    model = backend_tokenizer.model
    b2u = getattr(model, "bytes_to_unicode", None)
    if b2u is None:
        # fallback to characters if no bytes_to_unicode available
        return list(token_str)
    b = token_str.encode("utf-8")
    return [b2u[c] for c in b]


def sequence_to_token_strings(backend_tokenizer, sequence: str) -> List[str]:
    """
    Use backend.pre_tokenizer to split a textual sequence into token strings
    Returns list of token substrings (the textual tokens as the pre-tokenizer sees them)
    Example: ByteLevel.pre_tokenizer.pre_tokenize_str("Hello world!") ->
             [("Hello", (0,5)), ("Ġworld", (5,11)), ("!", (11,12))]
    We return the substring part (elem[0]) for each token.
    """
    # pre_tokenize_str returns list of (substr, (start, end))
    items = backend_tokenizer.pre_tokenizer.pre_tokenize_str(sequence)
    return items 
    # return [item[0] for item in items]

# Apply ordered merges across a symbol sequence (merge all occurrences of each pair in order)
def apply_ordered_merges_to_sequence(seq: List[str], merges_ordered: List[Tuple[str,str]]):
    for a, b in merges_ordered:
        i = 0
        out = []
        while i < len(seq):
            if i < len(seq)-1 and seq[i] == a and seq[i+1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        seq = out
    return seq


def group_tokens_from_pretokenization(pretok_items, tokens, offsets):
    grouped = []
    current_group = []
    current_pretok_idx = 0

    for token, (start_offset, end_offset) in zip(tokens, offsets):
        pretok_str, (pretok_start, pretok_end) = pretok_items[current_pretok_idx]
        if end_offset <= pretok_end:
            current_group.append(token)
        else:
            grouped.append(current_group)
            current_pretok_idx += 1
            current_group = [token]
        
        if current_pretok_idx == len(pretok_items):
            break

    if len(current_group) > 0:
        grouped.append(current_group)

    return grouped


def dataset_to_token_symbol_sequences_in_memory(dataset, text_column, backend_tokenizer, orig_merges):
    """
    Build in-memory list of symbol sequences (each token -> list of initial symbols -> apply existing merges)
    Returns: List[List[str]] where each inner list is the merged symbol seq for a *single token* (word-like unit).
    Note: we represent corpus as sequence-per-token (not sequence-per-sentence).
    """
    seqs = []
    for example in tqdm(dataset):
        text = example[text_column]
        pretok_items = sequence_to_token_strings(backend_tokenizer, text)
        tokens = [item[0] for item in pretok_items]


        encodings = backend_tokenizer.encode(text)
        encoding_tokens = encodings.tokens
        offsets = encodings.offsets
        tokenizer_tokens = group_tokens_from_pretokenization(
            pretok_items, 
            encoding_tokens, 
            offsets
            )
        seqs.extend(tokenizer_tokens)

    return seqs

# Count pair frequencies for a list of sequences
def count_pair_frequencies_in_seqs(seqs: Iterable[List[str]], orig_merges_dict):
    c = Counter()
    for s in seqs:
        for i in range(len(s)-1):
            if s[i] in orig_merges_dict:
                if s[i+1] in orig_merges_dict[s[i]]:
                    continue
            c[(s[i], s[i+1])] += 1
    return c