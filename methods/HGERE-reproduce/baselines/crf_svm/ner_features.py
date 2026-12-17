"""Handcrafted NER feature extraction for Linear-Chain CRF on SciERC."""

import re
from typing import Any, Dict, List

from .preprocessing import ProcessedSentence


_PUNCT_OR_SYMBOL_RE = re.compile(r"[^A-Za-z0-9]")
_SCIENTIFIC_SUFFIXES = (
    "tion",
    "ment",
    "ness",
    "ity",
    "ism",
    "ist",
    "ize",
    "ise",
    "ate",
    "ing",
    "ed",
    "er",
    "or",
    "al",
    "ic",
    "ical",
    "ive",
    "ous",
    "able",
    "ible",
    "gram",
    "graph",
    "metric",
    "score",
    "net",
    "based",
)


def _length_bin(n: int) -> str:
    if n <= 1:
        return "len_1"
    if n <= 3:
        return "len_2_3"
    if n <= 6:
        return "len_4_6"
    if n <= 10:
        return "len_7_10"
    return "len_11+"


def _rel_pos_bin(idx: int, total: int) -> str:
    if total <= 1:
        return "pos_0"
    ratio = idx / float(total - 1)
    if ratio < 0.2:
        return "pos_q1"
    if ratio < 0.5:
        return "pos_q2"
    if ratio < 0.8:
        return "pos_q3"
    return "pos_q4"


def extract_token_ner_features(
    sent: ProcessedSentence, idx: int, context_window: int = 2
) -> Dict[str, Any]:
    """Extract token-level, contextual (+/-2), and linguistic features at index ``idx``."""
    tokens = sent.tokens
    pos_tags = sent.pos_tags
    lemmas = sent.lemmas
    shapes = sent.word_shapes
    short_shapes = sent.short_shapes
    phrase_tags = sent.phrase_tags
    n = len(tokens)

    tok = tokens[idx]
    low = tok.lower()
    pos = pos_tags[idx]
    lemma = lemmas[idx]

    feats: Dict[str, Any] = {
        "bias": 1.0,
        # Token-level surface & morphological features
        "tok.word": tok,
        "tok.lower": low,
        "tok.lemma": lemma,
        "tok.pos": pos,
        "tok.pos2": pos[:2],
        "tok.phrase": phrase_tags[idx],
        "tok.shape": shapes[idx],
        "tok.short_shape": short_shapes[idx],
        "tok.len_bin": _length_bin(len(tok)),
        "tok.is_upper": tok.isupper(),
        "tok.is_title": tok.istitle(),
        "tok.is_lower": tok.islower(),
        "tok.has_digit": any(ch.isdigit() for ch in tok),
        "tok.is_digit": tok.isdigit(),
        "tok.has_hyphen": "-" in tok,
        "tok.has_slash": "/" in tok,
        "tok.has_special": bool(_PUNCT_OR_SYMBOL_RE.search(tok)),
        "tok.is_acronym": tok.isupper() and len(tok) >= 2 and any(c.isalpha() for c in tok),
        "tok.is_alpha": tok.isalpha(),
        "tok.rel_pos": _rel_pos_bin(idx, n),
        "tok.sci_suffix": any(low.endswith(sfx) for sfx in _SCIENTIFIC_SUFFIXES),
    }

    # Prefixes and suffixes (lengths 1..4)
    for k in range(1, 5):
        if len(low) >= k:
            feats[f"tok.pre{k}"] = low[:k]
            feats[f"tok.suf{k}"] = low[-k:]

    # Boundary markers
    if idx == 0:
        feats["BOS"] = True
    if idx == n - 1:
        feats["EOS"] = True

    # Contextual window (+/- context_window, at least +/-2)
    for offset in range(-context_window, context_window + 1):
        if offset == 0:
            continue
        j = idx + offset
        tag = f"ctx[{offset:+d}]"
        if 0 <= j < n:
            ctok = tokens[j]
            feats[f"{tag}.lower"] = ctok.lower()
            feats[f"{tag}.lemma"] = lemmas[j]
            feats[f"{tag}.pos"] = pos_tags[j]
            feats[f"{tag}.pos2"] = pos_tags[j][:2]
            feats[f"{tag}.phrase"] = phrase_tags[j]
            feats[f"{tag}.shape"] = short_shapes[j]
            feats[f"{tag}.is_title"] = ctok.istitle()
            feats[f"{tag}.is_upper"] = ctok.isupper()
            feats[f"{tag}.has_hyphen"] = "-" in ctok
        else:
            feats[f"{tag}.oob"] = "BOS" if j < 0 else "EOS"

    # Lexical & POS n-gram conjunctions
    if idx > 0:
        feats["bg[-1,0].lower"] = f"{tokens[idx - 1].lower()}_{low}"
        feats["bg[-1,0].pos"] = f"{pos_tags[idx - 1]}_{pos}"
    if idx + 1 < n:
        feats["bg[0,+1].lower"] = f"{low}_{tokens[idx + 1].lower()}"
        feats["bg[0,+1].pos"] = f"{pos}_{pos_tags[idx + 1]}"
    if 0 < idx < n - 1:
        feats["tg[-1,0,+1].pos"] = f"{pos_tags[idx - 1]}_{pos}_{pos_tags[idx + 1]}"
    if idx > 1:
        feats["bg[-2,-1].pos"] = f"{pos_tags[idx - 2]}_{pos_tags[idx - 1]}"
    if idx + 2 < n:
        feats["bg[+1,+2].pos"] = f"{pos_tags[idx + 1]}_{pos_tags[idx + 2]}"

    return feats


def extract_sentence_ner_features(
    sent: ProcessedSentence, context_window: int = 2
) -> List[Dict[str, Any]]:
    """Extract CRF feature dicts for every token in a ``ProcessedSentence``."""
    return [
        extract_token_ner_features(sent, i, context_window=context_window)
        for i in range(len(sent.tokens))
    ]


def extract_corpus_ner_features(
    sents: List[ProcessedSentence], context_window: int = 2
) -> List[List[Dict[str, Any]]]:
    """Extract CRF feature sequences for a corpus of ``ProcessedSentence`` objects."""
    return [extract_sentence_ner_features(s, context_window=context_window) for s in sents]

