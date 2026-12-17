"""Linguistic preprocessing and BIO span encoding/decoding for SciERC.

Uses NLTK's averaged perceptron POS tagger and WordNet lemmatizer on the exact
pre-tokenized SciERC word lists (no re-tokenization so span boundaries stay
100% aligned), plus deterministic shallow phrase/chunk tags.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import nltk
from nltk.stem import WordNetLemmatizer

from .data_loader import SentenceRecord, SpanEntity


def _ensure_nltk_resources() -> None:
    """Verify required NLTK models are installed locally."""
    required = [
        "taggers/averaged_perceptron_tagger_eng",
        "corpora/wordnet",
    ]
    for res in required:
        try:
            nltk.data.find(res)
        except LookupError:
            pkg = res.split("/")[-1]
            nltk.download(pkg, quiet=True)


def _penn_to_wordnet_pos(tag: str) -> str:
    """Map Penn Treebank POS tags to WordNet POS categories."""
    if tag.startswith("J"):
        return "a"
    if tag.startswith("V"):
        return "v"
    if tag.startswith("R"):
        return "r"
    return "n"


def word_shape(token: str) -> str:
    """Convert a token into a character-class pattern (e.g. SciBERT -> XxxXXXX)."""
    chars: List[str] = []
    for ch in token:
        if ch.isupper():
            chars.append("X")
        elif ch.islower():
            chars.append("x")
        elif ch.isdigit():
            chars.append("d")
        else:
            chars.append(ch)
    return "".join(chars)


def short_word_shape(token: str) -> str:
    """Collapse consecutive identical shape characters (e.g. XxxX -> XxX)."""
    raw = word_shape(token)
    if not raw:
        return ""
    collapsed = [raw[0]]
    for ch in raw[1:]:
        if ch != collapsed[-1]:
            collapsed.append(ch)
    return "".join(collapsed)


def _assign_shallow_phrase_tags(pos_tags: Sequence[str]) -> List[str]:
    """Assign lightweight deterministic NP/VP/PP/O shallow phrase roles from POS.

    Provides syntactic boundary cues without neural parsers or modifying token indices.
    """
    n = len(pos_tags)
    tags = ["O"] * n
    i = 0
    while i < n:
        p = pos_tags[i]
        if p in {"DT", "PRP$", "CD", "JJ", "JJR", "JJS", "NN", "NNS", "NNP", "NNPS", "VBG", "VBN"}:
            j = i
            has_noun = p.startswith("NN")
            while j + 1 < n and pos_tags[j + 1] in {
                "JJ",
                "JJR",
                "JJS",
                "NN",
                "NNS",
                "NNP",
                "NNPS",
                "CD",
                "VBG",
                "VBN",
                "HYPH",
            }:
                j += 1
                if pos_tags[j].startswith("NN"):
                    has_noun = True
            if has_noun:
                tags[i] = "B-NP"
                for k in range(i + 1, j + 1):
                    tags[k] = "I-NP"
                i = j + 1
                continue
        if p in {"IN", "TO"}:
            tags[i] = "B-PP"
        elif p.startswith("VB") or p == "MD":
            tags[i] = "B-VP"
        elif p == "CC":
            tags[i] = "B-CONJ"
        i += 1
    return tags


@dataclass
class ProcessedSentence:
    """A SciERC sentence enriched with linguistic annotations."""

    record: SentenceRecord
    tokens: List[str]
    pos_tags: List[str]
    lemmas: List[str]
    word_shapes: List[str]
    short_shapes: List[str]
    phrase_tags: List[str]

    @property
    def doc_idx(self) -> int:
        return self.record.doc_idx

    @property
    def sent_idx(self) -> int:
        return self.record.sent_idx

    @property
    def doc_offset(self) -> int:
        return self.record.doc_offset


class LinguisticPreprocessor:
    """Stateless rule/resource-backed POS, lemmatization, and shallow chunk annotator.

    Strictly operates on pre-tokenized words so SciERC token indices are preserved,
    and fits zero statistics on dev/test splits.
    """

    def __init__(self) -> None:
        _ensure_nltk_resources()
        self.lemmatizer = WordNetLemmatizer()

    def process_sentence(self, record: SentenceRecord) -> ProcessedSentence:
        """Annotate one ``SentenceRecord``."""
        tokens = record.tokens
        if not tokens:
            return ProcessedSentence(record, [], [], [], [], [], [])

        tagged = nltk.pos_tag(tokens)
        pos_tags = [tag for _, tag in tagged]
        lemmas = [
            self.lemmatizer.lemmatize(tok.lower(), _penn_to_wordnet_pos(pos))
            for tok, pos in tagged
        ]
        shapes = [word_shape(tok) for tok in tokens]
        short_shapes = [short_word_shape(tok) for tok in tokens]
        phrase_tags = _assign_shallow_phrase_tags(pos_tags)

        return ProcessedSentence(
            record=record,
            tokens=tokens,
            pos_tags=pos_tags,
            lemmas=lemmas,
            word_shapes=shapes,
            short_shapes=short_shapes,
            phrase_tags=phrase_tags,
        )

    def process_corpus(self, records: Sequence[SentenceRecord]) -> List[ProcessedSentence]:
        """Annotate a list of ``SentenceRecord`` objects."""
        return [self.process_sentence(rec) for rec in records]


def entities_to_bio(
    num_tokens: int, entities_local: Sequence[SpanEntity]
) -> Tuple[List[str], int]:
    """Encode local inclusive entity spans as BIO tag sequences.

    SciERC contains ~1.1% overlapping/nested gold entities. Because a flat BIO
    sequence tagger can assign at most one tag per token, overlapping spans are
    resolved deterministically by keeping longer spans first (and earlier start
    on ties). Returns ``(bio_tags, n_skipped_overlaps)``.
    """
    tags = ["O"] * num_tokens
    occupied = [False] * num_tokens
    skipped = 0

    ordered = sorted(entities_local, key=lambda x: (-(x[1] - x[0]), x[0], x[2]))
    for start, end, ent_type in ordered:
        if any(occupied[i] for i in range(start, end + 1)):
            skipped += 1
            continue
        tags[start] = f"B-{ent_type}"
        for i in range(start + 1, end + 1):
            tags[i] = f"I-{ent_type}"
        for i in range(start, end + 1):
            occupied[i] = True

    return tags, skipped


def bio_to_entities(
    bio_tags: Sequence[str], doc_offset: int = 0
) -> Tuple[List[SpanEntity], List[SpanEntity]]:
    """Decode BIO tag sequences into local and document-level inclusive spans.

    Handles invalid transitions cleanly: a stray ``I-X`` after ``O`` or ``B-Y``
    starts a new span of type ``X`` (standard CoNLL/BIO decoding convention).
    """
    local_spans: List[SpanEntity] = []
    cur_start: Optional[int] = None
    cur_type: Optional[str] = None

    for idx, tag in enumerate(bio_tags):
        if tag == "O" or "-" not in tag:
            if cur_start is not None and cur_type is not None:
                local_spans.append((cur_start, idx - 1, cur_type))
                cur_start, cur_type = None, None
            continue

        prefix, ent_type = tag.split("-", 1)
        if prefix == "B":
            if cur_start is not None and cur_type is not None:
                local_spans.append((cur_start, idx - 1, cur_type))
            cur_start = idx
            cur_type = ent_type
        elif prefix == "I":
            if cur_start is not None and cur_type == ent_type:
                continue
            if cur_start is not None and cur_type is not None:
                local_spans.append((cur_start, idx - 1, cur_type))
            cur_start = idx
            cur_type = ent_type

    if cur_start is not None and cur_type is not None:
        local_spans.append((cur_start, len(bio_tags) - 1, cur_type))

    doc_spans = [(s + doc_offset, e + doc_offset, t) for s, e, t in local_spans]
    return local_spans, doc_spans

