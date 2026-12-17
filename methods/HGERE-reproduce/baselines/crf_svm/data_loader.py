"""SciERC JSONL reader matching HGERE splits and sentence/document offsets.

Explicitly ignores ``predicted_ner`` from upstream Stage-1 pruner files so zero
neural Stage-1 predictions leak into the traditional CRF + SVM baseline.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Tuple


SpanEntity = Tuple[int, int, str]
SpanRelation = Tuple[int, int, int, int, str]

_PTB_ESCAPE_MAP: Dict[str, str] = {
    "-LRB-": "(",
    "-RRB-": ")",
    "-LSB-": "[",
    "-RSB-": "]",
    "-LCB-": "{",
    "-RCB-": "}",
}


def normalize_token(token: str) -> str:
    """Unescape PTB bracket tokens consistently with HGERE/PL-Marker."""
    return _PTB_ESCAPE_MAP.get(token, token)


@dataclass
class SentenceRecord:
    """Single SciERC sentence with both local (0-based) and doc-level span offsets."""

    doc_idx: int
    doc_key: str
    sent_idx: int
    doc_offset: int
    tokens: List[str]
    gold_entities_local: List[SpanEntity]
    gold_entities_doc: List[SpanEntity]
    gold_relations_local: List[SpanRelation]
    gold_relations_doc: List[SpanRelation]


def load_scierc_split(file_path: Path) -> List[SentenceRecord]:
    """Load a SciERC JSONL split into sentence records with exact HGERE indices.

    Only reads ``doc_key``, ``sentences``, ``ner``, and ``relations``.
    """
    records: List[SentenceRecord] = []
    with Path(file_path).open("r", encoding="utf-8") as f:
        for doc_idx, line in enumerate(f):
            if not line.strip():
                continue
            doc = json.loads(line)
            doc_key = str(doc.get("doc_key", f"doc_{doc_idx}"))
            sentences = doc["sentences"]
            doc_ners = doc["ner"]
            doc_rels = doc["relations"]

            offset = 0
            for sent_idx, raw_tokens in enumerate(sentences):
                tokens = [normalize_token(t) for t in raw_tokens]
                sent_len = len(tokens)
                sent_end = offset + sent_len - 1

                gold_ent_doc: List[SpanEntity] = []
                gold_ent_local: List[SpanEntity] = []
                for start, end, ent_type in doc_ners[sent_idx]:
                    if not (offset <= start <= end <= sent_end):
                        raise ValueError(
                            f"Entity {(start, end, ent_type)} out of bounds for "
                            f"doc={doc_key} sent={sent_idx} [{offset}, {sent_end}]"
                        )
                    gold_ent_doc.append((int(start), int(end), str(ent_type)))
                    gold_ent_local.append(
                        (int(start - offset), int(end - offset), str(ent_type))
                    )

                gold_rel_doc: List[SpanRelation] = []
                gold_rel_local: List[SpanRelation] = []
                for s1, e1, s2, e2, rel_type in doc_rels[sent_idx]:
                    if not (
                        offset <= s1 <= e1 <= sent_end
                        and offset <= s2 <= e2 <= sent_end
                    ):
                        raise ValueError(
                            f"Relation {(s1, e1, s2, e2, rel_type)} out of bounds for "
                            f"doc={doc_key} sent={sent_idx} [{offset}, {sent_end}]"
                        )
                    gold_rel_doc.append(
                        (int(s1), int(e1), int(s2), int(e2), str(rel_type))
                    )
                    gold_rel_local.append(
                        (
                            int(s1 - offset),
                            int(e1 - offset),
                            int(s2 - offset),
                            int(e2 - offset),
                            str(rel_type),
                        )
                    )

                records.append(
                    SentenceRecord(
                        doc_idx=doc_idx,
                        doc_key=doc_key,
                        sent_idx=sent_idx,
                        doc_offset=offset,
                        tokens=tokens,
                        gold_entities_local=gold_ent_local,
                        gold_entities_doc=gold_ent_doc,
                        gold_relations_local=gold_rel_local,
                        gold_relations_doc=gold_rel_doc,
                    )
                )
                offset += sent_len
    return records

