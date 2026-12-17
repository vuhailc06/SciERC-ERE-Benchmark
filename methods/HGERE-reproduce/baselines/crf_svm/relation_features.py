"""Candidate entity-pair generation and handcrafted relation feature extraction."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import NONE_LABEL, REV_SUFFIX, SYMMETRIC_RELATIONS
from .data_loader import SpanEntity, SpanRelation
from .preprocessing import ProcessedSentence


_REL_CUE_KEYWORDS = frozenset(
    {
        "of",
        "for",
        "in",
        "on",
        "with",
        "by",
        "via",
        "using",
        "use",
        "used",
        "based",
        "and",
        "or",
        "as",
        "than",
        "versus",
        "vs",
        "from",
        "to",
        "between",
        "such",
        "including",
        "evaluate",
        "evaluated",
        "outperform",
        "outperforms",
        "compare",
        "compared",
        "part",
        "type",
        "method",
        "approach",
        "task",
    }
)


@dataclass
class CandidatePair:
    """Ordered candidate entity pair ``(e1, e2)`` inside a single sentence."""

    sent: ProcessedSentence
    e1: SpanEntity
    e2: SpanEntity
    label: Optional[str] = None


def _build_gold_relation_lookup(
    gold_relations_local: Sequence[SpanRelation],
) -> Dict[Tuple[Tuple[int, int], Tuple[int, int]], str]:
    """Map ordered span pairs ``((s1, e1), (s2, e2))`` to directional 13-class labels.

    For each unordered span pair ``{A, B}`` with ``A < B``, maps ``(A, B)`` to:
    - ``rel`` if gold relation is symmetric or directed ``A -> B``;
    - ``f"{rel}_REV"`` if gold relation is directed ``B -> A``.
    """
    lookup: Dict[Tuple[Tuple[int, int], Tuple[int, int]], str] = {}
    for s1, e1, s2, e2, rel_type in gold_relations_local:
        a = (s1, e1)
        b = (s2, e2)
        if a == b:
            continue
        if a < b:
            lookup[(a, b)] = rel_type
        else:
            lookup[(b, a)] = rel_type if rel_type in SYMMETRIC_RELATIONS else f"{rel_type}{REV_SUFFIX}"
    return lookup


def generate_candidate_pairs(
    sent: ProcessedSentence,
    entities_local: Sequence[SpanEntity],
    gold_relations_local: Optional[Sequence[SpanRelation]] = None,
) -> List[CandidatePair]:
    """Generate unique unordered pairs ``(e1, e2)`` with ``e1`` preceding ``e2``.

    Deduplicates predicted entities by span ``(start, end)`` so at most one
    ordered candidate pair is produced per distinct entity pair, preventing
    duplicate relation predictions. When ``gold_relations_local`` is provided,
    pairs whose exact boundaries do not match any gold relation receive ``NONE``.
    """
    seen_spans: Dict[Tuple[int, int], SpanEntity] = {}
    for s, e, ent_type in sorted(entities_local, key=lambda x: (x[0], x[1], x[2])):
        span_key = (s, e)
        if span_key not in seen_spans:
            seen_spans[span_key] = (s, e, ent_type)

    unique_ents = list(seen_spans.values())
    rel_lookup = (
        _build_gold_relation_lookup(gold_relations_local)
        if gold_relations_local is not None
        else None
    )

    pairs: List[CandidatePair] = []
    for i in range(len(unique_ents)):
        for j in range(i + 1, len(unique_ents)):
            e1 = unique_ents[i]
            e2 = unique_ents[j]
            lbl = None
            if rel_lookup is not None:
                lbl = rel_lookup.get(((e1[0], e1[1]), (e2[0], e2[1])), NONE_LABEL)
            pairs.append(CandidatePair(sent=sent, e1=e1, e2=e2, label=lbl))
    return pairs


def decode_relation_prediction(
    e1: SpanEntity,
    e2: SpanEntity,
    pred_label: str,
    doc_offset: int,
) -> Optional[SpanRelation]:
    """Decode 13-class directional SVM label into doc-level ``(s1, e1, s2, e2, rel)``."""
    if pred_label == NONE_LABEL:
        return None
    if pred_label.endswith(REV_SUFFIX):
        base_rel = pred_label[: -len(REV_SUFFIX)]
        sub, obj = e2, e1
    else:
        base_rel = pred_label
        sub, obj = e1, e2
    return (
        sub[0] + doc_offset,
        sub[1] + doc_offset,
        obj[0] + doc_offset,
        obj[1] + doc_offset,
        base_rel,
    )


def _dist_bin(dist: int) -> str:
    if dist < 0:
        return "overlap"
    if dist == 0:
        return "d_0"
    if dist <= 2:
        return "d_1_2"
    if dist <= 5:
        return "d_3_5"
    if dist <= 10:
        return "d_6_10"
    if dist <= 15:
        return "d_11_15"
    return "d_16+"


def _find_syntactic_head_idx(sent: ProcessedSentence, s: int, e: int) -> int:
    """Estimate head token index inside span ``[s, e]``.

    In English scientific noun phrases, prepositions ('of', 'in', 'for', 'with',
    'on', 'to') often separate the syntactic head on the left from a PP modifier
    (e.g., ``accuracy of the classifier`` -> ``accuracy``); otherwise the
    rightmost content token (or last token) is the nominal head.
    """
    if s == e:
        return s
    for k in range(s + 1, e):
        if sent.pos_tags[k] in {"IN", "TO"} or sent.tokens[k].lower() in {"of", "for", "in", "with", "on"}:
            return k - 1
    return e


def extract_pair_features(
    pair: CandidatePair, all_entities_in_sent: Sequence[SpanEntity]
) -> Tuple[Dict[str, Any], str, str]:
    """Extract lexical, entity, syntactic, and contextual text features for ``pair``.

    Returns ``(dict_features, between_text, sentence_text)``.
    """
    sent = pair.sent
    tokens = sent.tokens
    pos_tags = sent.pos_tags
    lemmas = sent.lemmas
    phrases = sent.phrase_tags
    n = len(tokens)

    s1, e1_end, t1 = pair.e1
    s2, e2_end, t2 = pair.e2
    len1 = e1_end - s1 + 1
    len2 = e2_end - s2 + 1

    h1 = _find_syntactic_head_idx(sent, s1, e1_end)
    h2 = _find_syntactic_head_idx(sent, s2, e2_end)

    surf1 = "_".join(tokens[s1 : e1_end + 1]).lower()
    surf2 = "_".join(tokens[s2 : e2_end + 1]).lower()
    head1_w = tokens[h1].lower()
    head2_w = tokens[h2].lower()
    head1_l = lemmas[h1]
    head2_l = lemmas[h2]

    overlap = e1_end >= s2
    token_dist = -1 if overlap else (s2 - e1_end - 1)
    is_adjacent = token_dist == 0

    if not overlap and token_dist > 0:
        bet_toks = [t.lower() for t in tokens[e1_end + 1 : s2]]
        bet_lemmas = lemmas[e1_end + 1 : s2]
        bet_pos = pos_tags[e1_end + 1 : s2]
    else:
        bet_toks = []
        bet_lemmas = []
        bet_pos = []

    ents_between = sum(
        1
        for es, ee, _ in all_entities_in_sent
        if not overlap and es > e1_end and ee < s2
    )

    feats: Dict[str, Any] = {
        # --- Entity features ---
        "ent.t1": t1,
        "ent.t2": t2,
        "ent.type_pair": f"{t1}__{t2}",
        "ent.len1": min(len1, 8),
        "ent.len2": min(len2, 8),
        "ent.dist_bin": _dist_bin(token_dist),
        "ent.adjacent": is_adjacent,
        "ent.overlap": overlap,
        "ent.ents_between": min(ents_between, 5),
        "ent.no_ent_between": (not overlap) and (ents_between == 0),
        "ent.sent_ent_count": min(len(all_entities_in_sent), 12),
        "ent.pos_e1": "early" if s1 < n / 3 else ("mid" if s1 < 2 * n / 3 else "late"),
        "ent.pos_e2": "early" if s2 < n / 3 else ("mid" if s2 < 2 * n / 3 else "late"),
        # --- Lexical features ---
        "lex.e1_head": head1_w,
        "lex.e2_head": head2_w,
        "lex.e1_head_lemma": head1_l,
        "lex.e2_head_lemma": head2_l,
        "lex.head_pair": f"{head1_l}__{head2_l}",
        "lex.e1_surface": surf1,
        "lex.e2_surface": surf2,
        "lex.e1_first": tokens[s1].lower(),
        "lex.e2_first": tokens[s2].lower(),
        "lex.e1_last": tokens[e1_end].lower(),
        "lex.e2_last": tokens[e2_end].lower(),
        f"lex.t1_head1={t1}_{head1_l}": True,
        f"lex.t2_head2={t2}_{head2_l}": True,
        # --- Syntactic / POS features ---
        "syn.e1_head_pos": pos_tags[h1],
        "syn.e2_head_pos": pos_tags[h2],
        "syn.head_pos_pair": f"{pos_tags[h1]}__{pos_tags[h2]}",
        "syn.e1_phrase": phrases[h1],
        "syn.e2_phrase": phrases[h2],
        "syn.same_phrase": (not overlap) and all(p == "I-NP" for p in phrases[s1 + 1 : e2_end + 1]),
    }

    if bet_toks:
        if len(bet_toks) <= 5:
            feats[f"lex.bet_exact={'_'.join(bet_toks)}"] = True
            feats[f"syn.bet_pos_exact={'_'.join(bet_pos)}"] = True
            feats[f"syn.type_betpos={t1}->{'_'.join(bet_pos)}->{t2}"] = True
        for w, lm, p in zip(bet_toks, bet_lemmas, bet_pos):
            feats[f"lex.bet_w={w}"] = True
            feats[f"lex.bet_lm={lm}"] = True
            feats[f"syn.bet_pos={p}"] = True
            if w in _REL_CUE_KEYWORDS:
                feats[f"cue.bet={w}"] = True
                feats[f"cue.type_bet={t1}_{w}_{t2}"] = True
        for k in range(len(bet_toks) - 1):
            feats[f"lex.bet_bg={bet_toks[k]}_{bet_toks[k + 1]}"] = True
            feats[f"syn.bet_pos_bg={bet_pos[k]}_{bet_pos[k + 1]}"] = True

        bet_verbs = [lm for lm, p in zip(bet_lemmas, bet_pos) if p.startswith("VB")]
        bet_preps = [w for w, p in zip(bet_toks, bet_pos) if p in {"IN", "TO"}]
        for v in bet_verbs[:3]:
            feats[f"syn.bet_verb={v}"] = True
            feats[f"syn.type_verb={t1}_{v}_{t2}"] = True
        for pr in bet_preps[:3]:
            feats[f"syn.bet_prep={pr}"] = True
            feats[f"syn.type_prep={t1}_{pr}_{t2}"] = True
        feats["syn.has_verb_between"] = len(bet_verbs) > 0
        feats["syn.has_comma_between"] = "," in bet_toks
        feats["syn.has_conj_between"] = ("and" in bet_toks) or ("or" in bet_toks)
    elif is_adjacent:
        feats[f"syn.adjacent_types={t1}_{t2}"] = True

    for tag, anchor, side_dirs in (
        ("e1_L", s1, (-1, -2)),
        ("e1_R", e1_end, (1, 2)),
        ("e2_L", s2, (-1, -2)),
        ("e2_R", e2_end, (1, 2)),
    ):
        for off in side_dirs:
            pos_idx = anchor + off
            if 0 <= pos_idx < n:
                w = tokens[pos_idx].lower()
                feats[f"ctx.{tag}{off:+d}_w"] = w
                feats[f"ctx.{tag}{off:+d}_pos"] = pos_tags[pos_idx]
            else:
                feats[f"ctx.{tag}{off:+d}_oob"] = True

    between_text = " ".join(bet_toks) if bet_toks else ("__ADJACENT__" if is_adjacent else "__OVERLAP__")
    typed_sent_toks: List[str] = []
    for idx, tok in enumerate(tokens):
        if idx == s1:
            typed_sent_toks.append(f"__E1_{t1}__")
        elif idx == s2:
            typed_sent_toks.append(f"__E2_{t2}__")
        typed_sent_toks.append(tok.lower())
    sentence_text = " ".join(typed_sent_toks)

    return feats, between_text, sentence_text

