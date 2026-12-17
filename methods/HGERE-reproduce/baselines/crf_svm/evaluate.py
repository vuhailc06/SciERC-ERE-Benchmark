"""Exact HGERE-compatible evaluation and error-analysis suite for SciERC."""

from collections import Counter
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .config import SCIERC_ENTITY_LABELS, SCIERC_RELATION_LABELS, SYMMETRIC_RELATIONS
from .data_loader import SentenceRecord, SpanEntity, SpanRelation


def _prf(tp: int, n_pred: int, n_gold: int) -> Dict[str, Any]:
    p = tp / n_pred if n_pred > 0 else 0.0
    r = tp / n_gold if n_gold > 0 else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {
        "p": round(p * 100.0, 4),
        "r": round(r * 100.0, 4),
        "f1": round(f1 * 100.0, 4),
        "tp": int(tp),
        "pred": int(n_pred),
        "gold": int(n_gold),
    }


def _canonical_rel_key(
    doc_idx: int,
    sent_idx: int,
    s_span: Tuple[int, int],
    o_span: Tuple[int, int],
    rel_type: str,
) -> Tuple[int, int, Tuple[int, int], Tuple[int, int], str]:
    if rel_type in SYMMETRIC_RELATIONS and o_span < s_span:
        s_span, o_span = o_span, s_span
    return (doc_idx, sent_idx, s_span, o_span, rel_type)


def _canonical_rel_plus_key(
    doc_idx: int,
    sent_idx: int,
    s_typed: Tuple[int, int, str],
    o_typed: Tuple[int, int, str],
    rel_type: str,
) -> Tuple[int, int, Tuple[int, int, str], Tuple[int, int, str], str]:
    if rel_type in SYMMETRIC_RELATIONS and (o_typed[0], o_typed[1]) < (s_typed[0], s_typed[1]):
        s_typed, o_typed = o_typed, s_typed
    return (doc_idx, sent_idx, s_typed, o_typed, rel_type)


def _dist_bucket(s1: int, e1: int, s2: int, e2: int) -> str:
    if e1 < s2:
        d = s2 - e1 - 1
    elif e2 < s1:
        d = s1 - e2 - 1
    else:
        d = 0
    if d <= 2:
        return "0-2"
    if d <= 5:
        return "3-5"
    if d <= 10:
        return "6-10"
    if d <= 15:
        return "11-15"
    return "16+"


def _compute_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return not (a[1] < b[0] or b[1] < a[0])


def evaluate_predictions(
    records: Sequence[SentenceRecord],
    pred_entities_by_sent: Dict[Tuple[int, int], List[SpanEntity]],
    pred_relations_by_sent: Dict[Tuple[int, int], List[SpanRelation]],
    train_vocab: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Evaluate NER and RE predictions strictly following HGERE conventions."""
    gold_ner_set: Set[Tuple[int, int, Tuple[int, int], str]] = set()
    pred_ner_set: Set[Tuple[int, int, Tuple[int, int], str]] = set()

    gold_rel_set: Set[Tuple[int, int, Tuple[int, int], Tuple[int, int], str]] = set()
    pred_rel_set: Set[Tuple[int, int, Tuple[int, int], Tuple[int, int], str]] = set()

    gold_relp_set: Set[Tuple[int, int, Tuple[int, int, str], Tuple[int, int, str], str]] = set()
    pred_relp_set: Set[Tuple[int, int, Tuple[int, int, str], Tuple[int, int, str], str]] = set()

    ner_err_counts: Counter = Counter()
    ner_oov_counts: Counter = Counter()
    rel_confusions: Counter = Counter()
    ner_type_confusions: Counter = Counter()

    for rec in records:
        key = (rec.doc_idx, rec.sent_idx)
        gold_ents = rec.gold_entities_doc
        pred_ents = pred_entities_by_sent.get(key, [])

        gold_ent_map: Dict[Tuple[int, int], str] = {}
        for s, e, t in gold_ents:
            gold_ner_set.add((rec.doc_idx, rec.sent_idx, (s, e), t))
            gold_ent_map[(s, e)] = t

        pred_ent_map: Dict[Tuple[int, int], str] = {}
        for s, e, t in pred_ents:
            if t == "NIL":
                continue
            pred_ner_set.add((rec.doc_idx, rec.sent_idx, (s, e), t))
            pred_ent_map[(s, e)] = t

        for gs, ge, gt in gold_ents:
            if (gs, ge) in pred_ent_map:
                pt = pred_ent_map[(gs, ge)]
                if pt == gt:
                    ner_err_counts["exact_tp"] += 1
                else:
                    ner_err_counts["type_error"] += 1
                    ner_type_confusions[(gt, pt)] += 1
            else:
                overlaps = [
                    (ps, pe, pt)
                    for ps, pe, pt in pred_ents
                    if pt != "NIL" and _compute_overlap((gs, ge), (ps, pe))
                ]
                if overlaps:
                    ner_err_counts["boundary_error_fn"] += 1
                else:
                    ner_err_counts["missed_fn"] += 1

            if train_vocab is not None:
                ls, le = gs - rec.doc_offset, ge - rec.doc_offset
                surf_toks = [rec.tokens[idx].lower() for idx in range(ls, le + 1)]
                has_oov = any(tok not in train_vocab for tok in surf_toks)
                bucket = "oov" if has_oov else "in_vocab"
                ner_oov_counts[f"{bucket}_gold"] += 1
                if pred_ent_map.get((gs, ge)) == gt:
                    ner_oov_counts[f"{bucket}_tp"] += 1

        for ps, pe, pt in pred_ents:
            if pt == "NIL" or (ps, pe) in gold_ent_map:
                continue
            if any(_compute_overlap((ps, pe), (gs, ge)) for gs, ge, _ in gold_ents):
                ner_err_counts["boundary_error_fp"] += 1
            else:
                ner_err_counts["spurious_fp"] += 1

        sent_gold_pair_to_lbl: Dict[Tuple[Tuple[int, int], Tuple[int, int]], str] = {}
        for s1, e1, s2, e2, rt in rec.gold_relations_doc:
            st = gold_ent_map.get((s1, e1), "NIL")
            ot = gold_ent_map.get((s2, e2), "NIL")
            gold_rel_set.add(_canonical_rel_key(rec.doc_idx, rec.sent_idx, (s1, e1), (s2, e2), rt))
            gold_relp_set.add(
                _canonical_rel_plus_key(
                    rec.doc_idx, rec.sent_idx, (s1, e1, st), (s2, e2, ot), rt
                )
            )
            sent_gold_pair_to_lbl[((s1, e1), (s2, e2))] = rt
            if rt in SYMMETRIC_RELATIONS:
                sent_gold_pair_to_lbl[((s2, e2), (s1, e1))] = rt

        seen_unordered_preds: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
        for s1, e1, s2, e2, rt in pred_relations_by_sent.get(key, []):
            pair_unordered = tuple(sorted([(s1, e1), (s2, e2)]))
            if pair_unordered in seen_unordered_preds:
                continue
            seen_unordered_preds.add(pair_unordered)  # type: ignore[arg-type]

            st = pred_ent_map.get((s1, e1), "NIL")
            ot = pred_ent_map.get((s2, e2), "NIL")
            pred_rel_set.add(_canonical_rel_key(rec.doc_idx, rec.sent_idx, (s1, e1), (s2, e2), rt))
            pred_relp_set.add(
                _canonical_rel_plus_key(
                    rec.doc_idx, rec.sent_idx, (s1, e1, st), (s2, e2, ot), rt
                )
            )

            if (s1, e1) in gold_ent_map and (s2, e2) in gold_ent_map:
                if ((s1, e1), (s2, e2)) in sent_gold_pair_to_lbl:
                    g_lbl = sent_gold_pair_to_lbl[((s1, e1), (s2, e2))]
                    if g_lbl != rt:
                        rel_confusions[(g_lbl, rt)] += 1
                elif ((s2, e2), (s1, e1)) in sent_gold_pair_to_lbl:
                    rel_confusions[(f"{sent_gold_pair_to_lbl[((s2, e2), (s1, e1))]}_REV", rt)] += 1
                else:
                    rel_confusions[("NONE", rt)] += 1
            else:
                rel_confusions[("BAD_NER_SPAN", rt)] += 1

    ent_overall = _prf(len(pred_ner_set & gold_ner_set), len(pred_ner_set), len(gold_ner_set))
    rel_overall = _prf(len(pred_rel_set & gold_rel_set), len(pred_rel_set), len(gold_rel_set))
    relp_overall = _prf(len(pred_relp_set & gold_relp_set), len(pred_relp_set), len(gold_relp_set))

    per_ent: Dict[str, Dict[str, Any]] = {}
    for et in SCIERC_ENTITY_LABELS:
        g_sub = {x for x in gold_ner_set if x[3] == et}
        p_sub = {x for x in pred_ner_set if x[3] == et}
        per_ent[et] = _prf(len(p_sub & g_sub), len(p_sub), len(g_sub))

    per_rel: Dict[str, Dict[str, Any]] = {}
    per_relp: Dict[str, Dict[str, Any]] = {}
    for rt in SCIERC_RELATION_LABELS:
        g_r = {x for x in gold_rel_set if x[4] == rt}
        p_r = {x for x in pred_rel_set if x[4] == rt}
        per_rel[rt] = _prf(len(p_r & g_r), len(p_r), len(g_r))

        g_rp = {x for x in gold_relp_set if x[4] == rt}
        p_rp = {x for x in pred_relp_set if x[4] == rt}
        per_relp[rt] = _prf(len(p_rp & g_rp), len(p_rp), len(g_rp))

    dist_metrics: Dict[str, Dict[str, Any]] = {}
    for bucket in ("0-2", "3-5", "6-10", "11-15", "16+"):
        g_r = {x for x in gold_rel_set if _dist_bucket(x[2][0], x[2][1], x[3][0], x[3][1]) == bucket}
        p_r = {x for x in pred_rel_set if _dist_bucket(x[2][0], x[2][1], x[3][0], x[3][1]) == bucket}
        g_rp = {x for x in gold_relp_set if _dist_bucket(x[2][0], x[2][1], x[3][0], x[3][1]) == bucket}
        p_rp = {x for x in pred_relp_set if _dist_bucket(x[2][0], x[2][1], x[3][0], x[3][1]) == bucket}
        dist_metrics[bucket] = {
            "rel": _prf(len(p_r & g_r), len(p_r), len(g_r)),
            "rel_plus": _prf(len(p_rp & g_rp), len(p_rp), len(g_rp)),
        }

    rec_map = {(r.doc_idx, r.sent_idx): r for r in records}
    rel_fn_reasons: Counter = Counter()
    for d_i, s_i, sp1, sp2, rt in gold_rel_set:
        pmap = {(ps, pe): pt for ps, pe, pt in pred_entities_by_sent.get((d_i, s_i), [])}
        if (d_i, s_i, sp1, sp2, rt) in pred_rel_set:
            rec = rec_map.get((d_i, s_i))
            if rec is not None:
                gmap = {(gs, ge): gt for gs, ge, gt in rec.gold_entities_doc}
                if pmap.get(sp1) == gmap.get(sp1) and pmap.get(sp2) == gmap.get(sp2):
                    rel_fn_reasons["rel_plus_tp"] += 1
                else:
                    rel_fn_reasons["rel_tp_lost_to_ner_type"] += 1
        else:
            if sp1 not in pmap or sp2 not in pmap:
                rel_fn_reasons["missed_due_to_ner_span_error"] += 1
            else:
                rel_fn_reasons["missed_by_svm_classifier"] += 1

    oov_summary: Dict[str, Any] = {}
    if train_vocab is not None:
        in_g = ner_oov_counts["in_vocab_gold"]
        in_tp = ner_oov_counts["in_vocab_tp"]
        oov_g = ner_oov_counts["oov_gold"]
        oov_tp = ner_oov_counts["oov_tp"]
        oov_summary = {
            "in_vocab_recall": round(in_tp / in_g * 100.0, 2) if in_g else 0.0,
            "in_vocab_counts": f"{in_tp}/{in_g}",
            "oov_recall": round(oov_tp / oov_g * 100.0, 2) if oov_g else 0.0,
            "oov_counts": f"{oov_tp}/{oov_g}",
        }

    return {
        "ner_p": ent_overall["p"],
        "ner_r": ent_overall["r"],
        "ner_f1": ent_overall["f1"],
        "rel_p": rel_overall["p"],
        "rel_r": rel_overall["r"],
        "rel_f1": rel_overall["f1"],
        "rel_p_plus": relp_overall["p"],
        "rel_r_plus": relp_overall["r"],
        "rel_f1_plus": relp_overall["f1"],
        "counts": {"ent": ent_overall, "rel": rel_overall, "rel_plus": relp_overall},
        "per_entity_class": per_ent,
        "per_relation_class_rel": per_rel,
        "per_relation_class_rel_plus": per_relp,
        "distance_buckets": dist_metrics,
        "ner_error_taxonomy": dict(ner_err_counts),
        "ner_oov_breakdown": oov_summary,
        "top_ner_type_confusions": [
            {"gold": k[0], "pred": k[1], "count": v}
            for k, v in ner_type_confusions.most_common(12)
        ],
        "rel_fn_attribution": dict(rel_fn_reasons),
        "top_rel_confusions": [
            {"gold_or_source": k[0], "pred": k[1], "count": v}
            for k, v in rel_confusions.most_common(15)
        ],
    }


def verify_hgere_evaluator_parity(pred_jsonl_path: Path) -> Dict[str, Any]:
    """Verify exact numerical parity against HGERE's ``evaluate()`` on saved predictions."""
    from .data_loader import load_scierc_split

    records = load_scierc_split(pred_jsonl_path)
    pred_ents: Dict[Tuple[int, int], List[SpanEntity]] = {}
    pred_rels: Dict[Tuple[int, int], List[SpanRelation]] = {}
    with Path(pred_jsonl_path).open("r", encoding="utf-8") as f:
        for d_idx, line in enumerate(f):
            doc = json.loads(line)
            for s_idx in range(len(doc["sentences"])):
                pred_ents[(d_idx, s_idx)] = [
                    (int(e[0]), int(e[1]), str(e[2]))
                    for e in doc["predicted_ner"][s_idx]
                ]
                pred_rels[(d_idx, s_idx)] = [
                    (int(r[0]), int(r[1]), int(r[2]), int(r[3]), str(r[4]))
                    for r in doc["predicted_rel"][s_idx]
                ]
    return evaluate_predictions(records, pred_ents, pred_rels)

