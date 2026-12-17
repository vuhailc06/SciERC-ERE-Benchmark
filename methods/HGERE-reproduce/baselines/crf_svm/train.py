"""End-to-end training & evaluation pipeline for one random seed (CRF + SVM)."""

from collections import defaultdict
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.model_selection import KFold

from .config import ExperimentConfig
from .crf_model import CRFEntityRecognizer
from .data_loader import SentenceRecord, SpanEntity, SpanRelation, load_scierc_split
from .evaluate import evaluate_predictions
from .ner_features import extract_corpus_ner_features
from .preprocessing import LinguisticPreprocessor, ProcessedSentence, entities_to_bio
from .relation_features import (
    CandidatePair,
    decode_relation_prediction,
    generate_candidate_pairs,
)
from .svm_model import SVMRelationClassifier


def build_pairs_for_corpus(
    proc_sents: Sequence[ProcessedSentence],
    entities_by_sent: Dict[Tuple[int, int], List[SpanEntity]],
    use_gold_relations: bool,
) -> List[CandidatePair]:
    """Generate ordered candidate entity pairs across all sentences."""
    all_pairs: List[CandidatePair] = []
    for ps in proc_sents:
        key = (ps.doc_idx, ps.sent_idx)
        ents_local = entities_by_sent.get(key, [])
        gold_rels = ps.record.gold_relations_local if use_gold_relations else None
        all_pairs.extend(generate_candidate_pairs(ps, ents_local, gold_rels))
    return all_pairs


def predict_relations_for_pairs(
    svm: SVMRelationClassifier,
    pairs: Sequence[CandidatePair],
    entities_by_sent: Dict[Tuple[int, int], List[SpanEntity]],
) -> Tuple[Dict[Tuple[int, int], List[SpanRelation]], float]:
    """Run SVM prediction and decode 13-class labels into sentence relation lists."""
    pred_labels, inf_sec = svm.predict(pairs, entities_by_sent)
    return decode_pairs_with_labels(pairs, pred_labels), inf_sec


def decode_pairs_with_labels(
    pairs: Sequence[CandidatePair], pred_labels: Sequence[str]
) -> Dict[Tuple[int, int], List[SpanRelation]]:
    """Map predicted directional class strings back into sentence relation tuples."""
    rels_by_sent: Dict[Tuple[int, int], List[SpanRelation]] = defaultdict(list)
    for pair, lbl in zip(pairs, pred_labels):
        decoded = decode_relation_prediction(
            pair.e1, pair.e2, lbl, doc_offset=pair.sent.doc_offset
        )
        if decoded is not None:
            key = (pair.sent.doc_idx, pair.sent.sent_idx)
            rels_by_sent[key].append(decoded)
    return rels_by_sent


def generate_oof_crf_entities(
    train_proc: Sequence[ProcessedSentence],
    train_bio: Sequence[Sequence[str]],
    train_ner_feats: Sequence[Sequence[Dict[str, Any]]],
    cfg: ExperimentConfig,
    seed: int,
) -> Tuple[Dict[Tuple[int, int], List[SpanEntity]], Dict[Tuple[int, int], List[SpanEntity]], float]:
    """Generate document-level out-of-fold CRF entity predictions on Train to prevent leakage."""
    t0 = time.perf_counter()
    doc_ids = sorted({ps.doc_idx for ps in train_proc})
    kf = KFold(n_splits=cfg.n_oof_folds, shuffle=True, random_state=seed)

    oof_local: Dict[Tuple[int, int], List[SpanEntity]] = {}
    oof_doc: Dict[Tuple[int, int], List[SpanEntity]] = {}

    for fold_idx, (tr_doc_pos, val_doc_pos) in enumerate(kf.split(doc_ids)):
        tr_docs = {doc_ids[i] for i in tr_doc_pos}
        val_docs = {doc_ids[i] for i in val_doc_pos}

        tr_idx = [i for i, ps in enumerate(train_proc) if ps.doc_idx in tr_docs]
        va_idx = [i for i, ps in enumerate(train_proc) if ps.doc_idx in val_docs]

        fold_crf = CRFEntityRecognizer(cfg.crf)
        fold_crf.fit(
            [train_proc[i] for i in tr_idx],
            [train_bio[i] for i in tr_idx],
            seed=seed + fold_idx + 1,
            features_cache=[train_ner_feats[i] for i in tr_idx],
        )
        _, fold_local, fold_doc, _ = fold_crf.predict(
            [train_proc[i] for i in va_idx],
            features_cache=[train_ner_feats[i] for i in va_idx],
        )
        oof_local.update(fold_local)
        oof_doc.update(fold_doc)

    return oof_local, oof_doc, time.perf_counter() - t0


def _save_split_predictions_jsonl(
    source_file: Path,
    pred_entities_by_sent: Dict[Tuple[int, int], List[SpanEntity]],
    pred_relations_gold_by_sent: Dict[Tuple[int, int], List[SpanRelation]],
    pred_relations_pred_by_sent: Dict[Tuple[int, int], List[SpanRelation]],
    out_path: Path,
) -> None:
    """Save predictions in HGERE-compatible document JSONL format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with source_file.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for d_idx, line in enumerate(fin):
            if not line.strip():
                continue
            doc = json.loads(line)
            num_sents = len(doc["sentences"])
            p_ner, p_rel_pred, p_rel_gold = [], [], []
            for s_idx in range(num_sents):
                ents = sorted(pred_entities_by_sent.get((d_idx, s_idx), []))
                rels_p = sorted(pred_relations_pred_by_sent.get((d_idx, s_idx), []))
                rels_g = sorted(pred_relations_gold_by_sent.get((d_idx, s_idx), []))
                p_ner.append([list(x) for x in ents])
                p_rel_pred.append([list(x) for x in rels_p])
                p_rel_gold.append([list(x) for x in rels_g])
            doc["predicted_ner"] = p_ner
            doc["predicted_rel"] = p_rel_pred
            doc["predicted_rel_gold_entities"] = p_rel_gold
            fout.write(json.dumps(doc) + "\n")


def prepare_preprocessed_splits(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Load and linguistically preprocess Train, Dev, and Test splits once."""
    t0 = time.perf_counter()
    train_recs = load_scierc_split(cfg.data_dir / cfg.train_file)
    dev_recs = load_scierc_split(cfg.data_dir / cfg.dev_file)
    test_recs = load_scierc_split(cfg.data_dir / cfg.test_file)

    pre = LinguisticPreprocessor()
    train_proc = pre.process_corpus(train_recs)
    dev_proc = pre.process_corpus(dev_recs)
    test_proc = pre.process_corpus(test_recs)

    train_bio: List[List[str]] = []
    train_skipped = 0
    for ps in train_proc:
        tags, sk = entities_to_bio(len(ps.tokens), ps.record.gold_entities_local)
        train_bio.append(tags)
        train_skipped += sk

    train_ner_feats = extract_corpus_ner_features(train_proc, context_window=cfg.crf.context_window)
    dev_ner_feats = extract_corpus_ner_features(dev_proc, context_window=cfg.crf.context_window)
    test_ner_feats = extract_corpus_ner_features(test_proc, context_window=cfg.crf.context_window)

    train_vocab = {tok.lower() for ps in train_proc for tok in ps.tokens}
    gold_local_train = {(ps.doc_idx, ps.sent_idx): ps.record.gold_entities_local for ps in train_proc}
    gold_local_dev = {(ps.doc_idx, ps.sent_idx): ps.record.gold_entities_local for ps in dev_proc}
    gold_local_test = {(ps.doc_idx, ps.sent_idx): ps.record.gold_entities_local for ps in test_proc}
    gold_doc_dev = {(ps.doc_idx, ps.sent_idx): ps.record.gold_entities_doc for ps in dev_proc}
    gold_doc_test = {(ps.doc_idx, ps.sent_idx): ps.record.gold_entities_doc for ps in test_proc}

    return {
        "prep_time_sec": round(time.perf_counter() - t0, 3),
        "train_recs": train_recs,
        "dev_recs": dev_recs,
        "test_recs": test_recs,
        "train_proc": train_proc,
        "dev_proc": dev_proc,
        "test_proc": test_proc,
        "train_bio": train_bio,
        "train_nested_skipped": train_skipped,
        "train_ner_feats": train_ner_feats,
        "dev_ner_feats": dev_ner_feats,
        "test_ner_feats": test_ner_feats,
        "train_vocab": train_vocab,
        "gold_local_train": gold_local_train,
        "gold_local_dev": gold_local_dev,
        "gold_local_test": gold_local_test,
        "gold_doc_dev": gold_doc_dev,
        "gold_doc_test": gold_doc_test,
    }


def run_single_seed(
    seed: int,
    cfg: ExperimentConfig,
    prepared: Dict[str, Any],
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Execute the full CRF + SVM pipeline (Gold & Predicted Entity settings) for one seed."""
    random.seed(seed)
    np.random.seed(seed)

    seed_dir = cfg.output_dir / f"seed_{seed}"
    if save_artifacts:
        seed_dir.mkdir(parents=True, exist_ok=True)

    train_proc = prepared["train_proc"]
    dev_proc = prepared["dev_proc"]
    test_proc = prepared["test_proc"]

    # 1) Stage 1: Train CRF & predict Dev/Test
    crf = CRFEntityRecognizer(cfg.crf)
    crf_train_sec = crf.fit(
        train_proc,
        prepared["train_bio"],
        seed=seed,
        save_path=(seed_dir / "crf_model.crfsuite" if save_artifacts else None),
        features_cache=prepared["train_ner_feats"],
    )
    _, dev_pred_ents_local, dev_pred_ents_doc, crf_dev_inf_sec = crf.predict(
        dev_proc, features_cache=prepared["dev_ner_feats"]
    )
    _, test_pred_ents_local, test_pred_ents_doc, crf_test_inf_sec = crf.predict(
        test_proc, features_cache=prepared["test_ner_feats"]
    )

    # 2) Anti-leakage 5-fold document-level OOF CRF predictions on Train
    oof_train_local, oof_train_doc, oof_sec = generate_oof_crf_entities(
        train_proc,
        prepared["train_bio"],
        prepared["train_ner_feats"],
        cfg,
        seed=seed,
    )
    oof_train_ner_eval = evaluate_predictions(
        prepared["train_recs"], oof_train_doc, {}, train_vocab=prepared["train_vocab"]
    )

    # 3) Stage 2A: SVM under Gold Entity Setting (Oracle NER)
    gold_train_pairs = build_pairs_for_corpus(
        train_proc, prepared["gold_local_train"], use_gold_relations=True
    )
    gold_dev_pairs = build_pairs_for_corpus(
        dev_proc, prepared["gold_local_dev"], use_gold_relations=False
    )
    gold_test_pairs = build_pairs_for_corpus(
        test_proc, prepared["gold_local_test"], use_gold_relations=False
    )

    svm_gold = SVMRelationClassifier(cfg.svm)
    svm_gold_train_sec = svm_gold.fit(gold_train_pairs, prepared["gold_local_train"], seed=seed)
    gold_dev_rels, svm_gold_dev_inf_sec = predict_relations_for_pairs(
        svm_gold, gold_dev_pairs, prepared["gold_local_dev"]
    )
    gold_test_rels, svm_gold_test_inf_sec = predict_relations_for_pairs(
        svm_gold, gold_test_pairs, prepared["gold_local_test"]
    )

    # 4) Stage 2B: SVM under Predicted Entity Setting (End-to-End CRF -> SVM, using OOF train pairs)
    pred_train_pairs = build_pairs_for_corpus(
        train_proc, oof_train_local, use_gold_relations=True
    )
    pred_dev_pairs = build_pairs_for_corpus(
        dev_proc, dev_pred_ents_local, use_gold_relations=False
    )
    pred_test_pairs = build_pairs_for_corpus(
        test_proc, test_pred_ents_local, use_gold_relations=False
    )

    svm_pred = SVMRelationClassifier(cfg.svm)
    svm_pred_train_sec = svm_pred.fit(pred_train_pairs, oof_train_local, seed=seed)
    pred_dev_rels, svm_pred_dev_inf_sec = predict_relations_for_pairs(
        svm_pred, pred_dev_pairs, dev_pred_ents_local
    )
    pred_test_rels, svm_pred_test_inf_sec = predict_relations_for_pairs(
        svm_pred, pred_test_pairs, test_pred_ents_local
    )

    # 5) Evaluate Dev & Test in both settings using exact HGERE metrics
    dev_gold_eval = evaluate_predictions(
        prepared["dev_recs"], prepared["gold_doc_dev"], gold_dev_rels, train_vocab=prepared["train_vocab"]
    )
    test_gold_eval = evaluate_predictions(
        prepared["test_recs"], prepared["gold_doc_test"], gold_test_rels, train_vocab=prepared["train_vocab"]
    )
    dev_pred_eval = evaluate_predictions(
        prepared["dev_recs"], dev_pred_ents_doc, pred_dev_rels, train_vocab=prepared["train_vocab"]
    )
    test_pred_eval = evaluate_predictions(
        prepared["test_recs"], test_pred_ents_doc, pred_test_rels, train_vocab=prepared["train_vocab"]
    )

    result = {
        "seed": seed,
        "timings_sec": {
            "crf_train": round(crf_train_sec, 3),
            "crf_oof_5fold": round(oof_sec, 3),
            "crf_dev_inf": round(crf_dev_inf_sec, 3),
            "crf_test_inf": round(crf_test_inf_sec, 3),
            "svm_gold_train": round(svm_gold_train_sec, 3),
            "svm_gold_dev_inf": round(svm_gold_dev_inf_sec, 3),
            "svm_gold_test_inf": round(svm_gold_test_inf_sec, 3),
            "svm_pred_train": round(svm_pred_train_sec, 3),
            "svm_pred_dev_inf": round(svm_pred_dev_inf_sec, 3),
            "svm_pred_test_inf": round(svm_pred_test_inf_sec, 3),
            "total_train_e2e": round(crf_train_sec + oof_sec + svm_pred_train_sec, 3),
            "total_test_inf_e2e": round(crf_test_inf_sec + svm_pred_test_inf_sec, 3),
        },
        "oof_train_ner_f1": oof_train_ner_eval["ner_f1"],
        "candidate_counts": {
            "train_gold_pairs": len(gold_train_pairs),
            "train_oof_pred_pairs": len(pred_train_pairs),
            "test_gold_pairs": len(gold_test_pairs),
            "test_crf_pred_pairs": len(pred_test_pairs),
        },
        "dev_gold_setting": dev_gold_eval,
        "test_gold_setting": test_gold_eval,
        "dev_predicted_setting": dev_pred_eval,
        "test_predicted_setting": test_pred_eval,
        "crf_top_features": crf.get_top_features(top_k=20),
        "svm_top_features": svm_pred.get_top_features_per_class(top_k=8),
    }

    if save_artifacts:
        svm_gold.save(seed_dir / "svm_gold.joblib")
        svm_pred.save(seed_dir / "svm_pred.joblib")
        _save_split_predictions_jsonl(
            cfg.data_dir / cfg.dev_file,
            dev_pred_ents_doc,
            gold_dev_rels,
            pred_dev_rels,
            seed_dir / "pred_dev.json",
        )
        _save_split_predictions_jsonl(
            cfg.data_dir / cfg.test_file,
            test_pred_ents_doc,
            gold_test_rels,
            pred_test_rels,
            seed_dir / "pred_test.json",
        )
        (seed_dir / "metrics.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )

    return result

