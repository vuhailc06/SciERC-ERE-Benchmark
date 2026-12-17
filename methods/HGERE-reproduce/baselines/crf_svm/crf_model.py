"""Stage-1 Named Entity Recognition using Linear-Chain CRF (python-crfsuite)."""

from collections import defaultdict
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pycrfsuite

from .config import CRFConfig
from .data_loader import SpanEntity
from .ner_features import extract_corpus_ner_features
from .preprocessing import ProcessedSentence, bio_to_entities


class CRFEntityRecognizer:
    """Linear-Chain CRF sequence labeler for BIO Named Entity Recognition."""

    def __init__(self, config: Optional[CRFConfig] = None) -> None:
        self.config = config or CRFConfig()
        self.model_bytes: Optional[bytes] = None
        self.model_path: Optional[Path] = None

    def fit(
        self,
        sents: Sequence[ProcessedSentence],
        bio_labels: Sequence[Sequence[str]],
        seed: int = 42,
        save_path: Optional[Path] = None,
        features_cache: Optional[Sequence[Sequence[Dict[str, Any]]]] = None,
    ) -> float:
        """Train the L-BFGS CRF model and return wall-clock training time (seconds).

        Document order is deterministically shuffled with ``seed`` while keeping
        sentences within each document together so multi-seed runs are reproducible.
        """
        t0 = time.perf_counter()
        feat_seqs = (
            list(features_cache)
            if features_cache is not None
            else extract_corpus_ner_features(list(sents), context_window=self.config.context_window)
        )

        doc_to_indices: Dict[int, List[int]] = defaultdict(list)
        for idx, sent in enumerate(sents):
            doc_to_indices[sent.doc_idx].append(idx)
        doc_ids = list(doc_to_indices.keys())
        rng = random.Random(seed)
        rng.shuffle(doc_ids)

        ordered_indices: List[int] = []
        for did in doc_ids:
            ordered_indices.extend(doc_to_indices[did])

        trainer = pycrfsuite.Trainer(verbose=False)
        for idx in ordered_indices:
            if feat_seqs[idx]:
                trainer.append(feat_seqs[idx], list(bio_labels[idx]))

        trainer.set_params(
            {
                "c1": self.config.c1,
                "c2": self.config.c2,
                "max_iterations": self.config.max_iterations,
                "feature.possible_transitions": self.config.all_possible_transitions,
                "feature.minfreq": self.config.min_freq,
            }
        )

        if save_path is not None:
            target = Path(save_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            trainer.train(str(target))
            self.model_path = target
            self.model_bytes = target.read_bytes()
        else:
            with tempfile.NamedTemporaryFile(suffix=".crfsuite", delete=False) as tf:
                tmp_path = Path(tf.name)
            try:
                trainer.train(str(tmp_path))
                self.model_bytes = tmp_path.read_bytes()
            finally:
                tmp_path.unlink(missing_ok=True)

        return time.perf_counter() - t0

    def _open_tagger(self) -> pycrfsuite.Tagger:
        """Load trained weights into a ``pycrfsuite.Tagger``."""
        tagger = pycrfsuite.Tagger()
        if self.model_path is not None and self.model_path.exists():
            tagger.open(str(self.model_path))
            return tagger
        if self.model_bytes is None:
            raise RuntimeError("CRF model has not been trained or loaded.")
        tagger.open_inmemory(self.model_bytes)
        return tagger

    def predict(
        self,
        sents: Sequence[ProcessedSentence],
        features_cache: Optional[Sequence[Sequence[Dict[str, Any]]]] = None,
    ) -> Tuple[List[List[str]], Dict[Tuple[int, int], List[SpanEntity]], Dict[Tuple[int, int], List[SpanEntity]], float]:
        """Predict BIO tags and decode local/doc entity spans.

        Returns ``(bio_preds, local_entities_by_sent, doc_entities_by_sent, elapsed_sec)``.
        """
        t0 = time.perf_counter()
        feat_seqs = (
            list(features_cache)
            if features_cache is not None
            else extract_corpus_ner_features(list(sents), context_window=self.config.context_window)
        )
        tagger = self._open_tagger()

        bio_preds: List[List[str]] = []
        local_by_sent: Dict[Tuple[int, int], List[SpanEntity]] = {}
        doc_by_sent: Dict[Tuple[int, int], List[SpanEntity]] = {}

        for sent, feats in zip(sents, feat_seqs):
            key = (sent.doc_idx, sent.sent_idx)
            if not feats:
                bio_preds.append([])
                local_by_sent[key] = []
                doc_by_sent[key] = []
                continue
            tags = tagger.tag(feats)
            local_ents, doc_ents = bio_to_entities(tags, doc_offset=sent.doc_offset)
            bio_preds.append(tags)
            local_by_sent[key] = local_ents
            doc_by_sent[key] = doc_ents

        tagger.close()
        return bio_preds, local_by_sent, doc_by_sent, time.perf_counter() - t0

    def save(self, path: Path) -> None:
        """Save trained CRF model file to ``path``."""
        if self.model_bytes is None:
            raise RuntimeError("No trained CRF model to save.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.model_bytes)
        self.model_path = target

    @classmethod
    def load(cls, path: Path, config: Optional[CRFConfig] = None) -> "CRFEntityRecognizer":
        """Load a saved ``.crfsuite`` model from disk."""
        obj = cls(config=config)
        p = Path(path)
        obj.model_path = p
        obj.model_bytes = p.read_bytes()
        return obj

    def get_top_features(self, top_k: int = 25) -> Dict[str, List[Tuple[str, str, float]]]:
        """Return highest-weight positive/negative state features and top transitions."""
        tagger = self._open_tagger()
        info = tagger.info()
        state_items = [
            (attr, label, float(weight))
            for (attr, label), weight in info.state_features.items()
        ]
        trans_items = [
            (src, dst, float(weight))
            for (src, dst), weight in info.transitions.items()
        ]
        tagger.close()

        state_items.sort(key=lambda x: -x[2])
        trans_items.sort(key=lambda x: -x[2])
        return {
            "top_positive_state": state_items[:top_k],
            "top_negative_state": state_items[-top_k:][::-1],
            "top_transitions": trans_items[:top_k],
        }
