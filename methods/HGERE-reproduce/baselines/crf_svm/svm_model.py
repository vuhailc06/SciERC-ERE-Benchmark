"""Stage-2 Multiclass Relation Classification using LinearSVC + Sparse Features."""

from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from .config import SVMConfig
from .data_loader import SpanEntity
from .relation_features import CandidatePair, extract_pair_features


class SVMRelationClassifier:
    """Linear SVM relation classifier over DictVectorizer + TF-IDF context features.

    Design choice:
    - Manual relational feature engineering yields high-dimensional sparse vectors
      (~20k-80k features). LinearSVC (LIBLINEAR solver) converges fast, avoids
      overfitting compared to RBF kernels on SciERC's 3,219 positive pairs,
      supports ``class_weight`` for imbalanced relations, and exposes per-class
      feature weights for error analysis.
    """

    def __init__(self, config: Optional[SVMConfig] = None) -> None:
        self.config = config or SVMConfig()
        self.dict_vec = DictVectorizer(sparse=True)
        self.between_tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=self.config.tfidf_min_df,
            max_features=self.config.tfidf_max_features_between,
            lowercase=False,
            token_pattern=r"(?u)\S+",
        )
        self.sentence_tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=self.config.tfidf_min_df,
            max_features=self.config.tfidf_max_features_sentence,
            lowercase=False,
            token_pattern=r"(?u)\S+",
        )
        self.clf: Optional[LinearSVC] = None
        self.is_fitted = False

    def _featurize(
        self,
        pairs: Sequence[CandidatePair],
        entities_by_sent: Dict[Tuple[int, int], List[SpanEntity]],
    ) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
        dicts: List[Dict[str, Any]] = []
        bet_texts: List[str] = []
        sent_texts: List[str] = []
        for pair in pairs:
            key = (pair.sent.doc_idx, pair.sent.sent_idx)
            feats, btxt, stxt = extract_pair_features(pair, entities_by_sent.get(key, []))
            dicts.append(feats)
            bet_texts.append(btxt)
            sent_texts.append(stxt)
        return dicts, bet_texts, sent_texts

    def build_matrix(
        self,
        pairs: Sequence[CandidatePair],
        entities_by_sent: Dict[Tuple[int, int], List[SpanEntity]],
        fit_vectorizers: bool,
    ) -> csr_matrix:
        """Featurize ``pairs`` and return a sparse feature matrix."""
        dicts, bet_texts, sent_texts = self._featurize(pairs, entities_by_sent)
        if fit_vectorizers:
            x_dict = self.dict_vec.fit_transform(dicts)
        else:
            x_dict = self.dict_vec.transform(dicts)

        if not self.config.use_tfidf:
            return x_dict.tocsr()

        if fit_vectorizers:
            x_bet = self.between_tfidf.fit_transform(bet_texts)
            x_sent = self.sentence_tfidf.fit_transform(sent_texts)
        else:
            x_bet = self.between_tfidf.transform(bet_texts)
            x_sent = self.sentence_tfidf.transform(sent_texts)

        return hstack([x_dict, x_bet, x_sent], format="csr")

    def fit_matrix(self, X: csr_matrix, y: Sequence[str], seed: int = 42) -> float:
        """Fit LinearSVC directly on precomputed sparse matrix ``X`` and labels ``y``."""
        t0 = time.perf_counter()
        self.clf = LinearSVC(
            C=self.config.c,
            class_weight=self.config.class_weight,
            max_iter=self.config.max_iter,
            tol=self.config.tol,
            random_state=seed,
            dual="auto",
        )
        self.clf.fit(X, y)
        self.is_fitted = True
        return time.perf_counter() - t0

    def fit(
        self,
        pairs: Sequence[CandidatePair],
        entities_by_sent: Dict[Tuple[int, int], List[SpanEntity]],
        seed: int = 42,
    ) -> float:
        """Fit DictVectorizer, TF-IDF vectorizers, and LinearSVC on Train pairs only."""
        if not pairs:
            raise ValueError("Cannot train SVMRelationClassifier on empty pairs list.")
        t0 = time.perf_counter()
        y = [p.label for p in pairs]
        if any(lbl is None for lbl in y):
            raise ValueError("All training pairs must have non-None labels.")
        X = self.build_matrix(pairs, entities_by_sent, fit_vectorizers=True)
        self.fit_matrix(X, y, seed=seed)  # type: ignore[arg-type]
        return time.perf_counter() - t0

    def predict(
        self,
        pairs: Sequence[CandidatePair],
        entities_by_sent: Dict[Tuple[int, int], List[SpanEntity]],
    ) -> Tuple[List[str], float]:
        """Predict 13-class relation labels and return ``(predictions, elapsed_sec)``."""
        if not self.is_fitted or self.clf is None:
            raise RuntimeError("SVMRelationClassifier must be fitted before predict().")
        t0 = time.perf_counter()
        if not pairs:
            return [], time.perf_counter() - t0
        X = self.build_matrix(pairs, entities_by_sent, fit_vectorizers=False)
        preds = self.clf.predict(X).tolist()
        return preds, time.perf_counter() - t0

    def get_feature_names(self) -> List[str]:
        """Return aligned feature names across DictVectorizer and TF-IDF blocks."""
        names = [f"dict::{n}" for n in self.dict_vec.get_feature_names_out()]
        if self.config.use_tfidf:
            names.extend([f"bet_tfidf::{n}" for n in self.between_tfidf.get_feature_names_out()])
            names.extend([f"sent_tfidf::{n}" for n in self.sentence_tfidf.get_feature_names_out()])
        return names

    def get_top_features_per_class(self, top_k: int = 10) -> Dict[str, List[Tuple[str, float]]]:
        """Extract top positive-weight features per SVM class for interpretability."""
        if not self.is_fitted or self.clf is None:
            return {}
        feat_names = self.get_feature_names()
        coef = self.clf.coef_
        out: Dict[str, List[Tuple[str, float]]] = {}
        for c_idx, cls_name in enumerate(self.clf.classes_):
            row = coef[c_idx]
            top_indices = np.argsort(row)[-top_k:][::-1]
            out[str(cls_name)] = [(feat_names[i], round(float(row[i]), 4)) for i in top_indices]
        return out

    def save(self, path: Path) -> None:
        """Persist fitted vectorizers and LinearSVC via joblib."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)

    @classmethod
    def load(cls, path: Path) -> "SVMRelationClassifier":
        """Load a saved SVMRelationClassifier."""
        return joblib.load(Path(path))

