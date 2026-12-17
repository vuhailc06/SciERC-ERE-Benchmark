"""Configuration dataclasses and dataset label definitions for CRF + SVM baseline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent

DEFAULT_SCIERC_DIR = (
    REPO_ROOT
    / "saves"
    / "sciner_models"
    / "pruner"
    / "biafencoder-spanlen12-rank768-hid768-span256-entnum3-18-lr2e-5"
    / "scierc-scibert-45"
)
DEFAULT_OUTPUT_DIR = PACKAGE_DIR / "outputs"

SCIERC_ENTITY_LABELS: Tuple[str, ...] = (
    "Method",
    "OtherScientificTerm",
    "Task",
    "Generic",
    "Material",
    "Metric",
)

SCIERC_RELATION_LABELS: Tuple[str, ...] = (
    "CONJUNCTION",
    "COMPARE",
    "USED-FOR",
    "FEATURE-OF",
    "HYPONYM-OF",
    "PART-OF",
    "EVALUATE-FOR",
)

SYMMETRIC_RELATIONS = frozenset({"CONJUNCTION", "COMPARE"})
NONE_LABEL = "NONE"
REV_SUFFIX = "_REV"


def build_directional_relation_labels() -> Tuple[str, ...]:
    """Return all 13 multiclass SVM relation labels (NONE + symmetric + fwd + rev)."""
    labels = [NONE_LABEL]
    for rel in SCIERC_RELATION_LABELS:
        labels.append(rel)
    for rel in SCIERC_RELATION_LABELS:
        if rel not in SYMMETRIC_RELATIONS:
            labels.append(f"{rel}{REV_SUFFIX}")
    return tuple(labels)


SVM_RELATION_LABELS: Tuple[str, ...] = build_directional_relation_labels()
DEFAULT_SEEDS: Tuple[int, ...] = (13, 21, 42, 87, 100)


@dataclass
class CRFConfig:
    """Hyperparameters for pycrfsuite Linear-Chain CRF."""

    c1: float = 0.1
    c2: float = 0.1
    max_iterations: int = 100
    all_possible_transitions: bool = True
    min_freq: int = 1
    context_window: int = 2


@dataclass
class SVMConfig:
    """Hyperparameters for LinearSVC relation classifier."""

    c: float = 0.05
    class_weight: Optional[str] = "balanced"
    max_iter: int = 5000
    tol: float = 1e-4
    use_tfidf: bool = True
    tfidf_min_df: int = 2
    tfidf_max_features_between: int = 10000
    tfidf_max_features_sentence: int = 10000


@dataclass
class ExperimentConfig:
    """Top-level configuration for a CRF + SVM reproduction run."""

    dataset: str = "scierc"
    data_dir: Path = DEFAULT_SCIERC_DIR
    train_file: str = "ent_pred_train.json"
    dev_file: str = "ent_pred_dev.json"
    test_file: str = "ent_pred_test.json"
    output_dir: Path = DEFAULT_OUTPUT_DIR
    seeds: List[int] = field(default_factory=lambda: list(DEFAULT_SEEDS))
    n_oof_folds: int = 5
    crf: CRFConfig = field(default_factory=CRFConfig)
    svm: SVMConfig = field(default_factory=SVMConfig)
