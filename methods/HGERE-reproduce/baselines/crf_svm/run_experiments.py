"""CLI entrypoint to run multi-seed CRF + SVM experiments and aggregate results."""

import argparse
import csv
import json
import logging
from pathlib import Path
import statistics
import sys
from typing import Any, Dict, List

# Allow direct execution via `python run_experiments.py` inside baselines/crf_svm/
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from baselines.crf_svm.config import (
    CRFConfig,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SCIERC_DIR,
    DEFAULT_SEEDS,
    ExperimentConfig,
    SVMConfig,
)
from baselines.crf_svm.crf_model import CRFEntityRecognizer
from baselines.crf_svm.evaluate import evaluate_predictions, verify_hgere_evaluator_parity
from baselines.crf_svm.svm_model import SVMRelationClassifier
from baselines.crf_svm.train import (
    build_pairs_for_corpus,
    decode_pairs_with_labels,
    generate_oof_crf_entities,
    prepare_preprocessed_splits,
    run_single_seed,
)


def _mean_std(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    if len(vals) == 1:
        return {"mean": round(vals[0], 2), "std": 0.0}
    return {
        "mean": round(statistics.mean(vals), 2),
        "std": round(statistics.stdev(vals), 2),
    }


def _tune_dev_hyperparameters(
    cfg: ExperimentConfig, prepared: Dict[str, Any], logger: logging.Logger
) -> None:
    """Tune LinearSVC C and class_weight strictly on Dev (CRF + OOF computed once)."""
    logger.info("Running Dev-only SVM hyperparameter selection (seed=42)...")
    train_proc = prepared["train_proc"]
    dev_proc = prepared["dev_proc"]

    crf = CRFEntityRecognizer(cfg.crf)
    crf.fit(
        train_proc,
        prepared["train_bio"],
        seed=42,
        features_cache=prepared["train_ner_feats"],
    )
    _, dev_pred_ents_local, dev_pred_ents_doc, _ = crf.predict(
        dev_proc, features_cache=prepared["dev_ner_feats"]
    )
    oof_train_local, _, _ = generate_oof_crf_entities(
        train_proc, prepared["train_bio"], prepared["train_ner_feats"], cfg, seed=42
    )

    pred_train_pairs = build_pairs_for_corpus(train_proc, oof_train_local, use_gold_relations=True)
    pred_dev_pairs = build_pairs_for_corpus(dev_proc, dev_pred_ents_local, use_gold_relations=False)
    gold_train_pairs = build_pairs_for_corpus(train_proc, prepared["gold_local_train"], use_gold_relations=True)
    gold_dev_pairs = build_pairs_for_corpus(dev_proc, prepared["gold_local_dev"], use_gold_relations=False)

    vec_pred = SVMRelationClassifier(cfg.svm)
    x_tr_pred = vec_pred.build_matrix(pred_train_pairs, oof_train_local, fit_vectorizers=True)
    x_dv_pred = vec_pred.build_matrix(pred_dev_pairs, dev_pred_ents_local, fit_vectorizers=False)
    y_tr_pred = [p.label for p in pred_train_pairs]

    vec_gold = SVMRelationClassifier(cfg.svm)
    x_tr_gold = vec_gold.build_matrix(gold_train_pairs, prepared["gold_local_train"], fit_vectorizers=True)
    x_dv_gold = vec_gold.build_matrix(gold_dev_pairs, prepared["gold_local_dev"], fit_vectorizers=False)
    y_tr_gold = [p.label for p in gold_train_pairs]

    grid = [
        (0.05, "balanced"),
        (0.1, "balanced"),
        (0.25, "balanced"),
        (0.5, "balanced"),
        (1.0, "balanced"),
        (0.05, None),
        (0.1, None),
        (0.25, None),
        (0.5, None),
        (1.0, None),
    ]
    best_score = -1.0
    best_cfg = (cfg.svm.c, cfg.svm.class_weight)

    for c_val, cw in grid:
        svm_p = SVMRelationClassifier(SVMConfig(c=c_val, class_weight=cw))
        svm_p.fit_matrix(x_tr_pred, y_tr_pred, seed=42)  # type: ignore[arg-type]
        dev_lbls_p = svm_p.clf.predict(x_dv_pred).tolist()  # type: ignore[union-attr]
        dev_rels_p = decode_pairs_with_labels(pred_dev_pairs, dev_lbls_p)
        dev_pred_eval = evaluate_predictions(prepared["dev_recs"], dev_pred_ents_doc, dev_rels_p)

        svm_g = SVMRelationClassifier(SVMConfig(c=c_val, class_weight=cw))
        svm_g.fit_matrix(x_tr_gold, y_tr_gold, seed=42)  # type: ignore[arg-type]
        dev_lbls_g = svm_g.clf.predict(x_dv_gold).tolist()  # type: ignore[union-attr]
        dev_rels_g = decode_pairs_with_labels(gold_dev_pairs, dev_lbls_g)
        dev_gold_eval = evaluate_predictions(prepared["dev_recs"], prepared["gold_doc_dev"], dev_rels_g)

        score = dev_pred_eval["rel_f1_plus"]
        logger.info(
            "  [Dev Tune] C=%-4s cw=%-8s | Pred: Rel=%.2f Rel+=%.2f (P+=%.2f R+=%.2f) | Gold: Rel=%.2f",
            c_val,
            str(cw),
            dev_pred_eval["rel_f1"],
            dev_pred_eval["rel_f1_plus"],
            dev_pred_eval["rel_p_plus"],
            dev_pred_eval["rel_r_plus"],
            dev_gold_eval["rel_f1"],
        )
        if score > best_score:
            best_score = score
            best_cfg = (c_val, cw)

    cfg.svm.c, cfg.svm.class_weight = best_cfg
    logger.info(
        "Selected on Dev: SVM C=%s, class_weight=%s (Dev Pred Rel+ F1=%.2f)",
        cfg.svm.c,
        cfg.svm.class_weight,
        best_score,
    )


def _aggregate_class_or_bucket(
    seed_results: List[Dict[str, Any]], setting_key: str, field_key: str, subkeys: List[str]
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for sk in subkeys:
        p_vals = [r[setting_key][field_key][sk]["p"] for r in seed_results]
        r_vals = [r[setting_key][field_key][sk]["r"] for r in seed_results]
        f1_vals = [r[setting_key][field_key][sk]["f1"] for r in seed_results]
        out[sk] = {
            "p": _mean_std(p_vals),
            "r": _mean_std(r_vals),
            "f1": _mean_std(f1_vals),
        }
    return out


def _aggregate_distance_buckets(
    seed_results: List[Dict[str, Any]], setting_key: str
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for b in ("0-2", "3-5", "6-10", "11-15", "16+"):
        rel_f1s = [r[setting_key]["distance_buckets"][b]["rel"]["f1"] for r in seed_results]
        relp_f1s = [r[setting_key]["distance_buckets"][b]["rel_plus"]["f1"] for r in seed_results]
        rel_rs = [r[setting_key]["distance_buckets"][b]["rel"]["r"] for r in seed_results]
        out[b] = {
            "gold_count": seed_results[0][setting_key]["distance_buckets"][b]["rel"]["gold"],
            "rel_f1": _mean_std(rel_f1s),
            "rel_r": _mean_std(rel_rs),
            "rel_plus_f1": _mean_std(relp_f1s),
        }
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Traditional CRF + SVM Baseline for SciERC Joint Entity & Relation Extraction"
    )
    parser.add_argument("--dataset", type=str, default="scierc", choices=["scierc"])
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_SCIERC_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--c1", type=float, default=0.1, help="CRF L1 regularization")
    parser.add_argument("--c2", type=float, default=0.1, help="CRF L2 regularization")
    parser.add_argument("--crf_max_iter", type=int, default=100)
    parser.add_argument("--svm_c", type=float, default=0.05, help="LinearSVC penalty C")
    parser.add_argument(
        "--class_weight",
        type=str,
        default="balanced",
        choices=["balanced", "none"],
        help="Class weighting for LinearSVC",
    )
    parser.add_argument("--tune_dev", action="store_true", help="Tune SVM C & class_weight on Dev")
    parser.add_argument("--sanity_check", action="store_true", help="Run parity test + 1 seed only")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(args.output_dir / "experiment.log", mode="w", encoding="utf-8"),
        ],
    )
    logger = logging.getLogger("crf_svm")

    parity_file = _REPO_ROOT / "output" / "phase2_only" / "scierc_scibert" / "seed_42" / "pred_ent_pred_test.json"
    if parity_file.exists():
        par = verify_hgere_evaluator_parity(parity_file)
        logger.info(
            "HGERE evaluator parity check on seed_42: Ent=%.2f | Rel=%.2f | Rel+=%.2f",
            par["ner_f1"],
            par["rel_f1"],
            par["rel_f1_plus"],
        )

    cw = None if args.class_weight == "none" else args.class_weight
    seeds = [args.seeds[0]] if args.sanity_check else list(args.seeds)

    cfg = ExperimentConfig(
        dataset=args.dataset,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seeds=seeds,
        crf=CRFConfig(c1=args.c1, c2=args.c2, max_iterations=args.crf_max_iter),
        svm=SVMConfig(c=args.svm_c, class_weight=cw),
    )

    logger.info("Loading & preprocessing SciERC from %s ...", cfg.data_dir)
    prepared = prepare_preprocessed_splits(cfg)
    logger.info(
        "Loaded SciERC in %.2fs | Train=%d sents (skipped_nested=%d), Dev=%d sents, Test=%d sents",
        prepared["prep_time_sec"],
        len(prepared["train_recs"]),
        prepared["train_nested_skipped"],
        len(prepared["dev_recs"]),
        len(prepared["test_recs"]),
    )

    if args.tune_dev:
        _tune_dev_hyperparameters(cfg, prepared, logger)

    seed_results: List[Dict[str, Any]] = []
    per_seed_rows: List[Dict[str, Any]] = []

    for seed in seeds:
        logger.info(
            "=== Running seed %d (CRF c1=%.2f c2=%.2f | SVM C=%s cw=%s) ===",
            seed,
            cfg.crf.c1,
            cfg.crf.c2,
            cfg.svm.c,
            cfg.svm.class_weight,
        )
        res = run_single_seed(seed, cfg, prepared, save_artifacts=True)
        seed_results.append(res)

        te_p = res["test_predicted_setting"]
        te_g = res["test_gold_setting"]
        tm = res["timings_sec"]
        logger.info(
            "  Seed %d Test [Pred Entities]: Ent P=%.2f R=%.2f F1=%.2f | Rel P=%.2f R=%.2f F1=%.2f | Rel+ P=%.2f R=%.2f F1=%.2f",
            seed,
            te_p["ner_p"], te_p["ner_r"], te_p["ner_f1"],
            te_p["rel_p"], te_p["rel_r"], te_p["rel_f1"],
            te_p["rel_p_plus"], te_p["rel_r_plus"], te_p["rel_f1_plus"],
        )
        logger.info(
            "  Seed %d Test [Gold Entities]: Rel P=%.2f R=%.2f F1=%.2f | Time Train=%.2fs (CRF=%.2fs) Inf=%.2fs",
            seed,
            te_g["rel_p"], te_g["rel_r"], te_g["rel_f1"],
            tm["total_train_e2e"], tm["crf_train"], tm["total_test_inf_e2e"],
        )

        per_seed_rows.append(
            {
                "seed": seed,
                "oof_train_ner_f1": round(res["oof_train_ner_f1"], 2),
                "dev_ner_f1": round(res["dev_predicted_setting"]["ner_f1"], 2),
                "dev_pred_rel_f1": round(res["dev_predicted_setting"]["rel_f1"], 2),
                "dev_pred_rel_plus_f1": round(res["dev_predicted_setting"]["rel_f1_plus"], 2),
                "dev_gold_rel_f1": round(res["dev_gold_setting"]["rel_f1"], 2),
                "test_ner_p": round(te_p["ner_p"], 2),
                "test_ner_r": round(te_p["ner_r"], 2),
                "test_ner_f1": round(te_p["ner_f1"], 2),
                "test_pred_rel_p": round(te_p["rel_p"], 2),
                "test_pred_rel_r": round(te_p["rel_r"], 2),
                "test_pred_rel_f1": round(te_p["rel_f1"], 2),
                "test_pred_rel_plus_p": round(te_p["rel_p_plus"], 2),
                "test_pred_rel_plus_r": round(te_p["rel_r_plus"], 2),
                "test_pred_rel_plus_f1": round(te_p["rel_f1_plus"], 2),
                "test_gold_rel_p": round(te_g["rel_p"], 2),
                "test_gold_rel_r": round(te_g["rel_r"], 2),
                "test_gold_rel_f1": round(te_g["rel_f1"], 2),
                "crf_train_sec": tm["crf_train"],
                "crf_oof_sec": tm["crf_oof_5fold"],
                "svm_pred_train_sec": tm["svm_pred_train"],
                "svm_gold_train_sec": tm["svm_gold_train"],
                "total_train_e2e_sec": tm["total_train_e2e"],
                "crf_test_inf_sec": tm["crf_test_inf"],
                "svm_pred_test_inf_sec": tm["svm_pred_test_inf"],
                "total_test_inf_e2e_sec": tm["total_test_inf_e2e"],
            }
        )

    per_seed_csv = cfg.output_dir / "per_seed_results.csv"
    with per_seed_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_seed_rows)

    metric_cols = [k for k in per_seed_rows[0].keys() if k != "seed"]
    summary_dict: Dict[str, Any] = {
        "config": {
            "dataset": cfg.dataset,
            "seeds": seeds,
            "crf": vars(cfg.crf),
            "svm": vars(cfg.svm),
            "n_oof_folds": cfg.n_oof_folds,
        },
        "overall_mean_std": {col: _mean_std([float(r[col]) for r in per_seed_rows]) for col in metric_cols},
        "per_entity_class_test": _aggregate_class_or_bucket(
            seed_results,
            "test_predicted_setting",
            "per_entity_class",
            list(seed_results[0]["test_predicted_setting"]["per_entity_class"].keys()),
        ),
        "per_relation_class_gold_test": _aggregate_class_or_bucket(
            seed_results,
            "test_gold_setting",
            "per_relation_class_rel",
            list(seed_results[0]["test_gold_setting"]["per_relation_class_rel"].keys()),
        ),
        "per_relation_class_pred_rel_test": _aggregate_class_or_bucket(
            seed_results,
            "test_predicted_setting",
            "per_relation_class_rel",
            list(seed_results[0]["test_predicted_setting"]["per_relation_class_rel"].keys()),
        ),
        "per_relation_class_pred_rel_plus_test": _aggregate_class_or_bucket(
            seed_results,
            "test_predicted_setting",
            "per_relation_class_rel_plus",
            list(seed_results[0]["test_predicted_setting"]["per_relation_class_rel_plus"].keys()),
        ),
        "distance_buckets_gold_test": _aggregate_distance_buckets(seed_results, "test_gold_setting"),
        "distance_buckets_pred_test": _aggregate_distance_buckets(seed_results, "test_predicted_setting"),
    }

    tax_keys = list(seed_results[0]["test_predicted_setting"]["ner_error_taxonomy"].keys())
    summary_dict["ner_error_taxonomy_mean"] = {
        k: _mean_std([float(r["test_predicted_setting"]["ner_error_taxonomy"].get(k, 0)) for r in seed_results])
        for k in tax_keys
    }
    summary_dict["ner_oov_breakdown_seed0"] = seed_results[0]["test_predicted_setting"]["ner_oov_breakdown"]
    rel_attr_keys = list(seed_results[0]["test_predicted_setting"]["rel_fn_attribution"].keys())
    summary_dict["rel_fn_attribution_mean"] = {
        k: _mean_std([float(r["test_predicted_setting"]["rel_fn_attribution"].get(k, 0)) for r in seed_results])
        for k in rel_attr_keys
    }

    (cfg.output_dir / "summary_results.json").write_text(
        json.dumps(summary_dict, indent=2), encoding="utf-8"
    )

    oms = summary_dict["overall_mean_std"]
    summary_csv = cfg.output_dir / "summary_results.csv"
    summary_table = [
        {"setting": "CRF NER (Test)", "metric": "Ent", "P": f"{oms['test_ner_p']['mean']:.2f}±{oms['test_ner_p']['std']:.2f}", "R": f"{oms['test_ner_r']['mean']:.2f}±{oms['test_ner_r']['std']:.2f}", "F1": f"{oms['test_ner_f1']['mean']:.2f}±{oms['test_ner_f1']['std']:.2f}"},
        {"setting": "Gold Entity SVM (Test)", "metric": "Rel (=Rel+)", "P": f"{oms['test_gold_rel_p']['mean']:.2f}±{oms['test_gold_rel_p']['std']:.2f}", "R": f"{oms['test_gold_rel_r']['mean']:.2f}±{oms['test_gold_rel_r']['std']:.2f}", "F1": f"{oms['test_gold_rel_f1']['mean']:.2f}±{oms['test_gold_rel_f1']['std']:.2f}"},
        {"setting": "Predicted Entity CRF+SVM (Test)", "metric": "Rel", "P": f"{oms['test_pred_rel_p']['mean']:.2f}±{oms['test_pred_rel_p']['std']:.2f}", "R": f"{oms['test_pred_rel_r']['mean']:.2f}±{oms['test_pred_rel_r']['std']:.2f}", "F1": f"{oms['test_pred_rel_f1']['mean']:.2f}±{oms['test_pred_rel_f1']['std']:.2f}"},
        {"setting": "Predicted Entity CRF+SVM (Test)", "metric": "Rel+", "P": f"{oms['test_pred_rel_plus_p']['mean']:.2f}±{oms['test_pred_rel_plus_p']['std']:.2f}", "R": f"{oms['test_pred_rel_plus_r']['mean']:.2f}±{oms['test_pred_rel_plus_r']['std']:.2f}", "F1": f"{oms['test_pred_rel_plus_f1']['mean']:.2f}±{oms['test_pred_rel_plus_f1']['std']:.2f}"},
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["setting", "metric", "P", "R", "F1"])
        writer.writeheader()
        writer.writerows(summary_table)

    logger.info("=== FINAL 5-SEED SUMMARY ===")
    for row in summary_table:
        logger.info("  %-34s | %-10s | P=%-13s R=%-13s F1=%s", row["setting"], row["metric"], row["P"], row["R"], row["F1"])
    logger.info(
        "  Avg Timing: Total Train E2E = %.2f±%.2fs | Total Test Inf E2E = %.2f±%.2fs",
        oms["total_train_e2e_sec"]["mean"],
        oms["total_train_e2e_sec"]["std"],
        oms["total_test_inf_e2e_sec"]["mean"],
        oms["total_test_inf_e2e_sec"]["std"],
    )


if __name__ == "__main__":
    main()

