"""Audit saved test errors under the common scorer. Run with Python 3.10+."""

import csv
import itertools
import json
import random
from collections import Counter, defaultdict
from fractions import Fraction
from statistics import mean, stdev

import numpy as np

from common import ROOT, SYMMETRIC, load_runs, read_docs, score, validate


TABLES = ROOT / 'analysis/tables'
CASES = ROOT / 'analysis/cases'
MODELS = ('Traditional', 'PURE', 'PL-Marker', 'HGERE')
LIMIT = dict(zip(MODELS, (13, 8, 8, 12)))
MISSING = '__MISSING__'


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def sentence_map(docs):
    result = {}
    for doc in docs:
        offset = 0
        for si, words in enumerate(doc['sentences']):
            result[doc['doc_key'], si] = (offset, words)
            offset += len(words)
    return result


def relation_set(rows):
    result = set()
    for a, b, c, d, label in rows:
        u, v = (a, b), (c, d)
        if label in SYMMETRIC:
            u, v = sorted((u, v))
        result.add((u, v, label))
    return result


def diagnose_entities(gold, pred):
    """Exact boundaries first; remaining overlapping mentions matched greedily by IoU."""
    g = set(gold.items())
    p = set(pred.items())
    identified = {}
    extra = {}
    for boundary in gold.keys() & pred.keys():
        gold_item = (boundary, gold[boundary])
        pred_item = (boundary, pred[boundary])
        tag = 'correct' if gold_item == pred_item else 'wrong_type'
        identified[gold_item] = tag
        if tag == 'wrong_type':
            extra[pred_item] = tag
        g.remove(gold_item)
        p.remove(pred_item)
    overlaps = []
    for x, y in itertools.product(g, p):
        (a, b), (c, d) = x[0], y[0]
        inter = min(b, d) - max(a, c) + 1
        if inter > 0:
            iou = Fraction(inter, max(b, d) - min(a, c) + 1)
            overlaps.append((-iou, -inter, x, y))
    for _, _, x, y in sorted(overlaps):
        if x in g and y in p:
            tag = 'wrong_boundary' if x[1] == y[1] else 'wrong_boundary_and_type'
            identified[x] = extra[y] = tag
            g.remove(x)
            p.remove(y)
    identified.update(dict.fromkeys(g, 'unmatched_gold'))
    extra.update(dict.fromkeys(p, 'unmatched_prediction'))
    return identified, extra


def diagnose_relation(rel, other, endpoint_types, reference_types, model, candidates):
    u, v, label = rel
    if rel in other:
        wrong = sum(endpoint_types.get(x, MISSING) != reference_types[x] for x in (u, v))
        return ('correct', 'one_endpoint_type', 'two_endpoint_types')[wrong]
    if any(b - a + 1 > LIMIT[model] for a, b in (u, v)):
        return 'outside_span_limit'
    if model == 'HGERE' and (u not in candidates or v not in candidates):
        return 'missing_pruner_boundary'
    if u not in endpoint_types or v not in endpoint_types:
        return 'missing_final_boundary'
    if label not in SYMMETRIC and (v, u, label) in other:
        return 'reverse_direction'
    if any({u, v} == {x, y} for x, y, _ in other):
        return 'wrong_relation_label'
    return 'pair_without_positive'


def diagnose_extra(rel, gold_rel, gold_ent, pred_ent):
    u, v, label = rel
    if rel in gold_rel:
        return ('correct' if all(gold_ent[x] == pred_ent.get(x, MISSING) for x in (u, v))
                else 'wrong_endpoint_type')
    if u not in gold_ent or v not in gold_ent:
        return 'nongold_endpoint'
    if label not in SYMMETRIC and (v, u, label) in gold_rel:
        return 'reverse_direction'
    if any({u, v} == {x, y} for x, y, _ in gold_rel):
        return 'wrong_relation_label'
    return 'unannotated_pair'


def mean_counts(rows):
    counts = {(r['model'], r['seed'], r['side'], r['category']): r['count'] for r in rows}
    categories = sorted({(r['side'], r['category']) for r in rows})
    result = []
    for model in MODELS:
        seeds = sorted({r['seed'] for r in rows if r['model'] == model})
        for side, category in categories:
            values = [counts.get((model, seed, side, category), 0) for seed in seeds]
            result.append(dict(model=model, side=side, category=category,
                               mean=mean(values), sd=stdev(values)))
    return result


def entity_map(rows):
    types = {(a, b): t for a, b, t in rows}
    assert len(types) == len(set(map(tuple, rows))), 'Ambiguous entity type at a boundary'
    return types


def bootstrap_document_differences(per_doc):
    """Paired across abstracts; the five fitted runs of each system are held fixed."""
    metrics = ('NER', 'Rel', 'Rel+')
    n_docs = len(next(iter(per_doc.values())))
    assert n_docs == 100
    draws = np.random.default_rng(2026).multinomial(n_docs, [1 / n_docs] * n_docs, size=5000)
    # For a given system the axes are document, fitted run, metric and sufficient statistic.
    distributions, observed = {}, {}
    rows = []
    for model in MODELS:
        seeds = sorted(s for m, s in per_doc if m == model)
        counts = np.array([per_doc[model, seed] for seed in seeds], dtype=float).transpose(1, 0, 2, 3)
        sampled = (draws @ counts.reshape(n_docs, -1)).reshape(len(draws), len(seeds), len(metrics), 2)
        distributions[model] = (200 * sampled[..., 0] / sampled[..., 1]).mean(axis=1)
        original = counts.sum(axis=0)
        observed[model] = (200 * original[..., 0] / original[..., 1]).mean(axis=0)
    for a,b in itertools.combinations(MODELS, 2):
        diff = distributions[b] - distributions[a]
        lower, upper = np.percentile(diff, (2.5, 97.5), axis=0)
        for i, metric in enumerate(metrics):
            rows.append(dict(source=a, target=b, metric=metric,
                             delta_f1=observed[b][i]-observed[a][i],
                             ci025=lower[i], ci975=upper[i], draws=len(draws)))
    write_csv(TABLES/'error_paired_doc_bootstrap.csv', rows)


def save_case_evidence(selected, gold, candidates):
    train_count = Counter()
    for d in read_docs(ROOT/'dataset/scierc/train.json'):
        words = [w for sentence in d['sentences'] for w in sentence]
        for sentence in d['ner']:
            for a, b, t in sentence:
                train_count[' '.join(words[a:b+1]).lower(), t] += 1
    lookup = {d['doc_key']: d for d in gold}
    evidence = []
    for row in selected:
        d = lookup[row['document']]
        si = row['sentence_index']
        words = [w for sentence in d['sentences'] for w in sentence]
        ents = entity_map(d['ner'][si])
        spans = [tuple(v) for v in json.loads(row['event'])[:-1]]
        mentions = []
        for a,b in spans:
            surface = ' '.join(words[a:b+1])
            t = ents[a,b]
            mentions.append(dict(surface=surface, boundary=[a,b], gold_type=t,
                train_mentions_same_lower_surface_and_type=train_count[surface.lower(),t],
                retained_by_pruner_46=(a,b) in candidates[d['doc_key'],si]))
        evidence.append(dict(document=d['doc_key'], sentence_index=si, sentence=row['sentence'],
            task=row['task'], event=json.loads(row['event']), mentions=mentions,
            decisions=json.loads(row['outcomes_by_seed']), overlapping_entities={}))
    for model, seed, docs, _ in load_runs():
        pred = {d['doc_key']:d for d in docs}
        for case in evidence:
            d = pred[case['document']]
            si = case['sentence_index']
            words = [w for sentence in d['sentences'] for w in sentence]
            spans = case['event'][:-1]
            nearby = [dict(surface=' '.join(words[a:b+1]), boundary=[a,b], predicted_type=t)
                for a,b,t in d['predicted_ner'][si] if any(min(b,y)>=max(a,x) for x,y in spans)]
            case['overlapping_entities'].setdefault(model,{})[seed] = nearby
    (CASES/'error_review_evidence.json').write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    TABLES.mkdir(exist_ok=True, parents=True)
    CASES.mkdir(exist_ok=True, parents=True)
    gold = read_docs(ROOT / 'dataset/scierc/test.json')
    texts = sentence_map(gold)
    pruner = read_docs(ROOT / 'outputs/hgere_5seeds_outputs/pruner/scierc/seed_46/ent_pred_test.json')
    candidates = {(d['doc_key'], i): {(row[0], row[1]) for row in ents}
                  for d in pruner for i, ents in enumerate(d['predicted_ner'])}
    outcomes = defaultdict(lambda: defaultdict(dict))
    coverage = defaultdict(Counter)
    all_counts, false_positives, confusions = [], [], []
    per_doc = {}
    for model, seed, raw, _ in load_runs():
        docs = validate(gold, raw)
        totals = Counter()
        confusion = Counter()
        doc_counts = []
        for d in docs:
            metrics = score([d], [d])
            doc_counts.append([(v['TP'], v['gold'] + v['pred']) for v in metrics.values()])
            for i, g_rows in enumerate(d['ner']):
                ref = (d['doc_key'], i)
                g = entity_map(g_rows)
                p = entity_map(d['predicted_ner'][i])
                gr = relation_set(d['relations'][i])
                pr = relation_set(d['predicted_rel'][i])
                en, fp = diagnose_entities(g, p)
                for a in g.keys() & p.keys():
                    confusion['NER_equal_boundary', g[a], p[a]] += 1
                for item, tag in en.items():
                    totals['gold_NER', tag] += 1
                    outcomes[(*ref, 'NER', item)][model][seed] = tag
                for item in sorted(gr):
                    tag = diagnose_relation(item, pr, p, g, model, candidates[ref])
                    totals['gold_Rel+', tag] += 1
                    outcomes[(*ref, 'Rel+', item)][model][seed] = tag
                    if all(span in p for span in item[:2]):
                        coverage[(*ref, 'Rel+', item)][model] += 1
                extra_rel = [(item, diagnose_extra(item, gr, g, p)) for item in pr]
                errors = [('NER', k, v) for k, v in fp.items()]
                errors.extend(('Rel+', k, v) for k, v in extra_rel if v != 'correct')
                for task, item, tag in sorted(errors):
                    totals['FP_' + task, tag] += 1
                    false_positives.append(dict(model=model, seed=seed, document=ref[0],
                        sentence_index=i, task=task, event=pack(item), category=tag))
        metrics = score(gold, docs)
        per_doc[model, seed] = doc_counts
        for task in ('NER', 'Rel+'):
            t = metrics[task]
            assert totals['gold_' + task, 'correct'] == t['TP']
            assert sum(v for (s, _), v in totals.items() if s == 'gold_' + task) == t['gold']
            assert sum(v for (s, _), v in totals.items() if s == 'FP_' + task) == t['pred'] - t['TP']
        loose_correct = sum(totals['gold_Rel+', tag] for tag in ('correct','one_endpoint_type','two_endpoint_types'))
        assert loose_correct == metrics['Rel']['TP']
        all_counts.extend(dict(model=model, seed=seed, side=s, category=k, count=v)
                          for (s, k), v in sorted(totals.items()))
        confusions.extend(dict(model=model, seed=seed, condition=c, gold=g, predicted=p, count=v)
                          for (c, g, p), v in sorted(confusion.items()))
    write_csv(TABLES/'error_categories_per_seed.csv', all_counts)
    write_csv(TABLES/'error_categories_summary.csv', mean_counts(all_counts))
    write_csv(TABLES/'error_entity_confusion.csv', confusions)
    write_csv(CASES/'error_false_positives.csv', false_positives)
    bootstrap_document_differences(per_doc)

    trace, selected, changes, conditional = [], [], [], []
    hist = Counter()
    pairs = list(itertools.combinations(MODELS, 2))
    shifts = defaultdict(Counter)
    shared = defaultdict(list)
    review = defaultdict(list)
    for (doc, si, task, item), by_model in sorted(outcomes.items()):
        hit = {}
        for model in MODELS:
            tags = by_model[model]
            assert len(tags) == 5
            hit[model] = sum(t == 'correct' for t in tags.values())
            hist[model, task, hit[model]] += 1
            if task == 'Rel+':
                loose = sum(t in ('correct','one_endpoint_type','two_endpoint_types') for t in tags.values())
                hist[model, 'Rel', loose] += 1
        offset, words = texts[doc, si]
        surface = [' '.join(words[u-offset:v-offset+1]) for u, v in item[:-1]]
        row = dict(document=doc, sentence_index=si, task=task, event=pack(item),
                   mention=' | '.join(surface), label=item[-1], **hit)
        trace.append(dict(row, outcomes_by_seed=pack(by_model)))
        for a, b in pairs:
            left, right = hit[a], hit[b]
            shifts[a, b, task][left, right] += 1
            if task == 'Rel+' and all(coverage[doc, si, task, item][m] == 5 for m in (a,b)):
                shared[a,b].append(by_model)
            if (a,b) in zip(MODELS,MODELS[1:]) and {left,right} == {0,5}:
                review[a,b,task,left].append(dict(row, sentence=' '.join(words),
                     source_model=a, target_model=b, outcomes_by_seed=pack(by_model)))
    for (a,b,task), counts in sorted(shifts.items()):
        changes.extend(dict(source=a, target=b, task=task, source_hits=x, target_hits=y,
                            gold_items=counts[x,y]) for x,y in itertools.product(range(6), repeat=2))
    for (a,b), records in sorted(shared.items()):
        for m in (a,b):
            seeds = sorted(records[0][m])
            for metric in ('Rel','Rel+'):
                ok = {'correct'} if metric=='Rel+' else {'correct','one_endpoint_type','two_endpoint_types'}
                recalls = [100*sum(r[m][s] in ok for r in records)/len(records) for s in seeds]
                conditional.append(dict(source=a, target=b, evaluated_model=m, metric=metric,
                     shared_gold_support=len(records), recall_mean=mean(recalls), recall_sd=stdev(recalls)))
    rng = random.Random(2026)
    for _, pool in sorted(review.items()):
        selected.extend(rng.sample(pool, min(2, len(pool))))
    write_csv(CASES/'error_gold_item_stability.csv', trace)
    write_csv(CASES/'error_review_sample.csv', selected)
    save_case_evidence(selected, gold, candidates)
    write_csv(TABLES/'error_shared_endpoint_recall.csv', conditional)
    write_csv(TABLES/'error_changes.csv', changes)
    write_csv(TABLES/'error_stability_histogram.csv',
              [dict(model=m, task=t, correct_runs=k, gold_items=hist[m,t,k])
               for m in MODELS for t in ('NER','Rel','Rel+') for k in range(6)])
    print(f'{len(outcomes)} gold items, {len(false_positives)} run-specific strict FP, {len(selected)} review cases.')


if __name__ == '__main__':
    main()
