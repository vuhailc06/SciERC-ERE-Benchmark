"""Pair-aligned NIL/error corrections across 25 run combinations.

NER units are exact span boundaries. RE units are unordered boundary pairs with
direction encoded in the label; sets preserve multiple predictions per pair.
Rel+ additionally requires both endpoint types. No component attribution.
"""
from collections import Counter, defaultdict
import itertools
import statistics as st
from common import ROOT, SYMMETRIC, entities, load_runs, read_docs, relations
from quantitative import read_pruner, write


def decisions(docs, task, gold=False):
    result = defaultdict(set)
    if task == 'NER':
        for doc, si, a, b, label in entities(docs, 'ner' if gold else 'predicted_ner'):
            result[doc, si, a, b].add(label)
    else:
        for doc, si, u, v, label in relations(docs,
            'relations' if gold else 'predicted_rel',
            'ner' if gold else 'predicted_ner', task == 'Rel+'):
            if u[:2] > v[:2]:
                u, v = v, u
                if label not in SYMMETRIC: label += '__REVERSE'
            value = (label, u[2], v[2]) if task == 'Rel+' else label
            result[doc, si, u[:2], v[:2]].add(value)
    return result


def main():
    gold = read_docs(ROOT / 'dataset/scierc/test.json')
    candidates = read_pruner(gold, 'test', 46)
    runs = defaultdict(list)
    for model, seed, pred, _ in load_runs():
        if model in ['PURE', 'PL-Marker', 'HGERE']: runs[model].append((seed, pred))
    rows = []
    for task in ['NER', 'Rel', 'Rel+']:
        g = decisions(gold, task, True)
        ds = {m:[(seed, decisions(pred, task)) for seed, pred in rs] for m, rs in runs.items()}
        for source in ['PURE', 'PL-Marker']:
            universe = set(g)
            for m in [source, 'HGERE']:
                for _, d in ds[m]: universe.update(d)
            for (sa,a),(sb,b) in itertools.product(ds[source], ds['HGERE']):
                c = Counter()
                for key in universe:
                    truth, old, new = g.get(key,set()), a.get(key,set()), b.get(key,set())
                    if truth:
                        if not old and new == truth: c['missing_positive_restored'] += 1
                        if old and old != truth and new == truth: c['wrong_positive_fixed'] += 1
                        if old == truth and not new: c['new_missing_positive'] += 1
                        if old == truth and new and new != truth: c['new_wrong_positive'] += 1
                    else:
                        if old and not new:
                            c['false_positive_pair_suppressed_to_NIL'] += 1
                            spans = [(key[2], key[3])] if task == 'NER' else [key[2], key[3]]
                            kept = all(s in candidates[key[:2]] for s in spans)
                            c['suppressed_FP_with_candidate_boundaries' if kept else 'suppressed_FP_missing_candidate_boundary'] += 1
                        if not old and new: c['new_false_positive_pair_from_NIL'] += 1
                        if old and new: c['false_positive_pair_remains_positive'] += 1
                for category in ['missing_positive_restored','wrong_positive_fixed',
                    'new_missing_positive','new_wrong_positive',
                    'false_positive_pair_suppressed_to_NIL','new_false_positive_pair_from_NIL',
                    'false_positive_pair_remains_positive', 'suppressed_FP_with_candidate_boundaries',
                    'suppressed_FP_missing_candidate_boundary']:
                    rows.append(dict(source=source,target='HGERE',task=task,
                        source_seed=sa,target_seed=sb,category=category,count=c[category],
                        unit='exact span' if task=='NER' else 'boundary pair; exact predicted label set'))
    write('nil_error_corrections_per_run_pair', rows)
    summary = []
    for key in sorted({(r['source'],r['task'],r['category']) for r in rows}):
        rs = [r for r in rows if (r['source'],r['task'],r['category'])==key]
        summary.append(dict(source=key[0],target='HGERE',task=key[1],category=key[2],
            mean_count=st.mean(r['count'] for r in rs),pairings=len(rs),unit=rs[0]['unit']))
    write('nil_error_corrections_summary', summary)
    for r in summary: print(r)


if __name__ == '__main__':
    main()
