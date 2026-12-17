"""Compare saved systems on identical gold events; no component attribution."""
import itertools
import statistics as st
from collections import Counter
from common import ROOT, SYMMETRIC, entities, load_runs, read_docs, relations
from quantitative import by_sentence, degree_info, write


def main():
    gold = read_docs(ROOT / 'dataset/scierc/test.json')
    models = {'PURE': [], 'PL-Marker': [], 'HGERE': []}
    for model, seed, pred, _ in load_runs():
        if model in models:
            models[model].append((seed, pred))
    rows, stable = [], []
    for strict, task in [(False, 'Rel'), (True, 'Rel+')]:
        gs = relations(gold, 'relations', 'ner', strict)
        basic = by_sentence(relations(gold, 'relations', 'ner'))
        degrees = {key: degree_info(value) for key, value in basic.items()}
        groups = {'all': set(), 'shared_endpoint': set(), 'isolated': set(),
                  'shared_subject_directed_only': set(), 'shared_object_directed_only': set()}
        for g in gs:
            u, v, label = g[2], g[3], g[4]
            u, v = u[:2], v[:2]
            degree, sub, obj = degrees[g[:2]]
            groups['all'].add(g)
            groups['shared_endpoint' if degree[u] > 1 or degree[v] > 1 else 'isolated'].add(g)
            if label not in SYMMETRIC:
                if sub[u] > 1: groups['shared_subject_directed_only'].add(g)
                if obj[v] > 1: groups['shared_object_directed_only'].add(g)
            groups.setdefault('label:' + label, set()).add(g)
        correct, boundary, typed = {}, {}, {}
        for model, runs in models.items():
            correct[model], boundary[model], typed[model] = [], [], []
            for _, pred in runs:
                correct[model].append(gs & relations(pred, 'predicted_rel', 'predicted_ner', strict))
                es = entities(pred, 'predicted_ner')
                boundary[model].append({e[:4] for e in es})
                typed[model].append(es)
        for source in ['PURE', 'PL-Marker']:
            for name, group in groups.items():
                a_counts = [len(c & group) for c in correct[source]]
                b_counts = [len(c & group) for c in correct['HGERE']]
                stats = []
                for ai, bi in itertools.product(range(5), repeat=2):
                    a, b = correct[source][ai] & group, correct['HGERE'][bi] & group
                    recovered, regressed = b - a, a - b
                    cause = Counter()
                    for g in recovered:
                        doc, si, u, v, _ = g
                        has_boundary = all((doc, si, *s[:2]) in boundary[source][ai] for s in (u, v))
                        has_type = not strict or all((doc, si, *s) in typed[source][ai] for s in (u, v))
                        cause['missing_boundary' if not has_boundary else 'wrong_endpoint_type' if not has_type else 'relation_decision'] += 1
                    stats.append(dict(recovered=len(recovered), regressed=len(regressed),
                                      both_correct=len(a & b), both_wrong=len(group - (a | b)),
                                      **{k:cause[k] for k in ['missing_boundary', 'wrong_endpoint_type', 'relation_decision']}))
                row = dict(source=source, target='HGERE', task=task, group=name, gold=len(group),
                           source_TP_mean=st.mean(a_counts), source_TP_sd=st.stdev(a_counts),
                           target_TP_mean=st.mean(b_counts), target_TP_sd=st.stdev(b_counts),
                           source_recall=100*st.mean(a_counts)/len(group),
                           target_recall=100*st.mean(b_counts)/len(group),
                           net_TP_change=st.mean(b_counts)-st.mean(a_counts), pairings=25)
                for k in stats[0]: row[k + '_mean'] = st.mean(s[k] for s in stats)
                row['stable_recovered_0_to_5'] = sum(all(g not in c for c in correct[source]) and all(g in c for c in correct['HGERE']) for g in group)
                row['stable_regressed_5_to_0'] = sum(all(g in c for c in correct[source]) and all(g not in c for c in correct['HGERE']) for g in group)
                assert abs(row['net_TP_change'] - row['recovered_mean'] + row['regressed_mean']) < 1e-8
                rows.append(row)
                if task == 'Rel+' and name == 'all':
                    for g in sorted(group):
                        ac = sum(g in c for c in correct[source]); bc = sum(g in c for c in correct['HGERE'])
                        if (ac, bc) in [(0, 5), (5, 0)]:
                            stable.append(dict(source=source, doc_key=g[0], sentence=g[1],
                                               subject_span=str(g[2]), object_span=str(g[3]), label=g[4],
                                               source_correct_runs=ac, hgere_correct_runs=bc))
    write('hgere_recovery_by_structure_and_label', rows)
    write('hgere_recovery_stable_events', stable)
    for r in rows:
        if r['task']=='Rel+' and not r['group'].startswith('label:'):
            print({k:r[k] for k in ['source','group','gold','source_TP_mean','target_TP_mean',
                'recovered_mean','regressed_mean','missing_boundary_mean','wrong_endpoint_type_mean',
                'relation_decision_mean','stable_recovered_0_to_5','stable_regressed_5_to_0']})


if __name__ == '__main__':
    main()
