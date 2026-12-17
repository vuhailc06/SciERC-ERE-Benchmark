"""Evaluate full predictions in gold-defined sentence cohorts, including all FPs.

Cohort scores concern all relations in selected sentences, not just motif edges.
No model inference, hypergraph intervention, or causal component attribution.
"""
from common import ROOT, SYMMETRIC, entities, load_runs, prf, read_docs, relations
from quantitative import aggregate, by_sentence, degree_info, write


def main():
    gold = read_docs(ROOT / 'dataset/scierc/test.json')
    sentence_keys = {(d['doc_key'], i) for d in gold for i in range(len(d['sentences']))}
    rels = by_sentence(relations(gold, 'relations', 'ner'))
    cohorts = {name:set() for name in ['all', 'has_shared_endpoint',
        'has_shared_subject_asymmetric', 'has_shared_object_asymmetric',
        'relations_without_shared_endpoint', 'no_gold_relations']}
    cohorts['all'] = sentence_keys
    for key in sentence_keys:
        rs = rels.get(key, set())
        degree, sub, obj = degree_info(rs)
        if not rs:
            cohorts['no_gold_relations'].add(key)
        elif any(v > 1 for v in degree.values()):
            cohorts['has_shared_endpoint'].add(key)
        else:
            cohorts['relations_without_shared_endpoint'].add(key)
        if any(v > 1 for v in sub.values()): cohorts['has_shared_subject_asymmetric'].add(key)
        if any(v > 1 for v in obj.values()): cohorts['has_shared_object_asymmetric'].add(key)
    rows = []
    for model, seed, pred, _ in load_runs():
        for task in ['NER', 'Rel', 'Rel+']:
            if task == 'NER':
                gs, ps = entities(gold, 'ner'), entities(pred, 'predicted_ner')
            else:
                gs = relations(gold, 'relations', 'ner', task == 'Rel+')
                ps = relations(pred, 'predicted_rel', 'predicted_ner', task == 'Rel+')
            for name, keys in cohorts.items():
                g = {e for e in gs if e[:2] in keys}; p = {e for e in ps if e[:2] in keys}
                metrics = prf(g, p)
                rows.append(dict(model=model, seed=seed, task=task, cohort=name,
                    sentences=len(keys), **metrics, FP=len(p-g), FN=len(g-p)))
    write('structural_sentence_cohorts_per_seed', rows)
    summary = aggregate(rows, ['model','task','cohort'], ['sentences','gold','pred','TP','FP','FN','P','R','F1'])
    write('structural_sentence_cohorts_summary', summary)
    for r in summary:
        if r['task']=='Rel+' and r['model']!='Traditional':
            print({k:round(r[k],3) if isinstance(r[k],float) else r[k] for k in [
                'model','cohort','sentences_mean','gold_mean','TP_mean','FP_mean','P_mean','R_mean','F1_mean']})


if __name__ == '__main__':
    main()
