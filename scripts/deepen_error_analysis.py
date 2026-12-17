"""Offline matched-event transitions, stable false positives and NER confusion audit."""
import csv
import json
import statistics
from collections import Counter,defaultdict
from common import ROOT,read_docs,load_runs,relations

T=ROOT/'analysis/tables';C=ROOT/'analysis/cases'
def readcsv(path):return list(csv.DictReader(path.open(encoding='utf-8')))
def save(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
pairs=[('Traditional','PURE'),('PURE','PL-Marker'),('PL-Marker','HGERE')]
stability=readcsv(C/'error_gold_item_stability.csv')
transition=[]
for source,target in pairs:
    for task in ['NER','Rel+']:
        counts=defaultdict(float)
        for row in stability:
            if row['task']!=task:continue
            dec=json.loads(row['outcomes_by_seed'])
            a=Counter(dec[source].values());b=Counter(dec[target].values())
            for ca,na in a.items():
                for cb,nb in b.items():
                    counts[ca,cb]+=na*nb/25
        # Each of 25 model-run combinations has exactly the gold support.
        assert abs(sum(counts.values())-sum(r['task']==task for r in stability))<1e-6
        for (a,b),n in sorted(counts.items()):
            transition.append(dict(source=source,target=target,task=task,source_error=a,target_error=b,mean_events=n))
save(T/'error_matched_transitions.csv',transition)
summary=[]
for source,target in pairs:
    for task in ['NER','Rel+']:
        cats=sorted({r['source_error'] for r in transition if r['source']==source and r['target']==target and r['task']==task and r['source_error']!='correct'})
        for cat in cats:
            rs=[r for r in transition if r['source']==source and r['target']==target and r['task']==task and r['source_error']==cat]
            total=sum(r['mean_events'] for r in rs)
            fixed=sum(r['mean_events'] for r in rs if r['target_error']=='correct')
            same=sum(r['mean_events'] for r in rs if r['target_error']==cat)
            summary.append(dict(source=source,target=target,task=task,source_error=cat,mean_source_errors=total,
                mean_fixed=fixed,fixed_percent=100*fixed/total if total else 0,mean_same_error=same,mean_other_error=total-fixed-same))
save(T/'error_matched_recovery.csv',summary)

conf=readcsv(T/'error_entity_confusion.csv')
by=defaultdict(dict)
for r in conf:
    if r['condition']=='NER_equal_boundary':
        by[r['model'],r['gold'],r['predicted']][int(r['seed'])]=int(r['count'])
conf_rows=[]
for (m,g,p),vals in by.items():
    if g==p:continue
    denominator=[sum(int(r['count']) for r in conf if r['model']==m and r['gold']==g and int(r['seed'])==seed and r['condition']=='NER_equal_boundary') for seed in sorted({int(r['seed']) for r in conf if r['model']==m})]
    ordered=[vals.get(seed,0) for seed in sorted({int(r['seed']) for r in conf if r['model']==m})]
    rates=[100*a/b if b else 0 for a,b in zip(ordered,denominator)]
    conf_rows.append(dict(model=m,gold=g,predicted=p,mean_errors=statistics.mean(ordered),
        mean_gold_boundary_cases=statistics.mean(denominator),conditional_error_percent=statistics.mean(rates)))
save(T/'error_type_confusions_normalized.csv',conf_rows)

gold=read_docs(ROOT/'dataset/scierc/test.json'); gm={d['doc_key']:d for d in gold}
runs={(m,seed):ds for m,seed,ds,paths in load_runs()}
loose={(m,seed):relations(ds,'predicted_rel','predicted_ner') for (m,seed),ds in runs.items()}
fps=readcsv(C/'error_false_positives.csv')
frequencies=defaultdict(set);categories=defaultdict(Counter)
for row in fps:
    if row['task']!='Rel+':continue
    key=(row['model'],row['document'],int(row['sentence_index']),row['event'])
    frequencies[key].add(int(row['seed']));categories[key][row['category']]+=1
fp_changes=[];case_candidates=[]
for source,target in pairs:
    for (m,doc,si,event),seeds in frequencies.items():
        if m!=source or len(seeds)!=5:continue
        u,v,label=json.loads(event)
        key=(doc,si,tuple(u),tuple(v),label)
        target_seeds=sorted(seed for model,seed in runs if model==target)
        present=sum(key in loose[target,seed] for seed in target_seeds)
        fp_changes.append(dict(source=source,target=target,document=doc,sentence_index=si,event=event,
            source_false_positive_runs=5,target_relation_present_runs=present,category=categories[m,doc,si,event].most_common(1)[0][0]))
        if present:continue
        d=gm[doc];offset=sum(len(x) for x in d['sentences'][:si]);tokens=d['sentences'][si]
        source_ner={str(seed):next(x for x in ds if x['doc_key']==doc)['predicted_ner'][si] for (model,seed),ds in runs.items() if model==source}
        target_ner={str(seed):next(x for x in ds if x['doc_key']==doc)['predicted_ner'][si] for (model,seed),ds in runs.items() if model==target}
        event_count={m:sum(key in rs for (model,seed),rs in loose.items() if model==m) for m in ['Traditional','PURE','PL-Marker','HGERE']}
        case_candidates.append(dict(source=source,target=target,document=doc,sentence_index=si,sentence=' '.join(tokens),
            event=json.loads(event),subject=' '.join(tokens[u[0]-offset:u[1]-offset+1]),
            object=' '.join(tokens[v[0]-offset:v[1]-offset+1]),label=label,category=categories[m,doc,si,event].most_common(1)[0][0],
            relation_present_runs=event_count,gold_entities=d['ner'][si],gold_relations=d['relations'][si],
            source_predicted_entities=source_ner,target_predicted_entities=target_ner))
save(T/'error_stable_false_positive_changes.csv',fp_changes)
case_candidates.sort(key=lambda r:(r['source'],r['target'],len(r['sentence']),r['document']))
(C/'error_false_positive_case_candidates.json').write_text(json.dumps(case_candidates,ensure_ascii=False,indent=2),encoding='utf-8')
print('Transitions',len(transition),'recovery rows',len(summary),'stable FP disappearing',len(case_candidates))
for source,target in pairs:
    print(source,'->',target,[(r['document'],r['subject'],r['label'],r['object'],r['category']) for r in case_candidates if r['source']==source and r['target']==target][:5])
for r in summary:
    if r['source_error'] in ['wrong_type','pair_without_positive','missing_final_boundary']:
        print(r)
