"""Find a stable removed FP with no remaining target sentence FP and retained gold endpoints."""
import json
from common import ROOT,load_runs,score
cases=json.loads((ROOT/'analysis/cases/error_false_positive_case_candidates.json').read_text(encoding='utf-8'))
runs={(m,s):{d['doc_key']:d for d in ds} for m,s,ds,paths in load_runs()}
found=[]
for c in cases:
    if c['source']!='PL-Marker' or c['target']!='HGERE':continue
    u,v,label=c['event'];doc=c['document'];si=c['sentence_index']
    gold_spans={(a,b) for a,b,t in c['gold_entities']}
    if tuple(u) not in gold_spans or tuple(v) not in gold_spans:continue
    valid=True;detail=[]
    for seed in range(42,47):
        d=runs['HGERE',seed][doc]
        spans={(a,b) for a,b,t in d['predicted_ner'][si]}
        if tuple(u) not in spans or tuple(v) not in spans:valid=False;break
        one={k:[d[k][si]] for k in ['sentences','ner','relations','predicted_ner','predicted_rel']};one['doc_key']=doc
        r=score([one],[one])['Rel+']
        if r['pred']!=r['TP']:valid=False;break
        detail.append(d['predicted_rel'][si])
    if valid:
        c['target_all_sentence_FP_zero']=True
        c['target_relations_by_run']=detail;found.append(c)
(ROOT/'analysis/cases/error_confirmed_fp_corrections.json').write_text(json.dumps(found,ensure_ascii=False,indent=2),encoding='utf-8')
print('confirmed',len(found))
for r in found[:3]:print(r['document'],r['sentence_index'],r['sentence'],r['subject'],r['label'],r['object'],r['gold_relations'])
