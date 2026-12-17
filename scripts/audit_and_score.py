"""Audit/rescore saved artifacts; never train, infer or select checkpoints."""
import csv
import hashlib
import json
import statistics
from common import ROOT, read_docs, load_runs, validate, score

def main():
    gold=read_docs(ROOT/'dataset/scierc/test.json')
    assert len(gold)==len({d['doc_key'] for d in gold})
    rows=[]; details=[]
    for model,seed,predicted,paths in load_runs():
        predicted=validate(gold,predicted); result=score(gold,predicted)
        rows.append({'model':model,'seed':seed,**{k:v['F1'] for k,v in result.items()}})
        details.append({'model':model,'seed':seed,'metrics':result,
                        'sources':[{'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]})
    assert len(rows)==20
    summary={}
    for model in sorted({r['model'] for r in rows}):
        rr=[r for r in rows if r['model']==model]; assert len(rr)==5
        summary[model]={'seeds':[r['seed'] for r in rr],**{k:{'mean':statistics.mean(r[k] for r in rr),'std_sample':statistics.stdev(r[k] for r in rr)} for k in ('NER','Rel','Rel+')}}
    audits=ROOT/'analysis/audits'; tables=ROOT/'analysis/tables'
    audits.mkdir(parents=True,exist_ok=True);tables.mkdir(parents=True,exist_ok=True)
    result={'status':'passed','scope':'saved TEST prediction structure/gold consistency/common scorer only',
            'documents':len(gold),'sentences':sum(len(d['sentences']) for d in gold),
            'summary':summary,'runs':details,
            'caveats':['HGERE gold-dependent candidate export remains unresolved; scorer does not repair input protocol.',
                       'Original dev checkpoint selection retained; no run selected using test.',
                       'HGERE phase2 seeds share selected pruner46.']}
    (audits/'artifact_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with (tables/'common_per_seed.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    lines=['# Saved-output common scorer','', '| Model | NER | Rel | Rel+ |','|---|---:|---:|---:|']
    for model,s in summary.items():
        vals=[f"{s[k]['mean']:.2f} ± {s[k]['std_sample']:.2f}" for k in ('NER','Rel','Rel+')]
        lines.append('| '+' | '.join([model,*vals])+' |')
    lines+=['','Sample std (ddof=1); 5 runs/model. HGERE input protocol caveat remains; see docs/HGERE_SOURCE_AUDIT.md.']
    (tables/'common_summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'validated_runs':len(rows),'summary':summary},indent=2))

if __name__=='__main__': main()
