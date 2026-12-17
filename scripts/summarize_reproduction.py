"""Summarize original-scorer test reports without running any model."""
import csv
import json
import re
import statistics
from pathlib import Path
from common import ROOT

PAPER = {
    'PURE': {'NER':68.9,'Rel':50.1,'Rel+':36.8},
    'PL-Marker': {'NER':69.9,'Rel':53.2,'Rel+':41.6},
    'HGERE': {'NER':74.9,'Rel':55.7,'Rel+':43.6},
}

def main():
    rows=[]
    for seed in range(5):
        p=ROOT/f'outputs/pure_5seeds_outputs/pure_handoff_seed{seed}/seed_{seed}/run_info.txt'
        block=p.read_text(encoding='utf-8').split('--- Test E2E')[1].split('--- Dev E2E')[0]
        pairs=re.findall(r'^(NER|REL|REL \(strict\)) - P: [\d.]+, R: [\d.]+, F1: ([\d.]+)',block,re.M)
        assert len(pairs)==3
        rows.append({'model':'PURE','seed':seed,**{k:100*float(v) for k,(_,v) in zip(['NER','Rel','Rel+'],pairs)},'source':str(p.relative_to(ROOT))})
    pl=ROOT/'outputs/plmarker_5seeds42_46_outputs/plmarker_seeds42_46'
    hg_path=ROOT/'outputs/hgere_5seeds_outputs/summary_results.json'
    hg=json.loads(hg_path.read_text(encoding='utf-8'))['per_run']
    for seed in range(42,47):
        nr=pl/f'ner_models/seed_{seed}/results.json'
        rr=pl/f'inference/re_models/seed_{seed}/results.json'
        n=json.loads(nr.read_text());r=json.loads(rr.read_text())
        rows.append({'model':'PL-Marker','seed':seed,'NER':100*n['f1_'],'Rel':100*r['f1_'],'Rel+':100*r['f1_with_ner_'],'source':str(rr.relative_to(ROOT))})
        h=next(x for x in hg if x['run_id']==f'seed_{seed}')
        rows.append({'model':'HGERE','seed':seed,'NER':h['ner_f1'],'Rel':h['rel_f1'],'Rel+':h['rel_f1_plus'],'source':str(hg_path.relative_to(ROOT))})
    summary={}
    for model in PAPER:
        rr=[r for r in rows if r['model']==model];assert len(rr)==5
        summary[model]={}
        for metric in ['NER','Rel','Rel+']:
            values=[r[metric] for r in rr];mean=statistics.mean(values)
            summary[model][metric]={'mean':mean,'std_sample':statistics.stdev(values),'paper':PAPER[model][metric],'delta':mean-PAPER[model][metric]}
    out=ROOT/'analysis/tables';out.mkdir(parents=True,exist_ok=True)
    (out/'reproduction_original.json').write_text(json.dumps({'summary':summary,'per_seed':rows,'scope':'original implementation reports; conventions differ across systems; paper values manually verified against supplied PDFs','rounding':'PURE logs six decimals in proportion; HG summary four decimals in percent'},indent=2),encoding='utf-8')
    with (out/'reproduction_original_per_seed.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
