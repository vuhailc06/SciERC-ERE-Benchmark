"""Compare existing HGERE runs with own vs repository-supplied candidates."""
import ast
import csv
import hashlib
import json
import re
import statistics
from datetime import datetime
from common import ROOT, read_docs, validate, score, relations

def args(path):
    return ast.literal_eval(re.sub(r"device\(type='cuda'\)","'cuda'",path.read_text(encoding='utf-8')))

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    sources={'own_pruner':ROOT/'outputs/hgere_5seeds_outputs',
             'author_candidates':ROOT/'outputs/hgere_non_prunner_outputs'}
    gold=read_docs(ROOT/'dataset/scierc/test.json');rows=[];details=[];configs=[]
    for seed in range(42,47):
        previous=None
        for variant,base in sources.items():
            folder=base/f'scierc_scibert/seed_{seed}'
            path=folder/'pred_ent_pred_test.json';ds=validate(gold,read_docs(path));m=score(gold,ds)
            config=args(folder/'training_args.txt')
            if previous is not None:
                diff={k:[previous.get(k),config.get(k)] for k in previous.keys()|config.keys() if previous.get(k)!=config.get(k)}
                configs.append({'seed':seed,'differences':diff})
                assert set(diff)<= {'ner_prediction_dir','hostname'},diff
            previous=config
            logpath=next(folder.glob('all_*.log'));log=logpath.read_text(encoding='utf-8')
            lines=log.splitlines();start=next(l for l in lines if 'Running training' in l)
            end=next(l for l in lines if re.search(r'global_step = \d+, average loss',l))
            dt=lambda line:datetime.strptime(line[:23],'%Y-%m-%d %H:%M:%S,%f')
            row={'variant':variant,'seed':seed,**{k:v['F1'] for k,v in m.items()},'train_wall_minutes':(dt(end)-dt(start)).total_seconds()/60}
            rows.append(row);details.append({'variant':variant,'seed':seed,'metrics':m,'source':str(path.relative_to(ROOT)),
                                            'sha256':digest(path),'candidate_dir_recorded':config['ner_prediction_dir'],
                                            'precision':'native BF16' if 'dtype=torch.bfloat16' in log else 'not confirmed'})
    summary={}
    for variant in sources:
        rr=[x for x in rows if x['variant']==variant]
        summary[variant]={k:{'mean':statistics.mean(x[k] for x in rr),'std_sample':statistics.stdev(x[k] for x in rr)} for k in ['NER','Rel','Rel+','train_wall_minutes']}
    author=args(sources['author_candidates']/'scierc_scibert/seed_42/training_args.txt')['ner_prediction_dir']
    candidate_dirs={'own_pruner':sources['own_pruner']/'pruner/scierc/seed_46',
                    'author_candidates':ROOT/'methods/HGERE-original'/author}
    candidate_stats=[]
    for split in ['train','dev','test']:
        gg=read_docs(ROOT/f'dataset/scierc/{split}.json');events=relations(gg,'relations','ner')
        for variant,base in candidate_dirs.items():
            path=base/f'ent_pred_{split}.json';ds=read_docs(path);assert len(ds)==len(gg)
            spans=set();gold_spans=set();pairs=0;count=0
            for g,d in zip(gg,ds):
                for field in ['doc_key','sentences','ner','relations']:assert g[field]==d[field],(split,field)
                for si,es in enumerate(d['predicted_ner']):
                    keys={(a,b) for a,b,_ in es};count+=len(keys);pairs+=len(keys)*(len(keys)-1)
                    spans.update((g['doc_key'],si,a,b) for a,b in keys)
                    gold_spans.update((g['doc_key'],si,a,b) for a,b,_ in g['ner'][si])
            covered=sum((doc,si,*u) in spans and (doc,si,*v) in spans for doc,si,u,v,label in events)
            candidate_stats.append({'variant':variant,'split':split,'spans':count,'directed_pairs':pairs,
                                    'gold_boundary_recall':100*len(spans&gold_spans)/len(gold_spans),
                                    'relation_coverage':100*covered/len(events),'candidate_sha256':digest(path)})
    out=ROOT/'analysis/tables';out.mkdir(parents=True,exist_ok=True)
    payload={'summary':summary,'per_seed':rows,'details':details,'config_comparison':configs,'candidate_stats':candidate_stats,
             'caveats':['Folder name non_prunner means phase1 not retrained, not no-pruner model.',
                        'Repository candidate files matched by recorded path and available snapshot; historical hashes not logged by old runs.',
                        'Different hostnames/run dates; config match does not prove identical code/environment/numerics.',
                        'Inherited gold-dependent exporter caveat remains; this is not hypergraph ablation.']}
    (out/'hgere_candidate_sources.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    for name,data in [('hgere_candidate_sources_per_seed.csv',rows),('hgere_candidate_coverage.csv',candidate_stats)]:
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    print(json.dumps({'summary':summary,'candidate_stats':candidate_stats},indent=2))

if __name__=='__main__':main()
