"""CPU-only feature-based SciERC baseline. Train/dev selection; held-out test.

NER: multinomial logistic regression (MaxEnt) on candidate spans.
RE: LinearSVC on ordered-by-position entity pairs, with inverse output labels.
This is a group-authored baseline, not an exact reproduction of an older paper.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_key, '2')
import argparse
import copy
import csv
import hashlib
import itertools
import json
import platform
import random
import re
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

NIL = 'NIL'
NER = {'Method','OtherScientificTerm','Task','Generic','Material','Metric'}
REL = {'PART-OF','USED-FOR','FEATURE-OF','CONJUNCTION','EVALUATE-FOR','HYPONYM-OF','COMPARE'}
SYM = {'CONJUNCTION', 'COMPARE'}
ESC = {'-LRB-':'(', '-RRB-':')', '-LSB-':'[', '-RSB-':']', '-LCB-':'{', '-RCB-':'}'}

def read_docs(path):
    s=Path(path).read_text(encoding='utf-8-sig'); dec=json.JSONDecoder(); out=[]; i=0
    while i<len(s):
        while i<len(s) and s[i].isspace(): i+=1
        if i==len(s): break
        obj,i=dec.raw_decode(s,i); out.extend(obj if isinstance(obj,list) else [obj])
    return out

def sentences(ds):
    for di,d in enumerate(ds):
        offset=0
        for si,words in enumerate(d['sentences']):
            yield di,si,offset,words,d['ner'][si],d['relations'][si]
            offset+=len(words)

def validate(ds):
    keys=[d['doc_key'] for d in ds]
    assert len(keys)==len(set(keys)), 'Duplicate doc_key'
    stats=Counter(documents=len(ds))
    for d in ds:
        assert len(d['sentences'])==len(d['ner'])==len(d['relations'])
    for di,si,o,w,es,rs in sentences(ds):
        assert w
        bounds=set()
        for a,b,t in es:
            assert o<=a<=b<o+len(w) and t in NER
            assert (a,b) not in bounds
            bounds.add((a,b))
        for a,b,c,e,t in rs:
            assert (a,b) in bounds and (c,e) in bounds and t in REL and (a,b)!=(c,e)
        stats.update(sentences=1,tokens=len(w),entities=len(es),relation_rows=len(rs))
    return dict(stats)

def norm(w): return ESC.get(w,w).lower()
def shape(w): return re.sub(r'(.)\1+',r'\1',''.join('A' if c.isupper() else 'a' if c.islower() else '0' if c.isdigit() else c for c in w))
def span_features(words,a,b):
    ww=words[a:b+1]; low=[norm(w) for w in ww]
    f={'bias':1.,'width':str(b-a+1),'first':low[0],'last':low[-1],
       'phrase':' '.join(low),'first_shape':shape(ww[0]),'last_shape':shape(ww[-1]),
       'all_caps':str(all(w.isupper() for w in ww)), 'any_digit':str(any(any(c.isdigit() for c in w) for w in ww))}
    for w in set(low): f['word='+w]=1.
    for name,w in [('first',low[0]),('last',low[-1])]:
        for n in [2,3,4]:
            f[name+'_prefix'+str(n)]=w[:n];f[name+'_suffix'+str(n)]=w[-n:]
    for delta in [1,2]:
        f['left'+str(delta)]=norm(words[a-delta]) if a>=delta else '<BOS>'
        f['right'+str(delta)]=norm(words[b+delta]) if b+delta<len(words) else '<EOS>'
    f['left_first']=f['left1']+'|'+low[0]; f['last_right']=low[-1]+'|'+f['right1']
    return f

def spans(words,maxlen):
    return [(a,b) for a in range(len(words)) for b in range(a,min(len(words),a+maxlen))]

def ner_training(ds,maxlen,seed,negative_ratio=8):
    rng=random.Random(seed); feats=[]; y=[]; stats=Counter()
    for _,_,o,w,es,_ in sentences(ds):
        gold={(a-o,b-o):t for a,b,t in es}; cand=spans(w,maxlen)
        pos=[s for s in cand if s in gold]; neg=[s for s in cand if s not in gold]
        limit=negative_ratio*max(1,len(pos))
        chosen=neg if len(neg)<=limit else rng.sample(neg,limit)
        stats.update(full_candidates=len(cand),positive=len(pos),negative=len(chosen),full_negative=len(neg))
        for a,b in pos+chosen: feats.append(span_features(w,a,b));y.append(gold.get((a,b),NIL))
    return feats,np.array(y),dict(stats)

def empty_predictions(ds):
    pred=copy.deepcopy(ds)
    for d in pred:
        d.pop('predicted_ner',None);d.pop('predicted_rel',None)
        d['predicted_ner']=[[] for _ in d['sentences']]
        d['predicted_rel']=[[] for _ in d['sentences']]
    return pred

def ner_probabilities(ds,vec,model,maxlen,batch=4096):
    meta=[]; features=[]; probs=[]
    for di,si,o,w,_,_ in sentences(ds):
        for a,b in spans(w,maxlen):
            meta.append((di,si,a+o,b+o));features.append(span_features(w,a,b))
            if len(features)>=batch:
                probs.append(model.predict_proba(vec.transform(features)));features=[]
    if features:probs.append(model.predict_proba(vec.transform(features)))
    return meta,np.vstack(probs)

def decode_ner(ds,meta,probs,classes,threshold):
    out=empty_predictions(ds); ids=[i for i,t in enumerate(classes) if t!=NIL]
    best=np.argmax(probs[:,ids],axis=1); conf=probs[:,ids][np.arange(len(probs)),best]
    for (di,si,a,b),j,p in zip(meta,best,conf):
        if p>=threshold:out[di]['predicted_ner'][si].append([a,b,str(classes[ids[j]])])
    return out

def rel_features(words,a,b):
    # a,b are local inclusive spans plus entity labels. Pair order is positional.
    x,y=a[:2],b[:2];f={'bias':1.,'type_pair':a[2]+'|'+b[2], 'a_type':a[2],'b_type':b[2],
        'a_first':norm(words[x[0]]),'a_last':norm(words[x[1]]),
        'b_first':norm(words[y[0]]),'b_last':norm(words[y[1]]),
        'a_phrase':' '.join(norm(z) for z in words[x[0]:x[1]+1]),
        'b_phrase':' '.join(norm(z) for z in words[y[0]:y[1]+1]),
        'width_pair':str(x[1]-x[0]+1)+'|'+str(y[1]-y[0]+1)}
    gap=y[0]-x[1]-1
    f['distance']=str(min(max(gap,0),10) if gap<=10 else '11-20' if gap<=20 else '>20')
    f['overlap']=str(y[0]<=x[1]);f['nested']=str(x[0]<=y[0] and y[1]<=x[1])
    mid=[norm(z) for z in words[x[1]+1:y[0]]] if gap>=0 else []
    f['between_first']=mid[0] if mid else '<EMPTY>';f['between_last']=mid[-1] if mid else '<EMPTY>'
    for z in set(mid):f['between_word='+z]=1.
    for i in range(len(mid)-1):f['between_bigram='+mid[i]+'|'+mid[i+1]]=1.
    if len(mid)<=5:f['between_phrase']=' '.join(mid)
    for name,z in [('a',x),('b',y)]:
        f[name+'_left']=norm(words[z[0]-1]) if z[0] else '<BOS>'
        f[name+'_right']=norm(words[z[1]+1]) if z[1]+1<len(words) else '<EOS>'
    return f

def encoded_relation(a,b,label):
    # Inverse labels only encode direction for one positional pair; no bidirectional ensemble.
    return label if label in SYM or a<b else label+'__REVERSE'

def relation_training(ds):
    feats=[];labels=[];duplicates=0
    for _,_,o,w,es,rs in sentences(ds):
        gold={}
        for a,b,c,e,t in rs:
            u,v=(a,b),(c,e);pair=tuple(sorted((u,v)));label=encoded_relation(u,v,t)
            if pair in gold:
                if gold[pair]!=label:raise ValueError('Multiple relation labels for same span pair; requires multilabel extension')
                duplicates+=1
            gold[pair]=label
        for a,b in itertools.combinations(sorted(es),2):
            feats.append(rel_features(w,(a[0]-o,a[1]-o,a[2]),(b[0]-o,b[1]-o,b[2])))
            labels.append(gold.get((tuple(a[:2]),tuple(b[:2])),NIL))
    return feats,np.array(labels),dict(examples=len(labels),labels=dict(Counter(labels)),duplicate_annotations=duplicates)

def predict_relations(ds,vec,model,margin=0.,gold_entities=False,batch=4096):
    out=copy.deepcopy(ds); features=[];meta=[]
    def flush():
        if not features:return
        scores=model.decision_function(vec.transform(features));scores[:,list(model.classes_).index(NIL)]+=margin
        labels=model.classes_[scores.argmax(axis=1)]
        for (di,si,a,b),label in zip(meta,labels):
            if label==NIL:continue
            label=str(label)
            if label.endswith('__REVERSE'):a,b=b,a;label=label.removesuffix('__REVERSE')
            if label in SYM:a,b=sorted((a,b))
            out[di]['predicted_rel'][si].append([*a,*b,label])
        features.clear();meta.clear()
    for d in out:d['predicted_rel']=[[] for _ in d['sentences']]
    for di,si,o,w,_,_ in sentences(out):
        es=out[di]['ner' if gold_entities else 'predicted_ner'][si]
        for a,b in itertools.combinations(sorted(es),2):
            features.append(rel_features(w,(a[0]-o,a[1]-o,a[2]),(b[0]-o,b[1]-o,b[2])))
            meta.append((di,si,tuple(a[:2]),tuple(b[:2])))
            if len(features)>=batch:flush()
    flush();return out

def entity_set(ds,key):return {(d['doc_key'],si,*e) for d in ds for si,ss in enumerate(d[key]) for e in ss}
def relation_set(ds,key,strict=False,nerkey='ner',label_filter=None):
    out=set()
    for d in ds:
        for si,ss in enumerate(d[key]):
            et={tuple(e[:2]):e[2] for e in d[nerkey][si]}
            for a,b,c,e,t in ss:
                if label_filter and t!=label_filter:continue
                u=(a,b,et.get((a,b),'__MISSING__')) if strict else (a,b)
                v=(c,e,et.get((c,e),'__MISSING__')) if strict else (c,e)
                if t in SYM:u,v=sorted((u,v))
                out.add((d['doc_key'],si,u,v,t))
    return out
def prf(g,p):
    tp=len(g&p);return dict(gold=len(g),pred=len(p),tp=tp,precision=100*tp/len(p) if p else 0.,recall=100*tp/len(g) if g else 0.,f1=200*tp/(len(g)+len(p)) if g or p else 0.)
def score(gold,pred,gold_entities=False):
    nk='ner' if gold_entities else 'predicted_ner'
    return dict(ent=prf(entity_set(gold,'ner'),entity_set(pred,nk)),
       rel=prf(relation_set(gold,'relations'),relation_set(pred,'predicted_rel')),
       relplus=prf(relation_set(gold,'relations',True),relation_set(pred,'predicted_rel',True,nk)))
def write_json(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def write_predictions(p,ds):Path(p).write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in ds),encoding='utf-8')
def now():return time.perf_counter()
def log(*args):print(time.strftime('%H:%M:%S'),*args,flush=True)

def train(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists():raise FileExistsError('Output already completed; use a new output path')
    source=Path(args.data);train=read_docs(source/'train.json');dev=read_docs(source/'dev.json')
    stats={s:validate(ds) for s,ds in [('train',train),('dev',dev)]}
    assert not {d['doc_key'] for d in train}&{d['doc_key'] for d in dev}
    maxlen=max(b-a+1 for _,_,_,_,es,_ in sentences(train) for a,b,_ in es)
    manifest=dict(method='Feature-based MaxEnt span NER + Linear SVM RE',seed=args.seed,
       data=str(source.resolve()),max_span_length=maxlen,max_span_rule='maximum gold span length in TRAIN only',
       negative_ratio=8,ner_C_grid=[.25,1.],ner_threshold_grid=[.2,.35,.5,.65,.8],
       re_C_grid=[.25,1.],re_nil_margin_grid=[-.5,0.,.5,1.],
       scorer='micro exact span+type; symmetric COMPARE/CONJUNCTION canonicalized once',
       python=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,
       cpu=platform.processor(),platform=platform.platform(),logical_cpus=os.cpu_count(),threads=args.threads,
       source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       split_sha256={s:hashlib.sha256((source/(s+'.json')).read_bytes()).hexdigest() for s in ['train','dev','test']})
    write_json(out/'manifest.json',manifest);total_start=now();timings={};search=[]
    log('Preparing NER samples, max span length from train:',maxlen)
    t=now();nf,ny,nstats=ner_training(train,maxlen,args.seed);nv=DictVectorizer(dtype=np.float64);nx=nv.fit_transform(nf);del nf
    timings['ner_train_preprocess_seconds']=now()-t
    log('NER matrix',nx.shape,'nonzeros',nx.nnz,'labels',dict(Counter(ny)))
    best=None;fit_time=0.
    for c in manifest['ner_C_grid']:
        log('Training multinomial MaxEnt NER C=',c);t=now()
        nm=LogisticRegression(C=c,solver='lbfgs',max_iter=250,tol=1e-3,random_state=args.seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning);nm.fit(nx,ny)
        fit_time+=now()-t;log('NER fit complete, iterations:',nm.n_iter_.tolist())
        if caught:log('NER fit warnings:',[str(z.message) for z in caught])
        meta,probs=ner_probabilities(dev,nv,nm,maxlen)
        for threshold in manifest['ner_threshold_grid']:
            dp=decode_ner(dev,meta,probs,nm.classes_,threshold);m=prf(entity_set(dev,'ner'),entity_set(dp,'predicted_ner'))
            search.append(dict(stage='ner',C=c,threshold=threshold,dev=m,warnings=[str(z.message) for z in caught]))
            if best is None or m['f1']>best[0]:best=(m['f1'],nm,threshold,dp,c)
    timings['ner_fit_seconds']=fit_time
    _,nm,threshold,devpred,nc=best;del nx,ny
    log('Selected NER',nc,threshold,'dev F1',best[0]);joblib.dump(dict(vectorizer=nv,model=nm,threshold=threshold,max_span_length=maxlen),out/'ner.joblib')
    t=now();rf,ry,rstats=relation_training(train);rv=DictVectorizer(dtype=np.float64);rx=rv.fit_transform(rf);del rf
    timings['re_train_preprocess_seconds']=now()-t;log('RE matrix',rx.shape,'labels',rstats['labels'])
    best_re=None;fit_time=0.
    for c in manifest['re_C_grid']:
        log('Training RE LinearSVC C=',c);t=now();rm=LinearSVC(C=c,dual='auto',max_iter=10000,tol=1e-4,random_state=args.seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning);rm.fit(rx,ry)
        fit_time+=now()-t
        for margin in manifest['re_nil_margin_grid']:
            dp=predict_relations(devpred,rv,rm,margin);m=score(dev,dp)
            search.append(dict(stage='re',C=c,nil_margin=margin,dev=m,warnings=[str(z.message) for z in caught]))
            if best_re is None or m['relplus']['f1']>best_re[0]:best_re=(m['relplus']['f1'],rm,margin,dp,c)
    timings['re_fit_seconds']=fit_time;_,rm,margin,devpred,rc=best_re
    log('Selected RE',rc,margin,'dev Rel+ F1',best_re[0]);del rx,ry
    joblib.dump(dict(vectorizer=rv,model=rm,nil_margin=margin),out/'re.joblib')
    write_predictions(out/'pred_dev.jsonl',devpred);write_json(out/'dev_search.json',search)
    timings['development_and_training_total_seconds']=now()-total_start
    # First test use AFTER every model/threshold selection is frozen.
    test=read_docs(source/'test.json');stats['test']=validate(test)
    assert not {d['doc_key'] for d in test}&{d['doc_key'] for d in train+dev}
    log('Frozen configurations. Running held-out test once.');t=now()
    meta,probs=ner_probabilities(test,nv,nm,maxlen);tp=decode_ner(test,meta,probs,nm.classes_,threshold)
    timings['test_ner_seconds']=now()-t;t=now();tp=predict_relations(tp,rv,rm,margin);timings['test_re_seconds']=now()-t
    metrics=score(test,tp);oracle=predict_relations(empty_predictions(test),rv,rm,margin,gold_entities=True)
    oracle_metrics=score(test,oracle,gold_entities=True)
    write_predictions(out/'pred_test.jsonl',tp);write_predictions(out/'pred_test_gold_entities.jsonl',oracle)
    bytype={k:prf({e for e in entity_set(test,'ner') if e[-1]==k},{e for e in entity_set(tp,'predicted_ner') if e[-1]==k}) for k in sorted(NER)}
    byrel={k:dict(rel=prf(relation_set(test,'relations',label_filter=k),relation_set(tp,'predicted_rel',label_filter=k)),relplus=prf(relation_set(test,'relations',True,label_filter=k),relation_set(tp,'predicted_rel',True,'predicted_ner',k))) for k in sorted(REL)}
    coverage={s:dict(covered=sum(b-a+1<=maxlen for _,_,_,_,es,_ in sentences(ds) for a,b,_ in es),gold=sum(len(es) for _,_,_,_,es,_ in sentences(ds))) for s,ds in [('train',train),('dev',dev),('test',test)]}
    params=dict(ner=int(nm.coef_.size+nm.intercept_.size),re=int(rm.coef_.size+rm.intercept_.size))
    result=dict(test=metrics,dev=score(dev,devpred),test_gold_entity_re=oracle_metrics,by_entity_type=bytype,by_relation_type=byrel,
       selected=dict(ner_C=nc,ner_threshold=threshold,re_C=rc,re_nil_margin=margin),data=stats,span_coverage=coverage,
       training_samples=dict(ner=nstats,re=rstats),parameters=params,timings=timings)
    write_json(out/'results.json',result)
    with (out/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['split','metric','precision','recall','f1','tp','pred','gold']);writer.writeheader()
        for split,m in [('dev',result['dev']),('test',metrics),('test_gold_entity_re',oracle_metrics)]:
            for k,v in m.items():writer.writerow(dict(split=split,metric=k,**v))
    log('TEST',json.dumps(metrics));log('Saved to',out.resolve())

def infer(args):
    bundle=Path(args.model_dir);nb=joblib.load(bundle/'ner.joblib');rb=joblib.load(bundle/'re.joblib')
    ds=read_docs(args.input);validate(ds);start=now()
    meta,p=ner_probabilities(ds,nb['vectorizer'],nb['model'],nb['max_span_length'])
    pred=decode_ner(ds,meta,p,nb['model'].classes_,nb['threshold'])
    pred=predict_relations(pred,rb['vectorizer'],rb['model'],rb['nil_margin']);write_predictions(args.output,pred)
    log('Inference seconds',now()-start,'metrics',score(ds,pred))

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True)
    t=sub.add_parser('train');t.add_argument('--data',default='PL-Marker/scierc dataset');t.add_argument('--output',default='deliverables/traditional_baseline_cpu');t.add_argument('--seed',type=int,default=42);t.add_argument('--threads',type=int,default=2)
    i=sub.add_parser('infer');i.add_argument('--model-dir',required=True);i.add_argument('--input',required=True);i.add_argument('--output',required=True);i.add_argument('--threads',type=int,default=2)
    args=p.parse_args()
    with threadpool_limits(limits=args.threads):train(args) if args.mode=='train' else infer(args)
if __name__=='__main__':main()
