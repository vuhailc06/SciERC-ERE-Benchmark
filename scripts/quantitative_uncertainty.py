"""Paired document bootstrap of the difference between two five-run mean F1s.

Samples whole test documents, keeping the same draw for all four systems/runs.
The five trained checkpoints of each system remain fixed. Requires numpy.
"""
import itertools
from collections import Counter

import numpy as np

from common import ROOT, entities, load_runs, read_docs, relations, validate
from quantitative import MODELS, write

def main():
    gold=read_docs(ROOT/"dataset/scierc/test.json")
    docs=[d["doc_key"] for d in gold]
    counts={m:[] for m in MODELS}
    for model,_,pred,_ in load_runs():
        pred=validate(gold,pred)
        metrics=[]
        for g,p in ((entities(gold,"ner"),entities(pred,"predicted_ner")),
                    (relations(gold,"relations","ner"),relations(pred,"predicted_rel","predicted_ner")),
                    (relations(gold,"relations","ner",True),relations(pred,"predicted_rel","predicted_ner",True))):
            per_doc=[Counter(e[0] for e in x) for x in (g&p,g,p)]
            metrics.append([[c[d] for c in per_doc] for d in docs])
        counts[model].append(metrics)
    repetitions=5000
    rng=np.random.default_rng(2026)
    # Each row contains counts for one sample of len(docs) documents with replacement.
    weights=rng.multinomial(len(docs),np.full(len(docs),1/len(docs)),repetitions)
    weights=np.vstack((np.ones(len(docs),dtype=int),weights))
    values={}
    for m,arr in counts.items():
        total=np.einsum("bd,stdi->bsti",weights,np.array(arr),optimize=True)
        f1=200*total[...,0]/(total[...,1]+total[...,2])
        values[m]=np.mean(f1,axis=1)
    out=[]
    for a,b in itertools.combinations(MODELS,2):
        deltas=values[b]-values[a]
        for i,t in enumerate(("NER","Rel","Rel+")):
            lo,hi=np.quantile(deltas[1:,i],[.025,.975])
            out.append(dict(model_A=a,model_B=b,task=t,delta_B_minus_A=deltas[0,i],
                low_95_percentile=lo,high_95_percentile=hi,bootstrap_draws=repetitions,
                resampling_unit="test document",n_docs=len(docs),rng_seed=2026))
    write("quant_document_bootstrap",out)

if __name__=="__main__":
    main()
