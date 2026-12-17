"""Shared, standard-library-only readers/scorer for saved SciERC predictions."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYMMETRIC = {'COMPARE', 'CONJUNCTION'}

def read_docs(path):
    text = Path(path).read_text(encoding='utf-8-sig')
    decoder = json.JSONDecoder(); index = 0; result = []
    while index < len(text):
        while index < len(text) and text[index].isspace(): index += 1
        if index == len(text): break
        value, index = decoder.raw_decode(text, index)
        result.extend(value if isinstance(value, list) else [value])
    return result

def entities(documents, key):
    return {(d['doc_key'], si, a, b, label) for d in documents
            for si, sentence in enumerate(d[key]) for a, b, label in sentence}

def relations(documents, key, ner_key, strict=False):
    result = set()
    for d in documents:
        for si, sentence in enumerate(d[key]):
            types = {(a,b):label for a,b,label in d[ner_key][si]}
            for a,b,c,e,label in sentence:
                u = (a,b,types.get((a,b),'__MISSING__')) if strict else (a,b)
                v = (c,e,types.get((c,e),'__MISSING__')) if strict else (c,e)
                if label in SYMMETRIC: u,v = sorted((u,v))
                result.add((d['doc_key'],si,u,v,label))
    return result

def prf(gold, predicted):
    tp = len(gold & predicted)
    return {'gold':len(gold),'pred':len(predicted),'TP':tp,
            'P':100*tp/len(predicted) if predicted else 0.,
            'R':100*tp/len(gold) if gold else 0.,
            'F1':200*tp/(len(gold)+len(predicted)) if gold or predicted else 0.}

def score(gold, predicted):
    return {'NER':prf(entities(gold,'ner'),entities(predicted,'predicted_ner')),
            'Rel':prf(relations(gold,'relations','ner'),relations(predicted,'predicted_rel','predicted_ner')),
            'Rel+':prf(relations(gold,'relations','ner',True),relations(predicted,'predicted_rel','predicted_ner',True))}

def validate(gold, predicted):
    keys = [d['doc_key'] for d in predicted]
    assert len(keys)==len(set(keys)), 'Duplicate predicted documents'
    pred_map = {d['doc_key']:d for d in predicted}
    assert set(pred_map)=={d['doc_key'] for d in gold}, 'Document set mismatch'
    ordered=[]
    for g in gold:
        p=pred_map[g['doc_key']]
        for field in ('sentences','ner','relations'): assert p[field]==g[field], (field,g['doc_key'])
        assert len(p['predicted_ner'])==len(g['sentences'])
        assert len(p['predicted_rel'])==len(g['sentences'])
        offset=0
        for si, words in enumerate(g['sentences']):
            end=offset+len(words)
            for a,b,label in p['predicted_ner'][si]: assert offset<=a<=b<end
            for a,b,c,e,label in p['predicted_rel'][si]:
                assert offset<=a<=b<end and offset<=c<=e<end
            offset=end
        ordered.append(p)
    return ordered

def load_runs():
    pure=ROOT/'outputs/pure_5seeds_outputs'
    pl=ROOT/'outputs/plmarker_5seeds42_46_outputs/plmarker_seeds42_46'
    hg=ROOT/'outputs/hgere_5seeds_outputs'
    traditional=ROOT/'outputs/traditional_5seeds_outputs'
    for seed in range(5):
        path=pure/f'pure_handoff_seed{seed}/seed_{seed}/predictions_e2e_test.json'
        ds=read_docs(path)
        for d in ds: d['predicted_rel']=d['predicted_relations']
        yield 'PURE',seed,ds,[path]
    for seed in range(42,47):
        ner=pl/f'ner_models/seed_{seed}/ent_pred_test.json'
        rel=pl/f'inference/re_models/seed_{seed}/pred_results.json'
        ds=read_docs(ner); rp=json.loads(rel.read_text(encoding='utf-8'))
        for di,d in enumerate(ds):
            d['predicted_rel']=[[] for _ in d['sentences']]
            for si,rs in rp.get(str(di),[]): d['predicted_rel'][si]=[[*u,*v,label] for u,v,label in rs]
        yield 'PL-Marker',seed,ds,[ner,rel]
        path=hg/f'scierc_scibert/seed_{seed}/pred_ent_pred_test.json'
        yield 'HGERE',seed,read_docs(path),[path]
        path=traditional/f'seed_{seed}/pred_test.jsonl'
        yield 'Traditional',seed,read_docs(path),[path]
