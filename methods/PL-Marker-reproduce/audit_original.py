"""Optional local comparison against an untouched author checkout."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'transformers'/'src'))
from transformers import BertConfig, BertForSpanMarkerNER, BertForACEBothOneDropoutSub

def run(original):
    report={}
    spec=importlib.util.spec_from_file_location('transformers.author_bert',original/'transformers/src/transformers/modeling_bert.py')
    author=importlib.util.module_from_spec(spec); spec.loader.exec_module(author)
    torch.set_num_threads(2)
    for name,current in [('BertForSpanMarkerNER',BertForSpanMarkerNER),('BertForACEBothOneDropoutSub',BertForACEBothOneDropoutSub)]:
        ner=name=='BertForSpanMarkerNER'
        cfg=BertConfig(vocab_size=40,hidden_size=24,num_hidden_layers=2,num_attention_heads=4,intermediate_size=32,num_labels=7 if ner else 13)
        cfg.max_seq_length=8; cfg.num_ner_labels=7; cfg.alpha=1.; cfg.onedropout=True; cfg.use_full_layer=-1
        torch.manual_seed(42); a=getattr(author,name)(cfg)
        torch.manual_seed(42); b=current(cfg)
        assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
        inputs=dict(input_ids=torch.tensor([[2,5,6,3,0,0,0,0,1,1,2,2]]),
                    position_ids=torch.tensor([[0,1,2,3,4,5,6,7,1,2,1,2]]),
                    attention_mask=torch.ones(1,12,12,dtype=torch.long),labels=torch.tensor([[1,0]]))
        if ner: inputs['mention_pos']=torch.tensor([[[1,1],[2,2]]])
        else: inputs.update(sub_positions=torch.tensor([[1,2]]),ner_labels=torch.tensor([[1,0]]))
        torch.manual_seed(43); out_a=a(**inputs)
        torch.manual_seed(43); out_b=b(**inputs)
        assert all(torch.equal(x,y) for x,y in zip(out_a,out_b))
        out_a[0].backward(); out_b[0].backward()
        assert all((p.grad is None and dict(b.named_parameters())[n].grad is None) or torch.equal(p.grad,dict(b.named_parameters())[n].grad) for n,p in a.named_parameters())
        report[name]={'initial_weights_exact':True,'outputs_exact':True,'gradients_exact':True}
    # Dataset algorithm is identical except removing the path-triggered debug limit.
    for filename,classname in [('run_acener.py','ACEDatasetNER'),('run_re.py','ACEDataset')]:
        old=(original/filename).read_text(encoding='utf-8')
        limit=5 if filename=='run_acener.py' else 100
        old=old.replace(f"            if self.args.output_dir.find('test')!=-1:\n                if len(self.data) > {limit}:\n                    break",'')
        new=(ROOT/filename).read_text(encoding='utf-8')
        get=lambda s:next(x for x in ast.parse(s).body if isinstance(x,ast.ClassDef) and x.name==classname)
        assert ast.dump(get(old))==ast.dump(get(new))
        report[classname]={'author_dataset_algorithm_ast_exact':True}
    report['status']='passed'
    (ROOT/'AUTHOR_PARITY.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('original',type=Path); run(p.parse_args().original.resolve())
