"""Tiny end-to-end NER prediction -> RE prediction via author CLI; CPU, no train."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'transformers'/'src'))
from transformers import BertConfig,BertTokenizer,BertForSpanMarkerNER,BertForACEBothOneDropoutSub
from kaggle_run import command

def run():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix='plmarker_flow_') as tmp:
        root=Path(tmp); data=root/'scierc'; data.mkdir()
        document=dict(doc_key='mini',sentences=[['neural','models','work']],ner=[[[0,0,'Method'],[1,1,'Method']]],relations=[[[0,0,1,1,'USED-FOR']]])
        for split in ['train','dev','test']: (data/(split+'.json')).write_text(json.dumps(document)+'\n')
        for stage,cls in [('ner',BertForSpanMarkerNER),('re',BertForACEBothOneDropoutSub)]:
            output=root/(stage+'_models')/'seed_42'; checkpoint=output/'checkpoint-1'; checkpoint.mkdir(parents=True)
            vocab=['[PAD]','[unused0]','[unused1]','[unused2]','[unused3]','[UNK]','[CLS]','[SEP]','[MASK]','neural','models','work','entity','subject','object']
            (checkpoint/'vocab.txt').write_text('\n'.join(vocab)+'\n')
            cfg=BertConfig(vocab_size=len(vocab),hidden_size=24,num_hidden_layers=1,num_attention_heads=4,intermediate_size=32,num_labels=7 if stage=='ner' else 13)
            cfg.max_seq_length=512 if stage=='ner' else 256; cfg.num_ner_labels=7;cfg.alpha=1.;cfg.onedropout=True;cfg.use_full_layer=-1
            model=cls(cfg)
            if stage=='ner':
                with torch.no_grad(): model.ner_classifier.weight.zero_();model.ner_classifier.bias.zero_();model.ner_classifier.bias[1]=8
            model.save_pretrained(str(checkpoint))
            BertTokenizer(str(checkpoint/'vocab.txt'),do_lower_case=True).save_pretrained(str(checkpoint))
            cmd=command(stage,checkpoint,data,output,42,root/'ner_models',False,test_pipeline=True)
            cmd=[c for c in cmd if c not in ['--do_train','--evaluate_during_training']]
            if stage=='ner': cmd[cmd.index('--max_mention_ori_length')+1]='1'
            result=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
            if result.returncode: raise RuntimeError(result.stderr[-5000:])
            assert (output/'results.json').is_file() and (output/'timings.jsonl').is_file()
        predicted=json.loads((root/'ner_models'/'seed_42'/'ent_pred_test.json').read_text())
        assert len(predicted['predicted_ner'][0])==3
        assert (root/'re_models'/'seed_42'/'pred_results.json').is_file()
        report=dict(status='passed',device='cpu',optimizer_steps=0,ner_to_re_predictions=True,author_cli=True,timings_written=True)
        (ROOT/'FLOW_CHECK.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(report)

if __name__=='__main__': run()
