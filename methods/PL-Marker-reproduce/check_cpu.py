"""Small CPU checks; no optimizer steps and no pretrained-weight download."""
import argparse
import copy
import json
import sys
import importlib.metadata
import tempfile
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'transformers' / 'src'))
from transformers import BertConfig, BertModel, BertTokenizer, BertForSpanMarkerNER, BertForACEBothOneDropoutSub
from run_acener import ACEDatasetNER
from run_re import ACEDataset
from scierc_data import canonicalize_dataset, make_args, marker_contract, read_documents


def run(data, vocab, output):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    tok = BertTokenizer(str(vocab), do_lower_case=True)
    marker_contract(tok)
    with tempfile.TemporaryDirectory(prefix='plmarker_scierc_') as tmp:
        work = Path(tmp)
        canonical = work / 'scierc'
        stats = canonicalize_dataset(data, canonical)
        report = {'device': 'cpu', 'optimizer_steps': 0, 'python':sys.version,'torch':torch.__version__,
                  'tokenizers':importlib.metadata.version('tokenizers'), 'data': stats, 'checks': []}
        for stage, cls, model_cls in [('ner', ACEDatasetNER, BertForSpanMarkerNER), ('re', ACEDataset, BertForACEBothOneDropoutSub)]:
            for split in ('train', 'dev', 'test'):
                args = make_args(stage, data_dir=str(canonical), output_dir=str(work / 'outputs'),
                                 train_file=split+'.json', dev_file=split+'.json', test_file=split+'.json')
                dataset = cls(tok, args=args, evaluate=split!='train', **({'max_pair_length':16} if stage=='re' else {}))
                expected = {'ner': {'train':2103,'dev':301,'test':619}, 're': {'train':7231,'dev':811,'test':1685}}
                assert len(dataset) == expected[stage][split], (stage, split, len(dataset))
                docs = read_documents(canonical / (split+'.json'))
                for index in sorted({0,len(dataset)//2,len(dataset)-1}):
                    entry=dataset.data[index]
                    doc_idx,_=entry['example_index' if stage=='ner' else 'index']
                    words=[w for sentence in docs[doc_idx]['sentences'] for w in sentence]
                    for boundary,label,span in entry['examples']:
                        start,end=span[:2]
                        source_words=words[start:end+1]
                        if stage=='ner': source_words=[dataset.get_original_token(w) for w in source_words]
                        expected_tokens=[t for w in source_words for t in tok.tokenize(w)]
                        actual_tokens=entry['sentence'][boundary[0]:boundary[1]+1]
                        actual_tokens=[t for t in actual_tokens if t not in ('[unused0]','[unused1]')]
                        assert actual_tokens==expected_tokens, (stage,split,index,span,actual_tokens,expected_tokens)
                    tensors=dataset[index]
                    active=len(entry['examples']); seq=args.max_seq_length; pairs=args.max_pair_length
                    assert torch.equal(tensors[2][seq:seq+active],tensors[4][:active,0])
                    assert torch.equal(tensors[2][seq+pairs:seq+pairs+active],tensors[4][:active,1])
                    mask=tensors[1]
                    assert not mask[:seq,seq:].any()  # text cannot attend levitated markers
                    for j in range(active):
                        assert mask[seq+j,seq+j] and mask[seq+j,seq+pairs+j]
                        assert int(mask[seq+j,seq:].sum())==2
                if split != 'train':
                    report['checks'].append({'stage':stage,'split':split,'packs':len(dataset),'span_and_mask_samples':True})
                    continue
                # One real packed example, full original 1024/288 slots, tiny encoder.
                batch = [x.unsqueeze(0) for x in dataset[0]]
                cfg = BertConfig(vocab_size=tok.vocab_size, hidden_size=24, num_hidden_layers=2,
                                 num_attention_heads=4, intermediate_size=32, num_labels=7 if stage=='ner' else 13)
                cfg.max_seq_length = 512 if stage=='ner' else 256
                cfg.num_ner_labels = 7; cfg.alpha = 1.; cfg.onedropout = True; cfg.use_full_layer = -1
                source = work / stage
                source.mkdir()
                encoder = BertModel(cfg)
                encoder.save_pretrained(str(source))
                # Catch uninitialized missing task heads deterministically.
                torch.use_deterministic_algorithms(True)
                model = model_cls.from_pretrained(str(source), config=cfg)
                assert all(torch.isfinite(p).all() for p in model.parameters())
                assert all(torch.equal(v, model.bert.state_dict()[k]) for k,v in encoder.state_dict().items())
                inputs = dict(input_ids=batch[0], attention_mask=batch[1], position_ids=batch[2])
                if stage=='ner': inputs.update(labels=batch[3], mention_pos=batch[4])
                else: inputs.update(sub_positions=batch[3], labels=batch[5], ner_labels=batch[6])
                labels = inputs['labels']
                assert labels.dtype == torch.long and (labels >= 0).any()
                assert set(inputs['attention_mask'].unique().tolist()) <= {0,1}
                assert inputs['position_ids'].max() < 512
                base = copy.deepcopy(model)
                losses = []
                gradients = []
                for checkpointing in (False, True):
                    current = copy.deepcopy(base).train()
                    current.bert.encoder.gradient_checkpointing = checkpointing
                    torch.manual_seed(42)
                    outputs = current(**inputs)
                    loss = outputs[0]
                    assert torch.isfinite(loss)
                    loss.backward()
                    grad = {n:p.grad.clone() for n,p in current.named_parameters() if p.grad is not None}
                    assert grad and all(torch.isfinite(g).all() for g in grad.values())
                    losses.append(float(loss.detach())); gradients.append(grad)
                assert losses[0] == losses[1]
                assert gradients[0].keys() == gradients[1].keys()
                assert all(torch.equal(gradients[0][n], gradients[1][n]) for n in gradients[0])
                # Model inputs match the leading dimensions of packed multi-GPU training.
                if stage=='ner':
                    parallel_inputs=dict(input_ids=batch[0].repeat(2,1),attention_mask=batch[1].repeat(2,1,1),
                        position_ids=batch[2].repeat(2,1),labels=batch[3].repeat(2,1),mention_pos=batch[4].repeat(2,1,1))
                else:
                    parallel_inputs=dict(input_ids=batch[0].repeat(2,1),attention_mask=batch[1].repeat(2,1,1),
                        position_ids=batch[2].repeat(2,1),sub_positions=batch[3].repeat(2,1),
                        labels=batch[5].repeat(2,1),ner_labels=batch[6].repeat(2,1))
                assert torch.isfinite(base(**parallel_inputs)[0])
                (work / (stage+'_task')).mkdir()
                model.save_pretrained(str(work / (stage+'_task')))
                restored = model_cls.from_pretrained(str(work / (stage+'_task')), config=cfg)
                assert all(torch.equal(v, restored.state_dict()[k]) for k,v in model.state_dict().items())
                report['checks'].append(dict(stage=stage,split=split,packs=len(dataset),
                    shape=list(inputs['input_ids'].shape), active_labels=int((labels>=0).sum()), loss=losses[0],
                    checkpoint_roundtrip=True, checkpointing_exact_gradients=True, encoder_weights_preserved=True))
        report['status'] = 'passed'
        Path(output).write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2))
        return report

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); p.add_argument('--vocab',type=Path,required=True)
    p.add_argument('--output',default='CPU_CHECK.json'); a=p.parse_args(); run(a.data,a.vocab,a.output)
