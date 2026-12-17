import json,hashlib
from pathlib import Path
from types import SimpleNamespace
import torch
NER_LABELS = ['NIL', 'Method', 'OtherScientificTerm', 'Task', 'Generic', 'Material', 'Metric']

REL_LABELS = ['NIL', 'CONJUNCTION', 'COMPARE', 'PART-OF', 'USED-FOR', 'FEATURE-OF', 'EVALUATE-FOR', 'HYPONYM-OF']

SYM_LABELS = ['NIL', 'CONJUNCTION', 'COMPARE']

REL_CLASS_NAMES = REL_LABELS + [x + '__REVERSE' for x in REL_LABELS[len(SYM_LABELS):]]

BASE_MODEL = 'allenai/scibert_scivocab_uncased'

INVERSE_RELATION_IDS = [0, 1, 2, 8, 9, 10, 11, 12, 3, 4, 5, 6, 7]

NER_DEFAULTS = {'data_dir': 'ace_data', 'model_type': None, 'model_name_or_path': None, 'output_dir': None, 'config_name': '', 'tokenizer_name': '', 'cache_dir': '', 'max_seq_length': 384, 'do_train': False, 'do_eval': False, 'do_test': False, 'evaluate_during_training': False, 'do_lower_case': False, 'per_gpu_train_batch_size': 8, 'per_gpu_eval_batch_size': 8, 'gradient_accumulation_steps': 1, 'learning_rate': 2e-05, 'weight_decay': 0.0, 'adam_epsilon': 1e-08, 'max_grad_norm': 1.0, 'num_train_epochs': 3.0, 'max_steps': -1, 'warmup_steps': -1, 'logging_steps': 5, 'save_steps': 1000, 'eval_all_checkpoints': False, 'no_cuda': False, 'overwrite_output_dir': False, 'overwrite_cache': False, 'seed': 42, 'fp16': False, 'fp16_opt_level': 'O1', 'local_rank': -1, 'server_ip': '', 'server_port': '', 'save_total_limit': 1, 'train_file': 'train.json', 'dev_file': 'dev.json', 'test_file': 'test.json', 'alpha': 1, 'max_pair_length': 256, 'max_mention_ori_length': 8, 'lminit': False, 'norm_emb': False, 'output_results': False, 'onedropout': False, 'no_test': False, 'use_full_layer': -1, 'shuffle': False, 'group_edge': False, 'group_axis': -1, 'group_sort': False}

RE_DEFAULTS = {'data_dir': 'ace_data', 'model_type': None, 'model_name_or_path': None, 'output_dir': None, 'config_name': '', 'tokenizer_name': '', 'cache_dir': '', 'max_seq_length': 384, 'do_train': False, 'do_eval': False, 'evaluate_during_training': False, 'do_lower_case': False, 'per_gpu_train_batch_size': 8, 'per_gpu_eval_batch_size': 8, 'gradient_accumulation_steps': 1, 'learning_rate': 2e-05, 'weight_decay': 0.0, 'adam_epsilon': 1e-08, 'max_grad_norm': 1.0, 'num_train_epochs': 10.0, 'max_steps': -1, 'warmup_steps': -1, 'logging_steps': 5, 'save_steps': 1000, 'eval_all_checkpoints': False, 'no_cuda': False, 'overwrite_output_dir': False, 'overwrite_cache': False, 'seed': 42, 'fp16': False, 'fp16_opt_level': 'O1', 'local_rank': -1, 'server_ip': '', 'server_port': '', 'save_total_limit': 1, 'train_file': 'train.json', 'dev_file': 'dev.json', 'test_file': 'test.json', 'max_pair_length': 64, 'alpha': 1.0, 'save_results': False, 'no_test': False, 'eval_logsoftmax': False, 'eval_softmax': False, 'shuffle': False, 'lminit': False, 'no_sym': False, 'att_left': False, 'att_right': False, 'use_ner_results': False, 'use_typemarker': False, 'eval_unidirect': False}

def make_args(stage, **overrides):
    if stage not in ('ner', 're'):
        raise ValueError('stage must be ner or re')
    values = dict(NER_DEFAULTS if stage == 'ner' else RE_DEFAULTS)
    values.update(data_dir='/kaggle/working/scierc', output_dir='/kaggle/working/plmarker_' + stage,
                  model_type='bertspanmarker' if stage == 'ner' else 'bertsub',
                  model_name_or_path=BASE_MODEL, do_lower_case=True, n_gpu=1,
                  device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
                  per_gpu_train_batch_size=8, per_gpu_eval_batch_size=16,
                  max_seq_length=512 if stage == 'ner' else 256,
                  max_pair_length=256 if stage == 'ner' else 16,
                  num_train_epochs=50 if stage == 'ner' else 10,
                  save_steps=2000 if stage == 'ner' else 2500,
                  learning_rate=2e-5, seed=42, fp16=True, num_workers=0,
                  onedropout=True, use_full_layer=-1,
                  lminit=stage == 'ner', output_results=True,
                  eval_logsoftmax=stage == 're', use_ner_results=stage == 're')
    values.update(overrides)
    values['data_dir'] = str(values['data_dir'])
    values['output_dir'] = str(values['output_dir'])
    # Upstream infers labels from the data directory name.
    if 'scierc' not in values['data_dir'].lower() or 'ace' in values['data_dir']:
        raise ValueError('Use a canonical data directory containing scierc and not ace (e.g. /kaggle/working/scierc).')
    if values['model_type'] != ('bertspanmarker' if stage == 'ner' else 'bertsub'):
        raise ValueError('This audited port supports only the SciBERT SciERC models from the authors scripts.')
    return SimpleNamespace(**values)

def read_documents(path):
    """Read JSON array, JSONL, or concatenated pretty-printed JSON documents."""
    text = Path(path).read_text(encoding='utf-8-sig')
    decoder = json.JSONDecoder()
    objects, pos = [], 0
    while pos < len(text):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text):
            break
        try:
            obj, pos = decoder.raw_decode(text, pos)
        except json.JSONDecodeError as exc:
            raise ValueError(f'{path}: invalid JSON near character {pos}: {exc}') from exc
        if isinstance(obj, list):
            objects.extend(obj)
        elif isinstance(obj, dict):
            objects.append(obj)
        else:
            raise ValueError(f'{path}: expected document object, got {type(obj).__name__}')
    if not objects:
        raise ValueError(f'{path}: no documents found')
    return objects

def validate_documents(documents, *, reject_predicted=False):
    stats = dict(documents=len(documents), sentences=0, tokens=0, entities=0, relations=0,
                 duplicate_relation_rows=0, relation_endpoints_without_entity=0)
    keys = set()
    for d_i, doc in enumerate(documents):
        if not isinstance(doc, dict):
            raise ValueError(f'Document {d_i} is not an object')
        for field in ('doc_key', 'sentences', 'ner', 'relations'):
            if field not in doc:
                raise ValueError(f'Document {d_i}: missing {field}')
        key = doc['doc_key']
        if not isinstance(key, str) or not key or key in keys:
            raise ValueError(f'Document {d_i}: invalid/duplicate doc_key {key!r}')
        keys.add(key)
        if reject_predicted and 'predicted_ner' in doc:
            raise ValueError(f'{key}: source split contains predicted_ner; gold-only train/dev required')
        if len(doc['sentences']) != len(doc['ner']) or len(doc['sentences']) != len(doc['relations']):
            raise ValueError(f'{key}: sentences/ner/relations lengths differ')
        offset = 0
        for s_i, (sentence, ner, relations) in enumerate(zip(doc['sentences'], doc['ner'], doc['relations'])):
            if not sentence or any(not isinstance(w, str) or not w for w in sentence):
                raise ValueError(f'{key} sentence {s_i}: empty sentence/token or non-string token')
            lo, hi = offset, offset + len(sentence) - 1
            def span(start, end):
                if type(start) is not int or type(end) is not int or not (lo <= start <= end <= hi):
                    raise ValueError(f'{key} sentence {s_i}: span {(start,end)} is not document-level inclusive within {(lo,hi)}')
            entity_map = {}
            for ent in ner:
                if len(ent) != 3:
                    raise ValueError(f'{key}: malformed entity {ent!r}')
                start, end, label = ent
                span(start, end)
                if label not in NER_LABELS[1:]:
                    raise ValueError(f'{key}: unknown entity label {label}')
                if (start,end) in entity_map:
                    raise ValueError(f'{key}: repeated entity boundaries {(start,end)} overwrite original label map')
                entity_map[(start,end)] = label
            seen_relations = set()
            for rel in relations:
                if len(rel) != 5:
                    raise ValueError(f'{key}: malformed relation {rel!r}')
                a,b,c,d,label = rel
                span(a,b); span(c,d)
                if label not in REL_LABELS[1:]:
                    raise ValueError(f'{key}: unknown relation label {label}')
                if (a,b) not in entity_map or (c,d) not in entity_map:
                    raise ValueError(f'{key}: relation endpoint not in sentence gold entities: {rel!r}')
                if (a,b) == (c,d):
                    raise ValueError(f'{key}: self relation is discarded by original decoder: {rel!r}')
                if tuple(rel) in seen_relations:
                    # Train has four duplicate rows; upstream pos2label overwrites them.
                    # Preserve rows exactly and report them rather than altering labels.
                    stats['duplicate_relation_rows'] += 1
                seen_relations.add(tuple(rel))
            stats['sentences'] += 1; stats['tokens'] += len(sentence)
            stats['entities'] += len(ner); stats['relations'] += len(relations)
            offset += len(sentence)
    return stats

def canonicalize_dataset(source_dir, destination_dir):
    """Preserve document order, tokens and labels; only change JSON serialization."""
    src, dst = Path(source_dir), Path(destination_dir)
    if src.resolve() == dst.resolve():
        raise ValueError('Canonical output must differ from read-only input directory')
    dst.mkdir(parents=True, exist_ok=True)
    report = {'schema_version': 1, 'span_convention': 'document-level inclusive word offsets', 'splits': {}}
    split_keys = {}
    for split in ('train','dev','test'):
        path = src / f'{split}.json'
        docs = read_documents(path)
        stats = validate_documents(docs, reject_predicted=True)
        if split != 'train' and stats['duplicate_relation_rows']:
            raise ValueError(f'{split}: duplicate relation rows would break original scorer denominator')
        split_keys[split] = {doc['doc_key'] for doc in docs}
        canonical = ''.join(json.dumps(doc, ensure_ascii=False) + '\n' for doc in docs)
        (dst / path.name).write_text(canonical, encoding='utf-8')
        # Round-trip validates tokens, labels, metadata, order and indices exactly.
        if read_documents(dst / path.name) != docs:
            raise AssertionError(f'{split}: canonicalization changed document contents')
        stats['source_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        stats['canonical_sha256'] = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
        stats['document_keys_sha256'] = hashlib.sha256(json.dumps([d['doc_key'] for d in docs]).encode()).hexdigest()
        report['splits'][split] = stats
    for first, second in (('train','dev'),('train','test'),('dev','test')):
        overlap = split_keys[first] & split_keys[second]
        if overlap:
            raise ValueError(f'Split leakage: {first}/{second} share {len(overlap)} doc_key values')
    (dst / 'data_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report

def marker_contract(tokenizer):
    """Hardcoded marker IDs are part of the authors' SciBERT implementation."""
    expected = {'[PAD]':0, '[unused0]':1, '[unused1]':2, '[unused2]':3, '[unused3]':4}
    actual = {token:tokenizer.convert_tokens_to_ids(token) for token in expected}
    if actual != expected:
        raise ValueError(f'Tokenizer violates original SciBERT marker IDs: {actual}')
    return actual
