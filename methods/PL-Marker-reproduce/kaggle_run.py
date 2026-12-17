"""Run the authors' SciERC commands, five independent seeds."""
import argparse
import importlib.metadata
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time
import statistics
import torch
from scierc_data import canonicalize_dataset, NER_LABELS, REL_CLASS_NAMES

ROOT = Path(__file__).resolve().parent
MODEL_ID = 'allenai/scibert_scivocab_uncased'
REVISION = '24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1'

def summarize(root, seeds):
    runs={str(seed):json.loads((root/f'seed_{seed}'/'results.json').read_text()) for seed in seeds}
    metrics=set.intersection(*(set(r) for r in runs.values()))
    summary={'seeds':seeds,'runs':runs,'metrics':{}}
    for name in sorted(metrics):
        values=[r[name] for r in runs.values()]
        if all(isinstance(v,(int,float)) for v in values):
            summary['metrics'][name]={'mean':statistics.mean(values),'std_population':statistics.pstdev(values),'std_sample':statistics.stdev(values) if len(values)>1 else None}
    (root/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

def command(stage, model, data, output, seed, ner_root, fp16, test_pipeline=False):
    cmd = [sys.executable, str(ROOT / ('run_acener.py' if stage=='ner' else 'run_re.py')),
        '--model_type','bertspanmarker' if stage=='ner' else 'bertsub',
        '--model_name_or_path',str(model),'--do_lower_case','--data_dir',str(data),
        '--learning_rate','2e-5','--num_train_epochs','50' if stage=='ner' else '10',
        '--per_gpu_train_batch_size','8','--per_gpu_eval_batch_size','16',
        '--gradient_accumulation_steps','1','--max_seq_length','512' if stage=='ner' else '256',
        '--max_pair_length','256' if stage=='ner' else '16','--save_steps','2000' if stage=='ner' else '2500',
        '--do_train','--do_eval','--evaluate_during_training','--eval_all_checkpoints',
        '--seed',str(seed),'--output_dir',str(output),
        '--train_file','train.json','--dev_file','dev.json']
    if fp16: cmd += ['--fp16']
    if stage=='ner': cmd += ['--max_mention_ori_length','8','--onedropout','--lminit','--output_results','--test_file','test.json']
    elif not test_pipeline:
        cmd += ['--eval_logsoftmax','--use_ner_results','--save_results','--test_file','test.json']
    else:
        if ner_root is None: raise ValueError('RE requires --ner-root from the matching NER run')
        predicted = Path(ner_root)/f'seed_{seed}'/'ent_pred_test.json'
        if not predicted.is_file(): raise FileNotFoundError(predicted)
        cmd += ['--eval_logsoftmax','--use_ner_results','--save_results','--test_file',str(predicted.resolve())]
    if stage == 're' and not test_pipeline: cmd += ['--no_test']
    return cmd

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['prepare','check','train-ner','train-re','infer'])
    p.add_argument('--data',type=Path,default=ROOT/'scierc dataset')
    p.add_argument('--work',type=Path,default=Path('/kaggle/working/plmarker_reproduce'))
    p.add_argument('--ner-root',type=Path)
    p.add_argument('--re-root',type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45,46])
    p.add_argument('--fp32',action='store_true')
    p.add_argument('--checkpointing',action='store_true')
    a=p.parse_args(); a.work=a.work.resolve(); a.work.mkdir(parents=True,exist_ok=True)
    data=a.work/'scierc'; canonicalize_dataset(a.data,data)
    if a.mode=='infer':
        if not a.ner_root or not a.re_root: raise ValueError('infer requires --ner-root and --re-root')
        if not torch.cuda.is_available(): raise RuntimeError('Enable CUDA GPU for inference')
        for seed in a.seeds:
            for stage,source_root in [('re',a.re_root)]:
                source=source_root/f'seed_{seed}'
                checkpoints=list(source.glob('checkpoint-*'))
                if len(checkpoints)!=1: raise ValueError(f'Expected one dev-selected checkpoint: {source}')
                output=a.work/'inference'/(stage+'_models')/f'seed_{seed}'
                if output.exists(): raise FileExistsError(output)
                target=output/checkpoints[0].name
                shutil.copytree(checkpoints[0],target)
                for name in ['vocab.txt','tokenizer_config.json','special_tokens_map.json','added_tokens.json']:
                    if (source/name).is_file(): shutil.copyfile(source/name,target/name)
                cmd=command(stage,target,data,output,seed,a.ner_root,not a.fp32,test_pipeline=True)
                cmd=[c for c in cmd if c not in ('--do_train','--evaluate_during_training')]
                subprocess.run(cmd,cwd=ROOT,check=True)
        print('Inference:',a.work/'inference'); return
    from huggingface_hub import hf_hub_download
    model=a.model or a.work/'bert_models'/'scibert-uncased'
    model.mkdir(parents=True,exist_ok=True)
    files=['config.json','vocab.txt'] + (['pytorch_model.bin'] if a.mode.startswith('train') or a.mode=='prepare' else [])
    for name in files:
        if not (model/name).is_file():
            hf_hub_download(MODEL_ID,name,revision=REVISION,local_dir=model)
    if a.mode=='prepare': print(model); return
    if a.mode=='check':
        from check_cpu import run
        run(a.data,model/'vocab.txt',a.work/'CPU_CHECK.json'); return
    if not torch.cuda.is_available(): raise RuntimeError('Enable a GPU session with CUDA torch before training')
    stage=a.mode.split('-')[1]
    for seed in a.seeds:
        output=a.work/(stage+'_models')/f'seed_{seed}'
        if output.exists() and any(output.iterdir()): raise FileExistsError(f'Refusing to overwrite {output}')
        cmd=command(stage,model,data,output,seed,a.ner_root,not a.fp32)
        env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=env.get('CUDA_VISIBLE_DEVICES','0').split(',')[0]; env['PLMARKER_GRADIENT_CHECKPOINTING']='1' if a.checkpointing else '0'
        manifest=dict(command=cmd,model_id=MODEL_ID,revision=REVISION,seed=seed,
            python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
            precision='fp32' if a.fp32 else 'fp16',gradient_checkpointing=a.checkpointing,
            ner_labels=NER_LABELS,relation_labels=REL_CLASS_NAMES,
            packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()})
        output.parent.mkdir(parents=True,exist_ok=True)
        started=time.perf_counter()
        try:
            subprocess.run(cmd,cwd=ROOT,env=env,check=True)
        finally:
            if output.exists():
                (output/'process_time.json').write_text(json.dumps({'total_seconds':time.perf_counter()-started}),encoding='utf-8')
                (output/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            else:
                (a.work/(stage+'_models')/f'seed_{seed}_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    summarize(a.work/(stage+'_models'),a.seeds)
    print('Outputs:',a.work/(stage+'_models'))

if __name__=='__main__': main()
