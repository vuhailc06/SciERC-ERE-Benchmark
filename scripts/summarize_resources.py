"""Read run timers and count shapes without loading weights. Times retain their original scope."""
import csv
import io
import json
import math
import pickle
import re
import statistics
import zipfile
from collections import OrderedDict, defaultdict
from datetime import datetime

from common import ROOT, read_docs


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tensor_shape(storage, offset, shape, stride, *metadata):
    return shape


class ShapeReader(pickle.Unpickler):
    def find_class(self, module, name):
        return {("collections", "OrderedDict"): OrderedDict,
                ("torch", "FloatStorage"): object,
                ("torch._utils", "_rebuild_tensor_v2"): tensor_shape}[module, name]

    def persistent_load(self, pid):
        return None


def pl_size(directory):
    path, = directory.glob("checkpoint-*/pytorch_model.bin")
    with zipfile.ZipFile(path) as archive:
        member, = (n for n in archive.namelist() if n.endswith("/data.pkl"))
        shapes = ShapeReader(io.BytesIO(archive.read(member))).load()
    return sum(math.prod(s) for key,s in shapes.items()
               if key.split(".")[-1] not in {"position_ids","token_type_ids"})


def single_time(path, function, test):
    records = read_docs(path)
    row, = (r for r in records if r["status"]=="passed" and r["function"]==function and r["do_test"]==test)
    return row["seconds"]


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    tables = ROOT/"analysis/tables"
    tables.mkdir(parents=True,exist_ok=True)
    test_sentences = sum(len(d["sentences"]) for d in read_docs(ROOT/"dataset/scierc/test.json"))
    runs = []

    def add(model,seed,stage,activity,seconds,path,scope,parameters=None,device="RTX PRO 6000"):
        runs.append(dict(model=model,seed=seed,stage=stage,activity=activity,seconds=seconds,
                         sentences_per_sec=test_sentences/seconds if activity=="test" else None,
                         parameters=parameters,hardware=device,scope=scope,source=str(path.relative_to(ROOT))))

    for seed in range(5):
        path=ROOT/f"outputs/pure_5seeds_outputs/pure_handoff_seed{seed}/seed_{seed}/run_info.txt"
        info=path.read_text(encoding="utf-8")
        times=json.loads(re.search(r"Timings \(seconds\): (.*)",info)[1])
        n,r=map(int,re.search(r"Params NER: (\d+) \| Params RE: (\d+)",info).groups())
        add("PURE",seed,"NER","training",times["ner_train_dev_s"],path,"process incl. dev and I/O",n)
        add("PURE",seed,"RE","training",times["re_train_test_e2e_s"],path,"process incl. dev, test and I/O",r)
        add("PURE",seed,"NER","test",times["ner_eval_test_s"],path,"separate NER process incl. startup and I/O")
    hg_counts={(r["stage"],r["seed"]):r["parameters"]
               for r in read(ROOT/"analysis/audits/hgere_parameters.json")["runs"]}
    for seed in range(42,47):
        pl=ROOT/"outputs/plmarker_5seeds42_46_outputs/plmarker_seeds42_46"
        for stage in ["ner","re"]:
            model=pl/f"{stage}_models/seed_{seed}"
            path=model/"timings.jsonl"
            add("PL-Marker",seed,stage.upper(),"training",single_time(path,"train",False),path,
                "train() incl. dev and checkpointing",pl_size(model))
            if stage=="re":
                path=pl/f"inference/re_models/seed_{seed}/timings.jsonl"
            add("PL-Marker",seed,stage.upper(),"test",single_time(path,"evaluate",True),path,
                "test evaluate() incl. evaluation and postprocessing")
        hg=ROOT/"outputs/hgere_5seeds_outputs"
        for stage,folder in [("pruner",hg/"pruner/scierc"),("joint",hg/"scierc_scibert")]:
            run=folder/f"seed_{seed}"
            path,=run.glob("all_*.log")
            lines=path.read_text(encoding="utf-8").splitlines()
            start=next(l for l in lines if "Running training" in l)
            end=next(l for l in lines if re.search(r"global_step = \d+, average loss",l))
            def timestamp(line):
                return datetime.strptime(line[:23],"%Y-%m-%d %H:%M:%S,%f")
            add("HGERE",seed,stage,"training",(timestamp(end)-timestamp(start)).total_seconds(),
                path,"start to training summary incl. dev",hg_counts[stage,seed])
            path=run/"console.log"
            log=path.read_text(encoding="utf-8")
            suffix=re.split(r"Evaluate on [^\n]*\b(?:test|ent_pred_test)\.json",log)[-1]
            assert len(suffix)<len(log)
            secs,=re.findall(r"Evaluation done in total ([\d.]+) secs",suffix)
            add("HGERE",seed,stage,"test",float(secs),path,"logged test evaluation loop, excludes input preparation")
        path=ROOT/f"outputs/traditional_5seeds_outputs/seed_{seed}/results.json"
        results=read(path)
        ts,ps=results["timings"],results["parameters"]
        hardware="AMD64 Family 25 Model 117, CPU (2 threads)"
        add("Traditional",seed,"grid","training",ts["development_and_training_total_seconds"],path,
            "total development, preprocessing, fitting and dev selection",sum(ps.values()),hardware)
        for stage in ["ner","re"]:
            add("Traditional",seed,stage.upper(),"fit",ts[f"{stage}_fit_seconds"],path,
                "solver fits across grid",ps[stage],hardware)
            add("Traditional",seed,stage.upper(),"test",ts[f"test_{stage}_seconds"],path,
                "saved pipeline stage timer",None,hardware)
    save(tables/"resources_per_seed.csv",runs)
    by=defaultdict(list)
    for row in runs:
        by[row["model"],row["stage"],row["activity"]].append(row)
    summaries=[]
    for (model,stage,activity),group in by.items():
        row=dict(model=model,stage=stage,activity=activity,n=len(group),scope=group[0]["scope"])
        for name in ["seconds","sentences_per_sec","parameters"]:
            vals=[r[name] for r in group if r[name] is not None]
            row[name+"_mean"]=statistics.mean(vals) if vals else None
            row[name+"_sd"]=statistics.stdev(vals) if len(vals)>1 else None
        summaries.append(row)
    save(tables/"resources_summary.csv",summaries)
    print(f"{len(runs)} receipts, {len(summaries)} summaries")


if __name__=="__main__":
    main()
