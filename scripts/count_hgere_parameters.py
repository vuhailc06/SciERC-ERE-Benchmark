"""Instantiate the two saved architectures on PyTorch's meta device. No checkpoint or forward pass."""
import ast
import hashlib
import importlib
import json
import re
import sys
import types
from pathlib import Path

import torch

from common import ROOT


def main():
    # Load only the modeling portion of the bundled fork. Its top-level __init__
    # eagerly imports legacy tokenizers unrelated to model construction.
    source = ROOT / "methods/HGERE-reproduce/transformers/src/transformers"
    package = types.ModuleType("hgere_local_fork")
    package.__path__ = [str(source)]
    package.__version__ = "2.5.1"
    sys.modules[package.__name__] = package
    bert = importlib.import_module("hgere_local_fork.modeling_bert")
    rows = []
    outputs = ROOT / "outputs/hgere_5seeds_outputs"
    for stage, folder, cls in [
        ("pruner", outputs / "pruner/scierc", bert.BertForSpanMarkerNerPruner),
        ("joint", outputs / "scierc_scibert", bert.BertForHyperGNN),
    ]:
        for seed in range(42, 47):
            run = folder / f"seed_{seed}"
            logpath, = run.glob("all_*.log")
            with logpath.open(encoding="utf-8") as stream:
                prefix = stream.read(8192)
            config_dict, _ = json.JSONDecoder().raw_decode(prefix.split("Model config BertConfig ", 1)[1])
            # Saved repr contains device(type='cuda'); its value has no bearing on shapes.
            args_path = run / "training_args.txt"
            args = types.SimpleNamespace(**ast.literal_eval(
                re.sub(r"device\(type='cuda'\)", "'cuda'", args_path.read_text(encoding="utf-8"))))
            cfg = bert.BertConfig.from_dict(config_dict)
            cfg.num_labels = config_dict["num_labels"]
            cfg.max_seq_length, cfg.alpha = args.max_seq_length, args.alpha
            if stage == "joint":
                assert args.model_type == "hyper" and cfg.num_labels == 13
                cfg.num_ner_labels = 7
            else:
                assert args.model_type == "bertspanmarkerpruner"
                cfg.onedropout, cfg.use_full_layer = args.onedropout, args.use_full_layer
            with torch.device("meta"):
                model = cls(cfg, args=args)
            groups = {name: sum(p.numel() for p in part.parameters())
                      for name, part in model.named_children()}
            total = sum(p.numel() for p in model.parameters())
            assert total == sum(groups.values())
            rows.append(dict(stage=stage, seed=seed, parameters=total, modules=groups,
                             args=str(args_path.relative_to(ROOT)), config=str(logpath.relative_to(ROOT))))
    output = ROOT / "analysis/audits/hgere_parameters.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(torch=torch.__version__, method="source constructors, meta device",
        source_hashes={n: hashlib.sha256((source/n).read_bytes()).hexdigest()
                       for n in ["modeling_bert.py","modules.py"]}, runs=rows), indent=2), encoding="utf-8")
    print([(r["stage"], r["parameters"]) for r in rows if r["seed"] == 42])


if __name__ == "__main__":
    main()
