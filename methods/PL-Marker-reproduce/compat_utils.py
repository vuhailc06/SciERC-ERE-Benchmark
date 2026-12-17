"""Timing only; the decorated author functions retain their return values."""
from functools import wraps
from pathlib import Path
import json
import time
import torch

def timed(function):
    @wraps(function)
    def wrapped(args, *positional, **keywords):
        path = Path(args.output_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / 'arguments.json').write_text(json.dumps(vars(args), default=str, indent=2), encoding='utf-8')
        if args.device.type == 'cuda': torch.cuda.synchronize()
        start = time.perf_counter()
        status = 'failed'
        try:
            result = function(args, *positional, **keywords)
            status = 'passed'
            return result
        finally:
            if args.device.type == 'cuda': torch.cuda.synchronize()
            record = dict(function=function.__name__, seconds=time.perf_counter()-start,
                          status=status, do_test=keywords.get('do_test',False), prefix=keywords.get('prefix',''))
            with (path / 'timings.jsonl').open('a', encoding='utf-8') as file:
                file.write(json.dumps(record)+'\n')
    return wrapped
