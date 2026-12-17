"""Count analytical RE encoder inputs from saved PURE NER; does not run models."""
import csv
import math
import statistics
from common import ROOT, read_docs


def main():
    rows = []
    group_size = 16  # PL-Marker reproduction configuration, not a timed benchmark.
    for seed in range(5):
        path = ROOT / f'outputs/pure_5seeds_outputs/pure_handoff_seed{seed}/seed_{seed}/ent_pred_test.json'
        counts = [len(s) for d in read_docs(path) for s in d['predicted_ner']]
        pairs = sum(m * (m - 1) for m in counts)
        groups = sum(m * math.ceil((m - 1) / group_size) for m in counts if m > 1)
        # run_re.py can include self-pairs as objects and discard them at decoding.
        with_self = sum(m * math.ceil(m / group_size) for m in counts)
        rows.append(dict(seed=seed, sentences=len(counts), entities=sum(counts),
                         max_entities_per_sentence=max(counts), directed_nonself_pairs=pairs,
                         group_size=group_size, groups_excluding_self=groups,
                         groups_including_self=with_self,
                         encoder_input_ratio_excluding_self=pairs / groups,
                         encoder_input_ratio_including_self=pairs / with_self,
                         scope='analytical counts before tokenizer/truncation filtering; not measured forward calls'))
    target = ROOT / 'analysis/tables/re_packing_analytical_counts.csv'
    with target.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print('Means:', {k:statistics.mean(r[k] for r in rows) for k in [
        'directed_nonself_pairs', 'groups_excluding_self', 'groups_including_self',
        'encoder_input_ratio_excluding_self', 'encoder_input_ratio_including_self']})


if __name__ == '__main__':
    main()
