"""Package validated test predictions for the offline sentence explorer."""
import json
from pathlib import Path

from common import ROOT, load_runs, read_docs, validate


def local_entities(rows, offset):
    return [[a - offset, b - offset, label] for a, b, label in rows]


def local_relations(rows, offset):
    return [[a - offset, b - offset, c - offset, d - offset, label]
            for a, b, c, d, label in rows]


def main():
    gold = read_docs(ROOT / 'dataset/scierc/test.json')
    pruner = ROOT / 'outputs/hgere_5seeds_outputs/pruner/scierc/seed_46'
    candidates = {d['doc_key']: d for d in read_docs(pruner / 'ent_pred_test.json')}
    raw = {d['doc_key']: d for d in read_docs(pruner / 'ent_pred_test_overlap.json')}
    sentences = []
    for doc in gold:
        offset = 0
        key = doc['doc_key']
        assert candidates[key]['sentences'] == raw[key]['sentences'] == doc['sentences']
        for index, tokens in enumerate(doc['sentences']):
            boundaries = [row[:2] for row in local_entities(candidates[key]['predicted_ner'][index], offset)]
            assert len(set(map(tuple, boundaries))) == len(boundaries)
            assert all(0 <= a <= b < len(tokens) for a, b in boundaries)
            sentences.append(dict(document=key, number=index + 1, offset=offset, tokens=tokens,
                                  gold=[local_entities(doc['ner'][index], offset),
                                        local_relations(doc['relations'][index], offset)],
                                  retained=boundaries, before_filter=len(raw[key]['predicted_ner'][index]), runs={}))
            offset += len(tokens)

    for method, seed, docs, _ in load_runs():
        cursor = 0
        for doc in validate(gold, docs):
            for i, (entities, relations) in enumerate(zip(doc['predicted_ner'], doc['predicted_rel'])):
                sent = sentences[cursor]
                assert (doc['doc_key'], i + 1) == (sent['document'], sent['number'])
                sent['runs'].setdefault(method, {})[seed] = [
                    local_entities(entities, sent['offset']), local_relations(relations, sent['offset'])]
                cursor += 1
        assert cursor == len(sentences)
    assert all(len(s['runs']) == 4 and all(len(seeds) == 5 for seeds in s['runs'].values()) for s in sentences)
    assert sum(len(s['retained']) for s in sentences) == 4392
    out = ROOT / 'demo/data.js'
    payload = json.dumps(sentences, ensure_ascii=False, separators=(',', ':'))
    temp = out.with_suffix('.tmp')
    temp.write_text('window.SCIERC = ' + payload + ';\n', encoding='utf-8')
    temp.replace(out)
    print(f'{len(gold)} documents, {len(sentences)} sentences, 20 runs, {out.stat().st_size:,} bytes: {out}')


if __name__ == '__main__':
    main()
