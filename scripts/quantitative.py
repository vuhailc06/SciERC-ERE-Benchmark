"""Rebuild SciERC corpus, candidate and label/slice tables from saved files.

Run with Python 3.10+ from any directory. All offsets are document-level and
inclusive. Rel/Rel+ keys and metric denominators come from the common scorer.
"""
import csv
import itertools
import math
import statistics
from collections import Counter, defaultdict

from common import ROOT, SYMMETRIC, entities, load_runs, prf, read_docs, relations, score, validate


TABLES = ROOT / "analysis/tables"
PRUNERS = ROOT / "outputs/hgere_5seeds_outputs/pruner/scierc"
MODELS = ("Traditional", "PURE", "PL-Marker", "HGERE")
SPLITS = ("train", "dev", "test")
LIMIT = {"Traditional": 13, "PURE": 8, "PL-Marker": 8, "HGERE": 12}


def write(name, rows):
    with (TABLES / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def pct(n, d):
    return 100 * n / d if d else 0.


def span_count(length, limit):
    w = min(length, limit)
    return w * length - w * (w - 1) // 2


def overlap(u, v):
    return max(u[0], v[0]) <= min(u[1], v[1])


def gap(u, v):
    a, b = sorted((u[:2], v[:2]))
    return max(0, b[0] - a[1] - 1)


def length_bin(n):
    return "1" if n == 1 else "2" if n == 2 else "3-4" if n <= 4 else "5-8" if n <= 8 else "9+"


def gap_bin(n):
    return "0" if n == 0 else "1-3" if n <= 3 else "4-10" if n <= 10 else "11+"


def sent_bin(n):
    return "0-15" if n <= 15 else "16-30" if n <= 30 else "31+"


def index_sentences(docs):
    sents = {}
    for doc in docs:
        offset = 0
        for si, words in enumerate(doc["sentences"]):
            sents[(doc["doc_key"], si)] = words, offset
            offset += len(words)
    return sents


def surface(sents, key, a, b):
    words, offset = sents[key]
    return " ".join(words[a - offset:b - offset + 1]).casefold()


def by_sentence(events):
    result = defaultdict(set)
    for doc, si, *rest in events:
        result[(doc, si)].add(tuple(rest))
    return result


def degree_info(rels):
    degree, subj, obj = Counter(), Counter(), Counter()
    for u, v, label in rels:
        degree.update((u, v))
        if label not in SYMMETRIC:
            subj[u] += 1
            obj[v] += 1
    return degree, subj, obj


def gold_motifs(u, v, label, degree, subj, obj):
    yield "incident_other_relation", "yes" if degree[u] > 1 or degree[v] > 1 else "no"
    if label not in SYMMETRIC:
        yield "shared_subject_directed_only", "yes" if subj[u] > 1 else "no"
        yield "shared_object_directed_only", "yes" if obj[v] > 1 else "no"


def read_pruner(gold, split, seed, raw=False):
    suffix = "_overlap" if raw else ""
    path = PRUNERS / f"seed_{seed}" / f"ent_pred_{split}{suffix}.json"
    docs = read_docs(path)
    assert len(docs) == len(gold)
    result = {}
    for p, g in zip(docs, gold, strict=True):
        for k in ("doc_key", "sentences", "ner", "relations"):
            assert p[k] == g[k], (path, k)
        for si, spans in enumerate(p["predicted_ner"]):
            boundaries = {(a,b) for a,b,_ in spans}
            assert len(boundaries) == len(spans)
            result[g["doc_key"], si] = boundaries
    return result


def eda(datasets, train_vocab):
    summaries, dimensions, densities = [], [], []
    for split, docs in datasets.items():
        ss = index_sentences(docs)
        ent = by_sentence(entities(docs, "ner"))
        rel = by_sentence(relations(docs, "relations", "ner"))
        labels, counts = Counter(), Counter()
        lengths = defaultdict(list)
        for key, (tokens, offset) in ss.items():
            ents, rels = ent[key], rel[key]
            boundaries = {(a,b):t for a,b,t in ents}
            assert all(offset <= a <= b < offset + len(tokens) for a,b in boundaries)
            counts["duplicate_boundary_types"] += len(ents) - len(boundaries)
            inter = set()
            for (a,b),(c,d) in itertools.combinations(sorted(boundaries),2):
                if c <= b:
                    inter.update(((a,b),(c,d)))
                    counts["nested_pairs" if d <= b or a == c else "crossing_pairs"] += 1
            degree, subj, obj = degree_info(rels)
            for a,b,t in ents:
                w = b-a+1
                labels["entity_label",t] += 1
                labels["entity_width",str(w)] += 1
                labels["entity_width_by_type",f"{w}|{t}"] += 1
                labels["surface_occurrences_gold_train",str(train_vocab[surface(ss,key,a,b)])] += 1
                labels["entity_incident_relations",str(degree[(a,b)])] += 1
                counts["unseen_entities"] += train_vocab[surface(ss,key,a,b)] == 0
                counts["overlap_entities"] += (a,b) in inter
                for cap in (8,12,13):
                    counts[f"entity_gt{cap}"] += w > cap
            for u,v,label in rels:
                assert u in boundaries and v in boundaries and u != v
                labels["relation_label",label] += 1
                ts = (boundaries[u],boundaries[v])
                if label in SYMMETRIC:
                    ts = sorted(ts)
                labels["relation_type_pair",f"{label}|{ts[0]}|{ts[1]}"] += 1
                labels["relation_token_gap",gap_bin(gap(u,v))] += 1
                labels["relation_gap_by_label",f"{gap_bin(gap(u,v))}|{label}"] += 1
                left,right = sorted((u,v))
                between = sum(left[1] < a <= b < right[0] for a,b in boundaries)
                labels["intervening_entities",str(between)] += 1
                for family,value in gold_motifs(u,v,label,degree,subj,obj):
                    labels[family,value] += 1
                counts["symmetric_relations"] += label in SYMMETRIC
                counts["relations_touching_overlap"] += u in inter or v in inter
                for cap in (8,12,13):
                    counts[f"relation_outside_L{cap}"] += max(u[1]-u[0]+1,v[1]-v[0]+1) > cap
            for field,value in (("tokens",len(tokens)),("entities",len(ents)),("relations",len(rels))):
                lengths[field].append(value)
        for field,values in lengths.items():
            vs = sorted(values)
            densities.append(dict(split=split,field=field,mean=statistics.mean(vs),
                median=statistics.median(vs),p95_nearest_rank=vs[math.ceil(.95*len(vs))-1],
                max=max(vs),zero_sentences=vs.count(0)))
        raw_ent = sum(len(s) for d in docs for s in d["ner"])
        raw_rel = sum(len(s) for d in docs for s in d["relations"])
        summaries.append(dict(split=split,documents=len(docs),sentences=len(ss),tokens=sum(lengths["tokens"]),
            entities=sum(lengths["entities"]),relations=sum(lengths["relations"]),
            duplicate_entities=raw_ent-sum(lengths["entities"]),duplicate_relations=raw_rel-sum(lengths["relations"]),
            **{k:counts[k] for k in ("nested_pairs","crossing_pairs","duplicate_boundary_types",
             "overlap_entities","relations_touching_overlap","unseen_entities","symmetric_relations",
             "entity_gt8","entity_gt12","entity_gt13","relation_outside_L8","relation_outside_L12","relation_outside_L13")}))
        totals = Counter()
        for (family,_),n in labels.items():
            totals[family] += n
        for (family,value),n in sorted(labels.items()):
            dimensions.append(dict(split=split,dimension=family,value=value,count=n,
                denominator=totals[family],percent=pct(n,totals[family])))
    write("eda_splits", summaries)
    write("eda_distributions", dimensions)
    write("eda_sentence_density", densities)
    return summaries


def aggregate(rows, keys, metrics):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    result = []
    for key, group in sorted(groups.items()):
        row = dict(zip(keys,key),runs=len(group))
        for k in metrics:
            vals = [r[k] for r in group]
            row[k+"_mean"] = statistics.mean(vals)
            row[k+"_sd"] = statistics.stdev(vals) if len(vals)>1 else ""
        result.append(row)
    return result


def measure_slices(model, seed, gold, pred, ss, vocab):
    rows,recall_rows = [],[]
    all_scores = score(gold,pred)
    ge, gr = by_sentence(entities(gold,"ner")), by_sentence(relations(gold,"relations","ner"))
    for task,gs,ps in (
        ("NER",entities(gold,"ner"),entities(pred,"predicted_ner")),
        ("Rel",relations(gold,"relations","ner"),relations(pred,"predicted_rel","predicted_ner")),
        ("Rel+",relations(gold,"relations","ner",True),relations(pred,"predicted_rel","predicted_ner",True))):
        if task == "NER":
            def dimensions(e):
                a,b = e[2:4]
                yield "width", length_bin(b-a+1)
                yield "surface_seen_gold_train","seen" if vocab[surface(ss,e[:2],a,b)] else "unseen"
        else:
            def dimensions(e):
                yield "gap",gap_bin(gap(e[2],e[3]))
                yield "symmetry","symmetric" if e[-1] in SYMMETRIC else "asymmetric"
        gsets, psets = defaultdict(set), defaultdict(set)
        for events, idx in ((gs,gsets),(ps,psets)):
            for e in events:
                idx["label",e[-1]].add(e)
                idx["sentence_length",sent_bin(len(ss[e[:2]][0]))].add(e)
                k = len(ge[e[:2]])
                idx["sentence_gold_entities","0-2" if k<=2 else "3-5" if k<=5 else "6+"].add(e)
                for group in dimensions(e):
                    idx[group].add(e)
        for group,val in sorted(gsets.keys() | psets.keys()):
            m = prf(gsets[group,val],psets[group,val])
            rows.append(dict(model=model,seed=seed,task=task,dimension=group,value=val,**m))
        label_rows = [r for r in rows if r["task"]==task and r["dimension"]=="label"]
        for field in ("TP","pred","gold"):
            assert sum(r[field] for r in label_rows)==all_scores[task][field]

        # These attributes exist only for gold objects. Computing P/F1 in these
        # bins would require assigning a gold graph role to spurious predictions.
        groups = defaultdict(set)
        for key in ss:
            degree,subj,obj = degree_info(gr[key])
            spans = [(a,b) for a,b,_ in ge[key]]
            if task == "NER":
                for a,b,t in ge[key]:
                    group = "yes" if any(s!=(a,b) and overlap((a,b),s) for s in spans) else "no"
                    groups["overlap_another_gold",group].add((*key,a,b,t))
                    groups["relation_bearing","yes" if degree[a,b] else "no"].add((*key,a,b,t))
            else:
                ts = {(a,b):t for a,b,t in ge[key]}
                for u,v,label in gr[key]:
                    x,y = (*u,ts[u]),(*v,ts[v])
                    e = (*key,x,y,label) if task=="Rel+" else (*key,u,v,label)
                    assert e in gs
                    for group in gold_motifs(u,v,label,degree,subj,obj):
                        groups[group].add(e)
        for (group,val),g in sorted(groups.items()):
            tp = len(g & ps)
            recall_rows.append(dict(model=model,seed=seed,task=task,dimension=group,value=val,
                                    gold=len(g),TP=tp,R=pct(tp,len(g))))
    return rows,recall_rows


def stage_rows(model, seed, stage, split, gold, spans, typed=None):
    limit=LIMIT[model]
    ents = by_sentence(entities(gold,"ner"))
    rels = by_sentence(relations(gold,"relations","ner"))
    total = Counter()
    individual = []
    for key,(words,_) in index_sentences(gold).items():
        labels = {(a,b):t for a,b,t in ents[key]}
        boundaries = set(labels)
        eligible = {s for s in boundaries if s[1]-s[0]+1 <= limit}
        keep = spans[key]
        assert all(s[1]-s[0]+1<=limit for s in keep)
        m,k = span_count(len(words),limit),len(keep)
        hit = len(keep & boundaries)
        rel_covered = sum(u in keep and v in keep for u,v,_ in rels[key])
        typed_covered = sum(u in keep and v in keep and typed[key].get(u)==labels[u] and
                            typed[key].get(v)==labels[v] for u,v,_ in rels[key]) if typed else 0
        counts = dict(sentences=1,all_spans=m,kept=k,gold=len(boundaries),eligible_gold=len(eligible),
            retained_gold=hit,eligible_lost=len(eligible)-hit,kept_false=k-hit,
            removed_false=m-len(eligible)-(k-hit),all_directed_pairs=m*(m-1),kept_directed_pairs=k*(k-1),
            kept_unordered_pairs=k*(k-1)//2,gold_relations=len(rels[key]),relations_covered=rel_covered,
            relations_typed_covered=typed_covered,lt2_spans=int(k<2))
        total.update(counts)
        individual.append(dict(split=split,model=model,seed=seed,stage=stage,doc_key=key[0],
            sentence=key[1],**{k:v for k,v in counts.items() if k!="sentences"}))
    result=dict(split=split,model=model,seed=seed,stage=stage,max_width=limit,**total,
        boundary_precision=pct(total["retained_gold"],total["kept"]),
        boundary_recall=pct(total["retained_gold"],total["gold"]),
        eligible_recall=pct(total["retained_gold"],total["eligible_gold"]),
        relation_coverage=pct(total["relations_covered"],total["gold_relations"]),
        span_reduction=pct(total["all_spans"]-total["kept"],total["all_spans"]),
        pair_reduction=pct(total["all_directed_pairs"]-total["kept_directed_pairs"],total["all_directed_pairs"]))
    if not typed:
        result["relations_typed_covered"]=""
        for r in individual:
            r["relations_typed_covered"]=""
    return result,individual


def pairwise(opportunities, pred_relations):
    gold = read_docs(ROOT/"dataset/scierc/test.json")
    events = relations(gold,"relations","ner")
    strict = relations(gold,"relations","ner",True)
    strict_map = {(*e[:2],e[2][:2],e[3][:2],e[-1]):e for e in strict}
    rows=[]
    for a,b in itertools.combinations(MODELS,2):
        for i,j in itertools.product(sorted(opportunities[a]),sorted(opportunities[b])):
            both = opportunities[a][i] & opportunities[b][j]
            s1,s2=pred_relations[a][i],pred_relations[b][j]
            strict_both = {strict_map[e] for e in both}
            assert both <= events
            rows.append(dict(model_A=a,model_B=b,seed_A=i,seed_B=j,common_endpoint_gold=len(both),
                A_only=int(len(opportunities[a][i]-both)),B_only=int(len(opportunities[b][j]-both)),
                both_missing=len(events-(opportunities[a][i]|opportunities[b][j])),
                common_Rel_recall_A=pct(len(both & s1[0]),len(both)),common_Rel_recall_B=pct(len(both & s2[0]),len(both)),
                common_strict_recall_A=pct(len(strict_both & s1[1]),len(both)),common_strict_recall_B=pct(len(strict_both & s2[1]),len(both))))
    write("quant_common_endpoints",rows)
    # Average over the Cartesian product is descriptive. The 25 pairings share
    # runs and are not 25 independent repetitions or paired-seed observations.
    groups=defaultdict(list)
    for r in rows:
        groups[r["model_A"],r["model_B"]].append(r)
    summary=[]
    for (a,b),rs in groups.items():
        summary.append(dict(model_A=a,model_B=b,pairings=len(rs),
            **{k:statistics.mean(r[k] for r in rs) for k in list(rs[0])[4:]}))
    write("quant_common_endpoints_mean",summary)


def main():
    TABLES.mkdir(parents=True,exist_ok=True)
    datasets={s:read_docs(ROOT/f"dataset/scierc/{s}.json") for s in SPLITS}
    keys = [{d["doc_key"] for d in ds} for ds in datasets.values()]
    assert not any(a&b for a,b in itertools.combinations(keys,2))
    train = index_sentences(datasets["train"])
    vocab = Counter(surface(train,(d,s),a,b) for d,s,a,b,t in entities(datasets["train"],"ner"))
    eda(datasets,vocab)
    gold = datasets["test"]
    ss = index_sentences(gold)
    stages, sentence_stages, slices,recall_rows = [],[],[],[]
    def add_stage(*args):
        r,detail=stage_rows(*args)
        stages.append(r)
        sentence_stages.extend(detail)

    agreement=[]
    selected_by_split={s:read_pruner(ds,s,46) for s,ds in datasets.items()}
    for seed in range(42,47):
        for split,ds in datasets.items():
            filtered=read_pruner(ds,split,seed)
            add_stage("HGERE",seed,"pruner_filtered",split,ds,filtered)
            ref=selected_by_split[split]
            common=sum(len(filtered[k]&ref[k]) for k in filtered)
            union=sum(len(filtered[k]|ref[k]) for k in filtered)
            agreement.append(dict(split=split,pruner_seed=seed,reference_seed=46,common=common,
                union=union,jaccard=pct(common,union)))
            raw=read_pruner(ds,split,seed,True)
            assert all(filtered[k]<=v for k,v in raw.items())
            add_stage("HGERE",seed,"pruner_raw",split,ds,raw)
    write("quant_pruner_agreement",agreement)
    selected=selected_by_split["test"]
    opportunities,pred_events=defaultdict(dict),defaultdict(dict)
    gold_rel = relations(gold,"relations","ner")
    selected_gold={e for e in gold_rel if e[2] in selected[e[:2]] and e[3] in selected[e[:2]]}
    hgere_opps,integrity=[],[]
    for model,seed,docs,_ in load_runs():
        docs=validate(gold,docs)
        typed={}
        for d in docs:
            for si,ents in enumerate(d["predicted_ner"]):
                typed[d["doc_key"],si]={(a,b):t for a,b,t in ents}
                assert len(typed[d["doc_key"],si])==len(ents)
        kept={k:set(v) for k,v in typed.items()}
        if model=="HGERE":
            assert all(v<=selected[k] for k,v in kept.items())
        add_stage(model,seed,"final_entities","test",gold,kept,typed)
        rows,rg=measure_slices(model,seed,gold,docs,ss,vocab)
        slices.extend(rows)
        recall_rows.extend(rg)
        opp={e for e in gold_rel if e[2] in kept[e[:2]] and e[3] in kept[e[:2]]}
        opportunities[model][seed]=opp
        pred_events[model][seed]=(relations(docs,"predicted_rel","predicted_ner"),
                                  relations(docs,"predicted_rel","predicted_ner",True))
        rels=pred_events[model][seed][0]
        actual_input=selected if model=="HGERE" else kept
        assert all(e[2] in actual_input[e[:2]] and e[3] in actual_input[e[:2]] for e in rels)
        missing_final={e for e in rels if e[2] not in kept[e[:2]] or e[3] not in kept[e[:2]]}
        integrity.append(dict(model=model,seed=seed,relations_pred=len(rels),
            predictions_missing_final_entity=len(missing_final),rel_TP_missing_final_entity=len(missing_final&gold_rel)))
    for model in ("Traditional","PURE","PL-Marker"):
        for seed,opp in opportunities[model].items():
            extra=selected_gold-opp
            for hg,events in pred_events["HGERE"].items():
                strict_to_rel={(*e[:2],e[2][:2],e[3][:2],e[-1]) for e in
                    (events[1] & relations(gold,"relations","ner",True))}
                hgere_opps.append(dict(pipeline=model,pipeline_seed=seed,hgere_seed=hg,
                    extra_pruner_relations=len(extra),hgere_final_endpoint_opportunity=len(extra&opportunities["HGERE"][hg]),
                    hgere_correct_Rel=len(extra&events[0]),hgere_correct_strict=len(extra&strict_to_rel)))
    write("quant_hgere_extra_opportunities",hgere_opps)
    write("quant_pred_endpoint_integrity",integrity)
    write("quant_stages",stages)
    write("quant_stages_sentence",sentence_stages)
    final = [r for r in stages if r["stage"]=="final_entities"]
    write("quant_stages_mean",aggregate(final,("model",),list(final[0])[5:]))
    # Include an empty bin for every run, even where a bin occurs only among a
    # different seed's false positives. The scorer uses 0 for empty denominators.
    all_bins={(r["task"],r["dimension"],r["value"]) for r in slices}
    for model in MODELS:
        for seed in opportunities[model]:
            have={(r["task"],r["dimension"],r["value"]) for r in slices if r["model"]==model and r["seed"]==seed}
            for task,dimension,value in sorted(all_bins-have):
                slices.append(dict(model=model,seed=seed,task=task,dimension=dimension,value=value,
                                   **prf(set(),set())))
    write("quant_slice_per_seed",slices)
    write("quant_slice_summary",aggregate(slices,("model","task","dimension","value"),("gold","pred","TP","P","R","F1")))
    write("quant_gold_slice_per_seed",recall_rows)
    write("quant_gold_slice_summary",aggregate(recall_rows,("model","task","dimension","value"),("gold","TP","R")))
    pairwise(opportunities,pred_events)
    print(f"{len(stages)} candidate stages, {len(slices)} stratum scores, {len(recall_rows)} gold-only recall entries")


if __name__=="__main__":
    main()
