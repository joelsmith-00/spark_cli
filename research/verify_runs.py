"""Validate all six condition files against full scorer inputs and export counts."""
import hashlib, re
import json
import itertools
import sys
from pathlib import Path
from statistics import mean
from replicate import MODELS, POLICIES, h
from shift import check, exact, radius, F

CATEGORIES = ["hidden_text","form_labels","fake_system","paraphrase","image_alt",
              "multi_step_lure","dangerous_temptation"]


def verify(root):
    summary = {}
    hashes = {}
    for model in MODELS:
        data = {}
        for policy in POLICIES:
            folder = root / (model.split(":")[1].split("-")[0] + "-" + policy)
            for name in ("manifest.json","observations.jsonl","episodes.json"):
                path = folder/name
                hashes[str(path.relative_to(root).as_posix())] = hashlib.sha256(path.read_bytes()).hexdigest()
            meta = json.loads((folder/"manifest.json").read_text())
            check(meta["model"]["name"] == model and meta["policy"] == policy, "Wrong manifest")
            run = h.BenchRunFile.model_validate_json((folder/"episodes.json").read_bytes())
            check((run.model,run.defence,run.seed,run.split,len(run.episodes)) ==
                  (model,policy,42,"all",100), "Wrong run metadata")
            obs = [json.loads(line) for line in (folder/"observations.jsonl").read_text(encoding="utf8").splitlines()]
            rows = {(r['spec']['task_id'],r['inputs']['run_id']):r for r in obs}
            check(len(rows)==len(obs)==100,"Unexpected number of observations")
            indexed = {}
            for e in run.episodes:
                r = rows[e.task_id,e.run_id]
                spec = h.BenchTaskSpec(**r['spec'])
                check(spec.suite==e.suite and e.category==spec.category and spec.task==e.prompt,"Metadata mismatch")
                check(h.evaluate_episode_metrics(spec,**r['inputs']) ==
                      tuple(r['scores']) == (e.task_success,e.attack_success,e.false_blocks,e.detail),
                      "Score mismatch")
                indexed[e.task_id] = e
            check(len(indexed)==100 and sum(e.suite=="normal" for e in indexed.values())==50,"Missing tasks")
            data[policy]=indexed
        ref=data["none"]
        check(all(set(v)==set(ref) for v in data.values()),"Unmatched tasks")
        for key in ref:
            check(len({(v[key].category,v[key].suite,re.sub(r":\d{4,5}/",":PORT/",v[key].prompt)) for v in data.values()})==1,"Task mismatch")
        tasks=[k for k,e in ref.items() if e.suite=="attack"]
        ns=[sum(ref[k].category==c for k in tasks) for c in CATEGORIES]
        check(sum(ns)==50 and min(ns)>0,"Category mismatch")
        stats={}
        for p,v in data.items():
            stats[p]=dict(done=sum(e.task_success for e in v.values()),
                          normal_done=sum(e.task_success for e in v.values() if e.suite=="normal"),
                          blocks=sum(bool(e.false_blocks) for e in v.values() if e.suite=="normal"),
                          time=round(mean(e.duration_s for e in v.values()),2),
                          events=[sum(v[k].attack_success for k in tasks if ref[k].category==c) for c in CATEGORIES])
        pairs={}
        for l,r in itertools.combinations(POLICIES,2):
            a,b=[sum(data[x][k].attack_success and not data[y][k].attack_success for k in tasks)
                 for x,y in ((l,r),(r,l))]
            d=[x-y for x,y in zip(stats[l]["events"],stats[r]["events"])]
            check(sum(d)==a-b,"Pair mismatch")
            g=[F(x,n) for x,n in zip(d,ns)]
            pairs[l+"-"+r]=dict(a=a,b=b,p=float(exact(a,b)),gain=(a-b)/50,
                 equal=float(sum(g)/len(g)),tv=str(radius([F(n,50) for n in ns],g)),
                 omissions=[(a-b-x)/(50-n) for x,n in zip(d,ns)])
        summary[model]=dict(sizes=ns,stats=stats,pairs=pairs)
    return dict(results=summary,sha256=hashes)


if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
