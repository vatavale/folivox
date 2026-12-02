#!/usr/bin/env python3
"""Top functions of a py-spy speedscope profile, self and inclusive time (perf-observe, 2026-12-01).

    python3 speedscope_top.py PROFILE.speedscope.json [N]

bench_pipeline.py --profile writes the profile (py-spy record --format speedscope). For each profiled thread with 10 or
more samples it prints the N (default 15) functions with the most self time and the most inclusive time, as a share of
the thread's samples.
"""
import json, sys, collections
if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    print(__doc__.strip())
    sys.exit(0 if sys.argv[1:] else 2)
d = json.load(open(sys.argv[1]))
frames = d["shared"]["frames"]
for prof in d["profiles"]:
    name = prof.get("name", "")
    samples, weights = prof.get("samples", []), prof.get("weights", [])
    total = sum(weights) or 1
    if len(samples) < 10: continue
    selfc, incl = collections.Counter(), collections.Counter()
    for st, w in zip(samples, weights):
        if not st: continue
        f = frames[st[-1]]; selfc[f"{f['name']} ({f.get('file','').split('/')[-1]}:{f.get('line','')})"] += w
        for i in set(st):
            g = frames[i]; incl[f"{g['name']} ({g.get('file','').split('/')[-1]})"] += w
    print(f"== {name}: {total} samples")
    print("  self:")
    for k, v in selfc.most_common(int(sys.argv[2]) if len(sys.argv) > 2 else 15): print(f"   {v/total*100:5.1f}%  {k}")
    print("  inclusive:")
    for k, v in incl.most_common(int(sys.argv[2]) if len(sys.argv) > 2 else 15): print(f"   {v/total*100:5.1f}%  {k}")
