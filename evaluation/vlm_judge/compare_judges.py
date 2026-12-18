"""Compare the Claude and OpenAI judges on the same prompts, for the cross-provider check.

The question is not "do the two judges give the same score" but "does the
ranking of methods survive a judge from a different vendor". So this reports each judge's
per-method means restricted to the SAME prompt subset, the resulting rank order, and the
agreement between the two judges on individual judgements.
"""
import json, os, sys, collections, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
AXES = [("prompt_adherence", "adherence"), ("topology_correctness", "topology"),
        ("geometric_plausibility", "geometry"), ("image_file_consistency", "img/file"),
        ("elevation_correctness", "elevation")]


def load(path):
    recs = json.load(open(path))
    out = {}
    for r in recs:
        sc = r.get("scores") or {}
        if "parse_error" in sc or "error" in sc:
            continue
        out[(r["prompt_id"], r["method"])] = sc
    return out


def mean_by_method(d, key, keys):
    acc = collections.defaultdict(list)
    for (pid, m) in keys:
        v = d.get((pid, m), {}).get(key)
        if isinstance(v, (int, float)):
            acc[m].append(float(v))
    return {m: (st.mean(v) if v else None) for m, v in acc.items()}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("claude_results", help="main judge results (judge.py output)")
    ap.add_argument("openai_results", help="second-provider judge results (judge_openai.py output)")
    a = ap.parse_args()
    claude = load(a.claude_results)
    gpt = load(a.openai_results)
    shared = sorted(set(claude) & set(gpt))          # only cells both judges scored
    methods = sorted({m for _, m in shared})
    print(f"judgements scored by BOTH judges: {len(shared)}  "
          f"({len({p for p, _ in shared})} prompts x {len(methods)} methods)\n")

    for key, label in AXES:
        c = mean_by_method(claude, key, shared)
        g = mean_by_method(gpt, key, shared)
        if not any(v is not None for v in c.values()):
            continue
        print(f"--- {label} ---")
        print(f"   {'method':<17}{'judge A':>15}{'judge B':>14}")
        for m in methods:
            cv, gv = c.get(m), g.get(m)
            print(f"   {m:<17}{(f'{cv:.3f}' if cv is not None else '  n/a'):>15}"
                  f"{(f'{gv:.3f}' if gv is not None else '  n/a'):>14}")
        rank = lambda d: [m for m in sorted([x for x in methods if d.get(x) is not None],
                                            key=lambda x: -d[x])]
        rc, rg = rank(c), rank(g)
        print(f"   rank claude: {' > '.join(rc)}")
        print(f"   rank gpt   : {' > '.join(rg)}")
        print(f"   ORDERING {'HOLDS' if rc == rg else 'DIFFERS'};"
              f" top-1 {'same' if rc and rg and rc[0]==rg[0] else 'different'}\n")

    # per-judgement agreement on the main axis
    pairs = [(claude[k].get("prompt_adherence"), gpt[k].get("prompt_adherence"))
             for k in shared
             if isinstance(claude[k].get("prompt_adherence"), (int, float))
             and isinstance(gpt[k].get("prompt_adherence"), (int, float))]
    if pairs:
        diffs = [abs(a - b) for a, b in pairs]
        exact = sum(1 for d in diffs if d == 0) / len(diffs)
        within1 = sum(1 for d in diffs if d <= 1) / len(diffs)
        print(f"per-judgement agreement on adherence over {len(pairs)} cells: "
              f"exact {exact:.0%}, within 1 point {within1:.0%}, mean |diff| {st.mean(diffs):.2f}")


if __name__ == "__main__":
    main()
