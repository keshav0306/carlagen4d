"""One prompt, one arm, one process (the agents hold per-run state on the instance)."""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import arms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["A", "B", "C"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-iterations", type=int, default=30)
    ap.add_argument("--time-budget", type=float, default=arms.TIME_BUDGET_S)
    a = ap.parse_args()
    cls = {"A": arms.RefAgent, "B": arms.RawXodrAgent, "C": arms.NoLoopAgent}[a.arm]
    agent = cls(out_dir=a.out, max_iterations=a.max_iterations, time_budget=a.time_budget)
    res = agent.design(a.prompt)
    # arm C is a LayoutAgent subclass and writes result.json itself without the arm tag
    import json
    p = os.path.join(a.out, "result.json")
    if os.path.isfile(p):
        d = json.load(open(p)); d.setdefault("arm", cls.ARM)
        json.dump(d, open(p, "w"), indent=1)
    print("finished:", res.get("finished"), "runs:", res.get("runs"))


if __name__ == "__main__":
    main()
