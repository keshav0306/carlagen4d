import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import arms  # noqa
from arm_d import SumoApiAgent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="D", choices=["D"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-iterations", type=int, default=30)
    ap.add_argument("--time-budget", type=float, default=arms.TIME_BUDGET_S)
    a = ap.parse_args()
    agent = SumoApiAgent(out_dir=a.out, max_iterations=a.max_iterations, time_budget=a.time_budget)
    res = agent.design(a.prompt)
    p = os.path.join(a.out, "result.json")
    if os.path.isfile(p):
        d = json.load(open(p)); d.setdefault("arm", SumoApiAgent.ARM)
        json.dump(d, open(p, "w"), indent=1)
    print("finished:", res.get("finished"), "runs:", res.get("runs"))


if __name__ == "__main__":
    main()
