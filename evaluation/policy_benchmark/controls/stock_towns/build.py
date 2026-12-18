"""Step 2: write the chosen transplants as harness episodes (episodes/<Town>_<scenario>/) + side-by-side figures.
CHOSEN lists the placements used for the released episodes (picked from search.py's matches.json; restricted to
Town01-06 where possible). Writes jobs_stock.json (stock arm) next to this file."""
import json, os, sys, shutil, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from st_common import *
import transplant as TP
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

CHOSEN = {   # scenario -> (town, stock junction); ranked by topology, then path shape, then length
    "easy_G01_E27": ("Town03", 1221),
    "easy_G03_E03": ("Town03", 238),
    "easy_A01_E41": ("Town02", 298),
    "easy_A03_E43": ("Town03", 1696),
    "easy_S01_E48": ("Town03", 1135),
}
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "episodes"); FIG = os.path.join(HERE, "figs")
src = {name: dict(json.load(open(os.path.join(EPI, ep, "episode.json"))), name=name) for name, ep in EASY}

def best_candidate(name, town, jid):
    for c in json.load(open(os.path.join(HERE, "matches.json")))[name]:
        if c["town"] == town and c["junction"] == jid: return c
    raise KeyError((name, town, jid))

def draw_lanes(ax, m, cx, cy, R):
    for w in m.generate_waypoints(1.0):
        l = w.transform.location
        if abs(l.x - cx) < R and abs(l.y - cy) < R and w.lane_type == carla.LaneType.Driving:
            ax.plot(l.x, l.y, ",", color="0.75")

COL = ["tab:red", "tab:blue", "tab:green", "tab:purple"]
def panel(ax, m, agents, title):
    xs = [w["waypoint"]["x"] for a in agents for w in a["trajectory"]]
    ys = [w["waypoint"]["y"] for a in agents for w in a["trajectory"]]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    R = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + 25
    draw_lanes(ax, m, cx, cy, R)
    for i, a in enumerate(agents):
        p = [(w["waypoint"]["x"], w["waypoint"]["y"]) for w in a["trajectory"]]
        ax.plot(*zip(*p), "-", color=COL[i % 4], lw=2, label=("ego" if a["is_ego"] else a["type"]))
        ax.plot(*p[0], "o", color=COL[i % 4]); ax.annotate("", p[-1], p[-2], arrowprops=dict(arrowstyle="->", color=COL[i % 4]))
    ax.set_xlim(cx - R, cx + R); ax.set_ylim(cy + R, cy - R)   # CARLA y points down in top view
    ax.set_aspect("equal"); ax.set_title(title, fontsize=9); ax.legend(fontsize=7, loc="lower right")

def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    jobs, summary = [], {}
    for name, ep in EASY:
        town, jid = CHOSEN[name]
        c = best_candidate(name, town, jid)
        sm = stock_map(town)
        J = next(j for j in TP._junctions(sm) if j.id == jid)
        arms = TP.junction_arms(J)
        # re-derive the approach arm that produced this candidate (dyaw match)
        rep = fg2 = None
        for ak in arms:
            r, f = TP.transplant(ep, town, jid, ak)
            if abs(r.get("dyaw_deg", 999) - c["dyaw_deg"]) < 0.5 and r.get("score") == c["score"]:
                rep, fg2 = r, f; break
        assert fg2 is not None, name
        d = os.path.join(OUT, f"{town}_{name}")
        os.makedirs(d, exist_ok=True)
        shutil.copy(os.path.join(STOCK, town + ".xodr"), os.path.join(d, "map.xodr"))
        fg2["transplant"] = {"source_episode": ep, "source_name": name, "town": town, "junction": jid,
                             "report": rep, "method": "controls/stock_towns/transplant.py (topological, arm-relative)"}
        json.dump(fg2, open(os.path.join(d, "foreground.json"), "w"), indent=1)
        s = src[name]
        json.dump({"id": f"{town}_{name}", "category": s["category"], "prompt": s["prompt"], "map_id": town,
                   "town": town, "kind": "stock-town replica", "source_episode": name,
                   "source_group": s["group"]}, open(os.path.join(d, "episode.json"), "w"), indent=1)
        # --keep-scenario replays foreground.json, so no target length is needed
        jobs.append({"name": f"{town}_{name}", "dir": os.path.relpath(d, os.path.join(HERE, "..", "..")), "town": town,
                     "group": s["group"], "source_episode": name})
        # figure
        fig, axs = plt.subplots(1, 2, figsize=(11, 5.5))
        gfg = json.load(open(f"{EPI}/{ep}/foreground.json"))
        panel(axs[0], gen_map(ep), [a for a in gfg["agents"] if a.get("trajectory")], f"generated {name} (junction {rep['gen_junction']}, {rep['gen_arms']} arms)")
        panel(axs[1], sm, [a for a in fg2["agents"] if a.get("trajectory")], f"{town} junction {jid} ({rep['stock_arms']} arms), rotated {rep['dyaw_deg']} deg")
        fig.suptitle(s["prompt"][:140], fontsize=8); fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"{name}.png"), dpi=110); plt.close(fig)
        summary[name] = {"town": town, "junction": jid, "score": rep["score"], "arms": [rep["gen_arms"], rep["stock_arms"]],
                         "agents": rep["agents"]}
        print(name, "->", town, jid, "score", rep["score"])
    json.dump(jobs, open(os.path.join(HERE, "jobs_stock.json"), "w"), indent=1)
    json.dump(summary, open(os.path.join(HERE, "build_summary.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
