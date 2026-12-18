"""Convert Scenario Dreamer cached initial_scene samples (2-D nuPlan format) into our scene-graph pickles so that
scene_tools.py / sc_metrics.py can be pointed at them unchanged.
Scenario Dreamer agent_states: [x, y, speed, cos, sin, length, width]; road_points [N_l, 20, 2];
agent_types one-hot [N_a, 3]; lane_types one-hot [N_l, 3]; road_connection_types one-hot [N_l*N_l, 4] (row-major i,j)."""
import os, sys, glob, pickle, json
import numpy as np

def convert(sd_dir, out_dir, tag="scenario_dreamer"):
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(sd_dir, "*.pkl")))
    man = []
    for f in files:
        d = pickle.load(open(f, "rb"))
        A = np.asarray(d["agent_states"], dtype=np.float32)          # [N_a, 7]
        N = len(A)
        agents = np.zeros((N, 9), np.float32)
        agents[:, 0:2] = A[:, 0:2]; agents[:, 2] = 0.0                 # z unknown in 2-D model
        agents[:, 3:8] = A[:, 2:7]; agents[:, 8] = 1.6                 # nominal height
        R = np.asarray(d["road_points"], dtype=np.float32)            # [N_l, 20, 2]
        roads = np.concatenate([R, np.zeros(R.shape[:2] + (1,), np.float32)], -1)
        nl = len(R)
        conn = np.asarray(d["road_connection_types"]).argmax(-1).reshape(nl, nl).astype(np.int64)
        at = np.asarray(d["agent_types"]).argmax(-1).astype(np.int64)
        lt = np.asarray(d["lane_types"]).argmax(-1).astype(np.int64) if "lane_types" in d else np.zeros(nl, np.int64)
        sid = os.path.splitext(os.path.basename(f))[0]
        sc = dict(sample_id=f"sd_{sid}", prompt_id="unconditional", prompt="(unconditional Scenario Dreamer sample)",
                  cond_prompt_id="unconditional", cond_text="", seed=0, map_id=int(d["map_id"]), lg_type=int(d["lg_type"]),
                  num_lanes=int(nl), num_agents=int(N), agent_states=agents, agent_types=at, road_points=roads,
                  lane_types=lt, lane_conn=conn, fov=64.0, tag=tag, source_file=f)
        pickle.dump(sc, open(os.path.join(out_dir, sc["sample_id"] + ".pkl"), "wb"))
        man.append(dict(sample_id=sc["sample_id"], num_lanes=nl, num_agents=N, map_id=sc["map_id"]))
    json.dump({"samples": man}, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    print(f"converted {len(man)} samples -> {out_dir}")

if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
