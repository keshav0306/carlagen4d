#!/usr/bin/env python3
"""ML-SceGen (arXiv 2501.10782) minimal reimplementation: M1 parser (2 LLM calls) -> M2 clingo logical
scenarios -> M3 Table-I parameters + LLM criticality edit + validity script -> M4 scenariogeneration xodr/xosc ->
M5 validate / scene.json / render. All LLM calls via anthropic_agent.BaseAgent (claude-sonnet-5)."""
import json, math, os, random, re, sys, ctypes
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "carlagen4d"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
from anthropic_agent import BaseAgent
import clingo
from scenariogeneration import xodr, xosc
import validate_xodr
from xodr_to_scene import xodr_to_scene, load_rm, RM_PositionData, ID_UNDEFINED

MODEL = "claude-sonnet-5"

# ----------------------------------------------------------------------------- M1: Stage-1 parser (2 LLM calls)
SYS_A = """You are the traffic-parsing agent of a scenario-generation pipeline for UNCONTROLLED INTERSECTIONS.
Legs (roads meeting at the intersection) are numbered counter-clockwise starting from the EAST leg = 0
(four-way: 0=east, 1=north, 2=west, 3=south; T with an east-west main road and a south side road: 0=east, 1=west, 2=south).
Extract: num_entries (number of legs), num_cars, car_entry (entry leg index per car), the number of driving lanes
per direction on each leg ONLY if the text states it (else null; "two lanes per direction" means left=2 and right=2), leg_angles_deg (compass angle of each leg,
counter-clockwise from east; null if not implied), maneuvers stated for specific cars, and anything the model
cannot represent (pedestrians, roundabouts, signs, parked cars, weather). If ambiguous, choose reasonable values and
set "explicit": false. Reply with JSON only:
{"num_entries": int, "num_cars": int, "car_entry": [int,...], "explicit": bool,
 "lanes": [{"leg": int, "left": int, "right": int}, ...] | null, "leg_angles_deg": [float,...] | null,
 "maneuvers": [{"car": int, "turn": "left"|"right"|"straight"}], "unsupported": [str,...]}"""
SYS_B = """You are the danger-factor agent. Given a scenario description and the parsed traffic JSON, identify which
cars (by index) should be speeding, which should change lanes, which should turn left, and the most likely weather.
Reply with JSON only: {"speeding_cars": [int], "lane_change_cars": [int], "left_turn_cars": [int], "weather": str, "notes": str}"""
SYS_C = """You are the scenario-parameter agent. You receive a JSON parameter table describing a concrete scenario at an
uncontrolled intersection (roads: road_id, road_len, angle, left_num, right_num; cars: name, type, init_pos,
init_speed, init_road_id, init_lane_id, turning_pos, final_pos, final_road_id, final_lane_id; change_lanes: car_name,
change_lane_pos, lane_id_after_change) plus a danger-factor analysis. Modify ONLY the values of "angle",
"init_speed" and the "change_lanes" list so that the scenario becomes MORE CRITICAL (higher collision likelihood)
while staying physically plausible (speeds in m/s, 1-30; angles in degrees, each leg may move at most 30 degrees from its current direction; a lane
change needs a road with at least 2 lanes per direction). Do not add or remove roads or cars and do not change ids,
lane counts, positions or routes. Return the complete JSON with the same schema and nothing else."""


def _json_reply(agent, prompt, retry=True):
    resp = agent.pipeline(prompt)
    text = resp.content[0].text if resp else ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)), text
    except Exception as e:
        if retry:
            resp = agent.pipeline(f"Your reply was not valid JSON ({e}). Reply with the JSON object only.",
                                  continue_conversation=True)
            text2 = resp.content[0].text if resp else ""
            m = re.search(r"\{.*\}", text2, re.S)
            return json.loads(m.group(0)), text + "\n---RETRY---\n" + text2
        raise


def stage1(prompt, out_dir):
    a = BaseAgent("b2_traffic_agent", instructions=SYS_A, model=MODEL)
    traffic, raw_a = _json_reply(a, prompt)
    b = BaseAgent("b2_danger_agent", instructions=SYS_B, model=MODEL)
    danger, raw_b = _json_reply(b, f"Description: {prompt}\n\nParsed traffic JSON: {json.dumps(traffic)}")
    n = int(traffic["num_entries"]); traffic["car_entry"] = [int(e) % n for e in traffic["car_entry"]][: int(traffic["num_cars"])]
    traffic["num_cars"] = len(traffic["car_entry"])
    json.dump(traffic, open(f"{out_dir}/traffic.json", "w"), indent=1); json.dump(danger, open(f"{out_dir}/danger.json", "w"), indent=1)
    open(f"{out_dir}/llm_stage1_traffic_reply.txt", "w").write(raw_a); open(f"{out_dir}/llm_stage1_danger_reply.txt", "w").write(raw_b)
    return traffic, danger


# ----------------------------------------------------------------------------- M2: Stage-2 ASP (paper's program)
ASP = """
symbolic_direction(1..N-1) :- num_entry(N).
1 { symbolic_move(C,E,D) : symbolic_direction(D) } 1 :- car_entry(C,E).
final_move(C,E,FD) :- symbolic_move(C,E,D), num_entry(N), FD = (E+D) \\ N.
:- symbolic_move(C,E,D1), symbolic_move(C,E,D2), D1 != D2.
count(X,Y) :- symbolic_direction(X), Y = #count { C : symbolic_move(C,_,X) }.
#show symbolic_move/3. #show final_move/3. #show count/2.
"""
TURN = {"left": "D != N-1", "right": "D != 1", "straight": "2*D != N"}   # legs numbered ccw; inbound driver's left = previous leg


def stage2(traffic, seed, out_dir):
    n = traffic["num_entries"]
    facts = f"num_entry({n}).\n" + "".join(f"car_entry({c},{e}).\n" for c, e in enumerate(traffic["car_entry"]))
    # the paper's hook "further add traffic rules": stated manoeuvres become integrity constraints
    rules = "".join(f":- symbolic_move({m['car']},_,D), num_entry(N), {TURN[m['turn']]}.\n"
                    for m in traffic.get("maneuvers") or [] if m.get("turn") in TURN and 0 <= int(m["car"]) < traffic["num_cars"])
    ctl = clingo.Control(["0"]); ctl.add("base", [], facts + rules + ASP); ctl.ground([("base", [])])
    raw = []
    with ctl.solve(yield_=True) as h:
        for m in h:
            syms = [s for s in m.symbols(shown=True)]
            moves = sorted((s.arguments[0].number, s.arguments[1].number, s.arguments[2].number) for s in syms if s.name == "symbolic_move")
            exits = {s.arguments[0].number: s.arguments[2].number for s in syms if s.name == "final_move"}
            cnt = {s.arguments[0].number: s.arguments[1].number for s in syms if s.name == "count"}
            raw.append({"moves": moves, "exits": exits, "count": cnt})
    if not raw:   # manoeuvre constraints unsatisfiable (e.g. 'straight' at a 3-leg junction): drop them (recorded)
        ctl = clingo.Control(["0"]); ctl.add("base", [], facts + ASP); ctl.ground([("base", [])])
        with ctl.solve(yield_=True) as h:
            for m in h:
                syms = list(m.symbols(shown=True))
                raw.append({"moves": sorted((s.arguments[0].number, s.arguments[1].number, s.arguments[2].number) for s in syms if s.name == "symbolic_move"),
                            "exits": {s.arguments[0].number: s.arguments[2].number for s in syms if s.name == "final_move"},
                            "count": {s.arguments[0].number: s.arguments[1].number for s in syms if s.name == "count"}, "constraints_dropped": True})
    # symmetry reduction (paper Fig. 4): rotations of the entry legs give the same logical scenario
    def canon(moves):
        return min(tuple(sorted(((e + k) % n, d) for _, e, d in moves)) for k in range(n))
    seen, cases = {}, []
    for r in raw:
        key = canon(r["moves"])
        if key not in seen:
            seen[key] = True; cases.append(r)
    cases.sort(key=lambda r: r["moves"])
    idx = seed % len(cases); case = dict(cases[idx]); case.update({"case_index": idx, "n_cases": len(cases), "n_raw_answer_sets": len(raw)})
    json.dump(case, open(f"{out_dir}/logical.json", "w"), indent=1)
    open(f"{out_dir}/stage2_program.lp", "w").write(facts + rules + ASP)
    return case


# ----------------------------------------------------------------------------- M3: Table-I parameters + LLM edit
def default_angles(traffic):
    n = traffic["num_entries"]; a = traffic.get("leg_angles_deg")
    if a and len(a) == n:
        return [float(x) % 360 for x in a]
    return [360.0 * k / n for k in range(n)]


def stage3_params(traffic, danger, case, seed, out_dir):
    rng = random.Random(1000 + seed); n = traffic["num_entries"]
    lanes = {}
    for l in (traffic.get("lanes") or []):          # "N lanes per direction" -> left = right = N
        v = l.get("left") or l.get("right") or 1
        lanes[int(l["leg"])] = (max(1, int(l.get("left") or v)), max(1, int(l.get("right") or v)))
    abs_ang = default_angles(traffic)
    roads = []
    for k in range(n):
        ll, rl = lanes.get(k, (1, 1))
        rel = abs_ang[k] if k == 0 else (abs_ang[k] - abs_ang[k - 1]) % 360
        roads.append({"road_id": k, "road_len": 50.0, "angle": round(rel, 1), "left_num": ll, "right_num": rl})
    cars, changes = [], []
    for c, e in enumerate(traffic["car_entry"]):
        ll = roads[e]["left_num"]; ex = case["exits"][c]; d = (ex - e) % n
        left_turn = d == n - 1 or c in (danger.get("left_turn_cars") or [])
        lane = 1 if (left_turn or ll == 1) else ll          # inbound lanes are the LEFT lanes (ids > 0); lane 1 = innermost
        speed = rng.uniform(6, 14) * (1.5 if c in (danger.get("speeding_cars") or []) else 1.0)
        cars.append({"name": f"car{c}", "type": "car", "init_pos": round(rng.uniform(15, 40), 1), "init_speed": round(speed, 1),
                     "init_road_id": e, "init_lane_id": lane, "turning_pos": 0.0, "final_pos": 10.0, "final_road_id": ex, "final_lane_id": -1})
        if c in (danger.get("lane_change_cars") or []) and ll >= 2:
            changes.append({"car_name": f"car{c}", "change_lane_pos": round(rng.uniform(5, 15), 1), "lane_id_after_change": 1 if lane != 1 else ll})
    params = {"roads": roads, "cars": cars, "change_lanes": changes}
    json.dump(params, open(f"{out_dir}/params_init.json", "w"), indent=1)
    return params, rng


def stage3_llm(prompt, params, danger, out_dir):
    c = BaseAgent("b2_param_agent", instructions=SYS_C, model=MODEL)
    try:
        new, raw = _json_reply(c, f"Description: {prompt}\n\nParameters: {json.dumps(params)}\n\nDanger factors: {json.dumps(danger)}")
    except Exception as e:
        new, raw = None, f"LLM reply unusable: {e}"
    open(f"{out_dir}/llm_stage3_params_reply.txt", "w").write(raw)
    return new


def validity(params, new, rng, traffic):
    """Paper: a script checks the LLM's parameters; invalid ones get random values. Only angle / init_speed /
    change_lanes may change; everything else is restored from params."""
    out = json.loads(json.dumps(params)); log = []
    n = len(out["roads"])
    if new is None:
        return out, ["llm_reply_unusable: kept initial parameters"]
    for k, r in enumerate(out["roads"]):
        try:
            a = float(next(x for x in new["roads"] if int(x["road_id"]) == k)["angle"])
        except Exception:
            a = r["angle"]; log.append(f"road{k}.angle missing -> kept")
        r["angle"] = a
    abs_ang = np.cumsum([r["angle"] for r in out["roads"]]) % 360
    gaps = np.diff(np.sort(abs_ang)); gaps = np.append(gaps, 360 - (np.sort(abs_ang)[-1] - np.sort(abs_ang)[0]))
    base = default_angles(traffic)
    dev = max(min(abs(a - b) % 360, 360 - abs(a - b) % 360) for a, b in zip(abs_ang, base))
    if len(abs_ang) > 1 and (gaps.min() < 25 or dev > 30):   # legs must keep the prompt-implied layout (+-30 deg)
        jitter = [0.0] + [rng.uniform(-15, 15) for _ in range(n - 1)]
        for k, r in enumerate(out["roads"]):
            aa = [(base[i] + jitter[i]) % 360 for i in range(n)]
            r["angle"] = round(aa[k] if k == 0 else (aa[k] - aa[k - 1]) % 360, 1)
        log.append(f"angles invalid (min gap {gaps.min():.0f} deg, max deviation from layout {dev:.0f} deg) -> random jitter of defaults")
    for c in out["cars"]:
        try:
            v = float(next(x for x in new["cars"] if x["name"] == c["name"])["init_speed"])
            if not (1.0 <= v <= 30.0):
                raise ValueError(v)
            c["init_speed"] = round(v, 1)
        except Exception as e:
            c["init_speed"] = round(rng.uniform(1, 30), 1); log.append(f"{c['name']}.init_speed invalid ({e}) -> random {c['init_speed']}")
    ch = []
    for x in new.get("change_lanes") or []:
        car = next((c for c in out["cars"] if c["name"] == x.get("car_name")), None)
        if car is None:
            log.append(f"change_lanes for unknown car {x.get('car_name')} dropped"); continue
        ll = out["roads"][car["init_road_id"]]["left_num"]
        if ll < 2:
            log.append(f"change_lanes for {car['name']} on a 1-lane approach dropped"); continue
        try:
            pos = float(x["change_lane_pos"]); lane = int(x["lane_id_after_change"])
            if not (1 <= lane <= ll) or not (1 <= pos <= car["init_pos"]):
                raise ValueError
        except Exception:
            pos, lane = round(rng.uniform(5, 15), 1), (1 if car["init_lane_id"] != 1 else ll); log.append(f"{car['name']} change_lane invalid -> random")
        ch.append({"car_name": car["name"], "change_lane_pos": pos, "lane_id_after_change": lane})
    out["change_lanes"] = ch
    return out, log


# ----------------------------------------------------------------------------- M4: scenariogeneration xodr + xosc
def build_xodr(params, path):
    odr = xodr.OpenDrive("ml_scegen"); jc = xodr.CommonJunctionCreator(id=100, name="junction", startnum=100)
    n = len(params["roads"]); radius = 15.0 + 5.0 * max(max(r["left_num"], r["right_num"]) - 1 for r in params["roads"])
    ang = 0.0
    for r in params["roads"]:
        ang = (ang + r["angle"]) % 360
        road = xodr.create_road(xodr.Line(r["road_len"]), id=r["road_id"], left_lanes=r["left_num"], right_lanes=r["right_num"], lane_width=3.5)
        odr.add_road(road); jc.add_incoming_road_circular_geometry(road, radius, math.radians(ang), "predecessor")
    for i in range(n):
        for j in range(n):
            if i != j:
                jc.add_connection(i, j)
    odr.add_junction_creator(jc); odr.adjust_roads_and_lanes(); odr.write_xml(path)


def build_xosc(params, xodr_name, path):
    ents, init = xosc.Entities(), xosc.Init()
    bb = xosc.BoundingBox(2.0, 4.5, 1.6, 1.3, 0, 0.8); fa = xosc.Axle(0.5, 0.6, 1.8, 2.8, 0.3); ra = xosc.Axle(0.0, 0.6, 1.8, 0.0, 0.3)
    dyn = xosc.TransitionDynamics(xosc.DynamicsShapes.step, xosc.DynamicsDimension.time, 1)
    for c in params["cars"]:
        ents.add_scenario_object(c["name"], xosc.Vehicle(c["name"], xosc.VehicleCategory.car, bb, fa, ra, 69, 10, 10))
        init.add_init_action(c["name"], xosc.TeleportAction(xosc.LanePosition(c["init_pos"], 0, c["init_lane_id"], c["init_road_id"])))
        init.add_init_action(c["name"], xosc.AbsoluteSpeedAction(c["init_speed"], dyn))
        route = xosc.Route(c["name"] + "_route")
        route.add_waypoint(xosc.LanePosition(c["init_pos"], 0, c["init_lane_id"], c["init_road_id"]), xosc.RouteStrategy.shortest)
        route.add_waypoint(xosc.LanePosition(c["final_pos"], 0, c["final_lane_id"], c["final_road_id"]), xosc.RouteStrategy.shortest)
        init.add_init_action(c["name"], xosc.AssignRouteAction(route))
    for ch in params["change_lanes"]:   # lane changes recorded as a relative-lane-change init action (not simulated)
        init.add_init_action(ch["car_name"], xosc.AbsoluteLaneChangeAction(ch["lane_id_after_change"],
                             xosc.TransitionDynamics(xosc.DynamicsShapes.sinusoidal, xosc.DynamicsDimension.time, 3)))
    stop = xosc.ValueTrigger("stop", 0, xosc.ConditionEdge.none, xosc.SimulationTimeCondition(30, xosc.Rule.greaterThan), "stop")
    sce = xosc.Scenario("ml_scegen", "reimplementation", xosc.ParameterDeclarations(), entities=ents,
                        storyboard=xosc.StoryBoard(init, stop), roadnetwork=xosc.RoadNetwork(roadfile=xodr_name), catalog=xosc.Catalog())
    sce.write_xml(path)


# ----------------------------------------------------------------------------- M5: validate, scene.json, prompt match
def agent_poses(xodr_path, params):
    lib = load_rm(); assert lib.RM_Init(xodr_path.encode()) == 0
    ids = {}
    for i in range(lib.RM_GetNumberOfRoads()):
        rid = lib.RM_GetIdOfRoadFromIndex(i); ids[(lib.RM_GetRoadIdString(rid) or b"").decode() or str(rid)] = rid
    h = lib.RM_CreatePosition(); pd = RM_PositionData(); agents = []
    for k, c in enumerate(params["cars"]):
        rid = ids[str(c["init_road_id"])]
        lib.RM_SetLanePosition(h, rid, c["init_lane_id"], 0.0, c["init_pos"], False); lib.RM_GetPositionData(h, ctypes.byref(pd))
        head = pd.h + (math.pi if c["init_lane_id"] > 0 else 0.0)     # left lanes drive in -s (toward the junction)
        agents.append({"x": round(pd.x, 2), "y": round(pd.y, 2), "heading": round(head, 3), "length": 4.5, "width": 2.0,
                       "role": "ego" if k == 0 else "vehicle", "speed": c["init_speed"]})
    lib.RM_Close()
    return agents


def prompt_match(checks_json, traffic, expected, params):
    if not expected:
        na = validate_xodr._res(None, "N/A: no ground-truth \"expected\" for this prompt")
        return {"pm_legs": na, "pm_lanes": na, "pm_cars": na}
    js = list(checks_json["junctions"].values()); res = {}
    j = js[0] if js else {"n_legs": 0, "legs": {}}
    res["pm_legs"] = validate_xodr._res(j["n_legs"] == expected["legs"], f"built {j['n_legs']} legs, prompt asks {expected['legs']} (parser said {traffic['num_entries']})")
    exp_l = expected.get("lanes_into")
    if exp_l is None:
        res["pm_lanes"] = validate_xodr._res(None, "N/A: prompt does not pin lane counts (built " + ",".join(str(l["lanes_into_junction"]) for l in j["legs"].values()) + ")")
    else:
        built = {int(rid): l["lanes_into_junction"] for rid, l in j["legs"].items()}
        ok = all(built.get(int(k)) == v for k, v in exp_l.items()) and len(built) == len(exp_l)
        res["pm_lanes"] = validate_xodr._res(ok, f"lanes into junction per leg built {built} vs prompt {exp_l}")
    res["pm_cars"] = validate_xodr._res(len(params["cars"]) == expected["cars"], f"{len(params['cars'])} cars built, prompt asks {expected['cars']}")
    return res


def run_sample(prompt_rec, seed, out_dir, stage1_cache=None):
    os.makedirs(out_dir, exist_ok=True); prompt = prompt_rec["text"]
    traffic, danger = stage1_cache if stage1_cache else stage1(prompt, out_dir)
    if stage1_cache:
        json.dump(traffic, open(f"{out_dir}/traffic.json", "w"), indent=1); json.dump(danger, open(f"{out_dir}/danger.json", "w"), indent=1)
    case = stage2(traffic, seed, out_dir)
    params, rng = stage3_params(traffic, danger, case, seed, out_dir)
    new = stage3_llm(prompt, params, danger, out_dir)
    final, vlog = validity(params, new, rng, traffic)
    json.dump({"params": final, "validity_log": vlog}, open(f"{out_dir}/params_final.json", "w"), indent=1)
    xp, sp = f"{out_dir}/scenario.xodr", f"{out_dir}/scenario.xosc"
    build_xodr(final, xp)
    try:
        build_xosc(final, "scenario.xodr", sp)
    except Exception as e:
        open(sp, "w").write(f"<!-- xosc build failed: {e} -->"); vlog.append(f"xosc build failed: {e}")
    checks = validate_xodr.validate(xp, carla_port=None)
    checks["checks"]["carla_loads"] = validate_xodr._res(None, "N/A: run by orchestrator, see results/common/carla_crash_test.tsv")
    checks["checks"].update(prompt_match(checks, traffic, prompt_rec["expected"], final))
    checks["all_pass"] = all(v["pass"] for v in checks["checks"].values() if v["pass"] is not None)
    json.dump(checks, open(f"{out_dir}/checks.json", "w"), indent=1)
    scene = xodr_to_scene(xp, ds=1.0)
    scene["agents"] = agent_poses(xp, final)
    j = list(checks["junctions"].values())[0] if checks["junctions"] else {"n_legs": 0, "legs": {}}
    changed = [f for f in ("angle", "init_speed", "change_lanes") if json.dumps([r[f] for r in params["roads"]] if f == "angle" else [c[f] for c in params["cars"]] if f == "init_speed" else params[f])
               != json.dumps([r[f] for r in final["roads"]] if f == "angle" else [c[f] for c in final["cars"]] if f == "init_speed" else final[f])]
    exp = prompt_rec.get("expected")
    legs_part = f"legs req {exp['legs']}/built {j['n_legs']}  lanes-in req {list(exp['lanes_into'].values()) if exp.get('lanes_into') else '-'}/built {[l['lanes_into_junction'] for l in j['legs'].values()]}" \
        if exp else f"legs built {j['n_legs']}  lanes-in built {[l['lanes_into_junction'] for l in j['legs'].values()]} (no ground-truth expectation for this prompt)"
    ann = (f"{legs_part}  cars {len(final['cars'])}\n"
           f"case {case['case_index']+1}/{case['n_cases']} exits {[case['exits'][c] for c in range(len(final['cars']))]}  LLM edited: {','.join(changed) or 'nothing'}")
    scene.update({"name": f"b2_{prompt_rec['id']}_s{seed}", "baseline": "ml_scegen", "prompt": prompt, "seed": seed,
                  "annotation": ann, "checks": checks["checks"]})
    json.dump(scene, open(f"{out_dir}/scene.json", "w"))
    return scene, checks, (traffic, danger)
