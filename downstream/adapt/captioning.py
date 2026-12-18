"""Deterministic, template-based clip captioning for CARLA4DGen -> ADAPT.

Given a list of per-frame measurement dicts for one clip (in order, 4 Hz),
produces a narration ("action") sentence and a reasoning ("justification")
sentence, grounded entirely in logged simulator state. No LLM involved.

Command convention (standard carla_garage / TF++ / CARLA leaderboard):
  1 = LEFT (turn left at junction)      4 = LANEFOLLOW
  2 = RIGHT (turn right at junction)    5 = CHANGELANELEFT
  3 = STRAIGHT (through junction)       6 = CHANGELANERIGHT
"""
from __future__ import annotations

import hashlib
from collections import Counter

DT = 0.25  # seconds/frame at 4 Hz

CMD_LEFT, CMD_RIGHT, CMD_STRAIGHT, CMD_LANEFOLLOW, CMD_CHANGE_L, CMD_CHANGE_R = 1, 2, 3, 4, 5, 6

STOP_SPEED = 0.5           # m/s, mean speed below this we call it "stopped"
ACCEL_THRESH_ABS = 1.5     # m/s absolute change over the clip to call accel/decel
ACCEL_THRESH_REL = 0.20    # OR a >=20% relative change (of mean speed, floored at 1 m/s)
STEER_TURN_THRESH = 0.12   # mean |steer| over clip to call a lanefollow-curve a turn

STOPPED, ACCELERATING, DECELERATING, STEADY = "stopped", "accelerating", "decelerating", "steady"


def _variant(key: str, n: int) -> int:
    """Deterministic pseudo-random index in [0, n) from a string key, for
    varying surface form without being random/non-reproducible."""
    h = hashlib.sha1(key.encode()).hexdigest()
    return int(h[:8], 16) % n


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def humanize_obj_type(type_id: str | None) -> str | None:
    """CARLA actor type_ids seen in speed_reduced_by_obj_type are not all
    vehicles -- e.g. "traffic.stop" is a stop sign's type_id, not a vehicle,
    and naive `.split(".")[0]` on it gives the nonsensical "a traffic".
    Map known prefixes to a natural-language noun; return None for anything
    we can't confidently name (caller should fall back to generic phrasing).
    """
    if not type_id:
        return None
    if type_id.startswith("vehicle."):
        return "vehicle"
    if type_id.startswith("walker."):
        return "pedestrian"
    if type_id == "traffic.stop":
        return "stop sign"
    if type_id == "traffic.traffic_light":
        return "traffic light"
    if type_id.startswith("static."):
        return "obstacle"
    return None


def classify_speed_trend(frames: list[dict]) -> tuple[str, float, float]:
    """Single source of truth for the speed-trend category, used by BOTH
    narration() and reasoning() so they can never disagree about whether the
    clip is accelerating/decelerating/steady/stopped.

    Hybrid absolute-OR-relative test for accel/decel: a fixed 1.5 m/s bar
    alone mislabels slow-speed decelerations as "steady" (e.g. 2.09 -> 1.49
    m/s is a 29% drop but only a 0.60 m/s absolute change) -- found when
    reviewing the captions. >=20% relative change (denominator floored at
    1 m/s so near-zero speeds don't trigger on noise) catches those while the
    absolute bar still catches large swings at high speed that a % test
    would under-weight.
    """
    speeds = [f["speed"] for f in frames]
    speed_start = _mean(speeds[:4])
    speed_end = _mean(speeds[-4:])
    d_speed = speed_end - speed_start
    mean_speed = _mean(speeds)

    if mean_speed < STOP_SPEED and abs(d_speed) < ACCEL_THRESH_ABS:
        return STOPPED, d_speed, mean_speed

    rel = abs(d_speed) / max(mean_speed, 1.0)
    significant = abs(d_speed) > ACCEL_THRESH_ABS or rel > ACCEL_THRESH_REL
    if significant and d_speed > 0:
        return ACCELERATING, d_speed, mean_speed
    if significant and d_speed < 0:
        return DECELERATING, d_speed, mean_speed
    return STEADY, d_speed, mean_speed


def narration(frames: list[dict], clip_key: str) -> str:
    steers = [f["steer"] for f in frames]
    cmds = [f.get("command", CMD_LANEFOLLOW) or CMD_LANEFOLLOW for f in frames]
    mean_steer = _mean(steers)
    trend, d_speed, mean_speed = classify_speed_trend(frames)

    # dominant command over the clip (mode; ties broken by first occurrence)
    cmd = Counter(cmds).most_common(1)[0][0]

    # --- direction phrase ---
    if cmd == CMD_LEFT:
        dir_phrases = ["turning left", "making a left turn", "steering left through the junction"]
    elif cmd == CMD_RIGHT:
        dir_phrases = ["turning right", "making a right turn", "steering right through the junction"]
    elif cmd == CMD_CHANGE_L:
        dir_phrases = ["changing into the left lane", "moving over to the left lane"]
    elif cmd == CMD_CHANGE_R:
        dir_phrases = ["changing into the right lane", "moving over to the right lane"]
    elif cmd == CMD_STRAIGHT:
        dir_phrases = ["going straight through the junction", "continuing straight ahead through the intersection"]
    else:  # LANEFOLLOW
        if mean_steer > STEER_TURN_THRESH:
            dir_phrases = ["curving to the right while following the lane", "bearing right along the road"]
        elif mean_steer < -STEER_TURN_THRESH:
            dir_phrases = ["curving to the left while following the lane", "bearing left along the road"]
        else:
            dir_phrases = ["driving straight ahead", "continuing forward along the road", "going straight"]
    dir_phrase = dir_phrases[_variant(clip_key + "|dir", len(dir_phrases))]

    # --- speed phrase ---
    if trend == STOPPED:
        speed_phrases = ["The car is stopped", "The car is stationary", "The car comes to a stop"]
    elif trend == ACCELERATING:
        speed_phrases = ["The car is accelerating", "The car speeds up", "The car is picking up speed"]
    elif trend == DECELERATING:
        speed_phrases = ["The car is slowing down", "The car decelerates", "The car is braking"]
    else:
        speed_phrases = ["The car maintains its speed", "The car drives at a steady pace", "The car keeps a constant speed"]
    speed_phrase = speed_phrases[_variant(clip_key + "|speed", len(speed_phrases))]

    joiners = [" while ", " and is ", ", "]
    joiner = joiners[_variant(clip_key + "|join", len(joiners))]
    if trend == STOPPED:
        # stopped clips: don't say "stopped while stopped"
        return f"{speed_phrase}."
    sentence = f"{speed_phrase}{joiner}{dir_phrase}."
    return sentence[0].upper() + sentence[1:]


def reasoning(frames: list[dict], clip_key: str) -> str:
    """Reasoning is deliberately conditioned on the SAME classify_speed_trend()
    call narration() uses, so the two sentences never contradict each other.

    - stopped / decelerating: cite the hazard active at the END of the clip
      (what the car is slowing/stopping for).
    - accelerating: only cite a hazard that was present at the START and has
      CLEARED by the end (explains why it's now free to speed up); never cite
      a still-active hazard as a reason to accelerate.
    - steady: cite a hazard only if it is active at BOTH the start and the
      end (a continuously-present constraint, e.g. car-following at a fixed
      gap), which is the case that actually explains holding a constant
      speed; otherwise fall back to clear-road / under-the-limit framing.
    """
    first, last = frames[0], frames[-1]
    trend, d_speed, mean_speed = classify_speed_trend(frames)

    def hazard_at(f):
        walker = bool(f.get("walker_hazard")) or bool(f.get("walker_close"))
        vehicle = bool(f.get("vehicle_hazard"))
        stop = bool(f.get("stop_sign_hazard")) or bool(f.get("stop_sign_close"))
        light = bool(f.get("light_hazard"))
        return walker, vehicle, stop, light

    last_walker, last_vehicle, last_stop, last_light = hazard_at(last)
    first_walker, first_vehicle, first_stop, first_light = hazard_at(first)
    junction_flag = any(bool(f.get("junction")) for f in frames)
    reduced_obj_type = last.get("speed_reduced_by_obj_type")

    speed_limit = last.get("speed_limit")
    target_speed = last.get("target_speed")
    below_limit = (
        speed_limit is not None and target_speed is not None and speed_limit > 0
        and target_speed < 0.8 * speed_limit
    )

    if trend in (STOPPED, DECELERATING):
        # Reason from the END state: what is the car slowing/stopping for.
        if last_walker:
            opts = ["because a pedestrian is nearby", "because there is a pedestrian close to the road", "to yield to a pedestrian"]
        elif last_vehicle:
            opts = ["because there is a vehicle in its path", "because another vehicle is blocking the way", "to avoid a vehicle ahead"]
        elif last_stop:
            opts = ["because it is approaching a stop sign", "because there is a stop sign ahead"]
        elif last_light:
            opts = ["because the traffic light is red", "because it must stop for a red light"]
        elif humanize_obj_type(reduced_obj_type) is not None:
            obj_word = humanize_obj_type(reduced_obj_type)
            opts = [f"because a nearby {obj_word} is affecting its speed", f"to keep a safe distance from a {obj_word}"]
        elif junction_flag:
            opts = ["because it is navigating a junction", "because it is passing through an intersection"]
        elif below_limit:
            opts = ["to keep a safe and comfortable speed", "because it is driving cautiously below the speed limit"]
        else:
            opts = ["because the road ahead is clear", "because there are no obstacles in the way"]
    elif trend == ACCELERATING:
        # Only cite a hazard if it has CLEARED by the end of the clip (explains
        # why the car is now free to speed up); never cite a hazard that is
        # still active while the car speeds up.
        if first_walker and not last_walker:
            opts = ["because the pedestrian has moved out of the way", "now that the pedestrian has crossed"]
        elif first_vehicle and not last_vehicle:
            opts = ["because the vehicle ahead has moved on", "now that the vehicle ahead has cleared"]
        elif first_stop and not last_stop:
            opts = ["because it has passed the stop sign", "after coming to a stop, now continuing on"]
        elif first_light and not last_light:
            opts = ["because the traffic light has turned green", "now that the light is green"]
        elif junction_flag:
            opts = ["because it has cleared the junction", "after passing through the intersection"]
        else:
            opts = ["because the road ahead is clear", "because there are no obstacles in the way", "because the path ahead is open"]
    else:  # STEADY -- only cite a hazard that persists across the WHOLE clip
        if first_walker and last_walker:
            opts = ["to keep a safe distance from a pedestrian nearby"]
        elif first_vehicle and last_vehicle:
            opts = ["to keep a safe distance from a vehicle", "because it is following a vehicle ahead"]
        elif first_stop and last_stop:
            opts = ["because it is approaching a stop sign", "because there is a stop sign ahead"]
        elif first_light and last_light:
            opts = ["because the traffic light is red", "because it must stop for a red light"]
        elif humanize_obj_type(reduced_obj_type) is not None and reduced_obj_type == first.get("speed_reduced_by_obj_type"):
            obj_word = humanize_obj_type(reduced_obj_type)
            opts = [f"to keep a safe distance from a {obj_word}"]
        elif junction_flag:
            opts = ["because it is navigating a junction", "because it is passing through an intersection"]
        elif below_limit:
            opts = ["to keep a safe and comfortable speed", "because it is driving cautiously below the speed limit"]
        else:
            opts = ["because the road ahead is clear", "because there are no obstacles in the way", "because the path ahead is open"]
    return opts[_variant(clip_key + "|reason", len(opts))]


def caption_clip(frames: list[dict], clip_key: str) -> dict:
    return {
        "action": narration(frames, clip_key),
        "justification": reasoning(frames, clip_key),
    }
