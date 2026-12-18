import random
from collections import deque
from typing import List, Optional

import carla
import numpy as np

PEDESTRIAN_TYPE = {
    "cautious": 0.3,
    "normal":   0.5,
    "aggressive": 1.0,
}

TO_TARGET_THRESHOLD  = 1.0
RANGE_BUFFER         = 0.1
PEDESTRIAN_SPEED     = 5

# How close (metres) the walker must get to a queued location before
# advancing to the next one.  A tighter value gives more faithful path
# tracking; a looser value smooths out micro-jitter.
WAYPOINT_REACH_THRESHOLD = 0.8


class PedestrianAgent:
    """
    Controls a CARLA walker actor.

    Three mutually exclusive motion modes (selected automatically):

    1. TRAJECTORY  — follow a  List[carla.Location]  queue supplied via
                     set_trajectory().  The walker advances through the queue
                     location by location, applying WalkerControl toward each
                     target in turn.  Speed can be set per-step or left at the
                     default PEDESTRIAN_SPEED.

    2. PLAN        — adaptive mode: waits until the ego vehicle is close and
                     moving before walking toward a single destination
                     (original behaviour, unchanged).

    3. NORMAL      — walk straight to a single destination at a randomised
                     speed drawn from the behaviour profile (original
                     behaviour, unchanged).

    Mode priority: TRAJECTORY > PLAN > NORMAL.
    If a trajectory is loaded it is always used regardless of other flags.
    """

    def __init__(self, walker, behavior="normal", plan=False):
        self._vehicle = walker
        self.walker    = walker
        self.ai_controller = None
        self.behavior  = behavior
        self.plan      = plan
        self.start_walking = False
        self.destination   = None          # single-target destination (modes 2 & 3)
        self.des_norm_vector = None
        self.speed     = None
        self.ego_agent = None
        self.factor    = 1.0
        self.ego_straight_vector = None

        # Randomise the finish-detection radius slightly so multiple walkers
        # don't all stop at exactly the same pixel.
        self.to_finish = ((random.random() * 2) - 1) * RANGE_BUFFER + TO_TARGET_THRESHOLD

        # ── trajectory queue (mode 1) ─────────────────────────────────────
        self._traj_queue: deque = deque()
        # Current target location popped from the queue
        self._current_target: Optional[carla.Location] = None
        # Speed to use while following the trajectory (km/h style ignored —
        # WalkerControl uses m/s directly).
        self._traj_speed: float = float(PEDESTRIAN_SPEED)
        # If True, repeat the trajectory indefinitely.
        self._traj_loop: bool = False
        # Keep a copy of the original locations for looping.
        self._traj_original: List[carla.Location] = []

    # ── controller / ego helpers ──────────────────────────────────────────

    def set_controller(self, ai_controller):
        self.ai_controller = ai_controller

    def set_ego_agent(self, ego_agent, factor=1.0):
        self.ego_agent = ego_agent
        self.factor    = factor

    def set_ego_vector(self, ego_waypoint):
        next_waypoint = ego_waypoint.next(1)[0]
        diff_vector = np.array([
            next_waypoint.transform.location.x - ego_waypoint.transform.location.x,
            next_waypoint.transform.location.y - ego_waypoint.transform.location.y,
        ])
        self.ego_straight_vector = diff_vector / np.linalg.norm(diff_vector)

    # ── single-destination helpers (modes 2 & 3) ──────────────────────────

    def set_destination(self, destination: carla.Location):
        """Set a single walk-to destination (used in NORMAL and PLAN modes)."""
        self.destination = destination
        direction = self.destination - self.walker.get_location()
        norm = np.linalg.norm([direction.x, direction.y])
        self.des_norm_vector = (
            carla.Vector3D(direction.x / norm, direction.y / norm, 0)
            if norm >= 1e-3 else carla.Vector3D(1, 0, 0)
        )

    def check_finish(self) -> bool:
        """Return True if the walker has reached the single destination."""
        if self.destination is None:
            return False
        return self.destination.distance(self.walker.get_location()) < self.to_finish

    # ── trajectory API (mode 1) ───────────────────────────────────────────

    def set_trajectory(self,
                       locations: List[carla.Location],
                       speed: float = float(PEDESTRIAN_SPEED),
                       loop: bool = False) -> None:
        """
        Load a trajectory and switch the agent to TRAJECTORY mode.

        :param locations: ordered List[carla.Location] to visit in sequence.
        :param speed:     walking speed in m/s (default PEDESTRIAN_SPEED).
        :param loop:      if True, restart from the beginning when the last
                          location is reached.
        """
        self._traj_original = list(locations)
        self._traj_queue    = deque(locations)
        self._traj_speed    = float(speed)
        self._traj_loop     = loop
        self._current_target = None     # will be popped on first step

    def clear_trajectory(self) -> None:
        """Discard the trajectory and fall back to NORMAL / PLAN mode."""
        self._traj_queue.clear()
        self._traj_original  = []
        self._current_target = None

    def append_trajectory(self, locations: List[carla.Location]) -> None:
        """Append additional locations to the end of the current queue."""
        self._traj_original.extend(locations)
        self._traj_queue.extend(locations)

    @property
    def has_trajectory(self) -> bool:
        """True if a trajectory is loaded (queue non-empty or target active)."""
        return bool(self._traj_queue) or self._current_target is not None

    # ── internal step implementations ─────────────────────────────────────

    def _direction_to(self, target: carla.Location) -> carla.Vector3D:
        """Unit vector from walker's current position toward target."""
        diff = target - self.walker.get_location()
        print(target, self.walker.get_location(), diff)
        norm = np.linalg.norm([diff.x, diff.y])
        if norm < 1e-3:
            return carla.Vector3D(1, 0, 0)
        return carla.Vector3D(diff.x / norm, diff.y / norm, 0)

    def _trajectory_step(self) -> bool:
        """
        Advance the walker along the trajectory queue.

        Returns True when the entire trajectory has been completed (and
        looping is disabled), signalling the caller that the agent is done.
        """
        walker_loc = self.walker.get_location()
        walker_loc.z = 0   # ignore height when checking target reach

        # Advance to the next queued location if we have no current target
        # or if the walker has reached the current one.
        while True:
            if self._current_target is None:
                if not self._traj_queue:
                    # Queue exhausted
                    if self._traj_loop:
                        self._traj_queue = deque(self._traj_original)
                        if not self._traj_queue:
                            return True      # nothing to loop over
                        self._current_target = self._traj_queue.popleft()
                    else:
                        # Trajectory complete — stop the walker
                        self.walker.apply_control(carla.WalkerControl())
                        return True
                else:
                    self._current_target = self._traj_queue.popleft()

            # Check if the walker has reached the current target

            dist = walker_loc.distance(self._current_target)
            if dist < WAYPOINT_REACH_THRESHOLD:
                # Reached — pop next target on the next iteration
                self._current_target = None
                continue
            break   # current target is valid and not yet reached

        # Walk toward current target
        direction = self._direction_to(self._current_target)
        self.walker.apply_control(
            carla.WalkerControl(direction=direction, speed=self._traj_speed)
        )
        return False

    def _normal_step(self, speed: float) -> None:
        """Walk straight toward the single destination."""
        self.walker.apply_control(
            carla.WalkerControl(direction=self.des_norm_vector, speed=speed)
        )

    def _plan_step(self, move_dis_threshold=0.35, dynamic_range=0.25) -> None:
        """
        Adaptive step: waits until the ego is approaching before walking.
        """
        ego_location    = self.ego_agent.get_location()
        walker_location = self.walker.get_location()

        move_dis_threshold = random.random() * dynamic_range + move_dis_threshold

        vec_to_ego = np.array([
            ego_location.x - walker_location.x,
            ego_location.y - walker_location.y,
        ])
        vec_to_des = np.array([
            self.destination.x - walker_location.x,
            self.destination.y - walker_location.y,
        ])
        vec_to_ego = vec_to_ego / np.linalg.norm(vec_to_ego)
        vec_to_des = vec_to_des / np.linalg.norm(vec_to_des)

        cos = np.abs(np.dot(vec_to_ego, vec_to_des))

        if not self.start_walking:
            self.start_walking = cos >= move_dis_threshold
            if not self.start_walking:
                return

        if self.ego_agent.get_control().throttle < 1e-3:
            return

        self._normal_step(speed=PEDESTRIAN_SPEED)

    # ── main step ─────────────────────────────────────────────────────────

    def run_step(self, verbose=False) -> bool:
        """
        Execute one control step.

        Returns True when the walker has finished its task (reached the end
        of a trajectory or a single destination), False otherwise.
        """
        # Hard guards
        if not self.walker.is_alive:
            return True
        if self.ego_agent is not None and not self.ego_agent.is_alive:
            return True

        # ── MODE 1: trajectory ────────────────────────────────────────────
        mc = getattr(self, "motion_controller", None)
        if mc is not None and self.has_trajectory:
            # foreground agent's motion spec: walking speed, start trigger/delay, stops
            t = self.walker.get_world().get_snapshot().timestamp.elapsed_seconds
            cmd = mc.step(t, self.walker)
            if cmd["hold"]:
                self.walker.apply_control(carla.WalkerControl())
                return False
            self._traj_speed = max(0.0, float(cmd["speed_mps"]))
        if self.has_trajectory:
            return self._trajectory_step()

        # ── shared single-destination guard ───────────────────────────────
        if self.destination is None:
            if self.ai_controller is not None:
                self.ai_controller.stop()
            return True

        if self.check_finish():
            if self.ai_controller is None:
                self.walker.apply_control(carla.WalkerControl())
                self.destination = None
            else:
                self.ai_controller.stop()
            return True

        # AI controller takes over if present (no manual WalkerControl needed)
        if self.ai_controller is not None:
            return False

        # ── MODE 2: plan (adaptive) ───────────────────────────────────────
        if self.plan:
            self._plan_step()
            return False

        # ── MODE 3: normal (straight to destination) ──────────────────────
        self._normal_step(
            speed=(1 + random.random()) * PEDESTRIAN_TYPE[self.behavior]
        )
        return False