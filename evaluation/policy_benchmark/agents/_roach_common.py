"""Shared plumbing for agents built on the Roach code base (carla_gym ObsManagers): Roach, CILRS."""
import os, sys


def import_roach(roach_repo):
    """CARLA's PythonAPI ships a regular package 'agents'; Roach's repo has a namespace dir 'agents' (no __init__),
    which Python never prefers. Extend CARLA's package __path__ with Roach's dir so both resolve."""
    import agents as _agents_pkg
    d = os.path.join(roach_repo, "agents")
    if d not in list(_agents_pkg.__path__):
        _agents_pkg.__path__.append(d)
    if roach_repo not in sys.path:
        sys.path.insert(0, roach_repo)


class ParentActorShim:
    """Stand-in for carla_gym's TaskVehicle: what Roach's ObsManagers read (vehicle, route_plan, criteria_stop,
    global_plan_gps). route_plan is the replay's remaining route from its progress index (kept current by the
    harness calling rep.ego_progress every tick)."""

    def __init__(self, vehicle, replay, world, stop_criterion_cls):
        self.vehicle = vehicle
        self._replay = replay
        self.criteria_stop = stop_criterion_cls(world)
        self.collision_px = False

    @property
    def route_plan(self):
        return self._replay.route[self._replay._prog_i:]

    @property
    def global_plan_gps(self):
        if not hasattr(self, "_gps_plan"):
            from carla_gym.core.task_actor.common.navigation.route_manipulation import location_route_to_gps, downsample_route
            route = self._replay.route
            plan_gps = location_route_to_gps(route)
            self._gps_plan = [plan_gps[i] for i in downsample_route(route, 50)]
        return self._gps_plan


def torch_load_unsafe():
    """Context: old checkpoints pickle non-tensor objects; torch>=2.6 defaults weights_only=True."""
    import contextlib, torch

    @contextlib.contextmanager
    def cm():
        orig = torch.load

        def patched(*a, **k):
            k.setdefault("weights_only", False)
            return orig(*a, **k)
        torch.load = patched
        try:
            yield
        finally:
            torch.load = orig
    return cm()
