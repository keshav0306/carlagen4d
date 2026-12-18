"""Start / check / stop a private CARLA 0.9.15 server (one per evaluation lane).

CARLA_ROOT           the CARLA 0.9.15 install (see common/paths.py)
CARLA_INSTANCES      scratch dir for the per-port instance copies (hard links, no extra disk)
MAX_RENDER_PER_GPU   rendering servers allowed on one GPU at a time (default 2)
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_env as _BE  # noqa: E402

CARLA_ROOT = _BE.paths.CARLA_ROOT
INSTANCES = os.environ.get("CARLA_INSTANCES", os.path.join(_BE.paths.OUT, "carla_instances"))
# files CARLA writes when a client calls generate_opendrive_world(); two servers started from one install share
# them, and a server answers get_map() from that file — so every server gets its own instance directory
GENERATED = ("CarlaUE4/Content/Carla/Maps/OpenDrive/OpenDriveMap.xodr", "CarlaUE4/Content/Carla/Maps/Nav/OpenDriveMap.bin",
             "CarlaUE4/Content/Carla/Maps/Nav/OpenDriveMap.obj")


def instance_root(port: int) -> str:
    """A per-port CARLA install: hard links of CARLA_ROOT (no extra disk) with the generated-map files unshared."""
    root = os.path.join(INSTANCES, f"p{port}")
    if not os.path.isfile(os.path.join(root, ".ready")):
        subprocess.check_call(["rm", "-rf", root])
        os.makedirs(root)
        for name in ("CarlaUE4", "Engine"):
            subprocess.check_call(["cp", "-al", os.path.join(CARLA_ROOT, name), os.path.join(root, name)])
        subprocess.check_call(["cp", os.path.join(CARLA_ROOT, "CarlaUE4.sh"), root])
        open(os.path.join(root, ".ready"), "w").close()
    for rel in GENERATED:          # break any hard link to another instance's copy before every start
        f = os.path.join(root, rel)
        if os.path.exists(f):
            os.unlink(f)
    return root


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    import socket
    try:
        with socket.create_connection((host, port), timeout=2.0):
            return True
    except OSError:
        return False


def _probe(code: str, timeout: float):
    """Run a CARLA client call in a short-lived subprocess. The carla module holds the GIL during RPCs, so
    polling from a pool process froze every other slot (cleanup included) for minutes and each Client
    left ~100 threads behind in the long-running pool."""
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else None
    except subprocess.TimeoutExpired:
        return None


def alive(port: int, host: str = "127.0.0.1", timeout: float = 10.0) -> bool:
    if not _port_open(port, host):
        return False
    code = f"import carla; c = carla.Client({host!r}, {port}); c.set_timeout({timeout}); c.get_world(); print('ok')"
    return _probe(code, timeout + 15) == "ok"


STARTUP_LOCK = os.path.join(INSTANCES, ".startup.lock")
# Rendering servers allowed per GPU at once (Vulkan, Epic quality); too many on one host can hang it.
# Planning-only runs need no GPU at all (render=False, -nullrhi).
MAX_RENDER_PER_GPU = int(os.environ.get("MAX_RENDER_PER_GPU", "2"))


def _gpu_slot(gpu: int, wait_s: float = 3600.0):
    """Hold one of MAX_RENDER_PER_GPU slot locks for this GPU (released when the returned file closes)."""
    import fcntl
    t0 = time.time()
    while True:
        for k in range(MAX_RENDER_PER_GPU):
            fh = open(os.path.join(INSTANCES, f".gpu{gpu}.slot{k}.lock"), "w")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fh
            except BlockingIOError:
                fh.close()
        if time.time() - t0 > wait_s:
            raise RuntimeError(f"no free render slot on GPU {gpu} within {wait_s:.0f}s")
        time.sleep(10)


def start(port: int, gpu: int, log: str, wait_s: float = 300.0, attempts: int = 3, render: bool = True) -> subprocess.Popen:
    """Start a server; CARLA 0.9.15 occasionally segfaults during start-up, so retry.

    render=False starts a GPU-free server (-nullrhi): enough for planning, rollouts and anything else with
    rendering off; `gpu` is ignored. render=True needs one of MAX_RENDER_PER_GPU slots on `gpu`, held for
    the server's lifetime (the Popen keeps the lock file open; it frees when the Popen object is dropped).
    Start-ups are serialised machine-wide: several servers initialising Vulkan on one GPU at the same time
    die with "GameThread timed out waiting for RenderThread"."""
    import fcntl
    last = None
    os.makedirs(INSTANCES, exist_ok=True)
    slot = None
    if render:
        slot = _gpu_slot(gpu)
    for k in range(attempts):
        with open(STARTUP_LOCK, "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                p = _start_once(port, gpu, log if k == 0 else f"{log}.retry{k}", wait_s, render)
                p._gpu_slot = slot
                return p
            except RuntimeError as exc:
                last = exc
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
        time.sleep(5)
    if slot is not None:
        slot.close()
    raise last


def _die_with_parent():
    """preexec_fn: the server gets SIGKILL when the Python process that started it dies, however it dies
    (kill -9, crash, `timeout`). Servers run in their own session so they are killable as a group, which
    also meant every abnormal exit of a driver script left an orphaned CARLA holding RAM and GPU memory."""
    import ctypes, signal
    PR_SET_PDEATHSIG = 1
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)


def _listeners(port: int):
    """PIDs listening on a TCP port (from /proc/net/tcp and each process's socket inodes)."""
    inodes = set()
    for f in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            for line in open(f).read().splitlines()[1:]:
                parts = line.split()
                if parts[3] == "0A" and int(parts[1].rsplit(":", 1)[1], 16) == port:     # state LISTEN
                    inodes.add(parts[9])
        except OSError:
            pass
    pids = []
    if not inodes:
        return pids
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                link = os.readlink(f"/proc/{pid}/fd/{fd}")
                if link.startswith("socket:[") and link[8:-1] in inodes:
                    pids.append(int(pid))
                    break
        except OSError:
            continue
    return pids


def free_port(port: int) -> None:
    """Before starting a server: a leftover server of ours on this port (a crashed or killed run) is
    killed; anything else listening there is an error. Without this, `alive(port)` answered for the
    stale server and the new job silently drove an old, possibly wedged world."""
    for pid in _listeners(port):
        try:
            exe = os.readlink(f"/proc/{pid}/exe")
        except OSError:
            continue
        if exe.startswith(INSTANCES) or exe.startswith(CARLA_ROOT):
            # only an ORPHANED server is stale: one whose starting process is gone (re-parented to init or a
            # subreaper). A server whose parent is alive belongs to a running job — killing it broke an
            # evaluation once (two pools given the same port).
            try:
                ppid = int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])
                parent_cmd = open(f"/proc/{ppid}/cmdline", "rb").read().decode(errors="ignore").replace("\0", " ")
            except (OSError, ValueError, IndexError):
                ppid, parent_cmd = 1, ""
            if ppid != 1 and "python" in parent_cmd:
                raise RuntimeError(f"port {port} is in use by a live CARLA server (pid {pid}) of running job {ppid}: "
                                   f"{parent_cmd[:120]} — pick other ports")
            print(f"[carla_server] killing orphaned CARLA pid {pid} (parent {ppid}) on port {port}", flush=True)
            try:
                os.killpg(os.getpgid(pid), 9)
            except OSError:
                os.kill(pid, 9)
        else:
            raise RuntimeError(f"port {port} is used by a non-CARLA process {pid} ({exe})")
    for _ in range(30):
        if not _listeners(port):
            return
        time.sleep(1)
    raise RuntimeError(f"port {port} still busy after killing its stale server")


def _start_once(port: int, gpu: int, log: str, wait_s: float, render: bool = True) -> subprocess.Popen:
    free_port(port)
    fh = open(log, "w")
    root = instance_root(port)
    # the UE binary directly (CarlaUE4.sh only runs it as a child, which would not inherit the death signal)
    binary = [os.path.join(root, "CarlaUE4", "Binaries", "Linux", "CarlaUE4-Linux-Shipping"), "CarlaUE4"]
    args = binary + (["-RenderOffScreen", "-vulkan", "-nosound", f"-carla-rpc-port={port}",
                      "-quality-level=Epic", f"-graphicsadapter={gpu}"] if render else
                     ["-nullrhi", "-nosound", f"-carla-rpc-port={port}"])
    p = subprocess.Popen(args, cwd=root, stdout=fh, stderr=fh, stdin=subprocess.DEVNULL, start_new_session=True,
                         preexec_fn=_die_with_parent)
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if p.poll() is not None:
            raise RuntimeError(f"CARLA :{port} exited (see {log})")
        if alive(port):
            return p
        time.sleep(5)
    try:
        os.killpg(p.pid, 9)
    except Exception:
        pass
    raise RuntimeError(f"CARLA :{port} did not come up in {wait_s:.0f}s")


def kill_server(p) -> None:
    """Kill a server started by start() (its process group) and release its GPU slot."""
    if p is None:
        return
    try:
        os.killpg(p.pid, 9)
    except OSError:
        pass
    try:
        p.wait(timeout=30)
    except Exception:
        pass
    slot = getattr(p, "_gpu_slot", None)
    if slot is not None:
        slot.close()
