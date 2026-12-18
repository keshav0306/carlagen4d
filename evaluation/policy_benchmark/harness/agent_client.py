"""Harness-side handle for an agent: in-process EvalAgent, or an agent_server.py process in another env.

    agent = load_agent(spec)       # spec from agent_registry.REGISTRY
    sensors = agent.setup(cfg)
    agent.set_route(route)
    control, debug = agent.run_step(data, t)
    agent.destroy()
"""
import importlib, os, subprocess, sys, tempfile, time, uuid
from multiprocessing.connection import Client

HERE = os.path.dirname(os.path.abspath(__file__))


class LocalAgent:
    def __init__(self, adapter, paths=()):
        for p in reversed([HERE] + list(paths)):
            if p not in sys.path:
                sys.path.insert(0, p)
        mod, cls = adapter.split(':')
        self.agent = getattr(importlib.import_module(mod), cls)()

    def setup(self, cfg):
        self.agent.setup(cfg)
        return self.agent.sensors()

    def set_route(self, route):
        self.agent.set_route(route)

    def run_step(self, data, t):
        return self.agent.run_step(data, t), getattr(self.agent, 'debug', None)

    def view(self):
        return self.agent.render() if hasattr(self.agent, 'render') else None

    def destroy(self):
        self.agent.destroy()


class RemoteAgent:
    """Starts `python agent_server.py` in the agent's env and talks to it over a unix socket."""

    def __init__(self, adapter, python, paths=(), env=None, log=None, start_timeout=900):
        self.address = os.path.join(tempfile.gettempdir(), f'agent_{uuid.uuid4().hex[:10]}.sock')
        cmd = [python, os.path.join(HERE, 'agent_server.py'), '--adapter', adapter, '--address', self.address]
        for p in paths:
            cmd += ['--path', p]
        self._log = open(log, 'w') if log else subprocess.DEVNULL
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, env=env)
        t0 = time.time()
        while not os.path.exists(self.address):
            if self.proc.poll() is not None:
                raise RuntimeError(f'agent server exited early (code {self.proc.returncode}); see {log}')
            if time.time() - t0 > start_timeout:
                self.proc.kill(); raise RuntimeError('agent server did not start')
            time.sleep(0.2)
        self.conn = Client(self.address, family='AF_UNIX', authkey=b'carla-eval')

    def _call(self, cmd, payload=None):
        self.conn.send((cmd, payload))
        status, out = self.conn.recv()
        if status != 'ok':
            raise RuntimeError(f'agent {cmd} failed:\n{out}')
        return out

    def setup(self, cfg):
        return self._call('setup', cfg)

    def set_route(self, route):
        self._call('route', route)

    def run_step(self, data, t):
        return self._call('step', (data, t))

    def view(self):
        return self._call('view')

    def destroy(self):
        try:
            self._call('destroy')
        except Exception:
            pass
        try:
            self.conn.close()
        finally:
            try:
                self.proc.wait(30)
            except Exception:
                self.proc.kill()
            if os.path.exists(self.address):
                os.unlink(self.address)


def load_agent(spec, log=None):
    """spec: {'adapter': 'module:Class', 'python': path or None (None = in-process), 'paths': [...], 'env': {...}}"""
    if not spec.get('python'):
        return LocalAgent(spec['adapter'], spec.get('paths', ()))
    env = dict(os.environ, **spec.get('env', {}))
    return RemoteAgent(spec['adapter'], spec['python'], spec.get('paths', ()), env=env, log=log)
