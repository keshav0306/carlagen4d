"""Out-of-process agent host: run an EvalAgent adapter inside its own Python env and serve it to the harness.

usage (started by the harness, not by hand):
    <agent-env-python> agent_server.py --adapter pkg.module:ClassName --address /tmp/xyz.sock [--path extra/dir ...]
Protocol (multiprocessing.connection, pickled tuples), request -> reply:
    ('setup', cfg)            -> ('ok', sensors_list)
    ('route', route)          -> ('ok', None)
    ('step', (data, t))       -> ('ok', (control_dict, debug_dict_or_None))
    ('view', None)            -> ('ok', rgb_uint8_or_None)
    ('destroy', None)         -> ('ok', None) and exit
Errors come back as ('error', traceback_text); the server keeps running after a step error.
Only the standard library + numpy are needed here; everything else is the adapter's business.
"""
import argparse, importlib, os, sys, traceback
from multiprocessing.connection import Listener

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', required=True, help='module:Class')
    ap.add_argument('--address', required=True, help='unix socket path')
    ap.add_argument('--authkey', default='carla-eval')
    ap.add_argument('--path', action='append', default=[], help='extra sys.path entries (prepended)')
    a = ap.parse_args()
    for p in reversed([HERE] + a.path):
        if p not in sys.path:
            sys.path.insert(0, p)
    mod, cls = a.adapter.split(':')
    agent = getattr(importlib.import_module(mod), cls)()
    with Listener(a.address, family='AF_UNIX', authkey=a.authkey.encode()) as listener:
        print(f'[agent_server] {a.adapter} listening on {a.address}', flush=True)
        with listener.accept() as conn:
            while True:
                try:
                    cmd, payload = conn.recv()
                except EOFError:
                    break
                try:
                    if cmd == 'setup':
                        agent.setup(payload); conn.send(('ok', agent.sensors()))
                    elif cmd == 'route':
                        agent.set_route(payload); conn.send(('ok', None))
                    elif cmd == 'step':
                        data, t = payload
                        ctrl = agent.run_step(data, t)
                        conn.send(('ok', (ctrl, getattr(agent, 'debug', None))))
                    elif cmd == 'view':
                        conn.send(('ok', agent.render() if hasattr(agent, 'render') else None))
                    elif cmd == 'destroy':
                        try:
                            agent.destroy()
                        finally:
                            conn.send(('ok', None))
                        break
                    else:
                        conn.send(('error', f'unknown command {cmd}'))
                except Exception:
                    conn.send(('error', traceback.format_exc()))
    print('[agent_server] exit', flush=True)


if __name__ == '__main__':
    main()
