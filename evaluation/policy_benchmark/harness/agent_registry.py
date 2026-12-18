"""Registry of evaluation agents for eval_harness.py.

Each entry:
  adapter : 'module:Class' implementing agent_base.EvalAgent (modules live in ../agents/)
  python  : interpreter of the agent's own env (None = run in-process, in the harness env)
  paths   : extra sys.path entries for the adapter
  render  : True if the agent needs a rendering CARLA server (cameras / LiDAR)
  env     : extra environment variables for an out-of-process agent
  kind    : short description (for reporting)
Interpreters and third-party locations come from bench_env.py (environment variables).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_env as BE  # noqa: E402

AG = BE.AGENTS_DIR
# Bench2DriveZoo pins numba 0.48 / llvmlite 0.31, whose host-CPU probing can segfault on recent CPUs
_B2D_ENV = {'NUMBA_CPU_NAME': 'generic', 'NUMBA_CPU_FEATURES': ''}

REGISTRY = {
    'roach': {'adapter': 'roach_adapter:RoachAgent', 'python': None, 'paths': [AG], 'render': False,
              'kind': 'privileged BEV (ground-truth raster), RL expert'},
    'cilrs': {'adapter': 'cilrs_adapter:CilrsEvalAgent', 'python': None, 'paths': [AG], 'render': True,
              'kind': 'camera (1 wide front RGB), IL student of Roach'},
    'lbc':   {'adapter': 'lbc_eval_adapter:LbcEvalAgent', 'python': None, 'paths': [AG], 'render': True,
              'kind': 'camera (3 RGB), waypoint prediction + PID'},
    'tfpp':  {'adapter': 'tfpp_adapter:TfppAgent', 'python': None, 'paths': [AG], 'render': True,
              'kind': 'camera (1 wide front RGB) + LiDAR BEV, TransFuser++ transformer + waypoints/target-speed'},
    'interfuser': {'adapter': 'interfuser_adapter:InterFuserAgent', 'python': BE.INTERFUSER_PY,
                   'paths': [AG], 'render': True,
                   'kind': 'camera (3 RGB) + LiDAR -> BEV object density / safety map, transformer'},
    'vad':   {'adapter': 'b2d_adapter:VADAgent', 'python': BE.B2D_PY, 'paths': [AG], 'render': True, 'env': _B2D_ENV,
              'kind': '6 surround RGB -> vectorized BEV scene + planning (VAD-base, Bench2Drive)'},
    'uniad': {'adapter': 'b2d_adapter:UniADAgent', 'python': BE.B2D_PY, 'paths': [AG], 'render': True, 'env': _B2D_ENV,
              'kind': '6 surround RGB -> BEV transformer, unified perception/prediction/planning (UniAD-base, Bench2Drive)'},
    # Driving policies trained on the data mixes of downstream/policy (checkpoint: MIXPOLICY_CKPT).
    'mixpolicy': {'adapter': 'policy_adapter:MixPolicyAgent', 'python': None, 'render': True,
                  'paths': [os.path.join(BE._REPO, 'downstream', 'closed_loop')],
                  'kind': 'camera (1 front RGB), waypoints + PID'},
}
