"""450 N lateral pushes at shifted start steps, both directions forced.

The registered test always pushes at step 401 and the gait follows a clock, so
push direction and stance foot are confounded there. argv: policy seed first n out [mode]

mode: own (default); mirror = the left-right mirrored policy for the whole
episode; switch = the policy itself until the push, its mirror image after.
"""
import gzip, json, sys
from copy import deepcopy
from pathlib import Path
sys.path.insert(0, "scripts")
import numpy as np
import torch
torch.set_num_threads(1)
from phase3_robustness import EPISODE_STEPS
from rl_framework.core.config.config import DEFAULT_CONFIG_DIR, load_config, to_container
from rl_framework.physics.locomotion.analysis import walker_diagnostics as wd
from rl_framework.physics.locomotion.observation import ObservationLayout
from walker_v26_evaluation import SOURCES, SURVIVAL_TERRAIN, checkpoint

OFFSETS = range(0, 36, 4)
policy, seed, first, n, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
mode = sys.argv[6] if len(sys.argv) > 6 else "own"
cfg = to_container(load_config(SOURCES[policy][0], str(DEFAULT_CONFIG_DIR)))
cfg.setdefault("evaluation", {})["workers"] = 1
cfg["environment"]["termination"]["max_steps"] = EPISODE_STEPS
cfg["environment"]["terrain"] = deepcopy(SURVIVAL_TERRAIN)
path = checkpoint(policy, seed)
model = wd._model_class(cfg).load(str(path), device="cpu")
env = v = wd._evaluation_env(cfg, path, 1)
while hasattr(v, "venv"):
    v = v.venv
u = v.envs[0].unwrapped
LR = [3, 4, 5, 0, 1, 2, 8, 9, 6, 7]  # swap right and left joints; all axes are Y
L = ObservationLayout.from_config(u.obs_config)
assert L.names == ("z", "quat", "lin_vel", "ang_vel", "joint_pos", "joint_vel", "mass_scale", "friction_scale", "foot_contacts", "gait_phase")


def mirror(raw):
    """Reflect a raw observation through the XZ plane."""
    m = raw.copy()
    m[:, L["quat"]] *= [-1, 1, -1, 1]  # x, y, z, w
    m[:, L["lin_vel"]] *= [1, -1, 1]
    m[:, L["ang_vel"]] *= [-1, 1, -1]
    for name in ("joint_pos", "joint_vel"):
        m[:, L[name]] = raw[:, L[name]][:, LR]
    m[:, L["foot_contacts"]] = raw[:, L["foot_contacts"]][:, ::-1]
    m[:, L["gait_phase"]] *= -1  # half a cycle later
    return m


probe = np.random.default_rng(0).normal(size=(1, L.size)).astype(np.float32)
assert np.array_equal(mirror(mirror(probe)), probe)


def act(obs, mirrored):
    if not mirrored:
        return model.predict(obs, deterministic=True)[0]
    return model.predict(env.normalize_obs(mirror(env.get_original_obs())), deterministic=True)[0][:, LR]


rows = []
for ep in range(first, first + n):
    for offset in OFFSETS:
        for side in (1, -1):
            env.env_method("set_episode_seed_base", ep)
            obs = env.reset()
            u._pushes.maybe_start = lambda *a: False
            last = None
            for step in range(400 + offset + 66):
                if step == 400 + offset:  # 24 ticks = 6 control steps, as registered
                    u._pushes.vector = (0.0, side * 450.0, 0.0)
                    u._pushes.ticks_remaining = 24
                    state = dict(phase=last["gait_phase"], right=bool(last["right_foot_contact"]), left=bool(last["left_foot_contact"]))
                obs, _, done, info = env.step(act(obs, mode == "mirror" or (mode == "switch" and step >= 400 + offset)))
                last = info[0]
                if done[0]:
                    break
            if step < 400 + offset:
                continue  # fell before the push
            rows.append(dict(ep=ep, offset=offset, side=side, survived=not done[0], **state))
Path(out).write_bytes(gzip.compress(json.dumps(dict(policy=policy, seed=seed, rows=rows), default=float).encode(), mtime=0))
