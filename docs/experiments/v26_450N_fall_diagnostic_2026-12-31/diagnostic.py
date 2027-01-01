"""Why v25/v26 fall after one 450 N lateral push. Exploratory; run from the repo root.

Replays the registered 450 N episodes (already observed, so nothing here is a
fresh test). argv: policy state_seed first n out. Per episode:
  own            the policy itself, with telemetry from the push on
  sagittal       the same push turned to +/-x
  force_F        the same lateral push at F newtons
  noisy_K        the policy's own exploration noise from the push on, K draws
  handover_S     seed S's network of the same policy takes over at the push
Every variant shares the deterministic history up to the push.
"""
import gzip, json, sys
from copy import deepcopy
from pathlib import Path
sys.path.insert(0, "scripts")
import numpy as np
import pybullet as p
import torch
torch.set_num_threads(1)
from phase3_robustness import EPISODE_STEPS, _force_steps
from rl_framework.core.config.config import DEFAULT_CONFIG_DIR, load_config, to_container
from rl_framework.physics.locomotion.analysis import walker_diagnostics as wd
from rl_framework.physics.locomotion.config import SimConfig
from walker_v26_evaluation import SEEDS, SOURCES, SURVIVAL_TERRAIN, checkpoint

PUSH, WINDOW, NOISY = 400, 60, 8
FORCES = (225.0, 300.0, 375.0)


def telemetry(u):
    c, r = u._connection, u.robot_id
    links = range(p.getNumJoints(r, physicsClientId=c))
    pos, q = p.getBasePositionAndOrientation(r, physicsClientId=c)
    v, w = p.getBaseVelocity(r, physicsClientId=c)
    m = [p.getDynamicsInfo(r, i, physicsClientId=c)[0] for i in (-1, *links)]
    st = [p.getLinkState(r, i, computeLinkVelocity=1, physicsClientId=c) for i in links]
    com = np.average([pos, *(s[0] for s in st)], axis=0, weights=m)
    vel = np.average([v, *(s[6] for s in st)], axis=0, weights=m)
    R = np.array(p.getMatrixFromQuaternion(q)).reshape(3, 3)
    touch = {2: [], 5: []}
    for k in p.getContactPoints(bodyA=r, physicsClientId=c):
        if k[3] in touch and k[2] != r:
            touch[k[3]].append(k[5][1])
    return dict(com=com.tolist(), vel=vel.tolist(), up_y=R[1, 2], yaw=float(np.arctan2(R[1, 0], R[0, 0])),
                roll_rate=w[0], yaw_rate=w[2], feet_y=[st[2][0][1], st[5][0][1]], feet_x=[st[2][0][0], st[5][0][0]],
                touch_y=[[min(t), max(t)] if t else None for t in touch.values()], mass=sum(m))


def main(policy, seed, first, n, out):
    cfg = to_container(load_config(SOURCES[policy][0], str(DEFAULT_CONFIG_DIR)))
    cfg.setdefault("evaluation", {})["workers"] = 1
    cfg["environment"]["termination"]["max_steps"] = EPISODE_STEPS
    nets = {}
    def make(force):
        c = deepcopy(cfg); t = c["environment"]["terrain"] = deepcopy(SURVIVAL_TERRAIN)
        t["push_recovery"]["force"] = force
        return wd._evaluation_env(c, checkpoint(policy, seed), 1)
    envs = {f: make(f) for f in (450.0, *FORCES)}
    for s in SEEDS:
        path = checkpoint(policy, s)
        nets[s] = (wd._model_class(cfg).load(str(path), device="cpu"), wd._evaluation_env(cfg, path, 1))
    span = _force_steps(SURVIVAL_TERRAIN, SimConfig.from_dict(deepcopy(cfg["environment"]["sim"]))) + WINDOW

    def run(ep, force=450.0, taker=None, noise=None, sagittal=False, record=False):
        env = envs[force]; v = env
        while hasattr(v, "venv"):
            v = v.venv
        u = v.envs[0].unwrapped
        env.env_method("set_episode_seed_base", ep); env.reset()
        pushes = u._pushes; original = type(pushes).maybe_start
        def start(*a):
            began = original(pushes, *a)
            if began and sagittal:
                pushes.vector = (pushes.vector[1], 0.0, 0.0)
            return began
        pushes.maybe_start = start
        if noise is not None:
            torch.manual_seed(ep * 1000 + noise)
        trace = []; side = None
        for step in range(PUSH + span):
            model, norm = nets[taker if taker and step >= PUSH else seed]
            obs = norm.normalize_obs(env.get_original_obs())
            if record and step >= PUSH:
                trace.append(telemetry(u))
            _, _, done, info = env.step(model.predict(obs, deterministic=noise is None or step < PUSH)[0])
            if info[0]["push_applied"]:
                assert step == PUSH; side = 1 if sum(pushes.vector) > 0 else -1
            if done[0]:
                return dict(alive=step + 1 - PUSH, survived=False, side=side, trace=trace)
        return dict(alive=span, survived=True, side=side, trace=trace)

    rows = []
    for ep in range(first, first + n):
        row = dict(ep=ep, own=run(ep, record=True))
        if row["own"]["side"] is None:
            row["excluded"] = "fell before push"; rows.append(row); continue
        row["sagittal"] = run(ep, sagittal=True)
        for f in FORCES:
            row[f"force_{f:.0f}"] = run(ep, force=f)["survived"]
        row["noisy"] = [run(ep, noise=k)["survived"] for k in range(NOISY)]
        row["handover"] = {s: run(ep, taker=s)["survived"] for s in SEEDS if s != seed}
        rows.append(row)
    Path(out).write_bytes(gzip.compress(json.dumps(dict(policy=policy, seed=seed, rows=rows), default=float).encode(), mtime=0))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), int(a[4]), a[5])
