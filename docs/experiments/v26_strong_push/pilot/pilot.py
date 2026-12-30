"""Exploratory: 450 N gate survival by force, existing checkpoints only."""
import json,sys
from copy import deepcopy
from pathlib import Path
import numpy as np
from phase3_robustness import FOLLOWUP_TERRAINS, RECOVERY_WINDOW
from rl_framework.core.config.config import DEFAULT_CONFIG_DIR, load_config, to_container
from rl_framework.physics.locomotion.analysis import walker_diagnostics as wd
from walker_v14_evaluation import push_terrain, transfer_rows
from walker_v25_evaluation import SOURCES, checkpoint
from walker_v24_evaluation import SOURCES as S24, checkpoint as c24
from stable_baselines3.common.utils import set_random_seed
fam,seed,out=sys.argv[1],int(sys.argv[2]),Path(sys.argv[3])
conf=(SOURCES.get(fam) or S24[fam])[0]; path=checkpoint(fam,seed) if fam in SOURCES else c24(fam,seed)
cfg=to_container(load_config(conf,str(DEFAULT_CONFIG_DIR))); cfg["seed"]=cfg["environment"]["seed"]=seed
cfg.setdefault("evaluation",{})["workers"]=1
model=wd._model_class(cfg).load(str(path),device="cpu"); res={"family":fam,"seed":seed,"single":{},"schedule":{}}
for force in (300.,375.):
    t=deepcopy(FOLLOWUP_TERRAINS["push_strong"]); t["push_recovery"]["force"]=force
    cfg["environment"]["terrain"]=t; env=wd._evaluation_env(cfg,path,1); r=[]
    for s in range(90_001,90_017):
        env.env_method("set_episode_seed_base",s); obs=env.reset(); push=None; ok=None
        for i in range(800):
            obs,_,d,info=env.step(model.predict(obs,deterministic=True)[0])
            if info[0]["push_applied"]: push=i
            if d[0]: ok=False; break
            if push is not None and i>=push+6+RECOVERY_WINDOW-1: ok=True; break
        r.append([push is not None,bool(ok)])
    env.close(); res["single"][int(force)]=r
if fam!="v18":
    for force in (450.,):
        t=push_terrain(force,120,60); cfg["environment"]["terrain"]=t
        set_random_seed(91_000,using_cuda=False); env=wd._evaluation_env(cfg,path,1)
        rows=transfer_rows(env,model,91_000,8,t); env.close()
        res["schedule"][int(force)]=rows
out.write_text(json.dumps(res,default=float))
