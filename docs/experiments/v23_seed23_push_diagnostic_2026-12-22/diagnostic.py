"""Seed-23 diagnostic: push_strong with per-push state. argv: seed ckpt(v18|1..5) shard episodes out [force]"""
import sys,json,glob,time
sys.path.insert(0,'scripts')  # run from the repository root
from pathlib import Path
import torch; torch.set_num_threads(1)
import pybullet as p
from stable_baselines3.common.utils import set_random_seed
from rl_framework.core.config.config import DEFAULT_CONFIG_DIR,load_config,to_container
from rl_framework.physics.locomotion.analysis import walker_diagnostics as wd
from walker_v14_evaluation import push_terrain
from walker_v23_evaluation import SOURCES,checkpoint
def main(seed,ck,shard,n,out,force=240.0):
    pol='v18' if ck=='v18' else 'weak_teacher'
    path=checkpoint(pol,seed)
    if ck not in('v18','5'):
        path=sorted(path.parent.glob('ppo_model_*_steps.zip'))[int(ck)-1]
    cfg=to_container(load_config(SOURCES[pol][0],str(DEFAULT_CONFIG_DIR)))
    cfg['seed']=cfg['environment']['seed']=seed
    cfg.setdefault('evaluation',{})['workers']=1
    cfg['environment']['terrain']=push_terrain(force,120,60)
    model=wd._model_class(cfg).load(str(path),device='cpu')
    first=90_000_000+10_000*seed+shard*n   # diagnostic block, never registered
    set_random_seed(first,using_cuda=False)
    env=wd._evaluation_env(cfg,path,1)
    v=env
    while hasattr(v,'venv'): v=v.venv
    u=v.envs[0].unwrapped
    env.env_method('set_episode_seed_base',first)
    obs=env.reset(); rows=[]; steps=0; pushes=[]; last=None
    while len(rows)<n:
        a,_=model.predict(obs,deterministic=False)
        lv,av=p.getBaseVelocity(u.robot_id,physicsClientId=u._connection)
        pos,q=p.getBasePositionAndOrientation(u.robot_id,physicsClientId=u._connection)
        obs,r,d,info=env.step(a); i=info[0]; steps+=1
        if i['push_applied']:
            pushes.append(dict(step=steps,dir=1 if u._pushes.vector[1]>0 else -1,phase=last['gait_phase'],
              rc=bool(last['right_foot_contact']),lc=bool(last['left_foot_contact']),vx=lv[0],vy=lv[1],wx=av[0],
              roll=last['roll'],pitch=last['pitch'],z=pos[2]))
        last=i
        if d[0]:
            rows.append(dict(ep=first+len(rows),steps=steps,fell=i['termination_reason']!='time_limit',pushes=pushes,roll_end=i['roll'],pitch_end=i['pitch']))
            steps=0;pushes=[]
    env.close()
    Path(out).write_text(json.dumps(dict(seed=seed,ck=ck,force=force,file=path.name,rows=rows),default=float))
if __name__=='__main__':
    a=sys.argv; main(int(a[1]),a[2],int(a[3]),int(a[4]),a[5],float(a[6]) if len(a)>6 else 240.0)
