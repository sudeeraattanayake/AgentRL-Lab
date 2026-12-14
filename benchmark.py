"""Run seeded pilot or extended experiments; report held-out base reward only."""
import argparse,csv,json,statistics,platform
from pathlib import Path
import torch,numpy as np
from agentrl.engine import run,evaluate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=3000); p.add_argument('--episodes',type=int,default=12); p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]); p.add_argument('--out',default='results/extended'); p.add_argument('--external',action='store_true'); p.add_argument('--checkpoints',action='store_true'); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True); rows=[]; details=[]
    cases=[(alg,'grid',mode) for alg in ('ppo','dqn') for mode in ('none','fixed','adaptive','adaptive_v2')]+[(alg,'rescue',mode) for alg in ('vdn','qmix','mappo') for mode in ('none','fixed','adaptive','adaptive_v2')]
    if a.external: cases += [(alg,env,mode) for env in ('cartpole','minigrid') for alg in ('ppo','dqn') for mode in ('none','fixed','adaptive','adaptive_v2')]
    for alg,env,mode in cases:
        for seed in a.seeds:
            cfg=dict(seed=seed,steps=a.steps,algorithm=alg,environment=env,reward_mode=mode,shaping=1.,delay=0.)
            model,h,m=run(cfg,telemetry=False); variant='heldout' if env in ('grid','rescue') else 'train'; ev=evaluate(model,env,10000+seed,a.episodes,variant)
            if a.checkpoints:
                (out/'checkpoints').mkdir(exist_ok=True); torch.save({'config':cfg,'model_state_dict':model.state_dict()},out/'checkpoints'/f'{alg}-{env}-{mode}-{seed}.pt')
            row=dict(algorithm=alg,environment=env,mode=mode,seed=seed,steps=a.steps,eval_episodes=a.episodes,return_mean=float(np.mean([r['return'] for r in ev])),success_rate=float(np.mean([r['success'] for r in ev])),length_mean=float(np.mean([r['length'] for r in ev])),train_episodes=len(h),updates=m['updates'],seconds=m['seconds']); rows.append(row); details.append(dict(config=cfg,training=h,evaluation=ev)); print(alg,env,mode,seed,round(row['return_mean'],3),round(row['success_rate'],3),flush=True)
            with (out/'runs.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=row.keys()); w.writeheader(); w.writerows(rows)
            (out/'episodes.json').write_text(json.dumps(details,indent=2))
    groups=[]
    for alg,env,mode in cases:
        r=[x for x in rows if (x['algorithm'],x['environment'],x['mode'])==(alg,env,mode)]; groups.append(dict(algorithm=alg,environment=env,mode=mode,seeds=len(r),return_mean=statistics.mean(x['return_mean'] for x in r),return_sd=statistics.stdev(x['return_mean'] for x in r) if len(r)>1 else None,success_mean=statistics.mean(x['success_rate'] for x in r),success_sd=statistics.stdev(x['success_rate'] for x in r) if len(r)>1 else None))
    with (out/'summary.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=groups[0].keys()); w.writeheader(); w.writerows(groups)
    (out/'metadata.json').write_text(json.dumps(dict(args=vars(a),python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,protocol='Greedy policy; independent evaluation seed per training seed, same seed across arms. Held-out wall layout for custom environments. Environment steps, not individual agent actions.'),indent=2))
if __name__=='__main__': main()
