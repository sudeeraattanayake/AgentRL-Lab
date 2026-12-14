"""Post-hoc cross-layout evaluation of frozen checkpoints. No fitting."""
import argparse,csv,json
from pathlib import Path
import numpy as np,torch
from agentrl.envs import make_env
from agentrl.networks import Net
from agentrl.engine import evaluate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',default='results/v3'); p.add_argument('--episodes',type=int,default=16); a=p.parse_args(); root=Path(a.root); rows=[]; raw=[]; torch.set_num_threads(1)
    for path in sorted((root/'checkpoints').glob('*.pt')):
        ck=torch.load(path,map_location='cpu',weights_only=True); cfg=ck['config']; env=make_env(cfg['environment'],cfg['seed']); model=Net(env.reset().shape[-1],env.n_actions,cfg['algorithm']); env.close(); model.load_state_dict(ck['model_state_dict']); model.eval()
        for variant in ('train','heldout','challenge'):
            ev=evaluate(model,cfg['environment'],20000+cfg['seed'],a.episodes,variant); row=dict(algorithm=cfg['algorithm'],environment=cfg['environment'],mode=cfg['reward_mode'],seed=cfg['seed'],variant=variant,eval_seed=20000+cfg['seed'],eval_episodes=a.episodes,success_rate=float(np.mean([r['success'] for r in ev])),return_mean=float(np.mean([r['return'] for r in ev]))); rows.append(row); raw.append(dict(**row,episodes=ev))
        print(path.name,flush=True)
    with (root/'cross_layout.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    (root/'cross_layout_episodes.json').write_text(json.dumps(raw,indent=2))
if __name__=='__main__': main()
