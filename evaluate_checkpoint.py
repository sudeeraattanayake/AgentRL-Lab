"""Evaluate a trusted locally generated state_dict, without retraining."""
import argparse,json
import torch
from agentrl.envs import make_env
from agentrl.networks import Net
from agentrl.engine import evaluate

def main():
    p=argparse.ArgumentParser(); p.add_argument('checkpoint'); p.add_argument('--seed',type=int,default=20011); p.add_argument('--episodes',type=int,default=100); p.add_argument('--variant',choices=['train','heldout','challenge'],default='heldout'); a=p.parse_args()
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True); cfg=ck['config']; env=make_env(cfg['environment'],a.seed); model=Net(env.reset().shape[-1],env.n_actions,cfg['algorithm']); env.close(); model.load_state_dict(ck['model_state_dict']); model.eval()
    records=evaluate(model,cfg['environment'],a.seed,a.episodes,a.variant); print(json.dumps({'config':cfg,'eval_seed':a.seed,'variant':a.variant,'success_rate':sum(r['success'] for r in records)/len(records),'return_mean':sum(r['return'] for r in records)/len(records),'episodes':records},indent=2))
if __name__=='__main__': main()
