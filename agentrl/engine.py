import copy, random, time
from collections import deque
import numpy as np
import torch
from torch.distributions import Categorical
from .envs import make_env,RewardShaper
from .networks import Net
from .trainer import gae

def run(config,publish=lambda **kw:None,ready=lambda:True,wait=lambda t:None,telemetry=True):
    seed=config['seed']; steps=config['steps']; algorithm=config['algorithm']; env=make_env(config['environment'],seed); obs=env.reset(); rng=random.Random(seed); torch.manual_seed(seed); torch.set_num_threads(1)
    if (env.n_agents>1)!=(algorithm in ('vdn','qmix','mappo')): env.close(); raise ValueError('Rescue requires a multi-agent algorithm')
    on_policy=algorithm in ('ppo','mappo')
    model=Net(obs.shape[-1],env.n_actions,algorithm); target=copy.deepcopy(model); opt=torch.optim.Adam(model.parameters(),lr=3e-4 if on_policy else 1e-3); shaping=RewardShaper(config['reward_mode'],config['shaping']); replay=deque(maxlen=20000); rollout=[]; history=[]; ep=updates=0; base=shaped=0.; losses={}; grads={}; start=time.perf_counter(); epsilon=None; step=0
    try:
        for step in range(1,steps+1):
            if not ready(): break
            x=torch.from_numpy(obs)
            with torch.no_grad():
                q,v=model(x)
                if on_policy:
                    dist=Categorical(logits=q); a=dist.sample(); action=a.tolist() if env.n_agents>1 else int(a); logp=dist.log_prob(a).tolist(); value=float(v)
                else:
                    epsilon=max(.05,1-.95*step/max(1,steps*.7)); greedy=q.argmax(-1).reshape(-1).tolist(); choices=[rng.randrange(env.n_actions) if rng.random()<epsilon else i for i in greedy]; action=choices if env.n_agents>1 else choices[0]
            before=env.potential(); nxt,r,done,info=env.step(action); training_r=shaping.reward(r,before,env.potential(),done); base+=r; shaped+=training_r
            if on_policy: rollout.append((obs,action,logp,value,training_r,done))
            else: replay.append((obs,action,training_r,nxt,done))
            if done:
                ep+=1; history.append({'episode':ep,'step':step,'return':base,'shaped_return':shaped,'success':bool(info['success']),'alpha':shaping.alpha}); shaping.finish(info['success'])
            snap=env.snapshot() if telemetry else None
            if on_policy and (len(rollout)>=128 or step==steps):
                with torch.no_grad(): last=float(model(torch.from_numpy(nxt))[1]); xs,acts,oldp,vs,rs,ds=zip(*rollout); adv,ret=gae(rs,vs,ds,last)
                X=torch.tensor(np.stack(xs)); A=torch.tensor(acts); P=torch.tensor(oldp); V=torch.tensor(ret); G=torch.tensor(adv); G=(G-G.mean())/(G.std(unbiased=False)+1e-8)
                totals=[]
                for _ in range(4):
                    for ids in torch.randperm(len(rollout)).split(32):
                        logits,vals=model(X[ids]); d=Categorical(logits=logits); ratio=(d.log_prob(A[ids])-P[ids]).exp(); g=G[ids].unsqueeze(-1) if algorithm=='mappo' else G[ids]; pl=-torch.minimum(ratio*g,ratio.clamp(.8,1.2)*g).mean(); vl=(vals-V[ids]).square().mean(); ent=d.entropy().mean(); loss=pl+.5*vl-.01*ent
                        opt.zero_grad(); loss.backward(); grads=model.gradients(); torch.nn.utils.clip_grad_norm_(model.parameters(),.5); opt.step(); totals.append([pl.item(),vl.item(),ent.item(),loss.item()])
                losses=dict(zip(['policy','value','entropy','total'],np.mean(totals,axis=0).tolist())); updates+=1; rollout=[]
            elif not on_policy and len(replay)>=64 and step%4==0:
                xs,aa,rr,nn,dd=zip(*rng.sample(list(replay),64)); X=torch.tensor(np.stack(xs)); N=torch.tensor(np.stack(nn)); A=torch.tensor(aa).long(); R=torch.tensor(rr,dtype=torch.float32); D=torch.tensor(dd,dtype=torch.float32)
                pred=model(X)[0].gather(-1,A.unsqueeze(-1)).squeeze(-1)
                with torch.no_grad(): best=model(N)[0].argmax(-1,keepdim=True); nextq=target(N)[0].gather(-1,best).squeeze(-1)
                if algorithm in ('vdn','qmix'):
                    pred=model.combine(pred,X)
                    with torch.no_grad(): nextq=target.combine(nextq,N)
                expected=R+.99*(1-D)*nextq; loss=torch.nn.functional.smooth_l1_loss(pred,expected); opt.zero_grad(); loss.backward(); grads=model.gradients(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step(); updates+=1; losses={'td':loss.item()}
                if updates%50==0: target.load_state_dict(model.state_dict())
            if telemetry and (step%max(1,config.get('stream_every',1))==0 or done or step==steps):
                selected=x[0] if env.n_agents>1 else x; network=model.inspect(selected); network['display_agent']=0; names=env.action_names; acts=[names[i] for i in action] if isinstance(action,list) else [names[action]]
                publish(step=step,episode=ep,update=updates,history=history[-150:],network=network,environment=snap,action=' / '.join(acts),action_names=names,reward=training_r,base_reward=r,episode_return=base,success_rate=float(np.mean([h['success'] for h in history[-20:]])) if history else None,losses=losses,gradients=grads,alpha=shaping.alpha,epsilon=epsilon)
            obs=env.reset() if done else nxt
            if done: base=shaped=0.
            if config.get('delay'): wait(config['delay'])
        return model,history,{'updates':updates,'seconds':time.perf_counter()-start,'steps':step}
    finally: env.close()

@torch.no_grad()
def evaluate(model,environment,seed,episodes=20,variant='train'):
    env=make_env(environment,seed,variant); records=[]
    try:
        for i in range(episodes):
            obs=env.reset(); total=0.; n=0
            while True:
                q,_=model(torch.from_numpy(obs)); a=q.argmax(-1); obs,r,done,info=env.step(a.tolist() if env.n_agents>1 else int(a)); total+=r; n+=1
                if done: break
            records.append({'episode':i,'return':total,'success':int(info['success']),'length':n})
    finally: env.close()
    return records
