import time, threading, copy, random
from collections import deque
import numpy as np
import torch
from torch.distributions import Categorical
from .environment import GridWorld, ACTION_NAMES
from .model import ActorCritic

GAMMA=.99

def gae(rewards,values,dones,last_value,gamma=GAMMA,lam=.95):
    adv=np.zeros(len(rewards),dtype=np.float32); carry=0.
    for t in reversed(range(len(rewards))):
        mask=1.-float(dones[t]); nxt=last_value if t==len(rewards)-1 else values[t+1]
        delta=rewards[t]+gamma*nxt*mask-values[t]
        carry=delta+gamma*lam*mask*carry; adv[t]=carry
    return adv,adv+np.asarray(values,dtype=np.float32)

class TrainingSession:
    def __init__(self):
        self.lock=threading.Lock(); self.stop_event=threading.Event(); self.pause_event=threading.Event(); self.thread=None
        self.state={'status':'idle','step':0,'episode':0,'update':0,'history':[],'network':None,'losses':None,'gradients':None,'environment':None}

    def read(self):
        with self.lock: return copy.deepcopy(self.state)

    def publish(self,**kwargs):
        with self.lock: self.state.update(kwargs)

    def start(self,seed=11,steps=8192,shaping=0.,delay=.025):
        with self.lock:
            if self.thread and self.thread.is_alive(): return False
            self.stop_event.clear(); self.pause_event.clear()
            self.state={'status':'running','step':0,'episode':0,'update':0,'history':[],'network':None,'losses':None,'gradients':None,'environment':None,'config':{'seed':seed,'steps':steps,'shaping':shaping,'delay':delay},'error':None}
            self.thread=threading.Thread(target=self._guarded,args=(seed,steps,shaping,delay),daemon=True); self.thread.start()
        return True

    def control(self,action):
        with self.lock:
            if not self.thread or not self.thread.is_alive() or self.state['status'] in ('completed','stopped','error'): return False
            if action=='pause' and self.state['status']=='running': self.pause_event.set(); self.state['status']='paused'
            elif action=='resume' and self.state['status']=='paused': self.pause_event.clear(); self.state['status']='running'
            elif action=='stop': self.stop_event.set(); self.pause_event.clear(); self.state['status']='stopping'
            else: return False
        return True

    def _guarded(self,*args):
        try: self.train(*args)
        except Exception as e: self.publish(status='error',error=f'{type(e).__name__}: {e}')

    def train(self,seed,steps,shaping,delay):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
        env=GridWorld(seed,shaping,GAMMA); model=ActorCritic(); opt=torch.optim.Adam(model.parameters(),lr=3e-4)
        obs=env.reset(); buf=[]; history=deque(maxlen=150); recent=deque(maxlen=20)
        ep=0; update=0; base_return=0.; shaped_return=0.; last_losses=None; grads=None
        def wait_ready():
            while self.pause_event.is_set() and not self.stop_event.is_set(): time.sleep(.05)
            return not self.stop_event.is_set()
        for step in range(1,steps+1):
            if not wait_ready(): break
            x=torch.from_numpy(obs)
            with torch.no_grad():
                logits,v=model(x); dist=Categorical(logits=logits); a=dist.sample(); logp=dist.log_prob(a)
                network=model.inspect(x)
            nxt,r,done,info=env.step(int(a)); buf.append((obs,int(a),float(logp),float(v),r,done)); obs=nxt
            base_return+=info['base_reward']; shaped_return+=r
            if done:
                ep+=1; recent.append(int(info['success']))
                history.append({'episode':ep,'step':step,'return':round(base_return,4),'shaped_return':round(shaped_return,4),'success':info['success'],'success_rate':sum(recent)/len(recent)})
            self.publish(step=step,episode=ep,environment=env.snapshot(),network=network,action=ACTION_NAMES[int(a)],reward=r,base_reward=info['base_reward'],history=list(history),success_rate=sum(recent)/len(recent) if recent else None,episode_return=base_return,update=update,losses=last_losses,gradients=grads)
            if done: obs=env.reset(); base_return=0.; shaped_return=0.
            if len(buf)>=128 or step==steps:
                if not wait_ready(): break
                with torch.no_grad(): last=float(model(torch.from_numpy(obs))[1])
                xs,acts,oldp,vs,rs,ds=zip(*buf); adv,ret=gae(rs,vs,ds,last)
                X=torch.tensor(np.stack(xs)); A=torch.tensor(acts); P=torch.tensor(oldp); V=torch.tensor(ret); G=torch.tensor(adv)
                G=(G-G.mean())/(G.std(unbiased=False)+1e-8)
                sums=np.zeros(4); count=0
                for _ in range(4):
                    for ids in torch.randperm(len(buf)).split(32):
                        logits,values=model(X[ids]); d=Categorical(logits=logits); ratio=(d.log_prob(A[ids])-P[ids]).exp()
                        policy=-torch.minimum(ratio*G[ids],ratio.clamp(.8,1.2)*G[ids]).mean(); value=(values-V[ids]).square().mean(); entropy=d.entropy().mean()
                        loss=policy+.5*value-.01*entropy; opt.zero_grad(); loss.backward(); grads=model.gradients(); torch.nn.utils.clip_grad_norm_(model.parameters(),.5); opt.step()
                        sums+=np.array([policy.item(),value.item(),entropy.item(),loss.item()]); count+=1
                update+=1; last_losses=dict(zip(['policy','value','entropy','total'],(sums/count).tolist())); buf=[]
                self.publish(update=update,losses=last_losses,gradients=grads)
            if delay: self.stop_event.wait(delay)
        self.publish(status='stopped' if self.stop_event.is_set() else 'completed')
