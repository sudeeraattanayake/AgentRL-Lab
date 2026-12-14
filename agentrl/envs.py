"""Finite-horizon tasks; time limits are explicitly part of the task."""
import numpy as np
from .environment import GridWorld, ACTIONS, ACTION_NAMES

class TaskGrid(GridWorld):
    n_actions=4
    action_names=ACTION_NAMES
    n_agents=1
    def __init__(self,seed=11,variant='train'):
        self.walls=set(GridWorld.walls) if variant=='train' else {(1,2),(2,2),(3,2),(3,4),(4,4),(5,4)} if variant=='heldout' else {(1,1),(1,2),(3,3),(4,3),(5,3),(5,4)}
        super().__init__(seed,0.)
    def close(self): pass

class Rescue:
    """Three agents, shared reward, simultaneous proposed moves; collision resolution by agent index."""
    size=7; horizon=60; n_agents=3; n_actions=4; action_names=ACTION_NAMES
    def __init__(self,seed=11,variant='train'):
        self.rng=np.random.default_rng(seed); self.walls={(3,1),(3,2),(3,4),(3,5)} if variant=='train' else {(1,3),(2,3),(4,3),(5,3)} if variant=='heldout' else {(2,1),(2,2),(4,4),(4,5)}; self.reset()
    def reset(self):
        cells=[(x,y) for x in range(7) for y in range(7) if (x,y) not in self.walls]; ids=self.rng.choice(len(cells),6,replace=False)
        self.agents=[cells[i] for i in ids[:3]]; self.targets={cells[i] for i in ids[3:]}; self.initial_targets=set(self.targets); self.steps=0; return self.observe()
    def valid(self,p): return all(0<=v<7 for v in p) and p not in self.walls
    def observe(self):
        rows=[]
        for i,(x,y) in enumerate(self.agents):
            target=min(self.targets,key=lambda t:(abs(x-t[0])+abs(y-t[1]),t)) if self.targets else (x,y)
            rows.append([x/6,y/6,(target[0]-x)/6,(target[1]-y)/6,*[float(not self.valid((x+dx,y+dy))) for dx,dy in ACTIONS],self.steps/60,len(self.targets)/3,*[v/6 for j,p in enumerate(self.agents) if j!=i for v in p],*[float(i==j) for j in range(3)]])
        return np.asarray(rows,dtype=np.float32)
    def potential(self):
        return -sum(min(abs(x-a)+abs(y-b) for a,b in self.agents)/12 for x,y in self.targets)/3
    def step(self,actions):
        old=list(self.agents); collisions=0
        for i,a in enumerate(actions):
            dx,dy=ACTIONS[int(a)]; x,y=old[i]; p=(x+dx,y+dy)
            if self.valid(p) and p not in self.agents: self.agents[i]=p
            else: collisions+=1
        count=len(self.targets); self.targets.difference_update(self.agents); found=count-len(self.targets); self.steps+=1
        success=not self.targets; done=success or self.steps>=self.horizon; r=found/3-.01-.01*collisions
        return self.observe(),r,done,{'success':success,'base_reward':r,'rescued':3-len(self.targets)}
    def snapshot(self): return {'kind':'rescue','size':7,'walls':sorted(self.walls),'agents':self.agents,'targets':sorted(self.targets),'trail':[],'episode_step':self.steps,'rescued':3-len(self.targets)}
    def close(self): pass

class GymTask:
    n_agents=1
    def __init__(self,name,seed=11):
        try:
            import gymnasium as gym
            if name=='minigrid': import minigrid
        except ImportError as e: raise RuntimeError('Install optional environments: pip install -r requirements.txt') from e
        self.name=name; self.seed=seed; self.steps=0
        self.env=gym.make('CartPole-v1' if name=='cartpole' else 'MiniGrid-Empty-Random-6x6-v0')
        self.n_actions=int(self.env.action_space.n); self.action_names=['Left','Right'] if name=='cartpole' else ['Turn left','Turn right','Forward','Pickup','Drop','Toggle','Done']; self.reset()
    def encode(self,obs):
        if self.name=='cartpole': return np.concatenate([np.asarray(obs,dtype=np.float32)/np.array([2.4,3.,.21,3.],dtype=np.float32),np.array([self.steps/(self.env.spec.max_episode_steps or 500)],dtype=np.float32)])
        # Compact full-state research baseline, not partial-observation benchmark.
        e=self.env.unwrapped; x,y=e.agent_pos; gx,gy=self.goal; n=e.width-1
        return np.array([x/n,y/n,gx/n,gy/n,(gx-x)/n,(gy-y)/n,*[float(e.agent_dir==i) for i in range(4)],self.steps/e.max_steps],dtype=np.float32)
    def reset(self):
        obs,_=self.env.reset(seed=self.seed); self.seed=None; self.steps=0
        if self.name=='minigrid':
            e=self.env.unwrapped; self.goal=next((x,y) for x in range(e.width) for y in range(e.height) if getattr(e.grid.get(x,y),'type',None)=='goal')
        self.raw=obs; return self.encode(obs)
    def potential(self):
        if self.name=='cartpole': return -min(2.,abs(float(self.raw[2]))/.21+abs(float(self.raw[0]))/2.4)/2
        e=self.env.unwrapped; x,y=e.agent_pos; gx,gy=self.goal; return -(abs(x-gx)+abs(y-gy))/(2*(e.width-1))
    def step(self,a):
        obs,r,terminated,truncated,info=self.env.step(int(a)); self.raw=obs; self.steps+=1; done=terminated or truncated
        success=(truncated and not terminated) if self.name=='cartpole' else r>0
        return self.encode(obs),float(r),done,{'success':bool(success),'base_reward':float(r),'terminated':terminated,'truncated':truncated}
    def snapshot(self):
        if self.name=='cartpole': return {'kind':'cartpole','state':np.asarray(self.raw).tolist(),'episode_step':self.steps}
        e=self.env.unwrapped; return {'kind':'minigrid','size':e.width,'walls':[(x,y) for x in range(e.width) for y in range(e.height) if getattr(e.grid.get(x,y),'type',None)=='wall'],'agent':list(map(int,e.agent_pos)),'goal':self.goal,'direction':int(e.agent_dir),'trail':[],'episode_step':self.steps}
    def close(self): self.env.close()

def make_env(name,seed=11,variant='train'):
    if name=='grid': return TaskGrid(seed,variant)
    if name=='rescue': return Rescue(seed,variant)
    if name in ('cartpole','minigrid'): return GymTask(name,seed)
    raise ValueError(name)

class RewardShaper:
    """Episode-frozen coefficient; adaptation across episodes is experimental."""
    def __init__(self,mode='none',strength=1.): self.mode=mode; self.strength=strength; self.alpha=0. if mode=='none' else strength; self.ema=0.
    def reward(self,r,before,after,done): return r+self.alpha*(.99*(0. if done else after)-before)
    def finish(self,success):
        self.ema=.9*self.ema+.1*float(success)
        if self.mode=='adaptive': self.alpha=self.strength*max(.1,1-self.ema)
        elif self.mode=='adaptive_v2':
            # Slow, bounded competence schedule. Never changes within an episode.
            desired=self.strength*(.25+.75*(1-self.ema)**2)
            self.alpha=float(np.clip(desired,self.alpha-.05*self.strength,self.alpha+.05*self.strength))
