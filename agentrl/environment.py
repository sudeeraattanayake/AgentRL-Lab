import numpy as np

ACTIONS = [(0,-1),(1,0),(0,1),(-1,0)]
ACTION_NAMES = ['Up','Right','Down','Left']

class GridWorld:
    """Finite-horizon navigation with fixed walls and randomized start/goal."""
    size = 7
    walls = {(2,1),(2,2),(2,3),(4,3),(4,4),(4,5)}
    horizon = 60

    def __init__(self, seed=11, shaping=0., gamma=.99):
        self.rng = np.random.default_rng(seed)
        self.shaping, self.gamma = shaping, gamma
        self.cells = [(x,y) for y in range(self.size) for x in range(self.size) if (x,y) not in self.walls]
        self.reset()

    def reset(self):
        a,b = self.rng.choice(len(self.cells), size=2, replace=False)
        self.agent, self.goal = self.cells[a],self.cells[b]
        self.steps=0
        self.trail=[self.agent]
        return self.observe()

    def valid(self,p):
        return 0 <= p[0] < self.size and 0 <= p[1] < self.size and p not in self.walls

    def observe(self):
        x,y=self.agent; gx,gy=self.goal; n=self.size-1
        return np.array([x/n,y/n,gx/n,gy/n,(gx-x)/n,(gy-y)/n]+[float(not self.valid((x+dx,y+dy))) for dx,dy in ACTIONS]+[self.steps/self.horizon],dtype=np.float32)

    def potential(self):
        return -(abs(self.agent[0]-self.goal[0])+abs(self.agent[1]-self.goal[1]))/(2*(self.size-1))

    def step(self, action):
        before=self.potential(); x,y=self.agent; dx,dy=ACTIONS[action]; p=(x+dx,y+dy)
        blocked=not self.valid(p)
        if not blocked: self.agent=p
        self.steps+=1; self.trail.append(self.agent)
        success=self.agent==self.goal
        done=success or self.steps>=self.horizon
        base=1. if success else -.02-(.03 if blocked else 0.)
        shaped=base+self.shaping*(self.gamma*(0. if done else self.potential())-before)
        return self.observe(),float(shaped),done,{'success':success,'base_reward':base,'blocked':blocked}

    def snapshot(self):
        return {'size':self.size,'walls':sorted(self.walls),'agent':self.agent,'goal':self.goal,'trail':self.trail[-20:],'episode_step':self.steps}
