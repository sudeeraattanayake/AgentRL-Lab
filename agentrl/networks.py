import torch
from torch import nn

class Mixer(nn.Module):
    """Monotonic, state-conditioned value mixer with positive hypernetwork weights."""
    def __init__(self, state_dim, agents=3, hidden=16):
        super().__init__(); self.agents=agents; self.hidden=hidden
        self.w1=nn.Linear(state_dim,agents*hidden); self.b1=nn.Linear(state_dim,hidden)
        self.w2=nn.Linear(state_dim,hidden); self.b2=nn.Sequential(nn.Linear(state_dim,hidden),nn.ReLU(),nn.Linear(hidden,1))
    def forward(self,q,state):
        w1=self.w1(state).abs().reshape(-1,self.agents,self.hidden); w2=self.w2(state).abs().reshape(-1,self.hidden,1)
        h=torch.nn.functional.elu(torch.bmm(q.reshape(-1,1,self.agents),w1)+self.b1(state).unsqueeze(1))
        return (torch.bmm(h,w2).reshape(-1)+self.b2(state).reshape(-1)).reshape(q.shape[:-1])

class Net(nn.Module):
    def __init__(self,obs,actions,algorithm,agents=3):
        super().__init__(); self.algorithm=algorithm; self.fc1=nn.Linear(obs,32); self.fc2=nn.Linear(32,24); self.head=nn.Linear(24,actions); self.critic=nn.Linear(24,1) if algorithm=='ppo' else None
        self.central=nn.Sequential(nn.Linear(obs*agents,64),nn.Tanh(),nn.Linear(64,1)) if algorithm=='mappo' else None
        self.mixer=Mixer(obs*agents,agents) if algorithm=='qmix' else None
    def forward(self,x):
        a=torch.tanh(self.fc1(x)); b=torch.tanh(self.fc2(a)); q=self.head(b)
        v=self.critic(b).squeeze(-1) if self.critic is not None else self.central(x.flatten(-2)).squeeze(-1) if self.central is not None else None
        return q,v
    def combine(self,q,x):
        return self.mixer(q,x.flatten(-2)) if self.mixer is not None else q.sum(-1)
    @torch.no_grad()
    def inspect(self,x):
        a=torch.tanh(self.fc1(x)); b=torch.tanh(self.fc2(a)); q=self.head(b); layers=[self.fc1,self.fc2,self.head]; acts=[x,a,b,q.softmax(-1) if self.algorithm in ('ppo','mappo') else q]
        if self.critic is not None: layers.append(self.critic); acts.append(self.critic(b))
        return {'activations':[v.tolist() for v in acts],'weights':[l.weight.tolist() for l in layers],'output_kind':'probability' if self.algorithm in ('ppo','mappo') else 'Q value'}
    def gradients(self): return {n:float(p.grad.norm()) for n,p in self.named_parameters() if p.grad is not None and n.endswith('weight')}
