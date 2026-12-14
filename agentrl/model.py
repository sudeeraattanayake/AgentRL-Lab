import torch
from torch import nn
from torch.distributions import Categorical

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=nn.Linear(11,16)
        self.fc2=nn.Linear(16,12)
        self.actor=nn.Linear(12,4)
        self.critic=nn.Linear(12,1)
        for layer in (self.fc1,self.fc2,self.actor,self.critic):
            nn.init.orthogonal_(layer.weight, gain=0.01 if layer is self.actor else 1.)
            nn.init.zeros_(layer.bias)

    def forward(self,x):
        h1=torch.tanh(self.fc1(x)); h2=torch.tanh(self.fc2(h1))
        return self.actor(h2), self.critic(h2).squeeze(-1)

    @torch.no_grad()
    def inspect(self,x):
        h1=torch.tanh(self.fc1(x)); h2=torch.tanh(self.fc2(h1))
        logits=self.actor(h2); value=self.critic(h2)
        return {'activations':[x.tolist(),h1.tolist(),h2.tolist(),logits.softmax(-1).tolist(),value.tolist()],
                'weights':[l.weight.tolist() for l in (self.fc1,self.fc2,self.actor,self.critic)],
                'value':float(value.item())}

    def gradients(self):
        return {name:float(layer.weight.grad.norm()) if layer.weight.grad is not None else None for name,layer in [('hidden_1',self.fc1),('hidden_2',self.fc2),('actor',self.actor),('critic',self.critic)]}
