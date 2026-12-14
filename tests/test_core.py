import time
import numpy as np
import torch
from agentrl.environment import GridWorld
from agentrl.model import ActorCritic
from agentrl.trainer import TrainingSession, gae

def test_environment():
    e=GridWorld(11); e.agent=(0,0); e.goal=(1,0); e.steps=0
    assert e.observe().shape==(11,)
    _,r,d,info=e.step(0); assert not d and info['blocked'] and r<0
    _,r,d,info=e.step(1); assert d and info['success'] and r==1

def test_shaping_terminal():
    e=GridWorld(11,1.); e.agent=(0,0); e.goal=(1,0); e.steps=0
    _,r,d,_=e.step(1); assert d and np.isclose(r,1+1/12)

def test_gae_terminal():
    a,r=gae([1.,2.],[0.,0.],[True,True],99.); assert np.allclose(a,[1.,2.])

def test_model():
    model=ActorCritic(); x=torch.zeros(11); n=model.inspect(x)
    assert [len(a) for a in n['activations']]==[11,16,12,4,1]
    assert abs(sum(n['activations'][3])-1)<1e-6

def test_training():
    s=TrainingSession(); assert s.start(seed=11,steps=256,shaping=1.,delay=0.)
    s.thread.join(30); result=s.read(); assert result['status']=='completed', result.get('error')
    assert result['step']==256 and result['update']==2 and result['network']
    assert all(np.isfinite(v) for v in result['losses'].values())
    assert all(np.isfinite(v) for v in result['gradients'].values())
