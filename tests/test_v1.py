import importlib.util
import numpy as np
import pytest
from agentrl.envs import make_env, RewardShaper
from agentrl.engine import run,evaluate
from agentrl.session import Session
@pytest.mark.parametrize('alg,env',[('ppo','grid'),('dqn','grid'),('vdn','rescue')])
def test_training_engines(alg,env):
    cfg=dict(algorithm=alg,environment=env,seed=11,steps=256,reward_mode='adaptive',shaping=1.,delay=0.)
    state={}; model,h,m=run(cfg,lambda **kw:state.update(kw)); assert m['updates']>0 and state['step']==256
    assert all(np.isfinite(v) for v in state['losses'].values()); assert state['gradients']; assert len(state['network']['weights'])==(4 if alg=='ppo' else 3)
    assert len(evaluate(model,env,10011,2,'heldout'))==2

def test_adaptive_shaping():
    s=RewardShaper('adaptive',1.); assert s.reward(1.,-.5,0.,True)==1.5; old=s.alpha; s.finish(True); assert s.alpha<old
    f=RewardShaper('fixed',1.); f.finish(True); assert f.alpha==1.

def test_rescue():
    e=make_env('rescue'); assert e.observe().shape==(3,17); e.agents=[(0,0),(2,0),(4,0)]; e.targets={(1,0),(3,0),(5,0)}; _,r,d,info=e.step([1,1,1]); assert d and info['rescued']==3 and r>0

def test_session():
    s=Session(); cfg=dict(algorithm='dqn',environment='grid',seed=11,steps=128,reward_mode='none',shaping=1.,delay=0.); assert s.start(cfg); s.thread.join(20); assert s.read()['status']=='completed',s.read()
@pytest.mark.parametrize('env,dep',[('cartpole','gymnasium'),('minigrid','minigrid')])
def test_external(env,dep):
    if importlib.util.find_spec(dep) is None: pytest.skip('External package not installed')
    e=make_env(env); obs=e.reset(); nxt,r,d,i=e.step(0); assert obs.shape==nxt.shape and np.isfinite(nxt).all(); e.close()
