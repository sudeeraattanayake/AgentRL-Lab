import pytest,torch,numpy as np
from agentrl.engine import run,evaluate
from agentrl.networks import Mixer
from agentrl.envs import RewardShaper
@pytest.mark.parametrize('alg',['qmix','mappo'])
def test_new_algorithms(alg):
    cfg=dict(algorithm=alg,environment='rescue',seed=11,steps=256,reward_mode='adaptive_v2',shaping=1.,delay=0.)
    s={}; model,h,m=run(cfg,lambda **kw:s.update(kw)); assert m['updates']>0 and s['step']==256
    assert all(np.isfinite(v) for v in s['losses'].values()); assert len(evaluate(model,'rescue',10011,2,'heldout'))==2
    assert any(k.startswith('mixer' if alg=='qmix' else 'central') for k in s['gradients'])
def test_monotonic_mixer():
    m=Mixer(51); q=torch.randn(8,3,requires_grad=True); state=torch.randn(8,51); m(q,state).sum().backward(); assert (q.grad>=0).all()
def test_episode_potential_telescoping():
    for mode in ('fixed','adaptive','adaptive_v2'):
        s=RewardShaper(mode,1.); phi=[-.7,-.4,-.2,0.]; a=s.alpha
        f=sum(.99**i*s.reward(0.,phi[i],phi[i+1],i==2) for i in range(3)); assert abs(f+a*phi[0])<1e-8
        for _ in range(100):
            prev=s.alpha; s.finish(True)
            if mode=='adaptive_v2': assert abs(s.alpha-prev)<=.050001 and s.alpha>=.25

def test_api_websocket():
    from fastapi.testclient import TestClient
    from app import app,session
    with TestClient(app) as c:
        assert c.get('/').status_code==200
        assert c.post('/api/start',json={'algorithm':'qmix','environment':'grid'}).status_code==422
        assert c.post('/api/start',json={'algorithm':'mappo','environment':'rescue','steps':256,'delay':0}).status_code==200
        session.thread.join(20); assert not session.thread.is_alive()
        with c.websocket_connect('/ws') as ws:
            state=ws.receive_json(); assert state['status']=='completed'; assert state['step']==256; assert state['network']['output_kind']=='probability'
