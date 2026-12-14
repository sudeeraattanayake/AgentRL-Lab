import asyncio
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from agentrl.session import Session

app=FastAPI(title='AgentRL Lab',version='3.0.0')
session=Session()
class StartConfig(BaseModel):
    algorithm:Literal['ppo','dqn','vdn','qmix','mappo']='ppo'
    environment:Literal['grid','cartpole','minigrid','rescue']='grid'
    reward_mode:Literal['none','fixed','adaptive','adaptive_v2']='adaptive'
    seed:int=Field(default=11,ge=0,le=2147483647)
    steps:int=Field(default=8192,ge=128,le=100000)
    shaping:float=Field(default=1.,ge=0.,le=2.)
    delay:float=Field(default=.025,ge=0.,le=.5)

@app.get('/api/state')
def state(): return session.read()

@app.post('/api/start')
def start(config:StartConfig):
    if (config.environment=='rescue')!=(config.algorithm in ('vdn','qmix','mappo')): raise HTTPException(422,'Rescue and a multi-agent algorithm must be selected together.')
    if not session.start(config.model_dump() if hasattr(config,'model_dump') else config.dict()): raise HTTPException(409,'A training run is already active.')
    return {'accepted':True}

@app.post('/api/control/{action}')
def control(action:Literal['pause','resume','stop']):
    if not session.control(action): raise HTTPException(409,'Action unavailable in current state.')
    return {'accepted':True}

@app.websocket('/ws')
async def stream(ws:WebSocket):
    await ws.accept()
    try:
        while True:
            await ws.send_json(session.read()); await asyncio.sleep(.2)
    except (WebSocketDisconnect,RuntimeError): pass

app.mount('/',StaticFiles(directory=Path(__file__).parent/'static',html=True),name='dashboard')
