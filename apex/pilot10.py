"""Paired PPO pilots with an optional same-state steering correction cost."""
import argparse
import json
import numpy as np
from numba import njit
import torch
from .car import STEER
from .fleet08 import Fleet
from .planner08 import decode, follow, NA
from .load import Load
from .school08 import BATCH, Planner, ppo, preflight
from .study import OUT
from .study_policy import IL

@njit(cache=True)
def jump(st, aux, road, gate, previous, current):
    prev = follow(st, decode(road,gate,previous),aux.copy(),True)
    now = follow(st, decode(road,int(st[37]),current),aux.copy(),True)
    speed = np.hypot(st[3],st[4])
    weight = min(1.,max(0.,(speed-35.)/10.))
    if aux[2] >= 3:
        return 0.
    deg = np.degrees((prev[0]-now[0])*STEER)
    return weight*min(deg**2,4.)

class PilotFleet(Fleet):
    def __init__(self, config, scales):
        super().__init__(BATCH,config.seed,scales,800,'physics',continuous=True)
        self.last = np.zeros((BATCH,NA),np.float32)
        self.gate = np.full(BATCH,-1)
        self.cost = config.cost

    def step(self, actions, budget, penalty=2.):
        costs = np.zeros(BATCH)
        for i,st in enumerate(self.state):
            if self.cost and self.gate[i]>=0:
                c = self.courses[self.which[i]]
                costs[i] = jump(st,self.aux[i],c.road,self.gate[i],self.last[i],actions[i])
            self.gate[i] = int(st[37])
        self.last[:] = actions
        reward, cost, done, ticks = super().step(actions,budget,penalty)
        self.gate[done!=0] = -1
        reward -= self.cost*costs*(ticks>0)
        return reward,cost,done,ticks

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seed',type=int)
    parser.add_argument('cost',type=float)
    parser.add_argument('--steps',type=int,default=200000)
    parser.set_defaults(horizon=800,mode='physics',checks=1,stage='ppo')
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    scales = preflight(a)
    out = OUT/f'pilot-{a.seed}-{a.cost}-{a.steps}'
    out.mkdir(exist_ok=False)
    (out/'settings.json').write_text(json.dumps(dict(**vars(a),initial=IL.parent.name)))
    with Load('pilot',out):
        model = Planner()
        model.load_state_dict(torch.load(IL,map_location='cpu',weights_only=True)['weights'])
        ppo(model,a,out,PilotFleet(a,scales))
