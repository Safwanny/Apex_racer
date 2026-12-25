"""Matched direct-control PPO, SAC and TD3 experiments. All use the same frozen IL start."""
import argparse
import copy
import hashlib
import time


import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .car import STEER
from .circuits import TRAIN08, VALID08
from .direct11 import SIZE, load, observe, save
from .school11 import course, start, step, rank, validation
from .plan11 import MODELS, OUT
from .search11 import store
from . import ROOT

N, H = 16, 64
GAMMA = .995
ALGORITHMS = ("ppo11", "td311", "sac11")


def critic(size):
    return nn.Sequential(nn.Linear(size,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))


def advantages(reward, done, value, bootstrap):
    carry = 0.
    out = torch.empty_like(reward)
    for t in reversed(range(len(reward))):
        discount = GAMMA*(1.-done[t])
        carry = reward[t]+discount*(bootstrap+.95*carry)-value[t]
        out[t] = carry
        bootstrap = value[t]
    return out


class Environment:
    def __init__(self, courses, seed):
        if any(n not in TRAIN08 for n in courses):
            raise ValueError("Only training tracks may supply replay")
        self.courses = list(courses.values())
        self.random = np.random.default_rng(seed)
        self.index = np.arange(N)%len(courses)
        self.states = np.stack([start(self.courses[j]) for j in self.index])
        self.previous = np.zeros(N)

    def inputs(self):
        return torch.from_numpy(np.stack([observe(st,self.courses[j].road,int(st[29]))
                                          for st,j in zip(self.states,self.index)]))

    def critic_inputs(self, obs, mode):
        if mode is None:
            return obs
        # The control group gets the same number of critic parameters.
        extra = torch.zeros(len(obs), 4)
        if mode == "privileged":
            for i,(st,j) in enumerate(zip(self.states,self.index)):
                c = self.courses[j]
                gate = int(st[29])
                for k, shift in enumerate((0,10)):
                    idx = (gate + shift) % len(c.road)
                    dx,dy = c.target[idx,:2]-c.road[idx,:2]
                    extra[i,2*k] = float((dy*c.road[idx,2]-dx*c.road[idx,3])/5)
                    extra[i,2*k+1] = float(c.target[idx,6]/50)
        return torch.cat((obs,extra),1)

    def advance(self, actions):
        rewards = np.empty(N,np.float32)
        ends = np.empty(N,np.float32)
        for i,(st,j) in enumerate(zip(self.states,self.index)):
            c = self.courses[j]
            old, pedal = st[27]/STEER, st[28]
            hit,cut,finished,ds = step(st,c.args[0],c.args[-1],actions[i])
            change = st[27]/STEER-old
            speed = np.hypot(st[3],st[4])
            stalled = (st[32]>100 and st[31]<10) or st[32]>=5000
            failed = hit or cut or stalled
            ends[i] = failed or finished
            rewards[i] = (ds/50-.04 - (.04+.1*(speed/50)**2)*(change-self.previous[i])**2
                          -.005*(pedal-st[28])**2 + (-3. if failed else 3. if finished else 0.))
            self.previous[i] = change
            if ends[i]:
                self.previous[i] = 0
                self.index[i] = self.random.integers(len(self.courses))
                c = self.courses[self.index[i]]
                self.states[i] = start(c,None if self.random.random()<.25 else self.random)
        return torch.from_numpy(rewards),torch.from_numpy(ends)


def update(optimizer, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]],1.)
    optimizer.step()


def train(kind, seed, batches, courses, val, *, transfer=None):
    name = f"{kind}-{seed}-{batches}"
    mode = None
    output, models = OUT, MODELS
    if transfer is not None:
        name, output, models, mode = transfer
        if mode not in (None,"privileged","masked") or (mode and kind!="ppo11"):
            raise ValueError("Invalid critic mode")
    path = output/f"{name}.json"
    temp = ROOT/"runs"/f"resume-{name}.pt"
    warm = models/"il11.pt"
    fingerprint = hashlib.sha256(warm.read_bytes()).hexdigest()
    if path.exists():
        import json
        record = json.loads(path.read_text())
        if record.get("finished") and record["il"]==fingerprint:
            print("Already finished",name)
            return
        if record["il"] != fingerprint:
            raise ValueError("Changed IL checkpoint. Choose a new seed or budget.")
    torch.manual_seed(seed)
    env = Environment(courses,seed)
    sac, ppo = kind=="sac11",kind=="ppo11"
    teacher = load("il11",warm).requires_grad_(False)
    model = copy.deepcopy(teacher).requires_grad_(True)
    sd = nn.Parameter(torch.tensor([-2.8,-2.8]),requires_grad=sac)
    policy_opt = torch.optim.Adam([*model.parameters(),sd],lr=6e-6 if ppo else 1e-5)
    q = nn.ModuleList([critic(SIZE+(4 if mode else 0) if ppo else SIZE+2) for _ in range(1 if ppo else 2)])
    q_opt = torch.optim.Adam(q.parameters(),lr=4e-4)
    q_t = copy.deepcopy(q).requires_grad_(False)
    target = copy.deepcopy(model).requires_grad_(False)
    modules = (model,policy_opt,q,q_opt,q_t,target)
    replay = torch.zeros(32768,2*SIZE+4) if not ppo else None
    clock = time.monotonic()
    record = dict(algorithm=kind,seed=seed,il=fingerprint,history=[],finished=False)
    first,elapsed = 0,0.
    if temp.exists():
        # This file is written locally by the job and contains optimizer and RNG state.
        recovery = torch.load(temp,map_location="cpu",weights_only=True)
        record = recovery["record"]
        if record["il"]!=fingerprint:
            raise ValueError("Incompatible recovery checkpoint")
        first, elapsed, replay = recovery["batch"],recovery["elapsed"],recovery["replay"]
        for obj,data in zip(modules,recovery["modules"]):
            obj.load_state_dict(data)
        for attr in ("states","index","previous"):
            setattr(env,attr,recovery[attr].numpy())
        env.random.bit_generator.state = recovery["numpy"]
        torch.set_rng_state(recovery["torch"])
        sd.data.copy_(recovery["sd"])
    x = env.inputs()
    for b in range(first,batches):
        transitions, critic_obs = [], []
        with torch.no_grad():
            for _ in range(H):
                if ppo:
                    critic_obs.append(env.critic_inputs(x,mode))
                dist = Normal(model(x),sd.exp())
                act = dist.sample()
                reward, done = env.advance(act.numpy())
                nxt = env.inputs()
                transitions.append((x,act,reward,done,nxt,dist.log_prob(act).sum(1)))
                x = nxt
        obs,a,r,d,x2,old = [torch.cat(items) for items in zip(*transitions)]
        if ppo:
            with torch.no_grad():
                critic_batch = torch.cat(critic_obs)
                values = q[0](critic_batch).view(H,N)
                adv = advantages(r.view(H,N),d.view(H,N),values,q[0](env.critic_inputs(x,mode)).flatten())
                returns = (values+adv).flatten()
                adv = ((adv-adv.mean())/(adv.std()+1e-6)).flatten()
            for _ in range(3):
                ratio = (Normal(model(obs),sd.exp()).log_prob(a).sum(1)-old).clamp(-10,10).exp()
                anchor = (model(obs)-teacher(obs)).square().mean()
                update(policy_opt,-torch.minimum(ratio*adv,ratio.clamp(.85,1.15)*adv).mean()+.3*anchor)
                update(q_opt,(q[0](critic_batch).flatten()-returns).square().mean())
        else:
            offset = b*H*N%len(replay)
            replay[offset:offset+H*N] = torch.cat((obs,a,r[:,None],d[:,None],x2),1)
            for u in range(16):
                idx = torch.randint(min((b+1)*H*N,len(replay)),(256,))
                o,ac,rew,end,next_o = replay[idx].split((SIZE,2,1,1,SIZE),1)
                with torch.no_grad():
                    if sac:
                        dist = Normal(model(next_o),sd.exp())
                        action = dist.sample()
                        ent = -.005*dist.log_prob(action).sum(1,keepdim=True)
                    else:
                        action = target(next_o)+(.05*torch.randn_like(ac)).clamp(-.1,.1)
                        ent = 0.
                    pair = torch.cat((next_o,action),1)
                    y = rew+GAMMA*(1-end)*(torch.minimum(q_t[0](pair),q_t[1](pair))+ent)
                pair = torch.cat((o,ac),1)
                update(q_opt,sum((net(pair)-y).square().mean() for net in q))
                if not sac and u%2==0:
                    continue
                mu = model(o)
                if sac:
                    dist = Normal(mu,sd.exp())
                    action = dist.rsample()
                    pair = torch.cat((o,action),1)
                    loss = (.005*dist.log_prob(action).sum(1,keepdim=True)-
                            torch.minimum(q[0](pair),q[1](pair))).mean()
                else:
                    loss = -q[0](torch.cat((o,mu),1)).mean()
                update(policy_opt,loss+.5*(mu-teacher(o)).square().mean())
                with torch.no_grad():
                    sd.clamp_(-4,-2)
                    for slow,fast in ((q_t,q),(target,model)):
                        for dst,src in zip(slow.parameters(),fast.parameters()):
                            dst.lerp_(src,.01)
        if (b+1)%25 == 0 or b+1==batches:
            steps = (b+1)*H*N
            result = validation(model,val)
            seconds = elapsed + time.monotonic()-clock
            row = dict(ticks=steps,elapsed=seconds,validation=result)
            if not record["history"] or rank(result)>max(rank(v["validation"]) for v in record["history"]):
                record["selected"] = steps
                save(model,models/f"{name}.pt",kind,seed,steps)
            record["history"].append(row)
            chk = dict(batch=b+1,record=record,modules=[m.state_dict() for m in modules],
                       elapsed=seconds,sd=sd.detach(),torch=torch.get_rng_state(),replay=replay,
                       numpy=env.random.bit_generator.state,states=torch.tensor(env.states),
                       index=torch.tensor(env.index),previous=torch.tensor(env.previous))
            torch.save(chk,temp.with_suffix(".tmp"))
            temp.with_suffix(".tmp").replace(temp)
            print(name,steps,rank(result),round(seconds),flush=True)
            store(path,record)
    record["finished"] = True
    store(path,record)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--batches",type=int,default=100)
    parser.add_argument("--methods",choices=ALGORITHMS,nargs="+",default=ALGORITHMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    courses = {n:course(n) for n in TRAIN08}
    val = {n:course(n) for n in VALID08}
    for method in args.methods:
        train(method,args.seed,args.batches,courses,val)
