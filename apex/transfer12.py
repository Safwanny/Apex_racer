"""Small RL probes from the first evolved checkpoint. Never replace the starting driver."""
import copy
import json
import time

import torch
from torch import nn

from . import rl11
from .circuits import TRAIN08, VALID08
from .data12 import OUT, WEIGHTS, RUN, atomic, sha
from .direct11 import actor, load, save, SIZE
from .fit12 import rank
from .policy12 import Policy, restore
from .review12 import replay, write
from .school11 import course, validation
from .search11 import store

LOG = OUT/"rl"
CACHE = RUN/"rl"
METHODS = {"PPO":("ppo11","masked"), "PrivPPO":("ppo11","privileged"),
           "TD3":("td311",None), "SAC":("sac11",None), "TD3BC":("offline",None)}
BATCHES = 50


def export_actor(start):
    m = actor()
    m.net[:-1].load_state_dict(start.body.state_dict())
    m.net[-1].load_state_dict(start.head.state_dict())
    probe = torch.linspace(-1, 1, 4*SIZE).view(4,SIZE)
    torch.testing.assert_close(m(probe),start(probe)[0])
    return m


def offline(key, seed, courses, val):
    """Fixed noisy E-42 transitions. Twin critic, target smoothing, delayed BC-regularised actor."""
    path = LOG/f"{key}.json"
    start = CACHE/"il11.pt"
    if path.exists():
        record = json.loads(path.read_text())
        if record["il"]!=sha(start):
            raise ValueError("Offline start changed")
        if record["finished"] and (CACHE/f"{key}.pt").exists():
            return
    torch.manual_seed(seed)
    t = time.monotonic()
    env = rl11.Environment(courses,seed)
    policy = load("il11",start)
    obs = env.inputs()
    transitions = []
    with torch.no_grad():
        for _ in range(BATCHES*rl11.H):
            a = policy(obs) + .061*torch.randn(len(obs),2)
            r,d = env.advance(a.numpy())
            nxt = env.inputs()
            transitions.append(torch.cat((obs,a,r[:,None],d[:,None],nxt),1))
            obs = nxt
    data = torch.cat(transitions)
    del transitions, env
    q = nn.ModuleList([rl11.critic(SIZE+2) for _ in range(2)])
    qtarget = copy.deepcopy(q).requires_grad_(False)
    target = copy.deepcopy(policy).requires_grad_(False)
    opt = torch.optim.Adam(policy.parameters(),lr=1e-5)
    critic_opt = torch.optim.Adam(q.parameters(),lr=4e-4)
    record = dict(algorithm="TD3+BC",seed=seed,il=sha(start),collection_ticks=len(data),
                  collection_s=round(time.monotonic()-t,3),history=[],finished=False)
    for it in range(1,16*BATCHES+1):
        x,a,r,d,nxt = data[torch.randint(len(data),(256,))].split((SIZE,2,1,1,SIZE),1)
        with torch.no_grad():
            future = target(nxt)+(.05*torch.randn_like(a)).clamp(-.1,.1)
            pair = torch.cat((nxt,future),1)
            y = r+rl11.GAMMA*(1-d)*torch.minimum(qtarget[0](pair),qtarget[1](pair))
        pair = torch.cat((x,a),1)
        rl11.update(critic_opt,sum((net(pair)-y).square().mean() for net in q))
        if it%2:
            continue
        mu = policy(x)
        value = q[0](torch.cat((x,mu),1))
        weight = 2.5/value.detach().abs().mean().clamp_min(.001)
        rl11.update(opt,-weight*value.mean()+(mu-a).square().mean())
        with torch.no_grad():
            for old,new in ((target,policy),(qtarget,q)):
                for p,w in zip(old.parameters(),new.parameters()):
                    p.lerp_(w,.01)
        if it%400 == 0:
            rows = validation(policy,val)
            if not record["history"] or rank(rows)>max(rank(h["validation"]) for h in record["history"]):
                record["selected"] = it
                save(policy,CACHE/f"{key}.pt","offline",seed,it)
            record["history"].append(dict(updates=it,elapsed=time.monotonic()-t,validation=rows))
    record["finished"] = True
    store(path,record)


def published(key, converted):
    """Reuse a verified export even when the local training cache is absent."""
    history = LOG / f"{key}.json"
    manifest = OUT / "replay" / f"{key}.json"
    weights = WEIGHTS / f"{key}.pt"
    if not (history.exists() and manifest.exists() and weights.exists()):
        return None
    record = json.loads(history.read_text())
    if not record["finished"]:
        return None
    if record["il"] != sha(converted) or json.loads(manifest.read_text())["model"] != sha(weights):
        raise ValueError(f"{key} input or exported checkpoint changed")
    return record


def fit_and_export(key, kind, seed, mode, train, val):
    if kind=="offline":
        offline(key,seed,train,val)
    else:
        rl11.train(kind,seed,BATCHES,train,val,transfer=(key,LOG,CACHE,mode))
    record = json.loads((LOG/f"{key}.json").read_text())
    m = load(kind,CACHE/f"{key}.pt")
    exported = Policy("FT",warm=False)
    exported.body.load_state_dict(m.net[:-1].state_dict())
    exported.head.load_state_dict(m.net[-1].state_dict())
    exported.aux.requires_grad_(False)
    with torch.no_grad():
        for p in exported.aux.parameters():
            p.zero_()
    path = WEIGHTS/f"{key}.pt"
    if path.exists():
        old = restore(path)
        for k,v in exported.state_dict().items():
            torch.testing.assert_close(old.state_dict()[k],v,rtol=0,atol=0)
    else:
        atomic(path,dict(variant="FT",weights=exported.state_dict(),seed=seed))
    return record


def main():
    torch.set_num_threads(1)
    for path in (LOG,CACHE):
        path.mkdir(parents=True,exist_ok=True)
    master = WEIGHTS/"E-42.pt"
    start = export_actor(restore(master))
    converted = CACHE/"il11.pt"
    if converted.exists():
        original = load("il11",converted)
        for k,v in original.state_dict().items():
            torch.testing.assert_close(v, start.state_dict()[k], atol=0, rtol=0)
    else:
        save(start,converted,"il11",42,0)
    train = {n:course(n) for n in TRAIN08}
    val = {n:course(n) for n in VALID08}
    rows = []
    for seed in (42,137,271):
        for method,(kind,mode) in METHODS.items():
            key = f"{method}-{seed}"
            record = published(key, converted)
            if record is None:
                record = fit_and_export(key, kind, seed, mode, train, val)
            result = replay(key,challenge=True)
            rows.append(dict(**result,seed=seed,algorithm=method,source=sha(master),
                             ticks=rl11.N*rl11.H*BATCHES,seconds=round(record["history"][-1]["elapsed"],3),
                             unit="updates" if kind=="offline" else "ticks",selected=record["selected"]))
            if len(rows) == 15 or not (OUT/"transfer.csv").exists():
                write("transfer.csv",rows)


if __name__ == "__main__":
    main()
