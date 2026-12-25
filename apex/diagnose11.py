"""Branch the fast simulation before the first failed training turn to isolate action errors."""
import numpy as np
import torch

from .car import CONTROL, STEER
from .circuits import TRAIN08
from .direct11 import RATE, load, observe
from .school11 import course, expert, start, step
from .report11 import write


def branch(c,model,origin,limit,mode):
    st = origin.copy()
    rows = []
    for _ in range(limit):
        x = observe(st,c.road,int(st[29]))
        output = model(torch.from_numpy(x)).numpy().copy()
        label = expert(st,c.target)
        rows.append((st.copy(),output.copy(),label))
        if mode in ("steer","both"):
            output[0] = label[0]
        if mode in ("pedal","both"):
            output[1] = label[1]
        hit,cut,finished,_ = step(st,c.args[0],c.args[-1],output)
        if hit or cut:
            return rows,False
        if finished:
            break
    return rows,True


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    model = load("il11")
    results = []
    for n in TRAIN08:
        c = course(n)
        trace,legal = branch(c,model,start(c),5500,"student")
        if legal:
            continue
        window = trace[-125:]
        origin = window[0][0]
        # All comparisons must reach the same road position. Extra time allows braking.
        target = trace[-1][0][31]+35
        row = dict(track=n,teacher=c.source,first_issue_m=round(trace[-1][0][31]),
                   first_issue_s=round(len(trace)*CONTROL,2),start_m=round(origin[31]),
                   steer_error_deg=round(float(np.mean([abs(a[0]-b[0]) for _,a,b in window]))*RATE*STEER*180/np.pi,3),
                   pedal_error=round(float(np.mean([abs(a[1]-b[1]) for _,a,b in window])),3))
        for mode in ("steer","pedal","both"):
            states,_ = branch(c,model,origin,len(window)+125,mode)
            row[mode] = int(max(t[0][31] for t in states)>=target)
        results.append(row)
        print(row)
    if results:
        write("counterfactual.csv",results)


if __name__=="__main__":
    main()
