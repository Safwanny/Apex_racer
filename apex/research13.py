"""Small, read-only views. The dashboard never starts training during a repaint."""
from collections import defaultdict
import csv
import json

from . import ROOT
from .drivers import GP13_NAMES, LABELS, SEVEN
from .research import INK, GREEN, MUTED, RED

OUT = ROOT / "results/gp13"
VIEWS = ("Standings", "Lap times", "Recovery", "Training")
NOTES = (
    "Each car finished the same 15 dry circuits. Negative gaps mean faster than CEM-11. Steering is measured at 160 km/h and above.",
    "Standing starts in clean conditions. Each row uses the same circuit. Room is the smallest sampled distance to losing the last tyre over the limit.",
    "Four flying laps and eight disturbances. Room is the smallest sampled margin in the disturbance tests.",
    "Each spatial search ran three independent starts and a refinement. Ticks count simulated controls, including every candidate. Neural updates are separate.",
)


def rows(name):
    with (OUT/f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def table(view, track):
    if view == "Lap times":
        lap = {r["model"]:r for r in rows("laps") if r["track"]==track}
        data = [(GP13_NAMES[r["model"]], f'{float(l["legal_s"]):.2f}', f'{float(l["gap"]):+.2f}',
                 f'{float(l["max_kmh"]):.1f}',f'{float(l["min_room"]):.3f}')
                for r in SEVEN for l in [lap[r["record"]]]]
        return ("Driver","Lap s","Δ %","km/h","Room m"),sorted(data,key=lambda d:float(d[1]))
    if view == "Recovery":
        return ("Driver","Flying","Kicks","Room m"), [
            (GP13_NAMES[r["model"]],f'{r["fly"]}/4',f'{r["kicks"]}/8',f'{r["kick_room"]:.3f}') for r in SEVEN]
    if view == "Training":
        data = []
        for r in SEVEN:
            name = r["model"]
            fit = OUT/f"fit-{name}.json"
            update = f'Epoch {json.loads(fit.read_text())["selected"]}' if fit.exists() else "Spatial"
            if (OUT/f"rl/{name}.json").exists():
                update = "RL"
            parent = r["parent"]
            origin = "PPO-09 final" if parent == "final09" else LABELS.get(parent, parent).split()[0]
            data.append((GP13_NAMES[name],origin,f'{r["ticks"]/1e6:.2f}M',update))
        return ("Driver","Parent","Ticks","Extra fit"),data
    return ("Driver","Legal","Δ %","°/s","Rev/s","Pedal/s"), [
        (GP13_NAMES[r["model"]],f'{r["legal"]}/15',f'{r["gap"]:+.3f}',f'{r["steer"]:.2f}',
         f'{r["reversals"]:.3f}',f'{r["pedal"]:.2f}') for r in sorted(SEVEN,key=lambda r:r["gap"])]


def draw(c,txt,view,track):
    w,h = c.winfo_width(), c.winfo_height()
    if w<400 or h<250:
        return
    heads, data = table(view,track)
    title = track.title() if view=="Lap times" else "Seven drivers"
    txt(c,20,30,f"{title}    /    {view}",15,INK,True)
    txt(c,20,59,"GP13     •     MuJoCo     •     recorded results",10,MUTED)
    dy = min(54,(h-112)/(len(data)+1))
    for j,row in enumerate([heads,*data]):
        y = 82+j*dy
        c.create_rectangle(14,y,w-14,y+dy,fill=INK if not j else ("#eef5f4" if j%2 else "#ffffff"),outline="")
        for i,v in enumerate(row):
            x = 26 if not i else 132+(i-.5)*(w-152)/(len(row)-1)
            tone = "#fff" if not j else INK
            if j and heads[i]=="Δ %":
                tone = GREEN if float(v)<0 else RED
            txt(c,x,y+dy/2,v,10,tone,not i or not j,"center" if i else "w")


def training(c,txt,kind):
    w,h = c.winfo_width(), c.winfo_height()
    if w<400 or h<300:
        return
    chosen = next(r for r in SEVEN if "g13"+r["model"]==kind)
    groups = defaultdict(list)
    for row in rows("training"):
        if row["model"]==chosen["model"]:
            groups[row["seed"]].append(row)
    txt(c,24,32,LABELS[kind]+"    /    Training history",15,INK,True)
    txt(c,24,64,f'{chosen["ticks"]:,} spatial control ticks   •   8 training circuits',10,MUTED)
    if not groups:
        return
    txt(c,24,105,"Best training objective so far    •    lower is better",10,INK,True)
    curves = {}
    for key, group in groups.items():
        running = float("inf")
        curves[key] = []
        for r in group:
            running = min(float(r["objective"]),running)
            curves[key].append(running)
    values = sum(curves.values(),[])
    lo,hi = min(values),max(values)
    top,bottom = 150,h-140
    for level in (lo,(lo+hi)/2,hi):
        y = bottom-(level-lo)*(bottom-top)/max(1e-8,hi-lo)
        c.create_line(79,y,w-30,y,fill="#dde4e3")
        txt(c,16,y,f"{level:.2f}",9,MUTED)
    for j,(key,curve) in enumerate(sorted(curves.items())):
        color = ("#4774c1","#9458a1","#16806d","#b54d29")[j]
        txt(c,25+j*(w-30)/4,h-69,"Refinement" if key=="913" else f"Seed {key}",9,color,True)
        for i,val in enumerate(curve):
            x,y = 84+i*(w-120)/6, bottom-(val-lo)*(bottom-top)/max(1e-8,hi-lo)
            if i:
                c.create_line(*last,x,y,fill=color,width=2)
            c.create_oval(x-3,y-3,x+3,y+3,fill=color,outline="")
            last = (x,y)
    for i in range(7):
        txt(c,84+i*(w-120)/6,bottom+20,str(i+1),9,MUTED,anchor="center")
    txt(c,24,h-31,"Generation    /    compare curves within this driver only",9,MUTED)
