"""Read-only study browser. UI repaints never import the trainer or load weights."""
from collections import Counter
import csv
import json

from . import ROOT
from .circuits import VALID08
from .research import INK, GREEN, MUTED, RED

OUT = ROOT / "results/gp12"
VIEWS = ("Validation", "15-track challenge", "Learning curves", "Model sizes", "Circuit detail", "Corner failures",
         "RL pilots", "Recovery", "Paired pace", "Corner margins")
NOTES = (
    "Four validation circuits. DNF counts wall impacts and stuck cars. Check cuts and legal laps before pace. Δ is the mean percentage gap to CEM-11 on paired legal laps.",
    "Only entrants with four legal validation laps qualify. Negative Δ means quicker than CEM-11. Rates include all attempts.",
    "Fast simulator. Progress ends at the first failure. The selected epoch prioritises legal laps. Loss scales differ between objectives.",
    "Actor includes the deployed control weights. Trainable includes auxiliary outputs. Time is elapsed seconds during fitting and validation.",
    "Only legal laps have a time. Progress is the percentage reached at the first recorded violation or the end of the run.",
    "Location is in metres. The nearest numbered marker within 90 m approximates the turn. Side is relative to that turn.",
    "All start from E-42. TD3BC reuses fixed data. The other methods explore online. Compare gaps on identical legal circuits.",
    "A lateral impulse after five seconds tests recovery from a disturbance. Times are seconds. Recovery alone does not establish a legal lap.",
    "Common legal laps only. The percentage uses the opponent as denominator and equal weight per circuit.",
    "Four validation circuits. Speeds are km/h at entry, turn marker and exit. Room is the smallest sampled margin in metres. Below zero means a cut. Δ room compares with CEM-11. A partial window is marked *.",
)


def rows(name):
    path = OUT / f"{name}.csv"
    if not path.is_file():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def choices(view):
    if view == "Corner margins":
        return sorted({r["model"] for r in rows("turns") if r["model"] != "cem11"})
    if view == VIEWS[2]:
        return sorted(r["model"] for r in rows("screen"))
    return sorted({r["model"] for r in rows("laps")})


GROUPS = ("Calibration and RL", "Fine-tuning", "Architecture", "Legacy planners")


def group(key):
    family = key.split("-")[0]
    if family in ("legacy", "base"):
        return GROUPS[3]
    if family in ("MLP", "Wide", "Deep", "CNN", "GRU", "LSTM"):
        return GROUPS[2]
    if family in ("R","E","PPO","PrivPPO","TD3","SAC","TD3BC"):
        return GROUPS[0]
    return GROUPS[1]


def table(view, key, track, category=None):
    if view == "Corner margins":
        turns = [r for r in rows("turns") if r["track"] == track]
        reference = {r["turn"]:float(r["legal_margin_m"]) for r in turns if r["model"] == "cem11"}
        data = []
        for r in turns:
            if r["model"] != key:
                continue
            speeds = [f'{float(r[k]):.1f}' if r[k] else "" for k in ("entry_kmh","marker_kmh","exit_kmh")]
            complete = r["complete"] == "1"
            room = float(r["legal_margin_m"])
            change = f'{room-reference[r["turn"]]:+.3f}' if complete else ""
            data.append(("Turn " + r["turn"] + ("" if complete else "*"), *speeds,
                         f"{room:.3f}", change, r["segment_s"]))
        return ("Marker","Entry","Turn","Exit","Room","Δ room","Time s"), data
    if view == "Recovery":
        return ("Model","Circuit","Outcome","Cuts","Recovery","Lap s"), [
            tuple(r[k] for k in ("model","track","outcome","cuts","recovery_s","legal_s"))
            for r in rows("recovery")]
    if view == "Paired pace":
        return ("Model","Opponent","Paired","Wins","Δ %"), [
            tuple(r[k] for k in ("model","opponent","paired","wins","gap")) for r in rows("paired")]
    if view == "RL pilots":
        return ("Model","Legal","Cuts","First %","Δ %","Time s"), [
            (r["model"], r["legal"]+"/4", r["cuts"], f'{float(r["progress"]):.2f}',
             r["gap"], r["seconds"]) for r in rows("transfer")]
    if view in VIEWS[:2]:
        records = rows("validation" if view == VIEWS[0] else "challenge")
        if category and view == "Validation":
            records = [r for r in records if group(r["model"]) == category]
        dnfs = Counter(r["model"] for r in rows("laps")
                       if r["outcome"] in ("wall","stuck") and (view != "Validation" or r["track"] in VALID08))
        return ("Model","Legal","DNF","Cuts","Δ %","°/s","Rev/s","Pedal/s"), [
            (r["model"], r["legal"]+"/"+r["attempts"], str(dnfs[r["model"]]), r["cuts"],
             f'{float(r["gap"]):+.3f}' if r["gap"] else "", *[f"{float(r[k]):.3f}" for k in
                ("steer","reversals","pedal")]) for r in records]
    if view == "Model sizes":
        return ("Model","Actor","Trainable","Epoch","Progress","Time s"), [
            tuple(r[k] for k in ("model","actor","trainable","epoch","progress","seconds"))
            for r in rows("screen")]
    if view == "Circuit detail":
        return ("Circuit","Outcome","Time s","Δ %","Cuts","First %","°/s"), [
            (r["track"].title(),r["outcome"],r["legal_s"],r["gap"],r["cuts"],r["progress"],r["steer"])
            for r in rows("laps") if r["model"] == key]
    return ("Model","Turn","Type","Side","Metres","km/h"), [
        tuple(r[k] for k in ("driver","turn","type","side","at_m","kmh"))
        for r in rows("crossings") if r["driver"]==key and r["track"]==track]


def curves(canvas, txt, width, height, key):
    if key not in choices("Learning curves"):
        txt(canvas, 20, 100, "Waiting for a completed run.", 11, MUTED)
        return
    record = json.loads((OUT/f"{key}.json").read_text())
    epochs = record["history"]
    for i, (title, values) in enumerate((
        ("Mean validation progress (%)", [sum(1 if r["legal"] else r["fraction"]
                                              for r in e["validation"].values())*25 for e in epochs]),
        ("Training loss", [e["loss"] for e in epochs])
    )):
        top = 96+i*(height-105)/2
        bottom = top+(height-105)/2 - 52
        txt(canvas, 20, top-22, title, 11, INK, True)
        canvas.create_line(48,bottom,width-32,bottom,fill=MUTED)
        previous = None
        for j,value in enumerate(values):
            x = 56+(width-108)*j/max(1,len(values)-1)
            y = bottom-value*(bottom-top-15)/max(1e-8,max(values))
            if previous:
                canvas.create_line(*previous,x,y,fill=GREEN,width=2)
            previous = (x,y)
            color = RED if j+1==record["selected"] else GREEN
            canvas.create_oval(x-4,y-4,x+4,y+4,fill=color,outline="")
            txt(canvas,x,y-12,f"{value:.3g}",9,color,anchor="center")
            txt(canvas,x,bottom+13,str(j+1),9,MUTED,anchor="center")


def draw(c, txt, view, key, track, category=None):
    w,h = c.winfo_width(), c.winfo_height()
    if w<400 or h<250:
        return
    txt(c,20,28,f"APEX-12    /    {view}",15,INK,True)
    if view == "Learning curves":
        txt(c,20,53,f"{key}    •    epoch number along the bottom    •    selected epoch in orange",9,MUTED)
        curves(c,txt,w,h,key)
        return
    heads, data = table(view,key,track,category)
    if not data:
        txt(c,20,86,"No recorded rows for this selection.",11,MUTED)
        return
    caption = f"{key}    /    {track.title()}" if view in ("Corner margins","Corner failures") else "Saved measurements    /    results/gp12"
    txt(c,20,55,caption,9,MUTED)
    dy = min(40, (h-90)/(len(data)+1))
    for j,row in enumerate([heads,*data]):
        y = 74+j*dy
        c.create_rectangle(12,y,w-12,y+dy,fill=INK if not j else ("#eef5f4" if j%2 else "#ffffff"),outline="")
        for i,value in enumerate(row):
            x = 18 if not i else 132+(i-.5)*(w-145)/(len(row)-1)
            tone = "#fff" if not j else INK
            if j and value and heads[i] == "Δ %":
                tone = GREEN if float(value)<0 else RED
            if j and value and heads[i] in ("Room", "Δ room"):
                tone = RED if float(value) < 0 else GREEN
            txt(c,x,y+dy/2,value or "—",9,tone,not j or not i,"center" if i else "w")
