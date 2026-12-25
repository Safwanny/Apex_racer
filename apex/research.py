"""Small CSV-backed research views. No simulator or training job runs during repaint."""
import csv
import math

from . import ROOT

DATA = ROOT/"results/gp11"
VIEWS = ("Standings", "Lap by circuit", "Pace and steering", "Corner comparison", "RL pilots", "Track limits")
NAMES = dict(cem10="CEM-10",cem11="CEM-11",mpc08="MPC-08",mpc11="MPC-11",
             ppo08="PPO-08",final08="PPO-08 last",il09="IL-09",final09="PPO-09 last",
             il11="IL-11",ppo11="PPO-11",td311="TD3-11",sac11="SAC-11")
INK, GREEN, MUTED, RED = "#172a30", "#007b69", "#546970", "#b54323"


def rows(name):
    path = DATA / f"{name}.csv"
    if not path.exists():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def table(view, track, driver):
    if view == VIEWS[0]:
        return ("Driver","Legal","Δ %","Wins","°/s","Rev/s","Pedal/s"), [
            (NAMES[r["driver"]],r["legal"]+"/"+r["attempts"],r["gap"] and f'{float(r["gap"]):+.2f}',
             r["wins"],f'{float(r["steer"]):.2f}',f'{float(r["reversals"]):.3f}',f'{float(r["pedal"]):.2f}')
            for r in rows("standings")]
    if view == VIEWS[1]:
        laps = [r for r in rows("laps") if r["track"]==track]
        ref = next((float(r["seconds"]) for r in laps if r["driver"]=="cem10"),None)
        return ("Driver","Result","Time s","Δ s","Cuts","°/s"), [
            (NAMES[r["driver"]],r["outcome"],r["seconds"],
             f'{float(r["seconds"])-ref:+.2f}' if r["seconds"] and ref else "",r["violations"],f'{float(r["steer"]):.2f}')
            for r in sorted(laps,key=lambda r:float(r["seconds"] or "inf"))]
    if view == VIEWS[3]:
        data = [r for r in rows("corners") if r["track"]==track]
        base = {r["at_m"]:float(r["seconds"]) for r in data if r["driver"]=="cem10"}
        return ("Peak m","Brake m","Entry","Min","Exit","Δ s"), [
            (r["at_m"],r["first_brake_m"],r["entry_kmh"],r["min_kmh"],r["exit_kmh"],
             f'{float(r["seconds"])-base[r["at_m"]]:+.3f}')
            for r in data if r["driver"]==driver and r["at_m"] in base]
    if view == VIEWS[4]:
        return ("Driver","Seed","Ticks","Time s","Legal","Progress"), [
            (NAMES[r["driver"]],r["seed"],r["ticks"],r["seconds"],r["legal"]+"/4",r["progress"]+"%")
            for r in rows("pilots") if r["selected"]=="1"]
    return ("Driver","Crossing m","km/h","Offset m"), [
        (NAMES[r["driver"]],r["at_m"],r["kmh"],r["offset"]) for r in rows("excursions")
        if r["track"]==track and r["driver"]==driver]


def scatter(c,txt,w,h):
    data = [r for r in rows("standings") if r["gap"]]
    if not data:
        return
    left,right,top,bottom = 64,w-40,94,h-85
    for gap in (-2,-1,0,1,2):
        y = top+(gap+2.7)/5.4*(bottom-top)
        c.create_line(left,y,right,y,fill="#dbe6e7")
        txt(c,left-10,y,f"{gap:+}%",9,MUTED,anchor="e")
    for value in (2,4,8,16,32):
        x = left+math.log2(value/2)/4.5*(right-left)
        txt(c,x,bottom+15,str(value),9,MUTED,anchor="center")
    for r in data:
        x = left+math.log2(float(r["steer"])/2)/4.5*(right-left)
        y = top+(float(r["gap"])+2.7)/5.4*(bottom-top)
        color = GREEN if r["legal"]==r["attempts"] else RED
        c.create_oval(x-5,y-5,x+5,y+5,fill=color,outline="")
        leftward = x > right-100
        dy = {"final08":15,"il09":-14}.get(r["driver"],0)
        txt(c,x+(-10 if leftward else 10),y+dy,NAMES[r["driver"]],9,color,True,"e" if leftward else "w")
    txt(c,w/2,h-30,"High-speed steering rate (°/s, log scale)   •   lower left is better",9,MUTED,anchor="center")


def draw(c, txt, view, track, driver):
    w,h = c.winfo_width(), c.winfo_height()
    if w<400 or h<250:
        return
    titles = dict(zip(VIEWS,("Clean standing laps",track.title(),"Time gap vs CEM-10",
                            f"{NAMES[driver]}   /   {track.title()}","Selected pilot checkpoints",
                            f"{NAMES[driver]}   /   {track.title()}")))
    txt(c,20,30,titles[view],16,INK,True)
    if view==VIEWS[2]:
        txt(c,20,60,"Green completed every lap. Orange includes invalid attempts.",10,MUTED)
        scatter(c,txt,w,h)
        return
    headers,data = table(view, track, driver)
    txt(c,20,61,"Validation only" if view==VIEWS[4] else "Time differences use legal laps only.",10,MUTED)
    if not data:
        txt(c,20,116,"No matching records for this selection.",11,INK)
        return
    dy = min(42,(h-132)/(len(data)+1))
    for j,row in enumerate([headers,*data]):
        y = 84+j*dy
        c.create_rectangle(12,y,w-12,y+dy,fill=INK if not j else ("#f0f6f5" if j%2 else "#ffffff"),outline="")
        for i,value in enumerate(row):
            x = 20 if not i else 115+(i-.5)*(w-130)/(len(row)-1)
            color = "#ffffff" if not j else INK
            if j and headers[i].startswith("Δ") and value:
                color = RED if float(value)>0 else GREEN
            txt(c,x,y+dy/2,value or "—",9,color,not j or not i,"center" if i else "w")
    txt(c,20,h-21,"Source   /   results/gp11",9,MUTED)
