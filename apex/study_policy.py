"""Plan-space corrections. No circuit names or lap position in the decision rule."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from . import ROOT
from .network08 import driver
from .planner08 import LAT, VEL, NL

PPO = ROOT/'runs/20261217-211848-296822-ppo09/final.pt'
IL = ROOT/'runs/20261217-185616-590331-il09/policy.pt'

def weights(road):
    strength = np.clip((abs(road[:,5]) - .009)/.012,0,1)
    return gaussian_filter1d(maximum_filter1d(strength,13,mode='wrap'),6,mode='wrap')

def install(t, name, method, a, b):
    ck = {'il':IL,'ppo':PPO}.get(method, ROOT/'results/gp10'/method/'policy.pt')
    controller = driver(name,'il09' if method=='il' else 'ppo09',ck)
    agent = controller.agent
    w = weights(controller.road)
    def corrected(i,x,h):
        y,h = agent(i,x,h)
        y[:NL] *= 1-a*w[(i+LAT)%len(w)]
        y[NL:] -= b*w[(i+VEL)%len(w)]/40
        return y,h
    controller.agent = corrected
    t.pilot.plan = None
    t.pilot.planner = controller
