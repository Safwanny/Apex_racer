"""Small training-only comparison of engineering settings for MPC-11."""
from .search11 import Course, TRAIN08, evaluate, OUT, store

if __name__ == "__main__":
    courses = {n: Course(n,1.,800,"physics",True) for n in TRAIN08}
    rows = [evaluate(courses, (a, b, lat, brake, bonus, -.2))
            for a,b in [(0.,0.),(-.15,-.15),(-.25,-.2)]
            for lat,brake,bonus in [(1.4,.6,.2),(1.8,.85,.5),(2.5,1.3,0.),(3.,1.,.6)]]
    store(OUT/"tuning.json", sorted(rows,key=lambda x:(x["failures"],x["loss"])))
