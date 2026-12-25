"""Post-selection interventions only. Outputs cannot enter the training dataset."""
import torch

from .data12 import WEIGHTS
from .diagnose11 import branch
from .plan11 import plan
from .policy12 import restore
from .review12 import write
from .school11 import course, start


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    records = []
    c = course("monza")
    c.target = plan("monza", "cem11", 0.)
    for key in ("E-42","TD3-137","SAC-137","TD3-271","SAC-271"):
        model = restore(WEIGHTS/f"{key}.pt")
        def command(obs):
            return model(obs)[0]
        trace, ok = branch(c, command, start(c), 5500, "student")
        if ok:
            print(key, "no early failure")
            continue
        failure = trace[-1][0][31]
        goal = failure+120.
        for seconds in (1,2,5,8):
            window = trace[-seconds*25:]
            origin = window[0][0]
            for mode in ("student","steer","pedal","both"):
                frames,_ = branch(c,command,origin,len(window)+250,mode)
                reached = max(s[0][31] for s in frames)
                records.append(dict(model=key,track="monza",issue_m=round(failure,1),
                                    before_s=seconds,from_m=round(origin[31],1),expert=mode,
                                    reached_m=round(reached,1),passed=int(reached>=goal)))
    write("interventions.csv",records)


if __name__ == "__main__":
    main()
