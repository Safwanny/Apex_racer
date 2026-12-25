"""Race timing by interpolated first passage at equal distance."""

from bisect import bisect_left


def lap_time(seconds):
    m, ms = divmod(round(seconds * 1000), 60000)
    return f"{m}:{ms // 1000:02d}.{ms % 1000:03d}"


class Passage:
    def __init__(self):
        self.distance = [0.0]
        self.time = [0.0]

    def update(self, d, t):
        if d > self.distance[-1]:
            self.distance.append(d)
            self.time.append(t)

    def at(self, d):
        j = bisect_left(self.distance, d)
        if j == 0:
            return 0.0
        if j >= len(self.time):
            return self.time[-1]
        a = self.distance[j - 1]
        w = (d - a) / (self.distance[j] - a)
        return self.time[j - 1] + w * (self.time[j] - self.time[j - 1])


def eligible(t):
    return (
        not t.invalid
        and all(r["outcome"] == "lap" for r in t.results)
        and t.outcome in (None, "lap")
    )


def distance(t, length):
    return (len(t.results) - int(bool(t.outcome))) * length + max(0.0, t.progress)


def classification(cars, length):
    def rank(i):
        t = cars[i]
        return (
            eligible(t),
            t.outcome == "lap",
            -t.car.data.time if t.outcome == "lap" else distance(t, length),
        )

    return sorted(range(len(cars)), key=rank, reverse=True)


def gaps(cars, length):
    """Clock keeps running through a stop. Invalid cars cannot lead the classification."""
    valid = [cars[i] for i in classification(cars, length) if eligible(cars[i])]
    leader = valid[0] if valid else None
    out = []
    for t in cars:
        if t.outcome and t.outcome not in ("lap", "off track"):
            out.append("DNF")
        elif t not in valid:
            out.append("INVALID")
        elif t is leader:
            out.append("LEADER")
        else:
            passed = leader.car.data.time if t.outcome else leader.passage.at(distance(t, length))
            out.append(f"+{max(0.0, t.car.data.time - passed):.3f} s")
    return out
