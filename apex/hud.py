"""Race timing tower and driver telemetry in the MuJoCo framebuffer."""

import mujoco as mj

from .circuits import CIRCUITS
from .drivers import LABELS, paint
from .dynamics import drive_kw
from .timing import classification, gaps, lap_time

DARK = (0.035, 0.056, 0.095)
WHITE = (0.96, 0.98, 1.0)
DIM = (0.69, 0.75, 0.84)
MINT = (0.18, 0.92, 0.72)
RED = (1.0, 0.32, 0.30)
VIOLET = (0.84, 0.64, 1.0)


def instruments(sim, f, w, h):
    t = sim.session

    def box(x, y, b, d, bg, alpha=0.96):
        mj.mjr_rectangle(mj.MjrRect(x, y, b, d), *bg, alpha)

    def cell(x, y, b, d, txt, fg=WHITE, bg=DARK):
        mj.mjr_label(
            mj.MjrRect(x, y, b, d), mj.mjtFont.mjFONT_NORMAL, txt, *bg, 0.96, *fg, sim.context
        )

    if sim.has_field:
        order = classification(sim.cars, sim.track.length)
        gaps_s = gaps(sim.cars, sim.track.length)
        widths = (40, 116, 54, 112, 80, 120)
        y = h - 48
        wide = sum(widths)
        box(16, y + 34, wide, 4, RED)
        leader = sim.cars[order[0]]
        lap = len(leader.results) + int(not leader.outcome)
        cell(16, y, 128, 34, f"LAP {lap} / {sim.args.laps}", DARK, WHITE)
        cell(144, y, wide - 128, 34, CIRCUITS[sim.name][0].upper())

        def row(y, values, colors, bg):
            x = 16
            for b, value, col in zip(widths, values, colors):
                cell(x, y, b, 30, value, col, bg)
                x += b

        y -= 30
        row(y, ("P", "CAR", "LAP", "GAP", "KM/H", "LAP TIME"), [DIM] * 6, (0.09, 0.12, 0.17))
        for pos, i in enumerate(order, 1):
            car = sim.cars[i]
            y -= 31
            tone = paint(car.kind)
            gap = gaps_s[i].removesuffix(" s")
            current = car.car.data.time - car.begin
            row(
                y,
                (
                    str(pos) if gap not in ("INVALID", "DNF") else "-",
                    f"{i + 1}  {LABELS[car.kind].split()[0]}",
                    str(len(car.results) + int(not car.outcome)),
                    gap,
                    f"{car.frames[-1][4] * 3.6:.0f}",
                    lap_time(current),
                ),
                [WHITE, tone, DIM, RED if gap in ("DNF", "INVALID") else MINT, WHITE, WHITE],
                (0.13, 0.21, 0.27) if i == sim.focus else DARK,
            )
            box(16, y, 4, 30, tone)
    else:
        cell(16, h - 49, 314, 35, CIRCUITS[sim.name][0].upper())
        box(16, h - 14, 314, 4, RED)
        cell(
            16,
            h - 81,
            314,
            32,
            "REPLAY"
            if not t
            else f"LAP  {len(t.results) + int(not t.outcome)} / {sim.args.laps}     {lap_time(f[0])}",
        )
    x = w - 312
    y = 51
    color = paint(t.kind) if t else WHITE
    driver = ("MANUAL" if t.manual else LABELS[t.kind].split()[0]) if t else sim.title.split()[0]
    cell(
        x,
        y + 144,
        296,
        34,
        (f"CAR {sim.focus + 1}    /    " if sim.has_field else "") + driver,
        DARK,
        color,
    )
    cell(x, y + 109, 144, 35, f"{f[4] * 3.6:.0f} km/h")
    cell(x + 144, y + 109, 152, 35, f"{drive_kw(f[6], f[27:29]):.0f} kW", DIM)
    for k, (label, amount, bar) in enumerate(
        [("THR", max(0, f[6]), MINT), ("BRK", max(0, -f[6]), RED)]
    ):
        a = y + 81 - 27 * k
        cell(x, a, 58, 28, label, bar)
        box(x + 58, a, 174, 28, DARK)
        box(x + 62, a + 10, 166, 8, (0.15, 0.20, 0.25))
        if amount > 0:
            box(x + 62, a + 10, round(166 * min(1, amount)), 8, bar)
        cell(x + 232, a, 64, 28, f"{amount:.0%}")
    cell(x, y + 27, 296, 27, f"LAP TIME     {lap_time(f[0])}")
    best = lap_time(min(t.laps)) if t and t.laps else "--:--.---"
    cell(x, y, 296, 27, f"BEST LAP     {best}", VIOLET)
