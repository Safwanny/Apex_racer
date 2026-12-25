"""Native Tk engineering plots. Measurements retain physical units and original axes."""

import numpy as np
from scipy.signal import welch

from .circuits import VALID08

INK = "#172a30"
GREEN = "#007b69"
ORANGE = "#bf4a24"
GREY = "#536b75"
BLUE = "#2764ad"
LINE = "#d8e3e5"


def text(c, x, y, value, size=9, col=GREY, anchor="w", bold=False, **kw):
    c.create_text(
        x,
        y,
        text=value,
        anchor=anchor,
        fill=col,
        font=("Segoe UI", size, "bold" if bold else "normal"),
        **kw,
    )


def panel(c, top, bottom, label, xmax, series, xmin=0, bounds=None, points=False, envelope=None):
    """Plot separate line segments for gaps in validation. Never bridge invalid laps."""
    left, right = 84, c.winfo_width() - 32
    y0, y1 = top + 27, bottom - 10
    vals = np.concatenate([np.asarray(y) for _, y, _ in series])
    if bounds is None:
        good = vals[np.isfinite(vals)]
        lo, hi = (min(0.0, good.min()), max(0.0, good.max())) if len(good) else (0.0, 1.0)
        if lo == hi:
            hi += 1.0
    else:
        lo, hi = bounds
    text(c, 24, top + 6, label, 9, INK, bold=True)

    def X(x):
        return left + (right - left) * (x - xmin) / max(1e-8, xmax - xmin)

    def Y(y):
        return y1 - (y1 - y0) * (y - lo) / (hi - lo)

    mid = 0.0 if lo < 0 < hi and min(-lo, hi) / (hi - lo) > 0.19 else (hi + lo) / 2
    for v in np.unique([lo, hi, mid]):
        line = Y(v)
        c.create_line(left, line, right, line, fill=LINE if v else "#a5b7bc")
        text(
            c,
            left - 9,
            line,
            f"{v:.4f}" if hi - lo < 0.1 else f"{v:.2f}" if hi - lo < 10 else f"{v:.1f}",
            anchor="e",
        )
    for x in np.linspace(left, right, 6):
        c.create_line(x, y0, x, y1, fill=LINE, dash=(1, 5))
    if envelope is not None:
        x, a, b = envelope
        px = np.r_[X(x), X(x[::-1])]
        py = np.r_[Y(a), Y(b[::-1])]
        if len(px) >= 4:
            c.create_polygon(*np.c_[px, py].ravel().tolist(), fill="#beddd7", outline="")
    for x, y, col in series:
        x, y = np.asarray(x), np.asarray(y)
        mask = (x >= xmin) & (x <= xmax) & np.isfinite(y)
        for i, j in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2):
            xy = np.c_[X(x[i:j]), Y(y[i:j])]
            if j - i >= 2:
                c.create_line(*xy.ravel().tolist(), fill=col, width=1.65)
            if points or j - i == 1:
                for a, b in xy:
                    c.create_oval(a - 2.6, b - 2.6, a + 2.6, b + 2.6, fill=col, outline="")


def axis(c, y, lo, hi, unit):
    for x, v in zip(np.linspace(84, c.winfo_width() - 32, 6), np.linspace(lo, hi, 6)):
        text(c, x, y, f"{v:.2g}{unit}" if hi < 1 else f"{v:,.1f}{unit}", anchor="center")


def bins(rows, width=100):
    """Non-overlapping rollout blocks weighted by actual control ticks, including short tails."""
    x = np.array([int(r["step"]) for r in rows])
    ticks = np.diff(np.r_[0, x])
    if np.any(ticks <= 0):
        raise ValueError("Non-increasing training steps")
    reward = np.array([float(r["avg_reward"]) for r in rows])
    out = []
    for i in range(0, len(x), width):
        sl = slice(i, i + width)
        r = reward[sl]
        block = rows[sl]
        counts = [sum(int(z[k]) for z in block) for k in ("legal", "invalid", "failures")]
        out.append(
            [
                x[sl][-1] / 1e6,
                np.average(r, weights=ticks[sl]),
                min(r),
                max(r),
                counts[0] * 100 / sum(counts) if sum(counts) else np.nan,
                sum(float(z["cost"]) for z in block) * 1000 / ticks[sl].sum(),
                np.mean([float(z["penalty"]) for z in block]),
            ]
        )
    return np.array(out).T


def training(c, rows, checks, folder, mode, episodes=None):
    w, h = c.winfo_width(), c.winfo_height()
    if w < 300 or h < 340:
        return
    x, mean, low, high, legal, cost, weight = bins(rows)
    end = x[-1]
    title = (
        "PPO-09"
        if (folder / "architecture.txt").exists()
        and (folder / "architecture.txt").read_text().strip() == "ppo09"
        else "PPO-08"
    )
    text(c, 23, 27, f"{title}     /     {mode}", 15, INK, bold=True)
    text(c, w - 25, 27, f"{int(rows[-1]['step']):,} control ticks", 11, INK, "e", True)
    base = 87

    def draw(i, *args, **kw):
        band = (h - base - 40) / 3
        panel(c, base + i * band, base + (i + 1) * band, *args, **kw)

    if mode == "High-speed steering":
        if not checks or "fast_rate_deg_s" not in checks[0]:
            text(
                c, 24, 85, "This run did not log high-speed validation. Use Analyze for saved laps."
            )
            return
        text(
            c,
            24,
            59,
            "Validation above 160 km/h. Each dot averages circuits with high-speed running.",
        )
        groups = {}
        for r in checks:
            groups.setdefault(int(r["step"]), []).append(r)
        for i, (key, label) in enumerate(
            [
                ("fast_rate_deg_s", "Steering rate RMS  /  °/s"),
                ("fast_step99_deg", "99th percentile change per control tick  /  °"),
                ("fast_reversals_s", "Rapid reversals  /  s"),
            ]
        ):
            pts = []
            for step, batch in groups.items():
                if len(batch) != len(VALID08):
                    continue
                q = [float(r[key]) for r in batch if float(r["fast_s"]) > 0]
                pts.append((step / 1e6, np.mean(q) if q else np.nan))
            if pts:
                xx, yy = np.asarray(pts).T
                draw(i, label, end, [(xx, yy, GREEN)], points=True)
    elif mode == "Episode returns":
        if not episodes:
            text(
                c,
                24,
                80,
                "No episode returns were logged for this run. Per-tick rewards are in Training signals.",
            )
            return
        text(
            c,
            24,
            59,
            "Completed training episodes, including rolling starts and failures. Means per 100 episodes.",
        )
        xp = []
        returns = []
        duration = []
        legal_pct = []
        for i in range(0, len(episodes), 100):
            batch = episodes[i : i + 100]
            xp.append(int(batch[-1]["step"]) / 1e6)
            returns.append(np.mean([float(r["reward"]) for r in batch]))
            duration.append(np.mean([int(r["ticks"]) * 0.04 for r in batch]))
            legal_pct.append(100 * np.mean([r["outcome"] == "lap" for r in batch]))
        for i, (label, y) in enumerate(
            [
                ("Episode return", returns),
                ("Episode duration   /   s", duration),
                ("Legal finishes   /   %", legal_pct),
            ]
        ):
            draw(i, label, end, [(xp, y, GREEN)], bounds=(0, 100) if i == 2 else None)
    elif mode == "Training signals":
        text(
            c,
            24,
            59,
            "100 updates per block. Shading spans the raw values. The last block can be shorter.",
        )
        limits = min(low.min(), 0), max(0, high.max()) + 1.0e-10
        draw(
            0,
            "Reward per tick   /   weighted mean and range",
            end,
            [(x, mean, GREEN)],
            bounds=limits,
            envelope=(x, low, high),
        )
        draw(
            1,
            "Legal training finishes   /   % of ended episodes",
            end,
            [(x, legal, GREEN)],
            bounds=(0, 100),
        )
        draw(2, "Track-limit cost   /   1,000 ticks", end, [(x, cost, ORANGE)])
    elif mode == "Optimizer":
        text(c, 24, 59, "100-update means. KL measures the change in the policy during an update.")
        for i, (k, name) in enumerate(
            [
                ("kl", "Approximate KL"),
                ("noise", "Exploration standard deviation"),
                ("lr", "Actor learning rate   /   × 10⁻⁶"),
            ]
        ):
            y = np.array(
                [
                    np.mean([float(z[k]) for z in rows[j : j + 100]])
                    for j in range(0, len(rows), 100)
                ]
            )
            draw(i, name, end, [(x, y * (1e6 if k == "lr" else 1), GREEN)])
    else:
        text(c, 24, 58, "100-update blocks. Validation uses fixed clean laps with no exploration.")
        draw(0, "Training reward   /   tick-weighted trend", end, [(x, mean, GREEN)])
        if checks:
            names = VALID08
            grouped = {}
            for r in checks:
                grouped.setdefault(int(r["step"]), {})[r["track"]] = r
            complete = [(i, r) for i, r in grouped.items() if len(r) == len(names)]
            if complete:
                xx = np.array([i / 1e6 for i, r in complete])
                ok = np.array([sum(q["outcome"] == "lap" for q in r.values()) for _, r in complete])
                rms = np.degrees(
                    [np.mean([float(q["steer_rms"]) for q in r.values()]) for _, r in complete]
                )
                draw(
                    1,
                    f"Legal validation laps   /   {len(names)} circuits",
                    end,
                    [(xx, ok, BLUE)],
                    bounds=(0, len(names)),
                    points=True,
                )
                draw(
                    2,
                    "Validation steering rate   /   mean RMS, °/s",
                    end,
                    [(xx, rms, ORANGE)],
                    points=True,
                )
        else:
            text(c, 24, h * 0.6, "Waiting for the first validation batch.")
    axis(c, h - 21, 0, end, "M")


def validation(c, checks):
    w, h = c.winfo_width(), c.winfo_height()
    text(c, 23, 26, "Validation     /     Pace by circuit", 15, INK, bold=True)
    text(
        c,
        23,
        55,
        "Gap to teacher (%)   /   Negative is faster. Red marks below each axis are invalid attempts.",
    )
    if not checks:
        return
    steps = sorted({int(r["step"]) for r in checks})
    end = max(steps) / 1e6 or 1
    x = np.array(steps) / 1e6
    for i, name in enumerate(VALID08):
        src = {int(r["step"]): r for r in checks if r["track"] == name}
        y = np.array([float(src.get(j, {}).get("gap_pct") or "nan") for j in steps])
        band = (h - 122) / len(VALID08)
        a, b = 80 + i * band, 80 + (i + 1) * band
        panel(
            c,
            a,
            b,
            name.title() + f"    /    {np.isfinite(y).sum()} legal of {len(src)}",
            end,
            [(x, y, GREEN)],
            points=True,
        )
        for t in (j for j in src if src[j]["outcome"] != "lap"):
            z = 84 + (w - 116) * t / 1e6 / end
            c.create_rectangle(z - 2, b - 8, z + 2, b - 3, fill=ORANGE, outline="")
    axis(c, h - 21, 0, end, "M")


def spectrum(f):
    dt = np.median(np.diff(f[:, 0]))
    if dt <= 0 or len(f) < 32:
        raise ValueError("At least 32 regular telemetry samples needed.")
    freq, power = welch(np.degrees(f[:, 5]), fs=1 / dt, nperseg=min(512, len(f)), detrend="linear")
    return freq, 10 * np.log10(np.maximum(1e-10, power))


def engineering(c, f, title, other, ref, view, zoom=None):
    """Time domain for chatter. Track distance for lap comparison."""
    w, h = c.winfo_width(), c.winfo_height()
    if w < 325 or h < 340:
        return
    text(c, 24, 24, title, 12, INK, bold=True)
    text(c, 24, 52, "Selected", 10, GREEN, bold=True)
    text(c, 123, 52, ref, 10, ORANGE, bold=True)
    text(
        c,
        w - 25,
        52,
        "Full trace   /   Welch power density"
        if view == "Steering spectrum"
        else "Drag to zoom   /   Right click to reset",
        9,
        GREY,
        "e",
    )
    steer = view == "Steering stability"
    if view == "Steering spectrum" and min(len(f), len(other)) < 32:
        text(c, 24, 120, "A longer trace is required for frequency analysis.")
        return
    if steer:
        if min(len(f), len(other)) < 2:
            text(c, 24, 120, "A longer trace is required for frequency analysis.")
            return

        def values(a):
            ang = np.degrees(a[:, 5])
            rate = np.r_[0.0, np.diff(ang) / np.maximum(1e-6, np.diff(a[:, 0]))]
            return a[:, 0], (a[:, 4] * 3.6, ang, rate, np.degrees(a[:, 55]))

        x, ys = values(f)
        u, zs = values(other)
        labels = [
            "Speed  /  km/h",
            "Road wheel angle  /  °",
            "Steering rate  /  °/s",
            "Body sideslip  /  °",
        ]
        unit = " s"
    elif view == "Steering spectrum":
        a, b = spectrum(f)
        x, y = spectrum(other)
        end = min(a[-1], x[-1])
        panel(
            c,
            95,
            h - 50,
            "Steering power    /    dB relative to 1 deg²/Hz   ·   Higher peaks indicate repeated movement",
            end,
            [(x, y, ORANGE), (a, b, GREEN)],
        )
        px = 84 + (w - 116) * 5 / end
        c.create_line(px, 123, px, h - 60, dash=(4, 4), fill=BLUE)
        text(c, px + 7, 138, "5 Hz planner", 9, BLUE)
        axis(c, h - 28, 0, end, " Hz")
        return
    else:

        def values(a):
            d, ix = np.unique(np.maximum.accumulate(a[:, 7]), return_index=True)
            return d, (a[ix, 4] * 3.6, a[ix, 6] * 100, a[ix, 14] / 9.81, a[ix, 15] / 9.81, a[ix, 0])

        x, ys = values(f)
        u, zs = values(other)
        labels = [
            "Speed  /  km/h",
            "Throttle (+) and brake (−)  /  %",
            "Longitudinal acceleration  /  g",
            "Lateral acceleration  /  g",
            "Lap delta  /  s    ·    Negative is faster",
        ]
        unit = " m"
    lo, hi = max(x[0], u[0]), min(x[-1], u[-1])
    if zoom is not None:
        lo, hi = max(lo, zoom[0]), min(hi, zoom[1])
    if hi <= lo:
        text(c, 24, 120, "No shared forward travel at this position.")
        return
    band = (h - 118) / len(labels)
    xx = np.linspace(lo, hi, max(500, int(2 * w)))
    readings = []
    for i, (label, a, b) in enumerate(zip(labels, ys, zs)):
        top = 78 + i * band
        first, second = np.interp(xx, x, a), np.interp(xx, u, b)
        if "delta" in label:
            series = [(xx, first - second, GREEN)]
        else:
            series = [(xx, second, ORANGE), (xx, first, GREEN)]
        readings.append((top, series))
        panel(c, top, top + band, label, hi, series, xmin=lo)
    axis(c, h - 20, lo, hi, unit)

    def cursor(e):
        c.delete("cursor")
        if not 84 <= e.x <= w - 32:
            return
        j = round((len(xx) - 1) * (e.x - 84) / (w - 116))
        c.create_line(e.x, 90, e.x, h - 48, fill=GREY, dash=(3, 3), tags="cursor")
        text(c, w - 25, 24, f"{xx[j]:.2f}{unit}", 10, INK, anchor="e", tags="cursor")
        for top, series in readings:
            for index, (_, y, col) in enumerate(reversed(series)):
                text(
                    c,
                    w - 36 - 104 * index,
                    top + 6,
                    f"{y[j]:+.2f}",
                    10,
                    col,
                    "e",
                    True,
                    tags="cursor",
                )

    c.bind("<Motion>", cursor)
    c.bind("<Leave>", lambda e: c.delete("cursor"))
    c.axis_range = (lo, hi)
