"""Single local entry point for driving, testing, training and trace analysis."""

import csv
import os
import subprocess
import sys
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import psutil

from . import ROOT, charts, research, research12, research13
from .circuits import CIRCUITS, ROSTER, TRAIN08, UNSEEN08, VALID08
from .drivers import APEX12, APEX12_DEFAULT, GP13, SEVEN, HISTORICAL, DIRECT, ACTIVE, BUNDLES, LABELS, LIVERIES, NEURAL_GP, PLANNERS, checkpoints
from .timing import lap_time
from .track import track

INK = "#172a30"
PAPER = "#ffffff"
SOFT = "#f0f4f4"
MUTED = "#546970"
LINE = "#dee7e7"
ACCENT = "#007b69"
MINT = "#72e4bc"
CORAL = "#c55032"
FONT = "Segoe UI" if os.name == "nt" else "DejaVu Sans"
MONO = "Consolas" if os.name == "nt" else "DejaVu Sans Mono"
RUNS = ROOT / "runs"
BASELINE = ROOT / "results/gp08/baseline"
SPLITS = {
    f"All {len(CIRCUITS)} circuits": tuple(CIRCUITS),
    f"Training ({len(TRAIN08)})": TRAIN08,
    f"Validation ({len(VALID08)})": VALID08,
    f"Unseen ({len(UNSEEN08)})": UNSEEN08,
}


def recorded(kind, name, key=None):
    if kind in GP13:
        selected = next((r["record"] for r in SEVEN if "g13"+r["model"]==kind),kind[3:])
        return ROOT / "results/gp13/traces" / f"{selected}-{name}.npz"
    if key and key.startswith(("base-", "legacy-")):
        return ROOT / "results/gp12/traces" / f"{key}-{name}.npz"
    if kind in APEX12:
        key = key or APEX12_DEFAULT[kind]
        return ROOT / "results/gp12/traces" / f"{key}-{name}.npz"
    if kind in ("mpc11", "cem11", *DIRECT):
        return ROOT / "results/gp11" / kind / "traces" / f"{kind}-{name}.npz"
    if kind == "cem10":
        return ROOT / "results/gp10/deployed/traces" / f"cem10-{name}.npz"
    if kind in ("il09", "ppo09"):
        # Clean neural traces from the latest completed benchmark of this venue.
        found = sorted(RUNS.glob(f"*/traces/{kind}-{name}.npz"), reverse=True)
        if found:
            return found[0]
    if kind in ("mpc08", "il09", "ppo09"):
        return ROOT / "results/gp09" / kind / "traces" / f"{kind}-{name}.npz"
    folder = BASELINE.parent / "trained" if kind == "ppo08" else BASELINE
    return folder / "traces" / f"{kind}-{name}.npz"


COMPARE = (
    "Driver comparison",
    "Steering stability",
    "Steering spectrum",
    "Corner comparison",
    "Line and lap delta",
)

COURSES = {k: v[0] for k, v in CIRCUITS.items()}
SCENARIOS = {
    "Clean dry lap": "clean",
    "Dry": "dry",
    "Reduced grip": "grip",
    "GNSS outage": "blackout",
    "Skid recovery": "recovery",
    "Combined stress": "stress",
    "Lap memory on": "memory",
    "Lap memory off": "fixed",
}
STRENGTH = {
    "Pace": "Fastest mean lap. Watch the narrow margin in Austria.",
    "Balance": "Fastest under all three smoothness targets.",
    "Steering": "Lowest steering rate of the seven. Little room at Hungary T7.",
    "Recovery": "Most room under disturbances.",
    "Pedals": "Gentlest pedal changes of the seven.",
    "Slow bends": "Strong at low speed. Fewest high-speed steering reversals.",
    "Fast bends": "Quick in fast corners with extra room through chicanes.",
}
DESCRIBE = {
    **{"g13"+r["model"]: f'{STRENGTH[r["slot"]]} 15 legal laps, {r["gap"]:+.2f}% mean time versus CEM-11. '
       f'High-speed steering {r["steer"]:.2f}°/s. Eight disturbance tests passed.' for r in SEVEN},
    "apex12": "Direct neural controls at 25 Hz. Choose a study checkpoint. Experimental drivers can leave the track.",
    "apex12r": "A neural speed correction on the CEM-11 line. The classical tracker steers the car.",
    "mpc11": "Plans linked bends with extra braking reserve and a variable speed envelope.",
    "cem11": "Searches line displacement, exit positioning and speed together.",
    **{k: "Experimental direct steering and pedal control at 25 Hz. See Research for validation." for k in DIRECT},
    "ppo08": "Plans a path and speed five times a second. Clean dry laps only.",
    "cem10": "Cross-entropy search learned a speed profile over the MPC-08 line. Tight chicanes retain the original speeds.",
    "mpc08": "Plans speed from available grip and gradient, with extra line clearance and faster recovery after a slide.",
    "il09": "Learns a continuous driving line from MPC-08 demonstrations.",
    "ppo09": "Optimises lap pace with continuous path updates and steering control.",
}
LONG_RUNS = {
    "Review / 10M steps": 10000000,
    "Long / 100M steps": 100000000,
    "Extended / 200M steps": 200000000,
}


def label(parent, text="", size=10, fg=INK, bold=False, **kw):
    return tk.Label(
        parent,
        text=text,
        bg=parent["bg"],
        fg=fg,
        bd=0,
        anchor="w",
        font=(FONT, size, "bold" if bold else "normal"),
        **kw,
    )


def button(parent, text, command, primary=False):
    return tk.Button(
        parent,
        text=text,
        command=command,
        font=(FONT, 11, "bold"),
        relief="flat",
        bd=0,
        cursor="hand2",
        bg=ACCENT if primary else SOFT,
        fg=PAPER if primary else INK,
        activebackground=MINT,
        activeforeground=INK,
        pady=8,
        highlightthickness=0,
    )


def choice(parent, name, var, values, callback=None):
    if name:
        label(parent, name, 10, MUTED, True).pack(fill="x", pady=(12, 5))
    box = ttk.Combobox(
        parent, state="readonly", textvariable=var, values=list(values), font=(FONT, 11)
    )
    box.pack(fill="x")
    if callback:
        box.bind("<<ComboboxSelected>>", lambda _: callback())
    return box


def check(parent, name, var):
    tk.Checkbutton(
        parent,
        text=name,
        variable=var,
        bg=PAPER,
        fg=INK,
        font=(FONT, 10),
        activebackground=PAPER,
        anchor="w",
        highlightthickness=0,
    ).pack(fill="x", pady=1)


def txt(c, x, y, value, size=10, color=MUTED, bold=False, anchor="w", mono=False):
    c.create_text(
        x,
        y,
        text=value,
        anchor=anchor,
        fill=color,
        font=(MONO if mono else FONT, size, "bold" if bold else "normal"),
    )


def course(c, name):
    t = track(name)
    w, h = c.winfo_width(), c.winfo_height()
    if w < 100 or h < 200:
        return
    c.delete("all")
    p = t.g[:, :2]
    top, bottom = 98, h - 144
    for x in range(24, w - 23, 34):
        c.create_line(x, top, x, bottom, fill="#eff3f3")
    for y in range(top, bottom, 34):
        c.create_line(24, y, w - 24, y, fill="#eff3f3")
    txt(c, 26, 32, COURSES[name], 18, INK, True)
    widths = np.linalg.norm(t.left - t.right, axis=1)
    width = (
        f"{widths.min():.1f}–{widths.max():.1f}" if np.ptp(widths) > 0.1 else f"{widths.mean():.1f}"
    )
    info = ROSTER[name]
    txt(
        c,
        27,
        66,
        f"{t.length / 1000:.3f} km     /     {width} m wide     /     {info['turns']} turns",
        11,
    )
    scale = min((w - 115) / np.ptp(p[:, 0]), (bottom - top - 50) / np.ptp(p[:, 1]))
    xy = (p - (p.max(0) + p.min(0)) * 0.5) * scale + [w / 2, (top + bottom) / 2]
    path = np.vstack((xy[::2], xy[0])).ravel().tolist()
    for color, stroke in [("#c9d8d8", 12), (PAPER, 9), (INK, 6)]:
        c.create_line(*path, fill=color, width=stroke, joinstyle="round")
    x, y = xy[0]
    c.create_line(
        *xy[: max(5, int(56 / scale / 3))].ravel().tolist(), fill=ACCENT, width=5, arrow="last"
    )
    c.create_oval(x - 6, y - 6, x + 6, y + 6, fill=ACCENT, outline=PAPER, width=2)
    txt(c, 26, h - 112, "ELEVATION   /   TERRAIN ESTIMATE", 9, MUTED, True)
    txt(c, w - 26, h - 112, f"{np.ptp(t.z):.1f} m range", 10, INK, True, anchor="e")
    low, high = np.floor(t.z.min()), np.ceil(t.z.max())
    xs = 80 + (w - 108) * t.g[:, 4] / t.length
    ys = h - 42 - 49 * (t.z - low) / max(1.0, high - low)
    line = np.c_[xs, ys].ravel().tolist()
    c.create_polygon(80, h - 42, *line, w - 28, h - 42, fill="#d5f1ea", outline="")
    for y, width in ((h - 42, low), (h - 91, high)):
        txt(c, 26, y, f"{width:.0f} m", 9, MUTED)
        c.create_line(79, y, w - 28, y, fill=LINE)
    c.create_line(*line, fill=ACCENT, width=1.6)
    for x, frac in ((80, 0.0), ((w + 52) / 2, 0.5), (w - 28, 1.0)):
        txt(
            c,
            x,
            h - 20,
            f"{frac * t.length / 1000:.2f} km",
            9,
            MUTED,
            anchor="e" if frac == 1 else "w" if frac == 0 else "center",
        )


def telemetry(c, f, title):
    c.delete("all")
    w, h = c.winfo_width(), c.winfo_height()
    if w < 100 or h < 200:
        return
    txt(c, 24, 28, title, 13, INK, True)
    txt(
        c,
        24,
        59,
        f"{f[-1, 0]:.2f} s     /     {f[:, 4].max() * 3.6:.0f} km/h peak     /     {f[:, 11].sum():.2f} s locked",
        10,
    )
    bottom = h - 205
    x = np.linspace(65, w - 25, len(f))
    for k in (0, 100, 200, 300):
        y = bottom - k / 320 * (bottom - 106)
        c.create_line(65, y, w - 25, y, fill=LINE)
        txt(c, 54, y, str(k), 9, anchor="e", mono=True)
    txt(c, 25, 90, "SPEED   /   km/h", 9, MUTED, True)
    pts = np.c_[x, bottom - f[:, 4] * 3.6 / 320 * (bottom - 106)]
    c.create_line(*pts.ravel().tolist(), fill=ACCENT, width=2)
    for i in np.linspace(0, len(f) - 1, 5, dtype=int):
        txt(c, x[i], bottom + 16, f"{f[i, 0]:.0f}s", 9, anchor="center", mono=True)
    txt(c, 25, bottom + 49, "THROTTLE", 9, ACCENT, True)
    txt(c, 108, bottom + 49, "BRAKE", 9, CORAL, True)
    w2 = w * 0.54
    c.create_line(25, h - 85, w2, h - 85, fill=LINE)
    for sign, color in [(1, ACCENT), (-1, CORAL)]:
        pts = np.c_[np.linspace(25, w2, len(f)), h - 85 - 52 * np.maximum(0, sign * f[:, 6]) * sign]
        c.create_line(*pts.ravel().tolist(), fill=color, width=1)
    x0 = w * 0.777
    txt(c, x0, bottom + 49, "LATERAL × LONGITUDINAL  /  g", 8, MUTED, True, anchor="center")
    c.create_line(x0 - 61, h - 87, x0 + 61, h - 87, fill=LINE)
    c.create_line(x0, h - 148, x0, h - 26, fill=LINE)
    for r in (30, 60):
        c.create_oval(x0 - r, h - 87 - r, x0 + r, h - 87 + r, outline=LINE)
    for ax, ay in f[:: max(1, len(f) // 1100), 14:16]:
        x, y = x0 + ay * 30 / 9.81, h - 87 - ax * 30 / 9.81
        c.create_line(x, y, x + 2, y, fill=ACCENT if ax >= 0 else CORAL, width=2)


def detail(c, f, title, name, reference):
    """Align the two traces by forward distance, never by frame number."""
    w, h = c.winfo_width(), c.winfo_height()
    if w < 100 or h < 200:
        return
    txt(c, 24, 28, title, 13, INK, True)
    xmax = max(1.0, f[:, 7].max())
    if reference:
        path = recorded(reference, name)
        if not path.exists():
            txt(c, 24, 80, "No reference lap recorded.")
            return
        with np.load(path) as source:
            other = source["frames"]
        xmax = min(xmax, max(1.0, other[:, 7].max()))
    meters = np.linspace(0, xmax, 1400)
    x = 71 + (w - 105) * meters / xmax

    def aligned(a, channel):
        d, ix = np.unique(np.maximum.accumulate(a[:, 7]), return_index=True)
        return np.interp(meters, d, a[ix, channel])

    def plot(panel, heading, series):
        span = (h - 116) / 2
        y1 = 113 + panel * span
        y2 = y1 + span - 49
        limit = max(0.01, max(np.abs(y).max() for y, color in series))
        txt(c, 24, y1 - 22, heading, 9, MUTED, True)
        for frac in [1.0, 0.5, 0.0, -0.5, -1.0]:
            yy = y1 + (0.5 - frac / 2) * (y2 - y1)
            c.create_line(x[0], yy, x[-1], yy, fill=LINE)
            txt(c, 60, yy, f"{frac * limit:.1f}", 9, anchor="e", mono=True)
        for y, color in series:
            p = np.c_[x, y1 + (0.5 - y / (2 * limit)) * (y2 - y1)]
            c.create_line(*p.ravel().tolist(), fill=color, width=2 if color == ACCENT else 1)

    if reference:
        t = track(name)
        left, right = [
            np.interp(meters, t.g[:, 4], np.linalg.norm(edge - t.g[:, :2], axis=1))
            for edge in (t.left, t.right)
        ]
        delta = aligned(f, 0) - aligned(other, 0)
        ref = LABELS[reference].split()[0]
        txt(c, 24, 60, "Green   Selected driver", 10, ACCENT, True)
        txt(c, 238, 60, "Orange   " + ref, 10, CORAL, True)
        txt(c, w - 28, 60, f"{delta[-1]:+.2f} s", 12, INK, True, anchor="e")
        plot(
            0,
            "LINE   /   m from centre     ·     Grey shows road edges",
            [(right, MUTED), (-left, MUTED), (aligned(other, 8), CORAL), (aligned(f, 8), ACCENT)],
        )
        plot(1, "TIME DIFFERENCE   /   s     ·     Negative is faster", [(delta, ACCENT)])
    else:
        txt(
            c,
            24,
            59,
            f"Spin  {f[:, 12].sum():.2f} s      /      Lock  {f[:, 11].sum():.2f} s      /      Peak brake  {max(0.0, -f[:, 6].min()):.0%}",
            10,
        )
        pedal = 100 * aligned(f, 6)
        plot(
            0,
            "THROTTLE (+)    /    BRAKE (−)    %",
            [(np.maximum(0, pedal), ACCENT), (np.minimum(0, pedal), CORAL)],
        )
        slip = np.stack([aligned(f, k) for k in range(29, 33)])
        plot(
            1,
            "WHEEL SLIP   /   %     ·     Range across all four wheels, clipped at ±100%",
            [
                (100 * np.clip(slip.max(0), 0, 1), ACCENT),
                (100 * np.clip(slip.min(0), -1, 0), CORAL),
            ],
        )
    for i in np.linspace(0, len(x) - 1, 6, dtype=int):
        txt(c, x[i], h - 30, f"{meters[i] / 1000:.1f} km", 9, anchor="center", mono=True)


def corner_view(c, f, title, name, reference, i):
    """Actual XY, uniform scale, ±90 m around the selected numbered turn."""
    t = track(name)
    w, h = c.winfo_width(), c.winfo_height()
    if w < 200 or h < 260:
        return
    txt(c, 24, 29, title, 13, INK, True)
    if not recorded(reference, name).exists():
        txt(c, 24, 80, "No reference lap recorded.")
        return
    with np.load(recorded(reference, name)) as archive:
        other = archive["frames"]
    lo, hi = t.g[[i - 30, i + 30], 4]
    txt(
        c,
        24,
        61,
        f"Bend at {t.g[i, 4]:,.0f} m   /   {hi - lo:.0f} m window   /   Arrow shows travel direction",
    )
    if min(np.max(f[:, 7]), np.max(other[:, 7])) < hi:
        txt(c, 24, 115, "One of the recordings ends before this bend.")
        return
    sl = slice(i - 30, i + 31)
    left, right = t.left[sl], t.right[sl]
    strip = np.vstack((left, right[::-1]))
    mid = (strip.max(0) + strip.min(0)) / 2
    scale = min((w - 102) / np.ptp(strip[:, 0]), (h - 266) / np.ptp(strip[:, 1]))

    def project(p):
        return ((p - mid) * scale + [w / 2, (h - 70) / 2]).ravel().tolist()

    c.create_polygon(*project(strip), fill="#e1e9e9")
    for p in (left, right):
        c.create_line(*project(p), fill="#9aafb0")
    c.create_line(*project(t.g[sl, :2]), fill="#abbaBC", dash=(4, 4))
    for j, key in enumerate(["Driver", "Entry", "Minimum", "Exit", "Time"]):
        txt(
            c,
            [24, w * 0.39, w * 0.57, w * 0.74, w - 28][j],
            h - 113,
            key,
            9,
            MUTED,
            True,
            anchor="e" if j else "w",
        )
    for y, a, color, key in [
        (h - 77, f, ACCENT, title.split("     /")[1].strip() if "     /" in title else "Selected"),
        (h - 42, other, CORAL, LABELS[reference].split()[0]),
    ]:
        distance, ix = np.unique(np.maximum.accumulate(a[:, 7]), return_index=True)
        s = np.linspace(lo, hi, 181)

        def interp(col):
            return np.interp(s, distance, a[ix, col])

        v = interp(4) * 3.6
        time = interp(0)
        xy = np.c_[interp(1), interp(2)]
        c.create_line(*project(xy), fill=color, width=3)
        c.create_line(*project(xy[9:17]), fill=color, width=3, arrow="last", arrowshape=(11, 13, 4))
        txt(c, 24, y, key, 10, color, True)
        for x, value in zip(
            [w * 0.39, w * 0.57, w * 0.74, w - 28],
            [f"{v[0]:.0f}", f"{v.min():.0f}", f"{v[-1]:.0f}", f"{time[-1] - time[0]:.2f} s"],
        ):
            txt(c, x, y, value, 10, color, True, anchor="e", mono=True)
    txt(c, 24, h - 15, "Speeds in km/h    /    Dashed line is the road centre.", 9)


class Dashboard:
    def __init__(self, root):
        self.root = root
        root.title("Apex GP    /    Racing lines")
        root.configure(bg=SOFT)
        root.geometry("1100x760")
        root.minsize(975, 710)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox", padding=6, arrowsize=15, bordercolor="#cdd9da", relief="flat")
        style.map(
            "TCombobox", fieldbackground=[("readonly", PAPER)], foreground=[("readonly", INK)]
        )
        root.option_add("*TCombobox*Listbox.font", (FONT, 10))
        self.job = None
        self.job_type = ""
        self.folder = None
        self.chart = None
        self.dataset = None
        self.models = {}
        self.page = ""
        self.track = tk.StringVar(value=COURSES["austria"])
        self.driver = tk.StringVar(value=LABELS[ACTIVE[0]])
        self.laps = tk.StringVar(value="4")
        self.train_mode = tk.StringVar(value="Fine-tune a finalist")
        self.final_view = tk.StringVar(value="Standings")
        self.archive = tk.BooleanVar(value=False)
        self.study = tk.StringVar(value="GP13")
        self.study_view = tk.StringVar(value=research12.VIEWS[0])
        self.study_group = tk.StringVar(value=research12.GROUPS[0])
        self.study_key = tk.StringVar(value="E-42")
        self.research_view = tk.StringVar(value=research.VIEWS[0])
        self.research_name = tk.StringVar(value="CEM-11")
        self.preset = tk.StringVar(value=list(LONG_RUNS)[0])
        self.case = tk.StringVar(value="Clean dry lap")
        self.condition = tk.StringVar(value="Dry")
        self.view = tk.StringVar(value="Follow")
        self.race_view = tk.StringVar(value="Whole field")
        self.entrants = {
            k: tk.BooleanVar(
                value=k in ACTIVE[:2]
            )
            for k in ACTIVE
        }
        self.race_models = {k: tk.StringVar() for k in ACTIVE}
        self.race_count = tk.StringVar()
        self.preview = tk.StringVar(value="800 m")
        self.scope = tk.StringVar(value=next(iter(SPLITS)))
        self.model = tk.StringVar()
        self.run_selection = tk.StringVar(value="Latest")
        self.training_view = tk.StringVar(value="Learning curves")
        self.zoom = None
        self.drag = None
        self.compare = tk.BooleanVar(value=False)
        self.plot = tk.StringVar(value="Driver comparison")
        self.reference = tk.StringVar(value=LABELS[ACTIVE[1]])
        self.corner = tk.StringVar()
        self.options = {
            s: tk.BooleanVar(value=s == "Lap memory")
            for s in ("Show line", "Show sensors", "Grip control", "Lap memory", "Pause at start")
        }
        self.status = tk.StringVar(value="Ready")
        header = tk.Frame(root, bg=INK, height=66)
        header.pack(fill="x")
        header.pack_propagate(False)
        label(header, "APEX", 17, MINT, True).pack(side="left", padx=(28, 42))
        self.tabs = {}
        for name in ("Drive", "Ghost race", "Test", "Train", "Analyze", "Research"):
            b = tk.Button(
                header,
                text=name,
                command=lambda p=name: self.show(p),
                font=(FONT, 11, "bold"),
                bg=INK,
                activebackground=INK,
                activeforeground=MINT,
                relief="flat",
                cursor="hand2",
                highlightthickness=0,
                bd=0,
                padx=12,
            )
            b.pack(side="left", fill="y")
            self.tabs[name] = b
        self.meter = label(header, "", 10, "#cedede")
        self.meter.pack(side="right", padx=24)
        footer = tk.Frame(root, bg=SOFT)
        footer.pack(side="bottom", fill="x", padx=24, pady=(0, 12))
        self.cancel = button(footer, "Stop job", self.stop)
        self.cancel.pack(side="right")
        label(footer, textvariable=self.status, fg=MUTED).pack(side="left")
        main = tk.Frame(root, bg=SOFT)
        main.pack(fill="both", expand=True, padx=24, pady=(22, 6))
        self.left = tk.Frame(main, bg=PAPER, width=352)
        self.left.pack(side="left", fill="y", padx=(0, 16))
        self.left.pack_propagate(False)
        self.grid_panel = tk.Frame(main, bg=PAPER)
        self.canvas = tk.Canvas(main, bg=PAPER, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", lambda e: setattr(self, "drag", e.x))
        self.canvas.bind("<ButtonRelease-1>", self.zoom_trace)
        self.canvas.bind("<Button-3>", self.zoom_trace)
        self.canvas.bind("<Configure>", lambda _: self.paint())
        self.show("Drive")
        self.poll()
        root.protocol("WM_DELETE_WINDOW", self.close)

    @property
    def track_id(self):
        return next(k for k, v in COURSES.items() if v == self.track.get())

    @property
    def kind(self):
        return next(k for k, v in LABELS.items() if v == self.driver.get())

    def show(self, page):
        if page == "Test" and not self.job:
            self.dataset = None
            if self.job_type == "Calibration":
                self.job_type = ""
        self.page = page
        family = self.kind
        pool = (*ACTIVE, *HISTORICAL) if page=="Analyze" and self.archive.get() else ACTIVE
        available = [k for k in pool if recorded(k,self.track_id).exists()] if page=="Analyze" else list(ACTIVE)
        if not available:
            available = list(ACTIVE)
        if self.kind not in available:
            self.driver.set(LABELS[available[0]])
            family = self.kind
        self.models = checkpoints(family)
        if page == "Analyze" and family in ("ppo08","ppo09","il09"):
            self.models = {"Historical": None, **{k:None for k in research12.choices("Circuit detail")
                           if k.startswith((f"legacy-{family}-",f"base-{family}"))
                           and recorded(family, self.track_id, k).exists()}}
        if self.models and self.model.get() not in self.models:
            self.model.set(next(iter(self.models)))
        for n, b in self.tabs.items():
            b.configure(fg=MINT if n == page else "#dae5e7", bg="#253e42" if n == page else INK)
        if page == "Ghost race":
            self.canvas.pack_forget()
            self.grid_panel.pack(fill="both", expand=True)
        else:
            self.grid_panel.pack_forget()
            self.canvas.pack(fill="both", expand=True)
        for child in self.left.winfo_children():
            child.destroy()
        box = tk.Frame(self.left, bg=PAPER)
        box.pack(fill="both", expand=True, padx=23, pady=21)
        titles = {
            "Drive": "Live session",
            "Ghost race": "Ghost race",
            "Test": "Benchmark",
            "Train": "Training",
            "Analyze": "Telemetry",
            "Research": "Research",
        }
        label(box, titles[page], 17, INK, True).pack(fill="x", pady=(0, 6))
        if page == "Research":
            choice(box, "Study", self.study, ("GP13", "APEX-12", "Generation 11"), lambda: self.show(page))
            if self.study.get() == "GP13":
                choice(box, "View", self.final_view, research13.VIEWS, lambda: self.show(page))
                if self.final_view.get() == "Lap times":
                    choice(box, "Circuit", self.track, COURSES.values(), self.paint)
                self.note(box, research13.NOTES[research13.VIEWS.index(self.final_view.get())])
                self.note(box, "A + marks a GP13 refit. CEM-R models use the R-42 or R-271 speed network. G indicates the R-guard variant.")
                self.primary(box,"Analyze a lap",self.finalist_telemetry)
                self.paint()
                return
            if self.study.get() == "APEX-12":
                view = self.study_view.get()
                choice(box, "View", self.study_view, research12.VIEWS, lambda: self.show(page))
                if view == "Validation":
                    choice(box, "Comparison", self.study_group, research12.GROUPS, self.paint)
                if view in ("Learning curves", "Circuit detail", "Corner failures", "Corner margins"):
                    options = research12.choices(view)
                    if self.study_key.get() not in options:
                        self.study_key.set(options[0] if options else "")
                    choice(box, "Checkpoint", self.study_key, options, self.paint)
                if view in ("Corner failures", "Circuit detail", "Corner margins"):
                    choice(box, "Circuit for telemetry", self.track, COURSES.values(), self.paint)
                    self.primary(box, "Open telemetry", self.study_telemetry)
                else:
                    self.primary(box, "Refresh results", lambda: self.show(page))
                self.note(box, research12.NOTES[research12.VIEWS.index(view)])
                self.note(box, "B updates the output layer. FT updates all layers. P predicts motion, F predicts acceleration and slip, T learns teacher targets and M mixes experts. E tunes direct control. R adjusts speed. R-flat adds a constant. R-guard reduces the change in linked turns.")
                self.paint()
                return
            choice(box,"View",self.research_view,research.VIEWS,lambda: self.show("Research"))
            v = self.research_view.get()
            if v in ("Lap by circuit", "Corner comparison", "Track limits"):
                choice(box,"Circuit",self.track,COURSES.values(),self.paint)
            if v in ("Corner comparison", "Track limits"):
                choice(box,"Driver",self.research_name,research.NAMES.values(),self.paint)
            notes = [
                "Δ is the average percentage gap to CEM-10. Negative means faster. Wins count paired legal laps. The four direct pilots ran validation only.",
                "Times are in seconds. A dash means the driver did not post a legal time. Cuts count track-limit violations.",
                "Each point uses only laps that both drivers finished legally. Check the completion count in Standings before ranking a driver.",
                "Entry, minimum and exit speeds are in km/h. Brake shows the first braking sample in the preceding 160 m. Δ compares each 180 m window with CEM-10. Windows may overlap.",
                "Each seed trained for 102,400 ticks. Rows show the chosen checkpoint and elapsed training seconds at that point. Progress measures distance before the first failure.",
                "Each row shows the first sampled tyre-limit crossing in an excursion. Missing rows can also mean the driver was never tested here.",
            ]
            self.note(box, notes[research.VIEWS.index(v)])
            self.note(box,"Steering uses RMS road-wheel rate above 160 km/h. Rev/s counts rapid steering reversals. Pedal/s measures pedal movement.")
            self.primary(box,"Open telemetry",self.research_telemetry)
            self.paint()
            return
        if page != "Train":
            if page == "Analyze":
                tk.Checkbutton(box,text="Include archived drivers",variable=self.archive,
                               command=lambda: self.show(page),bg=PAPER,fg=INK).pack(anchor="w")
            refresh = (lambda: self.show("Analyze")) if page == "Analyze" else self.select
            choice(box, "Circuit", self.track, COURSES.values(), refresh)
            if page != "Ghost race":
                choice(
                    box,
                    "Driver",
                    self.driver,
                    [LABELS[k] for k in available],
                    lambda: self.show(page),
                )
        if page == "Drive":
            self.note(box, DESCRIBE[self.kind])
            choice(box, "Laps", self.laps, ("1", "2", "4", "8", "12"))
            if len(self.models) > 1:
                choice(box, "Checkpoint", self.model, self.models)
            button(box, "Session settings", self.settings).pack(fill="x", pady=16)
            self.primary(box, "Open MuJoCo", self.drive)
        elif page == "Ghost race":
            choice(box, "Laps", self.laps, ("1", "2", "4", "8", "12"))
            choice(box, "Starting camera", self.race_view, ("Whole field", "Follow", "Free"))
            self.note(
                box,
                "Cars start together and pass through each other. With a neural driver, everyone uses clean dry conditions.",
            )
            button(box, "Session settings", self.settings).pack(fill="x", pady=16)
            self.primary(box, "Start ghost race", self.drive)
            self.race_grid()
        elif page == "Train":
            choice(box, "Mode", self.train_mode, ("Fine-tune a finalist", "Legacy IL / PPO"),
                   lambda: self.show(page))
            if self.train_mode.get() == "Fine-tune a finalist":
                choice(box, "Driver", self.driver, [LABELS[k] for k in ACTIVE],lambda:self.show(page))
                self.note(box,"Refine the racing line and speed profile on eight training tracks. The chart shows the original searches for this driver.")
                self.note(box,"The trial saves a separate candidate only if it improves on four validation tracks. The racing lineup stays unchanged.")
                self.primary(box, "Start tuning trial", self.tune_finalist)
                self.paint()
                return
            self.note(
                box,
                "Train IL-09 first. PPO-09 uses its latest matching checkpoint.",
            )
            choices = ["Latest", *self.run_choices()]
            choice(box, "Run", self.run_selection, choices, self.paint)
            choice(
                box,
                "Chart",
                self.training_view,
                (
                    "Learning curves",
                    "Validation pace",
                    "Training signals",
                    "High-speed steering",
                    "Episode returns",
                    "Optimizer",
                ),
                self.paint,
            )
            choice(box, "Control steps", self.preset, LONG_RUNS)
            choice(box, "Road preview", self.preview, ("800 m", "350 m", "150 m"))
            self.primary(box, "Train PPO-09  /  RL", lambda: self.train("ppo"))
            self.il_button = button(box, "Train IL-09  /  imitation", lambda: self.train("il"))
            self.il_button.pack(side="bottom", fill="x", pady=6)
            self.stage_status = label(box, "", 10, MUTED)
            self.stage_status.pack(fill="x", pady=6)
            self.training_status()
        elif page == "Test":
            choice(box, "Scope", self.scope, (*SPLITS, "Selected circuit only"), self.clear_test)
            if self.kind in NEURAL_GP:
                self.case.set("Clean dry lap")
                check(box, "Compare all seven", self.compare)
                self.note(box, "Clean dry laps with exact position.")
            else:
                choice(box, "Test condition", self.case, SCENARIOS, self.clear_test)
                check(box, "Compare all seven", self.compare)
            if len(self.models) > 1:
                choice(box, "Checkpoint for single driver", self.model, self.models)
            self.primary(box, "Run benchmark", self.test)
            button(box, "Vehicle calibration", self.calibrate).pack(side="bottom", fill="x", pady=9)
        else:
            if self.kind in APEX12 or (self.kind in ("il09","ppo08","ppo09") and len(self.models)>1):
                keys = [k for k in self.models if recorded(self.kind, self.track_id, k).exists()]
                if self.model.get() not in keys:
                    self.model.set(keys[0] if keys else "")
                choice(box, "Recorded checkpoint", self.model, keys, self.select)
            choice(
                box,
                "View",
                self.plot,
                ["Overview", *COMPARE, "Tyres and braking"],
                lambda: self.show("Analyze"),
            )
            if self.plot.get() in COMPARE:
                choice(
                    box,
                    "Compare against",
                    self.reference,
                    [LABELS[k] for k in available],
                    self.paint,
                )
            if self.plot.get() == "Corner comparison":
                self.corner_box = choice(box, "Bend location", self.corner, [], self.paint)
            if self.plot.get() not in COMPARE:
                self.note(
                    box,
                    "PPO-08 shows the selected dry lap. Use Open trace for the final checkpoint."
                    if self.kind == "ppo08"
                    else "Select a recorded dry lap or open a saved drive.",
                )
            self.primary(box, "Replay in MuJoCo", self.replay)
            button(box, "Open trace…", self.open_trace).pack(fill="x", pady=16)
            self.select()
        self.paint()

    def finalist_telemetry(self):
        self.archive.set(False)
        if self.kind not in ACTIVE:
            self.driver.set(LABELS[ACTIVE[0]])
        self.show("Analyze")

    def study_telemetry(self):
        key = self.study_key.get()
        path = ROOT / "results/gp12/traces" / f"{key}-{self.track_id}.npz"
        if not path.exists():
            messagebox.showinfo("Telemetry", "No local trace for this checkpoint and circuit.")
            return
        if key.startswith(("base-", "legacy-")):
            kind = key.split("-")[1]
        else:
            kind = "apex12r" if key.startswith("R-") else "apex12"
        self.archive.set(True)
        self.driver.set(LABELS[kind])
        self.model.set(key)
        self.reference.set(LABELS["cem11"])
        self.show("Analyze")
        self.path = path
        self.load_trace()
        self.paint()

    def research_telemetry(self):
        self.archive.set(True)
        driver = next(k for k, v in research.NAMES.items() if v == self.research_name.get())
        if self.research_view.get() in ("Corner comparison", "Track limits"):
            if driver in HISTORICAL and recorded(driver, self.track_id).exists():
                self.driver.set(LABELS[driver])
            elif driver in ("final08", "final09"):
                folder = "gp08/final" if driver == "final08" else "gp09/post/final"
                path = ROOT / "results" / folder / "traces" / f"ppo{driver[-2:]}-{self.track_id}.npz"
                if path.exists():
                    self.show("Analyze")
                    self.path = path
                    self.load_trace()
                    self.paint()
                    return
                messagebox.showinfo("Telemetry", "No saved trace for this driver and circuit.")
                return
            else:
                messagebox.showinfo("Telemetry", "No saved trace for this driver and circuit.")
                return
        self.show("Analyze")

    def race_grid(self):
        for child in self.grid_panel.winfo_children():
            child.destroy()
        panel = tk.Frame(self.grid_panel, bg=PAPER)
        panel.pack(fill="both", expand=True, padx=24, pady=21)
        header = tk.Frame(panel, bg=PAPER)
        header.pack(fill="x")
        label(header, "Starting grid", 17, INK, True).pack(side="left")
        label(header, textvariable=self.race_count, size=11, fg=ACCENT, bold=True).pack(
            side="right"
        )
        label(
            panel, "Select at least two drivers. Only completed checkpoints can race.", 10, MUTED
        ).pack(fill="x", pady=(5, 18))
        table = tk.Frame(panel, bg=PAPER)
        table.pack(fill="both", expand=True)
        table.columnconfigure(1, weight=1)
        table.columnconfigure(2, weight=2)
        for col, text in [(1, "Driver"), (2, "Clean laps")]:
            label(table, text, 10, MUTED, True).grid(
                row=0, column=col, sticky="w", padx=6, pady=(0, 5)
            )
        self.ready_models = set(RUNS.glob("*/policy.pt"))
        self.grid_models = {}
        for k in ACTIVE:
            if k not in PLANNERS and not checkpoints(k):
                self.entrants[k].set(False)
        listed = [k for k in ACTIVE if k in PLANNERS or checkpoints(k)]
        for i, k in enumerate(listed, 1):
            table.rowconfigure(i, weight=1)
            models = checkpoints(k)
            self.grid_models[k] = models
            ready = k in PLANNERS or bool(models)
            if not ready:
                self.entrants[k].set(False)
            tk.Frame(table, bg=LIVERIES[k] if ready else LINE, width=6, height=24).grid(
                row=i, column=0, padx=(0, 6)
            )
            tk.Checkbutton(
                table,
                text=LABELS[k],
                variable=self.entrants[k],
                command=self.grid_changed,
                state="normal" if ready else "disabled",
                anchor="w",
                bg=PAPER,
                activebackground=PAPER,
                fg=INK,
                font=(FONT, 11),
                highlightthickness=0,
            ).grid(row=i, column=1, sticky="ew", padx=(0, 8))
            var = self.race_models[k]
            if models and var.get() not in models:
                var.set(next(iter(models)))
            if len(models) > 1:
                ttk.Combobox(
                    table,
                    values=list(models),
                    textvariable=var,
                    state="readonly",
                    width=20,
                    font=(FONT, 10),
                ).grid(row=i, column=2, sticky="ew")
            else:
                status = (
                    "Map planner"
                    if k in PLANNERS
                    else "No finished model"
                    if not ready
                    else "Included"
                    if k in BUNDLES
                    else "15 / 15" if k in GP13 else var.get()
                )
                label(table, status, 10, MUTED, wraplength=246).grid(
                    row=i, column=2, sticky="w", padx=6
                )
        tk.Frame(panel, bg=LINE, height=1).pack(fill="x", pady=(14, 12))
        label(
            panel,
            "Number   Select car      [  ]   Cycle drivers      C   Follow / whole field",
            10,
            INK,
            True,
        ).pack(fill="x")
        label(panel, "Drag to orbit, scroll to zoom, or press F for free camera.", 10, MUTED).pack(
            fill="x", pady=(5, 0)
        )
        self.grid_changed()

    def grid_changed(self):
        count = sum(v.get() for v in self.entrants.values())
        self.race_count.set(f"{count} selected")
        self.action.configure(state="normal" if count >= 2 and not self.job else "disabled")

    def primary(self, box, title, cmd):
        self.action = button(box, title, cmd, True)
        self.action.pack(side="bottom", fill="x")

    def note(self, box, text):
        label(box, text, 10, MUTED, wraplength=302, justify="left").pack(fill="x", pady=(12, 4))

    def settings(self):
        w = tk.Toplevel(self.root, bg=PAPER)
        w.title("Session settings")
        w.transient(self.root)
        w.resizable(False, False)
        p = tk.Frame(w, bg=PAPER)
        p.pack(padx=28, pady=22)
        if self.page != "Ghost race":
            choice(p, "Camera", self.view, ["Follow", "Free"])
        clean = (
            self.kind in NEURAL_GP
            if self.page != "Ghost race"
            else any(self.entrants[k].get() for k in ACTIVE if k in NEURAL_GP)
        )
        if clean:
            self.note(p, "Clean dry settings apply to the whole field.")
        else:
            choice(
                p,
                "Condition",
                self.condition,
                ["Dry", "Reduced grip", "GNSS outage", "Skid recovery"],
            )
        self.note(
            p,
            "Grip control reduces wheel spin and brake lock. Lap memory adapts pace after each lap.",
        )
        for name, v in self.options.items():
            if clean and name in ("Show sensors", "Grip control", "Lap memory"):
                continue
            check(p, name, v)
        button(p, "Done", w.destroy, True).pack(fill="x", pady=12)
        w.grab_set()

    def select(self):
        self.zoom = None
        if self.page == "Analyze":
            pool = (*ACTIVE,*HISTORICAL) if self.archive.get() else ACTIVE
            refs = [LABELS[k] for k in pool if k!=self.kind and recorded(k,self.track_id).exists()]
            if self.plot.get() in COMPARE and refs and self.reference.get() not in refs:
                self.reference.set(refs[0])
            self.path = recorded(self.kind, self.track_id, self.model.get() if self.models else None)
            self.load_trace()
        self.paint()

    def open_trace(self):
        path = filedialog.askopenfilename(
            initialdir=RUNS, filetypes=[("Driving telemetry", "*.npz")]
        )
        if path:
            self.path = Path(path)
            self.load_trace()
            self.paint()

    def load_trace(self):
        self.zoom = None
        self.chart = None
        if not self.path.exists():
            return
        try:
            with np.load(self.path) as data:
                f = data["frames"]
                if (
                    f.ndim != 2
                    or len(f) < 2
                    or f.shape[1] < 41
                    or (self.plot.get() == "Steering stability" and f.shape[1] < 56)
                ):
                    raise ValueError("This file does not contain a driving trace.")
                name = str(data["track"]) if "track" in data else self.track_id
                outcome = str(data["outcome"]) if "outcome" in data else "recorded"
                kind = str(data["driver"]) if "driver" in data else self.path.stem.split("-")[0]
                if name not in COURSES:
                    raise ValueError("Select a Grand Prix recording.")
                self.trace_name = name
                if self.plot.get() == "Corner comparison":
                    t = track(name)
                    self.bends = {
                        f"T{n}   /   {m:,} m": int(np.argmin(abs(t.g[:, 4] - m)))
                        for n, m in enumerate(ROSTER[name]["turn_m"], 1)
                    }
                    self.corner_box.configure(values=list(self.bends))
                    if self.corner.get() not in self.bends:
                        self.corner.set(next(iter(self.bends)))
                self.chart = (
                    f,
                    COURSES.get(name, name)
                    + "     /     "
                    + (self.path.stem.rsplit("-",1)[0] if self.path.parent == ROOT/"results/gp12/traces"
                       else LABELS.get(kind, kind).split()[0])
                    + "     /     "
                    + outcome,
                )
        except (KeyError, ValueError, OSError) as exc:
            messagebox.showerror("Cannot read trace", str(exc))

    def zoom_trace(self, event):
        limits = getattr(self.canvas, "axis_range", None)
        if limits is None:
            return
        if event.num == 3:
            self.zoom = None
        elif self.drag is not None and abs(self.drag - event.x) > 15:
            bounds = np.clip(
                (np.array(sorted([self.drag, event.x])) - 84) / (self.canvas.winfo_width() - 116),
                0,
                1,
            )
            if np.ptp(bounds) < 0.01:
                return
            self.zoom = limits[0] + bounds * (limits[1] - limits[0])
        else:
            return
        self.paint()

    def paint(self):
        if self.page == "Ghost race":
            return
        c = self.canvas
        c.axis_range = None
        c.unbind("<Motion>")
        c.unbind("<Leave>")
        c.delete("all")
        if self.page == "Research":
            if self.study.get() == "GP13":
                research13.draw(c,txt,self.final_view.get(),self.track_id)
                return
            if self.study.get() == "APEX-12":
                research12.draw(c, txt, self.study_view.get(), self.study_key.get(), self.track_id, self.study_group.get())
                return
            key = next(k for k,v in research.NAMES.items() if v == self.research_name.get())
            research.draw(c,txt,self.research_view.get(),self.track_id,key)
        elif self.page == "Drive":
            course(c, self.track_id)
        elif self.page == "Analyze":
            if self.chart:
                if self.plot.get() == "Overview":
                    telemetry(c, *self.chart)
                else:
                    ref = next(k for k, v in LABELS.items() if v == self.reference.get())
                    if self.plot.get() == "Corner comparison":
                        corner_view(
                            c, *self.chart, self.trace_name, ref, self.bends[self.corner.get()]
                        )
                        return
                    if self.plot.get() in COMPARE[:3]:
                        path = recorded(ref, self.trace_name)
                        if not path.exists():
                            txt(c, 24, 80, "No reference lap recorded.")
                            return
                        with np.load(path) as a:
                            charts.engineering(
                                c,
                                *self.chart,
                                a["frames"],
                                LABELS[ref].split()[0]
                                + (" (invalid)" if str(a["outcome"]) != "lap" else ""),
                                self.plot.get(),
                                self.zoom,
                            )
                        return
                    detail(
                        c,
                        *self.chart,
                        self.trace_name,
                        ref if self.plot.get() == "Line and lap delta" else None,
                    )
            else:
                txt(c, 26, 40, "Choose a GP circuit or open a saved drive.", 12, INK)
        elif self.page == "Train":
            if self.train_mode.get() == "Fine-tune a finalist":
                research13.training(c, txt, self.kind)
            else:
                self.training_chart()
        else:
            self.test_chart()

    def run_choices(self):
        runs = {}
        for path in sorted(RUNS.glob("*/architecture.txt"), reverse=True):
            driver = path.read_text().strip()
            if driver not in ("ppo08", "il09", "ppo09"):
                continue
            if driver == "ppo08" and not (path.parent / "learning.csv").exists():
                continue
            runs[f"{driver[:-2].upper()}-{driver[-2:]} / {path.parent.name[:15]}"] = path.parent
        return runs

    def training_chart(self):
        c = self.canvas
        choices = self.run_choices()
        folder = choices.get(
            self.run_selection.get(),
            self.folder
            if self.job_type == "Training" and self.job
            else next(iter(choices.values()), None),
        )
        if (
            folder
            and not (folder / "learning.csv").exists()
            and (folder / "architecture.txt").exists()
            and (folder / "architecture.txt").read_text().strip() == "ppo09"
        ):
            txt(c, 26, 34, "PPO-09   /   Waiting for the first update", 14, INK, True)
            return
        if folder is None or not (folder / "learning.csv").exists():
            txt(c, 26, 34, "IL-09   /   Trajectory imitation", 16, INK, True)
            rows = read_rows(folder / "imitation.csv") if folder else []
            txt(
                c,
                26,
                90,
                f"Stage {rows[-1]['stage']}   /   Epoch {rows[-1]['epoch']}   /   Loss {float(rows[-1]['loss']):.5f}"
                if rows
                else "No training results yet.",
                11,
            )
            for i, (group, names) in enumerate(list(SPLITS.items())[1:]):
                y = 160 + 125 * i
                txt(c, 26, y, group, 11, INK, True)
                for j in range(0, len(names), 5):
                    txt(c, 26, y + 24 + j * 4, ", ".join(n.title() for n in names[j : j + 5]), 10)
            return
        rows = read_rows(folder / "learning.csv")
        checks = read_rows(folder / "validation.csv")
        if not rows:
            return
        if self.training_view.get() == "Validation pace":
            charts.validation(c, checks)
        else:
            charts.training(
                c,
                rows,
                checks,
                folder,
                self.training_view.get(),
                read_rows(folder / "episodes.csv")
                if self.training_view.get() == "Episode returns"
                else None,
            )

    def clear_test(self):
        self.dataset = None
        if self.job_type == "Calibration" and not self.job:
            self.job_type = ""
        self.paint()

    def test_chart(self):
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        case = SCENARIOS[self.case.get()]
        if self.job_type == "Calibration":
            path = self.folder / "calibration.csv"
            rows = read_rows(path)
            txt(c, 26, 34, "Vehicle calibration", 16, INK, True)
            for i, r in enumerate(rows):
                y = 94 + 42 * i
                txt(c, 26, y, r["test"], 11, INK)
                txt(
                    c,
                    w - 30,
                    y,
                    r["value"] + " " + r["unit"],
                    11,
                    ACCENT,
                    True,
                    anchor="e",
                    mono=True,
                )
            return
        if self.dataset:
            rows = read_rows(self.dataset)
            subtitle = "Latest test   /   " + self.dataset.parent.name
            if rows:
                case = rows[0]["scenario"]
        else:
            rows = [dict(r, outcome="lap") for r in read_rows(ROOT/"results/gp13/verified.csv")]
            names = SPLITS.get(self.scope.get(), (self.track_id,))
            rows = [r for r in rows if r["track"] in names]
            subtitle = "GP13   /   Verified standing starts   /   Seed 42"
        title = next(k for k, v in SCENARIOS.items() if v == case)
        txt(c, 26, 34, title, 16, INK, True)
        txt(c, 26, 67, subtitle)
        if not rows:
            txt(
                c,
                26,
                115,
                "Waiting for the first lap…"
                if self.dataset
                else "Run a benchmark to record this condition.",
            )
            return
        rows = [r for r in rows if r["driver"] in ACTIVE]
        if not rows:
            return
        names = list(dict.fromkeys(r["track"] for r in rows))
        kinds = [k for k in ACTIVE if any(r["driver"] == k for r in rows)]
        start = 126 if len(kinds) > 4 else 175
        dx = (w - start - 14) / len(kinds)
        cell_size = max(8, min(11, int(dx / 8.9)))
        # Size the monospaced header in pixels so CEM-R271G fits narrow columns.
        header_px = max(9, min(14, int((dx - 6) / 5.6)))
        txt(c, 26, 124, "LAP TIME", 9, MUTED, True)
        for i, k in enumerate(kinds):
            txt(
                c,
                start + dx * (i + 0.5),
                124,
                LABELS[k],
                -header_px,
                INK,
                True,
                anchor="center",
                mono=True,
            )
        for j, name in enumerate(names):
            gap = min(52, (h - 208) / max(1, len(names)))
            y = 154 + j * gap
            c.create_line(26, y - gap * 0.48, w - 26, y - gap * 0.48, fill=LINE)
            txt(c, 26, y, name.title(), 9 if gap < 22 else 11, INK, True)
            by_driver = {r["driver"]: r for r in rows if r["track"] == name}
            times = [float(r["seconds"]) for r in by_driver.values() if r["outcome"] == "lap"]
            for i, k in enumerate(kinds):
                r = by_driver.get(k)
                if not r:
                    continue
                ok = r["outcome"] == "lap"
                fastest = ok and float(r["seconds"]) == min(times)
                val = (
                    lap_time(float(r["seconds"]))
                    if ok
                    else ("Invalid" if r["outcome"] == "off track" else "DNF")
                )
                txt(
                    c,
                    start + dx * (i + 0.5),
                    y,
                    val,
                    min(cell_size, 9 if gap < 22 else 11),
                    ACCENT if fastest else (INK if ok else CORAL),
                    fastest,
                    anchor="center",
                    mono=True,
                )
        notes = {
            "clean": "Dry tyres, exact pose and no sensor delay.",
            "stress": "Less grip, slippery patch, extra mass, sensor errors and control delay.",
            "recovery": "Lateral impulse of 4.5 m/s and yaw disturbance at 5 s.",
            "grip": "The whole circuit has 14% less grip.",
            "blackout": "GNSS fixes stop from 9 to 16 seconds.",
            "memory": "Lap four with section memory. A wall hit or stall ends the run.",
            "fixed": "Lap four without section memory. A wall hit or stall ends the run.",
            "dry": "Standing start, nominal grip.",
        }
        txt(c, 26, h - 52, notes[case], 9)
        txt(c, 26, h - 23, "Fastest legal lap highlighted in green.", 10, MUTED)

    def launch(self, label, module, flags):
        if self.job:
            messagebox.showinfo("Session active", "Finish the running session first.")
            return
        self.folder = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.folder.mkdir(parents=True)
        python = Path(sys.executable)
        if python.name.lower() == "pythonw.exe":
            python = python.with_name("python.exe")
        cmd = [
            str(python),
            "-u",
            "-m",
            "apex." + module,
            "--out",
            str(self.folder),
            *map(str, flags),
        ]
        if label == "Tuning":
            guard = ["apex.quiet"]
            if sys.platform.startswith("linux") and ({"k10temp","coretemp"} & psutil.sensors_temperatures().keys()):
                guard.append("--shared")
            cmd[3:3] = guard
        self.job_type = label
        self.stopped = False
        self.started = time.monotonic()
        self.status.set(label + "    /    Starting")
        if label == "Benchmark":
            self.dataset = self.folder / "suite.csv"
        with (self.folder / "session.log").open("w", encoding="utf8") as log:
            self.job = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env={**os.environ, "PYTHONUTF8": "1"},
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

    def checkpoint(self):
        return ["--checkpoint", self.models[self.model.get()]] if self.models else []

    def drive(self):
        a = ["--track", self.track_id, "--laps", self.laps.get()]
        if self.page == "Ghost race":
            grid = [k for k, v in self.entrants.items() if v.get()]
            if len(grid) < 2:
                return
            view = self.race_view.get()
            a += [
                "--driver",
                grid[0],
                "--ghosts",
                *grid[1:],
                "--camera",
                "field" if view == "Whole field" else view.lower(),
            ]
            for k in grid:
                if k not in PLANNERS:
                    model = self.grid_models[k][self.race_models[k].get()]
                    a += ["--checkpoint", model] if k == grid[0] else ["--ghost-model", k, model]
        else:
            a += ["--driver", self.kind, "--camera", self.view.get().lower(), *self.checkpoint()]
        clean = any(k in NEURAL_GP for k in (grid if self.page == "Ghost race" else [self.kind]))
        if not clean and self.condition.get() == "Reduced grip":
            a += ["--grip", ".86"]
        if not clean and self.condition.get() == "GNSS outage":
            a += ["--dropout"]
        if not clean and self.condition.get() == "Skid recovery":
            a += ["--recovery"]
        for k, flag, on in [
            ("Show sensors", "--rays", True),
            ("Show line", "--line", True),
            ("Grip control", "--stability", True),
            ("Lap memory", "--no-memory", False),
            ("Pause at start", "--paused", True),
        ]:
            if clean and k in ("Show sensors", "Grip control", "Lap memory"):
                continue
            if self.options[k].get() == on:
                a.append(flag)
        self.launch("Driving", "live", a)

    def replay(self):
        if self.chart:
            self.launch("Replay", "live", ["--replay", self.path, "--track", self.track_id])
        else:
            self.open_trace()

    def tune_finalist(self):
        self.launch("Tuning", "polish13", ["--driver",self.kind[3:],"--seed",time.time_ns()%2**31])

    def training_status(self):
        if self.train_mode.get() == "Fine-tune a finalist":
            self.action.configure(state="disabled" if self.job else "normal")
            return
        from .drivers import latest_imitation

        ready = latest_imitation(int(self.preview.get().split()[0]), "physics") is not None
        self.stage_status.configure(
            text="IL-09  "
            + ("Ready" if ready else "Not trained")
            + "    /    PPO-09  "
            + ("Ready" if checkpoints("ppo09") else "Not trained")
        )
        self.il_button.configure(state="disabled" if self.job else "normal")
        self.action.configure(state="normal" if ready and not self.job else "disabled")

    def train(self, stage):
        self.run_selection.set("Latest")
        horizon = self.preview.get().split()[0]
        if os.name == "nt":
            script = "Train-IL.cmd" if stage == "il" else "Train-PPO.cmd"
            flags = ["--horizon", horizon]
            if stage == "ppo":
                flags += ["--million", str(LONG_RUNS[self.preset.get()] // 1000000)]
            subprocess.Popen(
                ["cmd.exe", "/d", "/c", script, *flags],
                cwd=ROOT,
                creationflags=subprocess.CREATE_NEW_CONSOLE,
            )
            self.status.set("Training in a separate terminal. Use Ctrl+C there to stop.")
        else:
            self.launch(
                "Training",
                "school08",
                ["--stage", stage, "--steps", LONG_RUNS[self.preset.get()], "--horizon", horizon],
            )

    def calibrate(self):
        self.launch("Calibration", "characterize", [])

    def test(self):
        a = ["--cases", SCENARIOS[self.case.get()]]
        if self.compare.get():
            a += [
                "--policies",
                *ACTIVE,
            ]
        else:
            a += ["--policies", self.kind, *self.checkpoint()]
        if self.scope.get() == "Selected circuit only":
            a += ["--tracks", self.track_id, "--workers", "1"]
        else:
            a += ["--tracks", *SPLITS[self.scope.get()], "--workers", "1"]
        self.launch("Benchmark", "benchmark", a)

    def poll(self):
        mem = psutil.virtual_memory()
        self.meter.config(
            text=f"CPU  {psutil.cpu_percent():.0f}%     RAM  {mem.available / 2**30:.1f} GiB free"
        )
        if self.job:
            code = self.job.poll()
            if code is None:
                seconds = int(time.monotonic() - self.started)
                self.status.set(
                    f"{self.job_type}    /    {seconds // 60}:{seconds % 60:02d}    /    runs/{self.folder.name}"
                )
            else:
                state = (
                    "Stopped"
                    if self.stopped
                    else ("Failed — see session.log" if code else "Complete")
                )
                if not code and self.job_type == "Tuning" and not self.stopped:
                    state = ("Candidate saved" if (self.folder/"candidate.json").exists()
                             else "Original retained")
                self.status.set(f"{state}    /    runs/{self.folder.name}")
                self.job = None
                if code and not self.stopped:
                    logs = (self.folder / "session.log").read_text(
                        encoding="utf8", errors="replace"
                    )
                    messagebox.showerror("Session error", logs[-650:])
                if self.job_type == "Training" and (self.folder / "policy.pt").exists():
                    self.show(self.page)
            if self.page in ("Train", "Test"):
                self.paint()
        if self.page == "Train" and not self.job and self.train_mode.get() == "Legacy IL / PPO":
            newest = next(iter(self.run_choices().values()), None)
            if newest:
                paths = [
                    newest / "learning.csv",
                    newest / "validation.csv",
                    newest / "imitation.csv",
                ]
                signature = tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in paths)
                if self.run_selection.get() == "Latest" and signature != getattr(
                    self, "last_update", None
                ):
                    self.last_update = signature
                    self.paint()
        self.cancel.configure(state="normal" if self.job else "disabled")
        if self.page == "Ghost race":
            if self.ready_models != set(RUNS.glob("*/policy.pt")):
                self.race_grid()
            self.grid_changed()
        elif self.page == "Train":
            self.training_status()
        else:
            self.action.configure(state="disabled" if self.job else "normal")
        self.root.after(1000, self.poll)

    def stop(self):
        if self.job and self.job.poll() is None:
            self.stopped = True
            try:
                parent = psutil.Process(self.job.pid)
                for child in parent.children(recursive=True):
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
                self.job.terminate()
            except psutil.NoSuchProcess:
                pass

    def close(self):
        if self.job and self.job.poll() is None:
            if not messagebox.askyesno("Active session", "Stop the active session and close?"):
                return
            self.stop()
        self.root.destroy()


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf8") as stream:
        return [r for r in csv.DictReader(stream) if None not in r.values()]


def main():
    root = tk.Tk()
    Dashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
