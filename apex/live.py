"""Interactive, fixed-step driving. Rendering never supplies policy observations."""

import argparse
import csv
import math
import time
from datetime import datetime
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from . import ROOT
from .car import CONTROL
from .circuits import CIRCUITS
from .drivers import CLI_DRIVERS, NEURAL_GP, PLANNERS, paint
from .hud import instruments
from .load import Load
from .onboard import BEAMS
from .scenery import surface
from .timing import Passage
from .trial import CHANNELS, LABELS, Trial
from .view import Scene, display_args, frame_at


def car_position(f, track):
    return f[1], -f[2], surface(track, f[1], f[2], f[7])[0] + 0.55


class Live(Scene):
    """Native interactive session or time-indexed playback of the same trace."""

    def __init__(self, args):
        self.args = args
        self.replay = args.replay
        self.cars = []
        self.focus = 0
        if self.replay:
            with np.load(args.replay) as src:
                self.trace = src["frames"]
                if "track" in src:
                    args.track = str(src["track"])
                self.title = (
                    LABELS.get(str(src["driver"]), str(src["driver"]))
                    if "driver" in src
                    else args.replay.stem
                )
                self.result = str(src["outcome"]) if "outcome" in src else "end"
                self.length = self.trace[-1, 0]
        super().__init__(args.track)
        self.configure(args)
        self.reset()

    @property
    def session(self):
        return self.cars[self.focus] if self.cars else None

    @property
    def finished(self):
        return all(t.outcome for t in self.cars)

    def reset(self):
        self.elapsed = self.time = 0.0
        self.field_distance = 0.0
        if self.replay:
            return
        a = self.args
        self.save_partial()
        self.cars = []
        # Independent MuJoCo worlds and policy state, same seed and control clock.
        models = {k: Path(path) for k, path in a.ghost_model}
        models[a.driver] = a.checkpoint
        clean = any(k in NEURAL_GP for k in (a.driver, *a.ghosts))
        for kind in (a.driver, *a.ghosts):
            t = Trial(
                a.track,
                kind,
                clean=clean,
                grip=1.0 if clean else a.grip,
                noise=a.noise,
                delay=a.delay,
                runoff=True,
                memory=not a.no_memory,
                stability=a.stability,
                disturbance=(5.0, 4.5) if a.recovery else None,
                blackout=(9.0, 16.0) if a.dropout else None,
                checkpoint=models.get(kind),
            )
            t.manual = a.manual and len(self.cars) == self.focus
            t.passage = Passage()
            t.controls = ["start"]
            self.cars.append(t)

    def select_driver(self, index):
        index %= len(self.cars)
        if index != self.focus:
            self.session.manual = False
            self.focus = index

    def save(self, t, frames, outcome):
        if len(frames) < 2 or self.args.snapshot:
            return
        p = self.args.out / f"drive-{t.kind}-{time.time_ns()}.npz"
        np.savez_compressed(
            p,
            frames=frames,
            columns=CHANNELS,
            track=self.name,
            driver=t.kind,
            outcome=outcome,
            controls=t.controls,
            sectors=t.pilot.experience.history,
        )
        print("Saved", p, flush=True)

    def save_partial(self):
        for t in self.cars:
            if not t.outcome:
                self.save(t, t.frames, "partial")

    def key(self, window, key, scancode, action, mods):
        if action == glfw.PRESS and self.has_field:
            if glfw.KEY_1 <= key < glfw.KEY_1 + len(self.cars):
                self.select_driver(key - glfw.KEY_1)
                return
            if key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
                self.select_driver(self.focus + (1 if key == glfw.KEY_RIGHT_BRACKET else -1))
                return
        if key == glfw.KEY_R and action == glfw.PRESS:
            self.reset()
            self.paused = False
        elif (
            key == glfw.KEY_M and action == glfw.PRESS and self.session and not self.session.outcome
        ):
            self.session.manual = not self.session.manual
        elif key in (glfw.KEY_LEFT, glfw.KEY_RIGHT) and not self.replay:
            return
        elif key != glfw.KEY_S:
            self.replay_key(window, key, scancode, action, mods)

    def tick(self, window):
        for t in self.cars:
            if not t.outcome:
                self.tick_car(window, t)

    def tick_car(self, window, t):
        def held(k):
            return int(glfw.get_key(window, k) == glfw.PRESS)

        action = (
            (held(glfw.KEY_D) - held(glfw.KEY_A), held(glfw.KEY_W) - held(glfw.KEY_S))
            if t.manual
            else None
        )
        t.controls.append("manual" if t.manual else t.kind)
        n = len(t.results)
        t.step(action, continuous=n + 1 < self.args.laps)
        completed = len(t.results) - int(bool(t.outcome))
        t.passage.update(completed * t.t.length + t.progress, t.car.data.time)
        if len(t.results) > n:
            r = t.results[-1]
            print(r, flush=True)
            self.save(t, t.frames if t.outcome else t.rows[-1], t.results[-1]["outcome"])
            t.controls = ["start"]
            with (self.args.out / "laps.csv").open("a", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=r)
                if not stream.tell():
                    writer.writeheader()
                writer.writerow(r)

    def advance(self, window, dt):
        self.travel(window, dt, wasd=not (self.session and self.session.manual))
        if self.paused:
            return
        if self.replay:
            self.time = min(self.length, self.time + dt * self.rate)
            return
        if self.finished:
            return
        self.elapsed += min(dt, 0.15) * self.rate
        while self.elapsed >= CONTROL and not self.finished:
            self.tick(window)
            self.elapsed -= CONTROL

    def overlays(self, f, z, slope):
        t = self.session
        if self.rays:
            if t:
                nav = t.pilot.nav
                x, y, h = nav.scan_pose
                beams, dist = BEAMS[::5], nav.ranges[::5]
            else:
                x, y, h = f[16:19]
                beams, dist = BEAMS[[105, 142, 180, 218, 255]], f[20:25]
            for a, r in zip(beams, dist):
                if not 0 < r < 149.9:
                    continue
                u, v = r * math.cos(h + a), r * math.sin(h + a)
                self.line(
                    [x, -y, z + 0.67],
                    [x + u, -y - v, z + 0.67 + slope @ [u, v]],
                    (0.11, 0.88, 1.0, 1.0),
                    1,
                )
        if self.show_line:
            if t and t.pilot.planner is not None and t.pilot.planner.plan is not None:
                from .planner08 import ORIGIN

                pts = [
                    [x, -y, surface(self.track, x, y, t.position + d * 3)[0] + 0.09]
                    for d, (x, y) in enumerate(t.pilot.planner.plan[ORIGIN:, :2])
                ]
            elif t and t.pilot.plan is not None:
                p = t.pilot
                ix = np.arange(p.j - 15, p.j + 135) % len(self.track.g)
                pts = np.c_[p.plan[ix, 0], -p.plan[ix, 1], self.track.z[ix] + 0.09]
            else:
                path = self.trace if self.replay else (t.rows[-1] if t.rows else t.frames)
                i = min(len(path) - 1, int(f[0] * 25))
                pts = [
                    [x, -y, surface(self.track, x, y, row[4])[0] + 0.09]
                    for _, x, y, *row in path[max(0, i - 250) : i + 250 : 3]
                ]
            for a, b in zip(pts, pts[1:]):
                self.line(a, b, (0.78, 1.0, 0.04, 1.0), 3)

    def finish_message(self):
        times = [
            (round(t.car.data.time, 3), i + 1)
            for i, t in enumerate(self.cars)
            if t.outcome == "lap" and all(r["outcome"] == "lap" for r in t.results)
        ]
        if not times:
            return "No valid finish"
        fastest = min(times)[0]
        winners = [str(n) for seconds, n in times if seconds == fastest]
        return "Car " + winners[0] + " wins" if len(winners) == 1 else "Tie   " + ", ".join(winners)

    def race_hud(self, positions, w, h):
        # Driver numbers stay fixed even when the cars overtake one another.
        font = mj.mjtFont.mjFONT_NORMAL
        # Screen-size markers stay legible at kilometre scale and through terrain.
        cam = mj.mjv_averageCamera(*self.scene.camera)
        right = np.cross(cam.forward, cam.up)
        focal = h * cam.frustum_near / (cam.frustum_top - cam.frustum_bottom)
        used = []
        for i, point in enumerate(positions):
            v = point - cam.pos
            depth = v @ cam.forward
            if depth <= cam.frustum_near:
                continue
            x = round(w / 2 + focal * (v @ right) / depth)
            y = round(h / 2 + focal * (v @ cam.up) / depth)
            if not (0 <= x < w and 0 <= y < h):
                continue
            color = paint(self.cars[i].kind)
            top = min(h - 108, y + int(np.clip(2.6 * focal / depth, 18, 110)))
            cx = x
            # Fan out coincident tags at the start without displacing cars.
            for j in range(len(self.cars) * 2):
                cx = x + 34 * ((j + 1) // 2) * (-1 if j % 2 else 1)
                if 14 <= cx <= w - 14 and all(
                    abs(cx - u) > 28 or abs(top - v) > 32 for u, v in used
                ):
                    break
            used.append((cx, top))
            if cx != x:
                mj.mjr_rectangle(mj.MjrRect(min(x, cx), top - 2, abs(x - cx), 2), *color, 0.85)
            stem = y + int(np.clip(0.65 * focal / depth, 3, 60))
            if top > stem:
                mj.mjr_rectangle(mj.MjrRect(x - 1, stem, 2, top - stem), *color, 0.95)
            if i == self.focus:
                mj.mjr_rectangle(mj.MjrRect(cx - 16, top - 2, 32, 34), 1, 1, 1, 1)
            mj.mjr_label(
                mj.MjrRect(cx - 14, top, 28, 30),
                font,
                str(i + 1),
                *color,
                1,
                0.04,
                0.08,
                0.12,
                self.context,
            )

    def draw(self, w, h):
        t = self.session
        f = t.frames[-1] if t else frame_at(self.trace, self.time)
        x, y, a = f[1], -f[2], -f[3]
        z, slope = surface(self.track, x, -y, f[7])
        self.target_z = z
        if self.has_field:
            positions = np.array([car_position(car.frames[-1], self.track) for car in self.cars])
        if self.camera_mode == "field":
            self.frame_field(positions, w / h)
        else:
            self.position(x, y, a)
        mj.mjv_updateScene(
            self.model,
            self.data,
            self.option,
            None,
            self.camera,
            mj.mjtCatBit.mjCAT_ALL,
            self.scene,
        )
        self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        if self.has_field:
            for i, car in enumerate(self.cars):
                # Coincident meshes fight the depth buffer on the grid.
                # All numbers stay visible, with the selected livery on top.
                if car is not t and np.linalg.norm(positions[i] - positions[self.focus]) > 0.05:
                    self.car(car.frames[-1], paint(car.kind), 0.58)
            self.car(f, paint(t.kind))
        else:
            self.car(f)
        self.overlays(f, z, slope)
        view = mj.MjrRect(0, 0, w, h)
        mj.mjr_render(view, self.scene, self.context)
        if self.has_field and self.hud_visible:
            self.race_hud(positions, w, h)
        if not self.hud_visible:
            return

        def hud(where, text):
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, where, view, text, "", self.context)

        side = mj.mjtGridPos
        instruments(self, f, w, h)
        status = t.outcome if t else (self.result if self.time >= self.length else "")
        if self.has_field and self.finished:
            hud(side.mjGRID_TOPRIGHT, self.finish_message() + "   /   R restart")
        elif status:
            suffix = "R to restart" if self.finished else "Select another car"
            hud(side.mjGRID_TOPRIGHT, status.upper() + "    /    " + suffix)
        elif self.paused:
            hud(side.mjGRID_TOPRIGHT, "Paused")
        elif t and t.invalid:
            hud(side.mjGRID_TOPRIGHT, "Track limits    /    Lap invalid")
        elif t and (t.pilot.nav.tick - t.pilot.nav.last_fix) > 40:
            hud(side.mjGRID_TOPRIGHT, "GNSS unavailable")
        if self.camera_mode == "free":
            hint = (
                "Arrows move    Q/E height    Shift fast    Drag rotate    Scroll zoom    F return"
            )
        elif t and t.manual:
            hint = "W throttle    S brake    A/D steer    M resume driver"
        elif self.has_field:
            camera = "C follow car" if self.camera_mode == "field" else "C whole field"
            hint = f"1-{len(self.cars)} or [ ] switch    {camera}    Drag orbit    Wheel zoom    F free    M manual    Space pause"
        else:
            hint = (
                "Drag orbit    Wheel zoom    Home reset    F free    L line    V sensors    Tab HUD    Space pause    "
                + ("M manual" if t else "Arrows seek")
            )
        hud(side.mjGRID_BOTTOMLEFT, hint)
        hud(side.mjGRID_BOTTOMRIGHT, f"{self.rate:g}x")


def main(args):
    if not glfw.init():
        raise RuntimeError("MuJoCo needs an OpenGL desktop")
    glfw.window_hint(glfw.VISIBLE, not bool(args.snapshot))
    window = glfw.create_window(1280, 720, "Apex   /   MuJoCo", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("OpenGL window failed")
    if args.ghosts:
        glfw.set_window_size_limits(window, 960, 540, glfw.DONT_CARE, glfw.DONT_CARE)
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    sim = None
    try:
        sim = Live(args)
        glfw.set_cursor_pos_callback(window, sim.mouse)
        glfw.set_scroll_callback(window, sim.zoom)
        glfw.set_key_callback(window, sim.key)
        if args.replay:
            sim.time = min(sim.length, args.at)
        else:
            for _ in range(round(25 * args.at)):
                if sim.finished:
                    break
                sim.tick(window)
        last = time.perf_counter()
        while not glfw.window_should_close(window):
            now = time.perf_counter()
            sim.advance(window, now - last)
            last = now
            w, h = glfw.get_framebuffer_size(window)
            if w and h:
                sim.draw(w, h)
                if args.snapshot:
                    from PIL import Image

                    pixels = np.empty((h, w, 3), np.uint8)
                    mj.mjr_readPixels(pixels, None, mj.MjrRect(0, 0, w, h), sim.context)
                    Image.fromarray(pixels[::-1]).save(args.snapshot)
                    break
                glfw.swap_buffers(window)
            glfw.poll_events()
            time.sleep(max(0.0, 1 / 30 - (time.perf_counter() - now)))
    finally:
        if sim:
            sim.save_partial()
            sim.context.free()
        glfw.destroy_window(window)
        glfw.terminate()


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--track", choices=CIRCUITS, default="austria")
    # Old command lines and ghost recordings remain valid outside the dashboard.
    live_choices = (*CLI_DRIVERS, "mpc07", "il08")
    p.add_argument("--driver", choices=live_choices, default="mpc08")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--ghosts", nargs="+", choices=live_choices, default=[])
    p.add_argument(
        "--ghost-model", nargs=2, action="append", default=[], metavar=("DRIVER", "FILE")
    )
    p.add_argument("--laps", type=int, default=3)
    p.add_argument("--replay", type=Path)
    p.add_argument("--at", type=float, default=0.0)
    p.add_argument("--snapshot", type=Path)
    p.add_argument(
        "--out", type=Path, default=ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    p.add_argument("--grip", type=float, default=1.0)
    p.add_argument("--noise", type=float, default=1.0)
    p.add_argument("--delay", action="store_true")
    for flag in ("dropout", "recovery", "stability", "no-memory", "manual"):
        p.add_argument("--" + flag, action="store_true")
    display_args(p)
    args = p.parse_args(argv)
    if args.replay and args.ghosts:
        p.error("Ghost races need live drivers")
    if len(set([args.driver, *args.ghosts])) != 1 + len(args.ghosts):
        p.error("Choose each driver once")
    if args.camera == "field" and not args.ghosts:
        p.error("The field camera needs multiple drivers")
    for kind, path in args.ghost_model:
        if kind not in args.ghosts or kind in PLANNERS or not Path(path).is_file():
            p.error(f"Invalid ghost checkpoint for {kind}")
    if args.grip <= 0 or args.noise < 0 or args.laps < 1 or args.rate <= 0:
        p.error("Check grip, noise, laps and speed")
    return args


if __name__ == "__main__":
    args = parse_args()
    with Load("simulator", args.out):
        main(args)
