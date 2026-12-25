"""Native MuJoCo replay. No browser, web server or training process required."""

import math

import glfw
import mujoco as mj
import numpy as np

from .car import chassis
from .track import track


def frame_at(trace, t):
    i = max(0, min(len(trace) - 2, int(t * 25)))
    a, b = trace[i], trace[i + 1]
    return a + (b - a) * min(1.0, max(0.0, (t - a[0]) / (b[0] - a[0])))


def basis(a):
    s, c = math.sin(a), math.cos(a)
    return np.array([c, -s, 0, s, c, 0, 0, 0, 1.0], dtype=float)


def display_args(p):
    for name in ("line", "paused", "rays", "no-hud"):
        p.add_argument("--" + name, action="store_true")
    p.add_argument("--camera", choices=["follow", "field", "free"], default="follow")
    p.add_argument("--rate", type=float, default=1.0)


class Scene:
    def configure(self, args):
        self.cursor = None
        self.camera_mode = args.camera
        self.return_mode = "follow"
        self.has_field = bool(getattr(args, "ghosts", None))
        self.placed = False
        self.reset_views()
        self.hud_visible = not args.no_hud
        self.show_line, self.rays = args.line, args.rays
        self.paused, self.rate = args.paused, args.rate

    def reset_views(self):
        self.orbit, self.pitch, self.distance = 0.0, -17.0, 13.0
        self.field_yaw, self.field_pitch, self.padding = 90.0, -62.0, 1.0
        self.field_distance = 0.0

    def position(self, x, y, a):
        cam = self.camera
        if self.camera_mode == "free":
            if not getattr(self, "placed", False):
                cam.lookat[:] = x, y, getattr(self, "target_z", 0.0) + 0.6
                cam.azimuth, cam.elevation, cam.distance = math.degrees(a), -17.0, 17.0
        else:
            cam.azimuth = math.degrees(a) + self.orbit
            cam.elevation, cam.distance = self.pitch, self.distance
            # Keep the car centred during orbit, including a vertical overhead view.
            cam.lookat[:] = x, y, self.target_z + 0.55
        self.placed = True

    def frame_field(self, positions, aspect):
        """Fit each car in perspective, including height, body size and HUD margins."""
        cam = self.camera
        cam.azimuth, cam.elevation = self.field_yaw, self.field_pitch
        cam.lookat[:] = (positions.min(0) + positions.max(0)) / 2
        delta = positions - cam.lookat
        a, e = map(math.radians, (self.field_yaw, self.field_pitch))
        forward = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
        right = np.array([math.sin(a), -math.cos(a), 0.0])
        up = np.cross(right, forward)
        half = math.tan(math.radians(self.model.vis.global_.fovy / 2))
        width = (abs(delta @ right) + 2.6) / (half * aspect * 0.82)
        height = (abs(delta @ up) + 2.6) / (half * 0.65)
        needed = max(13.0, float(np.max(np.maximum(width, height) - delta @ forward)) + 2.6)
        # Expand immediately, ease back in as the field closes up.
        self.field_distance = max(needed, 0.94 * self.field_distance + 0.06 * needed)
        cam.distance = self.field_distance * self.padding
        self.placed = True

    def travel(self, window, dt, wasd=True):
        if self.camera_mode != "free":
            return

        def down(key):
            return glfw.get_key(window, key) == glfw.PRESS

        forward = int(down(glfw.KEY_UP) or (wasd and down(glfw.KEY_W))) - int(
            down(glfw.KEY_DOWN) or (wasd and down(glfw.KEY_S))
        )
        right = int(down(glfw.KEY_RIGHT) or (wasd and down(glfw.KEY_D))) - int(
            down(glfw.KEY_LEFT) or (wasd and down(glfw.KEY_A))
        )
        up = int(down(glfw.KEY_E)) - int(down(glfw.KEY_Q))
        a = math.radians(self.camera.azimuth)
        c, s = math.cos(a), math.sin(a)
        speed = 6 if down(glfw.KEY_LEFT_SHIFT) or down(glfw.KEY_RIGHT_SHIFT) else 1
        self.camera.lookat[:] += (
            np.array([forward * c + right * s, forward * s - right * c, up])
            * min(dt, 0.1)
            * speed
            * max(10, self.camera.distance * 0.75)
        )

    def mouse(self, window, x, y):
        last, self.cursor = self.cursor, (x, y)
        if last is None:
            return
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT):
            mode = mj.mjtMouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT):
            mode = mj.mjtMouse.mjMOUSE_MOVE_H_REL
        else:
            return
        h = max(1, glfw.get_window_size(window)[1])
        dx, dy = (x - last[0]) / h, (y - last[1]) / h
        if self.camera_mode == "free":
            mj.mjv_moveCamera(self.model, mode, dx, dy, self.camera)
        elif self.camera_mode == "field":
            self.field_yaw = (self.field_yaw - 180 * dx) % 360
            self.field_pitch = np.clip(self.field_pitch - 120 * dy, -90.0, -18.0)
        else:
            self.orbit = (self.orbit - 180 * dx) % 360
            self.pitch = np.clip(self.pitch - 120 * dy, -90.0, -4.0)

    def zoom(self, window, x, y):
        scale = math.exp(-0.12 * y)
        if self.camera_mode == "free":
            self.camera.distance = np.clip(self.camera.distance * scale, 2.0, 2500.0)
        elif self.camera_mode == "field":
            self.padding = np.clip(self.padding * scale, 1.0, 2.5)
        else:
            self.distance = np.clip(self.distance * scale, 3.5, 2500.0)

    def __init__(self, name):
        self.track = track(name)
        self.name = name
        self.show_line = False
        self.time, self.rate = 0.0, 1.0
        self.paused, self.rays = False, False
        from .scenery import road

        body, assets = road(self.track)
        self.model = chassis(900, body, assets=assets)
        self.model.stat.extent = 1800.0
        self.model.vis.map.znear = 0.0002
        self.model.vis.map.zfar = 20.0
        self.model.vis.quality.offsamples = 0
        self.model.vis.headlight.ambient[:] = 0.54
        self.model.vis.headlight.diffuse[:] = 0.40
        self.data = mj.MjData(self.model)
        self.camera = mj.MjvCamera()
        self.camera.type = mj.mjtCamera.mjCAMERA_FREE
        self.scene = mj.MjvScene(self.model, maxgeom=self.model.ngeom + 1400)
        self.option = mj.MjvOption()
        self.context = mj.MjrContext(self.model, mj.mjtFontScale.mjFONTSCALE_150)
        mj.mj_forward(self.model, self.data)

    def replay_key(self, window, key, scancode, action, mods):
        if action != glfw.PRESS and (
            action == glfw.RELEASE or key not in (glfw.KEY_LEFT, glfw.KEY_RIGHT)
        ):
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_SPACE:
            self.paused = not self.paused
        elif key == glfw.KEY_HOME:
            self.reset_views()
        elif key == glfw.KEY_C:
            if self.has_field:
                self.camera_mode = "follow" if self.camera_mode == "field" else "field"
            else:
                self.camera_mode = "follow"
                self.reset_views()
        elif key == glfw.KEY_F:
            if self.camera_mode == "free":
                self.camera_mode = self.return_mode
            else:
                self.return_mode, self.camera_mode = self.camera_mode, "free"
        elif key == glfw.KEY_TAB:
            self.hud_visible = not self.hud_visible
        elif key == glfw.KEY_L and action == glfw.PRESS:
            self.show_line = not self.show_line
        elif key == glfw.KEY_V:
            self.rays = not self.rays
        elif self.camera_mode == "free":
            return
        elif key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            self.time = max(0.0, min(self.length, self.time + (5 if key == glfw.KEY_RIGHT else -5)))
        elif key in (glfw.KEY_DOWN, glfw.KEY_UP):
            self.rate = min(8.0, max(0.25, self.rate * (2 if key == glfw.KEY_UP else 0.5)))

    def geom(self, kind, size, pos, mat, color):
        g = self.scene.geoms[self.scene.ngeom]
        mj.mjv_initGeom(
            g, kind, np.array(size, float), np.array(pos, float), mat, np.array(color, np.float32)
        )
        g.transparent = int(color[3] < 1.0)
        self.scene.ngeom += 1
        return g

    def line(self, a, b, color, width=2):
        kind = mj.mjtGeom.mjGEOM_LINE
        geom = self.geom(kind, [1, 1, 1], a, basis(0), color)
        mj.mjv_connector(geom, kind, width, np.array(a, float), np.array(b, float))
        geom.emission = 1.0

    def car(self, f, rgb=(0.58, 0.88, 0.13), alpha=1.0):
        from .scenery import surface

        first = self.scene.ngeom
        x, y, angle = f[1], -f[2], -f[3]
        elevation, slope = surface(self.track, x, -y, f[7])
        c, s = math.cos(angle), math.sin(angle)
        paint = (*rgb, alpha)
        black = (0.045, 0.055, 0.07, alpha)

        def block(u, v, z, length, w, h, color, turn=0.0):
            self.geom(
                mj.mjtGeom.mjGEOM_BOX,
                (length / 2, w / 2, h / 2),
                (x + c * u - s * v, y + s * u + c * v, z),
                basis(angle + turn),
                color,
            )

        block(-0.15, 0, 0.24, 3.55, 1.25, 0.25, black)
        block(-0.23, 0, 0.44, 2.4, 1.1, 0.38, paint)
        block(1.35, 0, 0.35, 1.65, 0.39, 0.2, paint)
        block(2.0, 0, 0.18, 0.39, 1.83, 0.13, paint)
        block(-1.78, 0, 0.5, 0.38, 0.38, 0.97, black)
        block(-1.97, 0, 0.97, 0.45, 1.8, 0.12, paint)
        block(-0.24, 0, 0.71, 1.0, 0.61, 0.26, black)
        block(-0.91, 0, 0.73, 0.60, 0.4, 0.32, paint)
        block(1.05, 0, 0.47, 1.66, 0.08, 0.04, black)
        for side in (-1, 1):
            block(-1.97, side * 0.88, 0.87, 0.49, 0.05, 0.37, black)
            block(2.0, side * 0.87, 0.24, 0.46, 0.05, 0.3, black)
            block(-0.62, side * 0.57, 0.38, 1.32, 0.34, 0.30, paint)
            block(-0.6, side * 0.57, 0.55, 1.13, 0.14, 0.03, black)
            block(1.53, side * 0.44, 0.33, 0.13, 0.63, 0.1, black)
        block(-1.99, 0, 0.52, 0.06, 0.23, 0.15, (1, 0.04, 0.01, alpha) if f[6] < 0 else black)
        for i in range(4):
            u, v = (1.54 if i < 2 else -1.26), (0.77 if i % 2 == 0 else -0.77)
            a = angle - (f[5] if i < 2 else 0)
            mat = basis(a).reshape(3, 3) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])
            self.geom(
                mj.mjtGeom.mjGEOM_CYLINDER,
                [0.32, 0.16, 0],
                (x + c * u - s * v, y + s * u + c * v, 0.32),
                mat.flatten(),
                black,
            )
        normal = np.array([-slope[0], slope[1], 1.0])
        normal /= np.linalg.norm(normal)
        cross = np.array([[0, 0, normal[0]], [0, 0, normal[1]], [-normal[0], -normal[1], 0]])
        rot = np.identity(3) + cross + cross @ cross / (1 + normal[2])
        for i in range(first, self.scene.ngeom):
            geom = self.scene.geoms[i]
            geom.pos[:] = rot @ (geom.pos - [x, y, 0]) + [x, y, elevation]
            geom.mat[:] = rot @ geom.mat
