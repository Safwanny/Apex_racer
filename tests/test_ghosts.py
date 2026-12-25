"""Live race tests without a display or a neural training job."""

import math
from types import SimpleNamespace

import glfw
import mujoco as mj
import numpy as np
import pytest

from apex.live import Live, parse_args
from apex.trial import Trial
from apex.view import Scene


def press(sim, key):
    sim.key(None, key, 0, glfw.PRESS, 0)


def session(tmp_path):
    sim = Live.__new__(Live)
    sim.args = parse_args(["--driver", "mpc07", "--ghosts", "mpc08", "--out", str(tmp_path)])
    sim.configure(sim.args)
    sim.cars = []
    sim.focus = 0
    sim.name = sim.args.track
    sim.replay = None
    sim.camera = mj.MjvCamera()
    sim.reset()
    return sim


def test_independent_ghosts_and_finish(tmp_path):
    sim = session(tmp_path)
    a, b = sim.cars
    solo = Trial(sim.name, "mpc07")
    assert a.car is not b.car and a.pilot is not b.pilot
    np.testing.assert_array_equal(a.car.q, b.car.q)
    for _ in range(50):
        sim.tick(None)
        solo.step()
    np.testing.assert_allclose(a.car.q, solo.car.q, atol=1.0e-10)
    assert a.car.data.time == b.car.data.time
    a.outcome = "wall"
    sim.advance(None, 0.05)
    assert b.car.data.time > a.car.data.time and not sim.finished
    press(sim, glfw.KEY_2)
    assert sim.session is b
    sim.save_partial()
    with np.load(next(tmp_path.glob("drive-mpc08-*.npz"))) as f:
        assert str(f["driver"]) == "mpc08"
        assert len(f["controls"]) == len(f["frames"])


def test_driver_and_camera_switches(tmp_path, monkeypatch):
    sim = session(tmp_path)
    monkeypatch.setattr(glfw, "get_mouse_button", lambda *_: glfw.PRESS)
    monkeypatch.setattr(glfw, "get_window_size", lambda *_: (1280, 720))
    sim.mouse(None, 0, 0)
    sim.mouse(None, 360, 600)
    sim.zoom(None, 0, 2)
    sim.target_z = 15
    sim.position(12, 13, math.pi)
    assert sim.camera_mode == "follow" and sim.camera.elevation == -90.0
    distance = sim.camera.distance
    assert 3.5 < distance < 13
    press(sim, glfw.KEY_M)
    press(sim, glfw.KEY_RIGHT_BRACKET)
    assert sim.focus == 1 and not any(t.manual for t in sim.cars)
    sim.position(110, 220, 0)
    assert sim.camera.azimuth % 360 == 270 and sim.camera.distance == distance
    np.testing.assert_allclose(sim.camera.lookat, [110, 220, 15.55])
    press(sim, glfw.KEY_C)
    sim.zoom(None, 0, -2)
    press(sim, glfw.KEY_LEFT_BRACKET)
    assert sim.camera_mode == "field" and sim.focus == 0 and sim.padding > 1.0
    press(sim, glfw.KEY_F)
    assert sim.camera_mode == "free"
    press(sim, glfw.KEY_F)
    assert sim.camera_mode == "field"
    press(sim, glfw.KEY_C)
    assert sim.camera_mode == "follow" and sim.distance == distance
    press(sim, glfw.KEY_R)
    assert sim.camera_mode == "follow" and sim.distance == distance
    press(sim, glfw.KEY_HOME)
    assert sim.orbit == 0 and sim.distance == 13


@pytest.mark.parametrize("aspect", [0.65, 16 / 9, 2.4])
def test_field_fits_projected_cars_in_mujoco(aspect):
    sim = Scene.__new__(Scene)
    sim.model = mj.MjModel.from_xml_string("<mujoco/>")
    sim.model.stat.extent = 1800.0
    sim.model.vis.map.zfar = 20.0
    sim.camera = mj.MjvCamera()
    sim.camera.type = mj.mjtCamera.mjCAMERA_FREE
    scene = mj.MjvScene(sim.model, maxgeom=10)
    data = mj.MjData(sim.model)
    sim.reset_views()
    points = np.array(
        [
            [850.0, 220.0, 18.0],
            [-1100.0, -220.0, 95.0],
            [650.0, -595.0, -16.0],
            [800.0, -500.0, 22.0],
        ]
    )
    for yaw, pitch in [(90, -62), (183, -18), (0, -90)]:
        sim.field_yaw, sim.field_pitch = yaw, pitch
        sim.field_distance = 0
        sim.frame_field(points, aspect)
        mj.mjv_updateCamera(sim.model, data, sim.camera, scene)
        cam = mj.mjv_averageCamera(*scene.camera)
        delta = points - cam.pos
        depth = delta @ cam.forward
        assert np.all((depth > cam.frustum_near) & (depth < cam.frustum_far))
        height = depth * cam.frustum_top / cam.frustum_near
        assert np.all(abs(delta @ cam.up) < 0.66 * height)
        assert np.all(abs(delta @ np.cross(cam.forward, cam.up)) < 0.83 * height * aspect)


def test_valid_finish_ranking():
    sim = Live.__new__(Live)

    def car(t, outcome):
        return SimpleNamespace(
            car=SimpleNamespace(data=SimpleNamespace(time=t)),
            results=[{"outcome": outcome}, {"outcome": "lap"}],
            outcome="lap",
        )

    sim.cars = [car(301.0, "off track"), car(302.0, "lap"), car(305.0, "lap")]
    assert sim.finish_message() == "Car 2 wins"
    sim.cars.append(car(302.0, "lap"))
    assert "Tie" in sim.finish_message()


@pytest.mark.parametrize(
    "flags",
    [
        ["--camera", "field"],
        ["--driver", "mpc08", "--ghosts", "mpc08"],
        ["--ghosts", "mpc07", "--replay", "lap.npz"],
    ],
)
def test_unsupported_modes(flags):
    with pytest.raises(SystemExit):
        parse_args(flags)
