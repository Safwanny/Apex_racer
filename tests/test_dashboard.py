from types import SimpleNamespace

import glfw
import mujoco as mj
import numpy as np

from apex.live import Live
from apex.trial import CHANNELS, Trial


def test_free_camera_paused_manual(monkeypatch):
    sim = Live.__new__(Live)
    sim.cars = [SimpleNamespace(manual=True)]
    sim.focus = 0
    sim.camera = mj.MjvCamera()
    sim.camera_mode = "free"
    sim.paused = True
    sim.position(0, 0, 0)
    origin = sim.camera.lookat.copy()
    keys = {glfw.KEY_W}
    monkeypatch.setattr(glfw, "get_key", lambda window, key: int(key in keys))
    sim.advance(None, 0.05)
    np.testing.assert_allclose(sim.camera.lookat, origin)
    keys.update((glfw.KEY_UP, glfw.KEY_RIGHT, glfw.KEY_E))
    sim.advance(None, 0.05)
    sim.position(400, 200, 0)
    np.testing.assert_allclose(sim.camera.lookat - origin, [0.6375, -0.6375, 0.6375])


def test_live_trace(tmp_path):
    sim = Live.__new__(Live)
    sim.args = SimpleNamespace(out=tmp_path, snapshot=None, driver="mpc")
    sim.name = "monza"
    sim.cars = [Trial(sim.name)]
    sim.focus = 0
    sim.session.controls = ["start", "mpc", "manual"]
    sim.session.step()
    sim.session.step([0, -1])
    sim.save_partial()
    with np.load(next(tmp_path.glob("drive-*.npz"))) as data:
        assert data["frames"].shape == (3, len(CHANNELS))
        assert list(data["controls"]) == ["start", "mpc", "manual"]
        assert str(data["outcome"]) == "partial"
        assert data["frames"][-1, 0] > 0


def test_vehicle_calibration_launch():
    from apex.dashboard import Dashboard

    calls = []
    Dashboard.calibrate(SimpleNamespace(launch=lambda *args: calls.append(args)))
    assert calls == [("Calibration", "characterize", [])]
