from apex.shared12 import decision


def test_pressure_hysteresis():
    assert decision(77, 5300, 85, 67, True) == "run"
    for readings in [(95, 6000, 70, 50), (25, 3400, 70, 50), (25, 6000, 92, 60),
                     (25, 6000, 70, 75), (20, 6000, None, None)]:
        assert decision(*readings, False) == "pause"
    assert decision(77, 4100, 89, 68, True) == "pause"
    assert decision(77, 4100, 89, 68, False) == "run"
    assert decision(80, 1900, 93, 70, True) == "release"


def test_windows_use_future_in_same_episode():
    import numpy as np
    import pytest
    from apex.data12 import windows, collect
    samples = [(np.full(70, i), [1, 0], [0]*4, [0]*4) for i in range(42)]
    assert not windows(samples[:-1])
    row, = windows(samples)
    assert row.shape == (32, 84)
    assert row[0, 72] == 10 and row[-1, 72] == 41
    with pytest.raises(ValueError):
        collect({"monza": None}, None)


def test_model_initialisation_and_memory():
    import torch
    import pytest
    from apex.direct11 import load
    from apex.policy12 import Policy, Stream, WARM, SCRATCH
    torch.set_num_threads(1)
    x = torch.linspace(-1, 1, 2*4*70).reshape(2, 4, 70)
    for name in WARM + SCRATCH:
        m = Policy(name)
        action, _, _ = m(x)
        assert action.shape == (2, 4, 2)
        streaming = Stream(m)
        torch.testing.assert_close(action, torch.stack([streaming(u) for u in x.unbind(1)], 1))
        if name in WARM:
            torch.testing.assert_close(action, load("il11")(x))
        with pytest.raises(ValueError):
            m(torch.zeros(1, 1, 84))


def test_resumed_fit_keeps_weights(tmp_path, monkeypatch):
    import pytest
    import torch
    from apex import fit12
    torch.set_num_threads(1)
    for name in ("RUN", "WEIGHTS", "OUT"):
        path = tmp_path / name
        path.mkdir()
        monkeypatch.setattr(fit12, name, path)
    (fit12.OUT / "dataset.json").write_text('{"sha256":"test"}')
    data = torch.randn(32, 32, 84)
    def validate(stream, val):
        value = float(stream(data[:1, 0, :70])[0, 0])
        return {"test": dict(legal=False, fraction=.5 + .01*value)}
    monkeypatch.setattr(fit12, "validation", validate)
    fit12.fit("FT", 42, data, {}, 3, tag="continuous")
    with monkeypatch.context() as m:
        def stop(*args):
            raise InterruptedError
        m.setattr(fit12, "store", stop)
        with pytest.raises(InterruptedError):
            fit12.fit("FT", 42, data, {}, 3, tag="restart")
    fit12.fit("FT", 42, data, {}, 3, tag="restart")
    a,b = [torch.load(fit12.RUN/f"{key}.pt", weights_only=True) for key in ("continuous","restart")]
    for k in a["weights"]:
        assert torch.equal(a["weights"][k], b["weights"][k])
    assert a["chosen"] == b["chosen"]


def test_zero_residual_retains_plan_and_command(tmp_path):
    import numpy as np
    import json
    from apex.search12 import residual
    from apex.plan11 import plan
    from apex.trial import Trial
    weights = [0.] * 19
    base = plan("monza", "cem11", 0.).copy()
    np.testing.assert_array_equal(residual("monza", weights), base)
    path = tmp_path / "test.json"
    path.write_text(json.dumps(dict(variant="R", weights=weights)))
    a = Trial("monza", "apex12r", clean=True, checkpoint=path)
    b = Trial("monza", "cem11", clean=True)
    for _ in range(50):
        a.step()
        b.step()
        np.testing.assert_array_equal(a.action, b.action)
    assert np.isfinite(residual("monza", [1.]*19)).all()
    np.testing.assert_array_equal(plan("monza", "cem11", 0.), base)


def test_illegal_laps_excluded_from_comparison():
    from apex.review12 import summary
    row = dict(model="example", outcome="off track", cuts=1, progress=50, gap="", legal_s="",
               steer=3., reversals=.1, pedal=1., band5=.01)
    assert summary([row])["gap"] == ""
    combined = summary([row, dict(row, legal_s=99., gap=-1., outcome="lap", cuts=0)])
    assert combined["wins"] == combined["legal"] == combined["cuts"] == 1


def test_privileged_inputs_stay_in_critic():
    import torch
    from apex.rl11 import Environment
    from apex.school11 import course
    from apex.transfer12 import export_actor
    from apex.policy12 import Policy
    env = Environment({"austria": course("austria")}, 42)
    x = env.inputs()
    assert x.shape[-1] == 70
    masked = env.critic_inputs(x, "masked")
    privileged = env.critic_inputs(x, "privileged")
    assert masked.shape == privileged.shape == (len(x),74)
    assert torch.equal(privileged[:,:70],x)
    assert not masked[:,70:].any() and privileged[:,70:].any()
    assert torch.equal(x,env.inputs())
    model = Policy("FT")
    torch.testing.assert_close(export_actor(model)(x),model(x)[0])


def test_research_panels_without_display():
    from types import SimpleNamespace
    from apex import research12
    canvas = SimpleNamespace(winfo_width=lambda:630, winfo_height=lambda:580,
                             create_line=lambda *args,**kwargs:None,
                             create_oval=lambda *args,**kwargs:None,
                             create_rectangle=lambda *args,**kwargs:None)
    for view in research12.VIEWS:
        labels = []
        key = "P-42" if view == "Learning curves" else "E-42"
        research12.draw(canvas,lambda *a,**k:labels.append(a[3]),view,key,"monza",research12.GROUPS[0])
        assert len(labels) >= 5, view


def test_challenge_gate_and_paired_times():
    from apex.research12 import rows
    from apex.circuits import VALID08
    laps = rows("laps")
    for item in rows("challenge"):
        group = [r for r in laps if r["model"] == item["model"]]
        assert len({r["track"] for r in group}) == 15
        assert all(r["outcome"]=="lap" for r in group if r["track"] in VALID08)
        assert sum(float(r["gap"]) < 0 for r in group if r["gap"]) == int(item["wins"])
    assert all((r["outcome"]=="lap") == bool(r["legal_s"]) == bool(r["gap"]) for r in laps)


def test_combination_starts_from_evolved_network():
    from apex.combine12 import adjust
    from apex.policy12 import restore
    from apex.data12 import WEIGHTS
    import torch
    model = restore(WEIGHTS / "E-42.pt")
    sample = torch.randn(4,70)
    torch.testing.assert_close(model(sample)[0], adjust(model,[0.]*4)(sample)[0], atol=0,rtol=0)


def test_dashboard_groups_and_legacy_checkpoints():
    from apex.drivers import ACTIVE, ROSTERS, checkpoints
    from apex.trial import Trial
    import numpy as np
    assert len(set(ACTIVE)) == len(ACTIVE)
    assert ROSTERS["Archive"] == ("cem10",)
    for family, key in [("apex12","P-42"), ("apex12r","R-271"), ("ppo09","legacy-ppo09-42")]:
        trial = Trial("monza", family, checkpoint=checkpoints(family)[key])
        trial.step()
        assert trial.clean and np.isfinite(trial.action).all()


def test_one_parameter_and_linked_turn_controls():
    import json
    import numpy as np
    from apex.data12 import WEIGHTS, sha
    from apex.flat12 import constant
    from apex.search12 import residual
    from apex.plan11 import plan
    name = "hungary"
    base = plan(name, "cem11", 0.)
    flat = residual(name, constant(.22))
    np.testing.assert_allclose(flat[:,6]-base[:,6], .22, atol=1e-10)
    parent = WEIGHTS / "R-271.json"
    guarded = json.loads((WEIGHTS / "R-guard.json").read_text())
    assert guarded["parent"] == sha(parent)
    w = json.loads(parent.read_text())["weights"]
    assert guarded["weights"] == w and guarded["guard"]
    full = residual(name, w)
    limited = residual(name, w, guard=True)
    np.testing.assert_array_equal(limited[:,:6], base[:,:6])
    assert np.all(abs(limited[:,6]-base[:,6]) <= abs(full[:,6]-base[:,6])+1e-10)
    assert np.max(abs(limited[:,6]-full[:,6])) > .01


def test_margin_measurement_and_invalid_times():
    import numpy as np
    from apex.turns12 import margins
    from apex.track import track
    from apex.research12 import rows, table
    g = track("hungary").g
    f = np.zeros((2, 62))
    f[:,1:3] = g[0,:2]
    f[:,3] = np.arctan2(g[0,3], g[0,2])
    f[1,1:3] += 25*np.array([-g[0,3],g[0,2]])
    a, b = margins(g, f)
    assert b < 0 < a
    assert all(not r["segment_s"] for r in rows("turns") if r["outcome"] != "lap")
    assert all((r["outcome"] == "lap") == bool(r["legal_s"]) for r in rows("chicane"))
    headers, values = table("Corner margins", "R-guard", "hungary")
    assert float(values[6][headers.index("Room")]) >= .10
    headers, values = table("Validation", "", "")
    assert next(r for r in values if r[0] == "TD3-137")[headers.index("DNF")] == "1"


def test_replay_manifest_and_paired_comparisons():
    import csv
    import json
    from statistics import mean
    from apex import ROOT
    from apex.data12 import sha
    from apex.research12 import OUT, rows
    laps = rows("laps")
    assert len(laps) == len({(r["model"], r["track"]) for r in laps}) > 0
    for model in {r["model"] for r in laps}:
        record = json.loads((OUT / "replay" / f"{model}.json").read_text())
        if not model.startswith("base-"):  # Historical runs are locally archived.
            assert sha(ROOT / record["source"]) == record["model"]
        saved = [{k:str(v) for k,v in x["lap"].items()} for x in record["results"].values()]
        assert saved == [r for r in laps if r["model"] == model]
    with (ROOT / "results/gp11/laps.csv").open() as stream:
        old = list(csv.DictReader(stream))
    for p in rows("paired"):
        times = {r["track"]:float(r["seconds"]) for r in old
                 if r["driver"] == p["opponent"] and r["outcome"] == "lap"}
        gaps = [100*(float(r["legal_s"])/times[r["track"]] - 1) for r in laps
                if r["model"] == p["model"] and r["outcome"] == "lap" and r["track"] in times]
        assert len(gaps) == int(p["paired"])
        assert sum(g < 0 for g in gaps) == int(p["wins"])
        assert round(mean(gaps), 4) == float(p["gap"])


def test_dashboard_and_benchmark_agree_on_default_checkpoints():
    from apex.drivers import checkpoints
    from apex.dashboard import recorded
    for family, key in (("apex12", "TD3-137"), ("apex12r", "R-271")):
        assert next(iter(checkpoints(family))) == key
        assert recorded(family, "monza").name == f"{key}-monza.npz"


def test_rl_restart_uses_published_weights_without_training_cache(tmp_path, monkeypatch):
    import json
    import pytest
    from apex import transfer12
    from apex.data12 import sha
    monkeypatch.setattr(transfer12, "LOG", tmp_path)
    monkeypatch.setattr(transfer12, "OUT", tmp_path)
    monkeypatch.setattr(transfer12, "WEIGHTS", tmp_path)
    (tmp_path / "replay").mkdir()
    start = tmp_path / "il11.pt"
    start.write_bytes(b"start")
    deployed = tmp_path / "SAC-42.pt"
    deployed.write_bytes(b"actor")
    record = {"finished":True, "il":sha(start)}
    (tmp_path / "SAC-42.json").write_text(json.dumps(record))
    assert transfer12.published("SAC-42", start) is None
    (tmp_path / "replay/SAC-42.json").write_text(json.dumps({"model":sha(deployed)}))
    assert transfer12.published("SAC-42", start) == record
    deployed.write_bytes(b"changed")
    with pytest.raises(ValueError):
        transfer12.published("SAC-42", start)
