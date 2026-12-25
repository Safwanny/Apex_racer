import csv
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from apex import research
from apex.circuits import VALID08
from apex.direct11 import controls, RATE, load
from apex.drivers import ACTIVE, DIRECT, checkpoints
from apex.plan11 import plan, OUT
from apex.planning import race_plan
from apex.report11 import standings
from apex.rl11 import advantages, Environment
from apex.school11 import course
from apex.trial import Trial


def test_roster_and_direct_actions():
    assert not set(ACTIVE) & {"mpc07", "il08"}
    for kind in DIRECT:
        path = next(iter(checkpoints(kind).values()))
        assert not load(kind,path).training
        t = Trial("monza",kind)
        assert t.clean and t.pilot.plan is None
        assert np.isfinite(t.pilot.command()).all()
    assert controls(np.array([1.,-2.]),0.) == (RATE,-1.)
    with pytest.raises(ValueError):
        load("il11",next(iter(checkpoints("ppo11").values())))


def test_preview_is_bounded_and_no_teacher_in_validation():
    base = race_plan("hungary",0.)
    original = base.copy()
    for kind in ("mpc11","cem11"):
        p = plan("hungary",kind,0.)
        assert np.all(np.isfinite(p)) and min(p[:,6])>0
        np.testing.assert_allclose(p[:,7],(np.roll(p[:,6],-1)**2-p[:,6]**2)/(2*p[:,4]))
        np.testing.assert_array_equal(plan("hungary",kind,.18),race_plan("hungary",.18))
        np.testing.assert_array_equal(plan("hungary",kind,.05)[:,:6],race_plan("hungary",.05)[:,:6])
    np.testing.assert_array_equal(base,original)
    with pytest.raises(ValueError):
        Environment({VALID08[0]:None},42)
    with pytest.raises(ValueError):
        course("austin")


def test_returns_stop_at_resets():
    reward = torch.tensor([[3.],[100.]])
    done = torch.ones_like(reward)
    out = advantages(reward,done,torch.ones_like(reward),torch.tensor([50.]))
    torch.testing.assert_close(out, reward-1)


def test_report_uses_legal_times_and_counts_failed_attempts():
    with (OUT/"laps.csv").open() as stream:
        laps = list(csv.DictReader(stream))
    assert all(bool(r["seconds"])==(r["outcome"]=="lap") for r in laps)
    rows = {r["driver"]:r for r in standings(laps)}
    assert rows["cem10"]["gap"] == 0
    assert rows["cem11"]["wins"] == 15
    assert rows["il11"]["gap"] == ""
    assert len(research.rows("pilots"))==24


@pytest.mark.parametrize("view",research.VIEWS)
def test_research_page_without_display(view):
    labels = []
    canvas = SimpleNamespace(winfo_width=lambda:600,winfo_height=lambda:550,
                             create_line=lambda *a,**k:None, create_rectangle=lambda *a,**k:None,
                             create_oval=lambda *a,**k:None)
    research.draw(canvas,lambda *a,**k:labels.append(a[3]),view,"monza",
                  "ppo08" if view=="Track limits" else "cem11")
    assert len(labels)>5


def test_checkpoint_continuation(tmp_path, monkeypatch):
    """Interrupt after a real TD3 optimizer step and compare the resumed weights."""
    import shutil
    from apex import rl11
    torch.set_num_threads(1)
    monkeypatch.setattr(rl11, "H", 4)
    monkeypatch.setattr(rl11, "N", 2)
    monkeypatch.setattr(rl11, "validation", lambda m,v: {"lap":dict(legal=False,seconds=1.,fraction=.1)})
    train = {"austria":course("austria")}
    for label in ("baseline","restart"):
        root = tmp_path/label
        (root/"runs").mkdir(parents=True)
        shutil.copyfile(rl11.MODELS/"il11.pt",root/"il11.pt")
        for key in ("ROOT","OUT","MODELS"):
            monkeypatch.setattr(rl11,key,root)
        if label=="restart":
            store = rl11.store
            def stop(path, data):
                store(path,data)
                raise InterruptedError
            monkeypatch.setattr(rl11,"store",stop)
            with pytest.raises(InterruptedError):
                rl11.train("td311", 42, 26, train, {})
            monkeypatch.setattr(rl11,"store",store)
        rl11.train("td311",42,26,train,{})
    def read(label):
        return torch.load(tmp_path/label/"runs/resume-td311-42-26.pt",weights_only=True)
    a,b = read("baseline"),read("restart")
    for key in ("states","replay","torch"):
        assert torch.equal(a[key],b[key])
    for key,value in a["modules"][0].items():
        assert torch.equal(value,b["modules"][0][key])


def test_pedal_study_preserves_original_steering():
    from apex.pedal11 import PedalStudy
    from apex.direct11 import SIZE

    model = PedalStudy()
    x = torch.linspace(-1, 1, 3 * SIZE).reshape(3, SIZE)
    expected = model.base(x)
    torch.testing.assert_close(model(x), expected)
    assert all(not p.requires_grad for p in model.base.parameters())
    optimizer = torch.optim.AdamW(model.pedal.parameters())
    model(x)[:, 1].sum().backward()
    optimizer.step()
    actual = model(x)
    assert torch.equal(actual[:, 0], expected[:, 0])
    assert not torch.equal(actual[:, 1], expected[:, 1])


def test_pedal_diagnostics_match_violations_and_separate_chicane_turns():
    with (OUT / "pedal-crossings.csv").open() as stream:
        events = list(csv.DictReader(stream))
    with (OUT / "pedal-check.csv").open() as stream:
        results = list(csv.DictReader(stream))
    for row in results:
        actual = sum(e["track"] == row["track"] and e["driver"] == "pedal" for e in events)
        assert actual == int(row["violations"])
    first_chicane = [e for e in events if e["track"] == "monza"
                     and e["driver"] == "pedal" and int(e["at_m"]) < 800]
    assert [e["turn"] for e in first_chicane] == ["1", "2"]
    assert all(e["type"] == "opposing" for e in first_chicane)
    hungary = [e for e in events if e["track"] == "hungary" and e["driver"] == "pedal"]
    assert [(e["turn"], e["side"]) for e in hungary] == [("7", "inside"), ("7", "outside")]
