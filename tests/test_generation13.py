"""Integrity checks for the published seven and the driver selection process."""
import json
import os
from statistics import mean
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from apex import polish13, research13
from apex.circuits import TRAIN08, VALID08, UNSEEN08
from apex.data12 import sha
from apex.drivers import ACTIVE, CLI_DRIVERS, HISTORICAL, LABELS, SEVEN, checkpoints
from apex.fit13 import course
from apex.qualify13 import ALL, screen
from apex.report13 import old_results, paired, read, shortlist
from apex.season13 import MODELS, NEURAL, OUT
from apex.stress13 import scenarios
from apex.trial import Trial


def load(path):
    return json.loads(path.read_text())


def test_seven_distinct_roster_and_archive():
    assert len(ACTIVE) == len(set(ACTIVE)) == len({LABELS[k] for k in ACTIVE}) == 7
    assert not set(ACTIVE).intersection(HISTORICAL)
    assert set(HISTORICAL).union(ACTIVE) <= set(CLI_DRIVERS)
    initial = load(OUT/"qualified.json")
    assert [r["model"] for r in initial] == [r["model"] for r in SEVEN]
    assert [r["slot"] for r in initial] == [r["slot"] for r in SEVEN]
    with pytest.raises(ValueError):
        shortlist([*initial[:-1],dict(initial[-1],kicks=7)])


@pytest.mark.parametrize("row", SEVEN, ids=[LABELS[k] for k in ACTIVE])
def test_published_laps_and_challenges(row):
    key = row["model"]
    kind = "g13"+key
    (path,) = checkpoints(kind).values()
    assert path == MODELS/"selected"/f"{key}.json" and sha(path) == row["sha256"]
    spec = load(path)
    assert spec.pop("record") == row["record"]
    evidence = load(OUT/"replay"/(row["record"]+".json"))
    assert evidence["spec"] == spec
    assert set(evidence["results"]) == set(ALL)
    laps = {k:v["lap"] for k,v in evidence["results"].items()}
    assert all(r["outcome"]=="lap" and not r["cuts"] for r in laps.values())
    refs = {r["track"]:float(r["legal_s"]) for r in old_results()["cem11"]}
    assert row["gap"] == round(mean(100*(r["legal_s"]/refs[k]-1) for k,r in laps.items()),5)
    stress = [r for r in read(OUT/"final-stress.csv") if r["model"]==key]
    assert len(stress)==16 and all(r["outcome"]=="lap" and int(r["cuts"])==0 for r in stress)
    assert {(r["track"],r["test"],float(r["impulse"])) for r in stress} == set(scenarios())
    assert sum(r["lap"]=="2" for r in stress)==4
    for r in stress:
        if r["test"]=="stint" and r["lap"]=="1":
            assert float(r["legal_s"])==laps[r["track"]]["legal_s"]
    assert row["kick_room"]==min(float(r["room"]) for r in stress if r["test"]!="stint")
    history = load(OUT/"polish"/key/"refinement.json")
    assert history["finished"] and 5<=len(history["history"])<=12
    assert all(len(batch)==8 for batch in history["history"])
    trial = Trial("hungary",kind,clean=True,seed=42)
    trial.step()
    assert not trial.outcome


def test_paired_legal_only():
    rows = read(OUT/"laps.csv")
    assert all(bool(r["legal_s"])==(r["outcome"]=="lap") for r in rows)
    refs = old_results()
    for r in SEVEN:
        laps = [l for l in rows if l["model"]==r["record"]]
        for opponent in ("ppo08","final09","cem11","R-271"):
            p = paired(r["model"],laps,opponent,refs[opponent])
            saved = next(s for s in read(OUT/"final-paired.csv")
                         if s["model"]==r["model"] and s["opponent"]==opponent)
            assert {k:str(v) for k,v in p.items()}==saved
            if opponent=="ppo08":
                assert p["wins"]==p["paired"]==13


def test_separate_train_and_audit():
    assert len(set(ALL))==len(ALL)==15
    for circuit in UNSEEN08:
        for attempt in (lambda: screen({},[circuit]), lambda: course(circuit),
                        lambda: polish13.measure({},[circuit])):
            with pytest.raises(ValueError,match="reporting"):
                attempt()
    for key in NEURAL:
        log = load(OUT/f"fit-{key}.json")
        assert log["tracks"]==list(TRAIN08) and log["model"]==sha(MODELS/f"{key}.pt")
        assert len(log["history"])==18 and log["selected"]%3==0
        assert all(any(name.startswith(block+".") for name in log["changed_tensors"])
                   for block in ("road","memory","actor"))
        assert not any(name.startswith("critic.") for name in log["changed_tensors"])


def test_matched_direct_pilots():
    parents = set()
    for key in ("td3","ppo","sac"):
        log = load(OUT/f"rl/{key}.json")
        parents.add(log["start"])
        assert log["model"]==sha(MODELS/f"{key}.pt")
        assert log["matched"]==[True,True] and log["trained"]==1024000
        curve = load(OUT/f"rl/gp13-{key}-137.json")
        assert [r["ticks"] for r in curve["history"]]==list(range(25600,1024001,25600))
    assert len(parents)==1


def test_tuning_isolated_restart(tmp_path,monkeypatch):
    def measure(spec,names):
        return dict(ticks=1,legal=len(names),room=.2,steer=1.,rev=.01,pedal=.5,seconds=120.,loss=120.)
    monkeypatch.setattr(polish13,"measure",measure)
    log = polish13.tune("linked",tmp_path,seed=3,use_selected=True)
    assert log["parent"]==sha(MODELS/"selected"/"linked.json")
    assert not log["accepted"] and not (tmp_path/"candidate.json").exists()
    assert len(log["history"])==5
    log["history"]=log["history"][:2]
    log["finished"]=False
    (tmp_path/"refinement.json").write_text(json.dumps(log))
    again = polish13.tune("linked",tmp_path,seed=3,use_selected=True)
    assert again["finished"] and len(again["history"])==5
    assert again==polish13.tune("linked",tmp_path,seed=3,use_selected=True)
    with pytest.raises(ValueError,match="seed"):
        polish13.tune("linked",tmp_path,seed=4,use_selected=True)


def test_driver_names_are_independent_of_selection_criteria():
    assert {k: LABELS[k] for k in ACTIVE} == {
        "g13ppo09": "PPO-09+", "g13ppo08": "PPO-08+", "g13il09": "IL-09+",
        "g13line": "CEM-11+", "g13attack": "CEM-R271", "g13linked": "CEM-R271G",
        "g13flow": "CEM-R42",
    }
    assert not {LABELS[k] for k in ACTIVE} & {LABELS[k].split()[0] for k in HISTORICAL}


def test_dashboard_views_and_actions():
    from apex.dashboard import Dashboard, recorded
    canvas, txt = Mock(),Mock()
    canvas.winfo_width.return_value,canvas.winfo_height.return_value = 660,575
    for view in research13.VIEWS:
        for circuit in VALID08:
            _, data = research13.table(view,circuit)
            assert len(data) == 7
            assert {row[0] for row in data} == {LABELS[k] for k in ACTIVE}
            research13.draw(canvas,txt,view,circuit)
    for k,row in zip(ACTIVE,SEVEN,strict=True):
        assert recorded(k,"monza").name==row["record"]+"-monza.npz"
        research13.training(canvas,txt,k)
        app = SimpleNamespace(launch=Mock(),kind=k)
        Dashboard.tune_finalist(app)
        label,module,args = app.launch.call_args.args
        assert (label,module,args[:2])==("Tuning","polish13",["--driver",k[3:]])
    assert canvas.create_line.called and txt.called


@pytest.mark.skipif(os.environ.get("APEX_TEST_TK")!="1",reason="Opt-in hidden Tk test")
def test_hidden_dashboard():
    import tkinter as tk
    from apex.dashboard import Dashboard
    root = tk.Tk()
    root.withdraw()
    try:
        ui = Dashboard(root)
        assert tuple(ui.entrants)==ACTIVE
        ui.launch = Mock()
        for k in ACTIVE:
            ui.driver.set(LABELS[k])
            for page in ("Drive","Test","Train","Analyze"):
                ui.show(page)
                root.update_idletasks()
                assert ui.kind==k
            ui.show("Drive")
            ui.drive()
            assert str(next(iter(checkpoints(k).values()))) in map(str,ui.launch.call_args.args[-1])
        ui.show("Test")
        ui.compare.set(True)
        ui.test()
        assert set(ACTIVE)<=set(ui.launch.call_args.args[-1])
        ui.show("Ghost race")
        for v in ui.entrants.values():
            v.set(True)
        ui.drive()
        assert set(ACTIVE)<=set(ui.launch.call_args.args[-1])
        for view in research13.VIEWS:
            ui.final_view.set(view)
            ui.show("Research")
        ui.train_mode.set("Legacy IL / PPO")
        ui.show("Train")
        root.update_idletasks()
    finally:
        root.destroy()


def test_neural_proposals_and_weight_controls():
    from apex.teachers13 import compile_plan, load as weights, proposal
    import numpy as np
    for key in NEURAL:
        log = load(OUT/f"fit-{key}.json")
        assert log["parent"]==sha(MODELS/"parents"/f"{key}.pt")
        np.testing.assert_array_equal(proposal("monza",key),
                                      compile_plan("monza",key,weights(key)))
        assert not np.array_equal(proposal("monza",key),proposal("monza",key,True))
        controls = [r for r in read(OUT/"ablation.csv") if r["model"]==key]
        assert {r["mode"] for r in controls}=={"fitted","parent","removed"}
        for row in controls:
            spec = load(OUT/"replay"/(row["record"]+".json"))["spec"]
            assert spec["params"]==load(MODELS/f"{key}.json")["params"]
        trial = load(OUT/"smooth"/key/"search.json")
        assert len(trial["trials"])==50 and trial["finished"]


def test_verified_results_on_dashboard():
    from apex.dashboard import Dashboard, SCENARIOS
    from apex.drivers import LABELS
    recorded = read(OUT/"verified.csv")
    assert len(recorded)==105
    assert {(r["driver"],r["track"]) for r in recorded}=={(k,t) for k in ACTIVE for t in ALL}
    app = Mock()
    app.canvas.winfo_width.return_value = 672
    app.canvas.winfo_height.return_value = 570
    app.case.get.return_value = next(k for k,v in SCENARIOS.items() if v=="clean")
    app.dataset, app.job_type, app.track_id = None,"","monza"
    app.scope.get.return_value = "Selected circuit only"
    Dashboard.test_chart(app)
    labels = [str(call.kwargs["text"]) for call in app.canvas.create_text.call_args_list]
    assert all(LABELS[k].split()[0] in labels for k in ACTIVE)
    assert "Monza" in labels
