"""Driver identities shared by the dashboard, CLI, archived traces and live HUD."""

import json

from . import ROOT

OUTPUT = ROOT / "results/gp"
NEXT = ROOT / "results/gp07"
RUNS = ROOT / "runs"
DIRECT = ("il11", "ppo11", "sac11", "td311")
APEX12_DEFAULT = {"apex12": "TD3-137", "apex12r": "R-271"}
APEX12 = tuple(APEX12_DEFAULT)
# Keys identify saved runs. Display names identify the algorithm and lineage.
# "+" marks a GP13 refit. R numbers identify the parent speed network, G its guarded variant.
GP13_NAMES = {
    "attack": "CEM-R271", "linked": "CEM-R271G", "flow": "CEM-R42",
    "line": "CEM-11+", "apex": "MPC-11+", "drive": "CEM-10+", "tour": "MPC-08+",
    "ppo09": "PPO-09+", "ppo08": "PPO-08+", "il09": "IL-09+",
    "td3": "TD3+CEM", "sac": "SAC+CEM", "ppo": "PPO+CEM",
}
GP13 = tuple("g13" + key for key in GP13_NAMES)
NEURAL_GP = (*GP13, *APEX12, "il08", "ppo08", "il09", "ppo09", *DIRECT)
ROSTERS = {"Main": ("mpc08", "mpc11", "cem11", "ppo08", "ppo09", "il09"),
           "Experimental": (*APEX12, *DIRECT), "Archive": ("cem10",)}
HISTORICAL = tuple(k for group in ROSTERS.values() for k in group)
ROSTER_FILE = ROOT / "results/gp13/roster.json"
SEVEN = json.loads(ROSTER_FILE.read_text()) if ROSTER_FILE.is_file() else []
ACTIVE = tuple("g13"+r["model"] for r in SEVEN)
CLI_DRIVERS = (*HISTORICAL,*GP13)
if SEVEN and (len(set(ACTIVE)) != 7 or len(ACTIVE) != 7 or not set(ACTIVE) <= set(GP13)):
    raise ValueError("Invalid GP13 lineup")
LABELS = {
    **{"g13" + key: name for key, name in GP13_NAMES.items()},
    "apex12": "APEX-12 / Neural study",
    "apex12r": "APEX-12R / Speed residual",
    "mpc11": "MPC-11 / Linked turns",
    "cem11": "CEM-11 / Line and speed",
    "il11": "IL-11 / Expert imitation",
    "ppo11": "PPO-11 / Direct",
    "sac11": "SAC-11 / Direct",
    "td311": "TD3-11 / Direct",
    "cem10": "CEM-10 / Learned speed",
    "mpc08": "MPC-08 / Pace and grip",
    "il09": "IL-09 / Continuous path",
    "ppo09": "PPO-09 / Continuous path",
    "il08": "IL-08 / Trajectory imitation",
    "ppo08": "PPO-08 / Race planner",
    "mpc07": "MPC-07 / Racing line",
    "ppo100": "PPO-06 / 100M GP",
    "hybrid": "HYB-06 / Planner + RL",
    "mpc": "MPC-04 / Original planner",
    "ppo": "PPO-06 / Original",
    "ppo07": "PPO-07 / Line choice",
    "il07": "IL-07 / MPC imitation",
}

# Stable colours across the selector, live standings and 3D paint.
LIVERIES = {
    **dict(zip(GP13, ("#2965ff","#ef4739","#8b56ff","#00aa87","#ffb000","#27c5da","#dd5092",
                      "#ce304d","#7544c9","#48b9dd","#1a9d59","#ff873c","#ca7ed9"))),
    "apex12": "#7f52ff",
    "apex12r": "#00a398",
    "mpc11": "#f25c54",
    "cem11": "#61a6ff",
    "il11": "#ffc857",
    "ppo11": "#9381ff",
    "sac11": "#38d996",
    "td311": "#ff8ab4",
    "cem10": "#a7e54c",
    "mpc08": "#ffad3b",
    "il09": "#ff79c5",
    "ppo09": "#23dfc1",
    "il08": "#efbd9e",
    "ppo08": "#0086ff",
    "mpc07": "#b6ed35",
    "ppo07": "#38c9ff",
    "il07": "#ff8f45",
    "ppo100": "#ff6283",
    "hybrid": "#c697ff",
    "mpc": "#ffda46",
    "ppo": "#43e4ba",
}


def paint(kind):
    return tuple(channel / 255 for channel in bytes.fromhex(LIVERIES[kind][1:]))


PLANNERS = ("mpc11", "cem11", "cem10", "mpc", "mpc07", "mpc08")
CURRENT = ("mpc08", "cem10")
ARCHIVE = ("mpc", "ppo", "hybrid")
BUNDLES = {
    "ppo": ROOT / "models/ppo06/policy.pt",
    "ppo100": ROOT / "models/ppo100/policy.pt",
    "hybrid": ROOT / "models/hybrid06/policy.pt",
}


def recorded(kind, name):
    if kind == "mpc07":
        return NEXT / "mpc07/traces" / f"mpc07-{name}.npz"
    if kind == "ppo100":
        return NEXT / "ppo100/traces" / f"ppo-{name}.npz"
    return OUTPUT / "traces" / f"{kind}-{name}.npz"


def checkpoints(kind):
    if kind in GP13:
        path = ROOT / "models/gp13" / f"{kind[3:]}.json"
        selected = path.parent / "selected" / path.name
        if kind in ACTIVE and selected.is_file():
            path = selected
        return {"Qualified": path} if path.is_file() else {}
    if kind in APEX12:
        suffix = ".json" if kind == "apex12r" else ".pt"
        files = (ROOT / "models/gp12").glob("*"+suffix)
        ordered = sorted(files, key=lambda p: (p.stem != APEX12_DEFAULT[kind], p.stem))
        return {p.stem: p for p in ordered
                if not p.stem.startswith("legacy-") and (kind != "apex12r" or p.stem.startswith("R-"))}
    if kind in DIRECT:
        path = ROOT / "models/gp11" / f"{kind}.pt"
        return {"Pilot": path} if path.is_file() else {}
    family = "ppo" if kind == "ppo100" else kind
    choices = {}
    if kind in BUNDLES:
        choices[LABELS[kind]] = BUNDLES[kind]
    if kind == "ppo100":
        return choices
    for p in sorted(RUNS.glob("*/policy.pt"), reverse=True):
        folder = p.parent
        try:
            if (folder / "architecture.txt").read_text().strip() != family:
                continue
            settings = json.loads((folder / "settings.json").read_text())
        except (OSError, ValueError):
            continue
        if family == "ppo" and p.read_bytes() == BUNDLES["ppo100"].read_bytes():
            continue
        steps = settings.get("steps", 0)
        scope = f"{len(settings.get('training', ())) or (8 if settings.get('all_gp') else 5)} GP"
        date = folder.name[:15]
        if len(date) == 15 and date[8] == "-":
            date = f"{date[6:8]}/{date[4:6]} {date[9:11]}:{date[11:13]}:{date[13:]}"
        desc = f"{steps / 1e6:g}M {scope}" if steps else LABELS[kind].split(" / ")[1]
        if kind == "ppo07":
            ticks = settings.get("control_steps")
            desc = f"{ticks / 1e6:g}M control steps" if ticks else f"{steps / 1e6:g}M decisions"
        if kind == "il07":
            desc = f"{settings.get('epochs', '?')} epochs"
            if settings.get("master_weight"):
                desc = f"MPC masters / {desc}"
        if kind in NEURAL_GP:
            desc = f"{settings['horizon']} m / {settings['mode']} / {len(settings['training'])} circuits"
            if kind.startswith("ppo"):
                marker = folder / "selected.txt"
                selected = marker.read_text().strip() if marker.is_file() else ""
                if selected.isdigit():
                    tag = f"{int(selected) / 1e6:.2f}M" if int(selected) else "IL start"
                    title = f"Selected {tag} / {date}"
                    choices[title if title not in choices else folder.name] = p
                    last = folder / "final.pt"
                    if last.is_file() and int(selected) != steps:
                        title = f"Final {steps / 1e6:g}M / {date}"
                        choices[title if title not in choices else folder.name + " final"] = last
                    continue
                desc += f" / {steps / 1e6:g}M"
        title = f"{desc} / {date}"
        choices[title if title not in choices else folder.name] = p
    for p in sorted((ROOT / "models/gp12").glob(f"legacy-{kind}-*.pt")):
        choices[p.stem] = p
    return choices


def latest_imitation(horizon, mode):
    from .circuits import TRAIN08

    for path in sorted(RUNS.glob("*/policy.pt"), reverse=True):
        try:
            if (path.parent / "architecture.txt").read_text().strip() != "il09":
                continue
            meta = json.loads((path.parent / "settings.json").read_text())
            if (
                meta["horizon"] == horizon
                and meta["mode"] == mode
                and meta["training"] == list(TRAIN08)
            ):
                return path
        except (OSError, ValueError, KeyError):
            continue
    return None
