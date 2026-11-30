"""A replay panel: one self-contained HTML page that shows a saved run round by round.

For each round the page shows the three squares the judges saw, every vote, the
decision and whether it was right, while the accuracy per level fills in. It
reads only the files of a run folder (config.yaml, trials.jsonl, summary.json),
so it works for any run, simulated or live, and opens in a browser with no
server, no GPU and no network.

For reputation runs the panel also marks the agents in quarantine. The trials
do not record the weights, so they are rebuilt by replaying the same tracker
over the recorded votes; the replay must reach the same decisions as the run,
or the panel refuses to be built.

    uv run bcc replay results/<run> [results/<other run>] --labels qwen3-vl minicpm bizantino
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path

from byzantine_color_consensus.consensus.reputation import ReputationTracker
from byzantine_color_consensus.core.config import load_config
from byzantine_color_consensus.core.schemas import Vote
from byzantine_color_consensus.tasks.colors.levels import default_levels

PLACEHOLDER = "/*__REPLAY_DATA__*/null"


def load_run(folder: str | Path) -> dict:
    """Everything the panel needs from one run folder, as plain JSON-ready data."""
    folder = Path(folder)
    config = load_config(folder / "config.yaml")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    agents = [f"AG{i + 1}" for i in range(config.judges.n)]
    tracker = (
        ReputationTracker(agents, beta=config.beta, min_weight=config.min_weight)
        if config.aggregation == "reputation"
        else None
    )

    rounds = []
    with open(folder / "trials.jsonl", encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            trial = json.loads(line)
            by_agent = {v["agent_id"]: v["choice"] for v in trial["votes"]}
            quarantined = sorted(tracker.quarantined) if tracker else []
            if tracker is not None and trial["votes"]:
                replayed = tracker([Vote(**v) for v in trial["votes"]])
                if replayed.decision != trial["result"]["decision"]:
                    raise ValueError(
                        f"round {number}: replaying the reputation gave {replayed.decision}, "
                        f"the run decided {trial['result']['decision']}"
                    )
            rounds.append(
                {
                    "level": trial["level"],
                    "truth": trial["truth"],
                    "votes": [by_agent.get(agent) for agent in agents],
                    "status": trial["result"]["status"],
                    "decision": trial["result"]["decision"],
                    "quarantined": quarantined,
                }
            )

    return {
        "name": folder.name,
        "experiment": config.experiment,
        "aggregation": config.aggregation,
        "transport": config.transport,
        "ms_per_round": summary.get("ms_per_round"),
        "agents": agents,
        "honest": sorted(config.honest_ids),
        "rounds": rounds,
    }


def panel_data(folders: Sequence[str | Path], labels: Sequence[str] | None = None) -> dict:
    """The data of several runs (for example majority and reputation) in one panel."""
    if not folders:
        raise ValueError("give at least one run folder")
    runs = [load_run(folder) for folder in folders]
    agents = runs[0]["agents"]
    if any(run["agents"] != agents for run in runs):
        raise ValueError("all runs in one panel must have the same judges")
    if labels is not None and len(labels) != len(agents):
        raise ValueError(f"give one label per judge ({len(agents)})")
    levels = [
        {"a": pair.a, "b": pair.b, "delta_e": round(pair.delta_e, 2)} for pair in default_levels()
    ]
    return {
        "levels": levels,
        "labels": list(labels) if labels is not None else agents,
        "runs": runs,
    }


def render_panel(data: dict) -> str:
    """Put the data inside the page template. The result needs no other file."""
    template = files("byzantine_color_consensus.experiments").joinpath("replay.html")
    page = template.read_text(encoding="utf-8")
    if PLACEHOLDER not in page:
        raise ValueError("the replay template has no data placeholder")
    # "</" inside a <script> would end it early: escape it so any text is safe.
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return page.replace(PLACEHOLDER, payload)


def write_panel(
    folders: Sequence[str | Path],
    out: str | Path | None = None,
    labels: Sequence[str] | None = None,
) -> Path:
    """Build the panel and save it; by default as replay.html in the first run folder."""
    target = Path(out) if out is not None else Path(folders[0]) / "replay.html"
    target.write_text(render_panel(panel_data(folders, labels)), encoding="utf-8")
    return target
