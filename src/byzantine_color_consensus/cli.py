"""Command line: `bcc run`, `bcc report` and `bcc replay`."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path

from byzantine_color_consensus.core.config import load_config
from byzantine_color_consensus.experiments.replay import write_panel
from byzantine_color_consensus.experiments.runner import run_from_config, save_run


def print_summary(summary: dict) -> None:
    print(
        f"{summary['experiment']}: {summary['rounds']} rodadas em {summary['elapsed_s']} s"
        f" ({summary['ms_per_round']} ms por rodada)"
    )
    print(f"{'nível':>5} {'ΔE00':>7} {'consenso':>9} {'honesto':>8}")
    for row in summary["accuracy_by_level"]:
        honest = row["honest_agents"]
        honest_text = "   –" if honest is None or math.isnan(honest) else f"{honest:.2f}"
        print(f"{row['level']:>5} {row['delta_e']:>7.2f} {row['consensus']:>9.2f} {honest_text:>8}")


def command_run(args: argparse.Namespace) -> Path:
    config = load_config(args.config)
    results, elapsed = asyncio.run(run_from_config(config))
    folder = save_run(config, results, elapsed, out_dir=args.out)
    print_summary(json.loads((folder / "summary.json").read_text(encoding="utf-8")))
    print(f"\nResultados salvos em {folder}")
    return folder


def command_report(args: argparse.Namespace) -> None:
    summary_path = Path(args.run_dir) / "summary.json"
    print_summary(json.loads(summary_path.read_text(encoding="utf-8")))


def command_replay(args: argparse.Namespace) -> Path:
    target = write_panel(args.run_dirs, out=args.out, labels=args.labels)
    print(f"Painel salvo em {target} (abra no navegador)")
    return target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="bcc", description="byzantine-color-consensus")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run an experiment from a YAML config")
    run.add_argument("config")
    run.add_argument("--out", default="results")
    run.set_defaults(handler=command_run)

    report = commands.add_parser("report", help="print the summary of a saved run")
    report.add_argument("run_dir")
    report.set_defaults(handler=command_report)

    replay = commands.add_parser("replay", help="build an HTML panel that replays saved runs")
    replay.add_argument("run_dirs", nargs="+", help="one or more run folders")
    replay.add_argument("--out", help="output file (default: replay.html in the first folder)")
    replay.add_argument("--labels", nargs="+", help="one name per judge, in order")
    replay.set_defaults(handler=command_replay)

    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
