"""Command line: infer-eval check | run | report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ConfigError, load_campaign


def _log(msg: str) -> None:
    print(msg, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="infer-eval", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def campaign_args(p):
        p.add_argument("campaign", help="campaign YAML file")
        p.add_argument("--model", action="append", help="only this model (repeatable)")
        p.add_argument("--engine", action="append", help="only this engine (repeatable)")

    p = sub.add_parser("check", help="start each model x engine and send one request")
    campaign_args(p)
    p = sub.add_parser("run", help="run the campaign (resumes where it stopped)")
    campaign_args(p)
    p.add_argument("--dry-run", action="store_true", help="print commands and plan, run nothing")
    p = sub.add_parser("report", help="rebuild summary.csv, levels.csv and report.md")
    p.add_argument("results", help="results/<campaign> directory")

    a = ap.parse_args(argv)
    try:
        if a.cmd == "report":
            from .report import build
            _log(f"wrote {build(Path(a.results))}")
            return 0
        from .runner import Runner
        r = Runner(load_campaign(a.campaign), log=_log, models=a.model, engines=a.engine)
        if a.cmd == "check":
            return 0 if r.check() else 1
        if a.dry_run:
            r.dry_run()
            return 0
        root = r.run()
        _log(f"\nresults: {root}\nreport:  {root / 'report.md'}")
        return 0
    except ConfigError as e:
        _log(f"config error: {e}")
        return 2
    except KeyboardInterrupt:
        _log("interrupted; rerun the same command to resume")
        return 130


if __name__ == "__main__":
    sys.exit(main())
