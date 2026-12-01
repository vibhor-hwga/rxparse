"""CLI: python -m rxparse.bot "Which drugs did Asha Verma get in March 2024?" [--json]"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from rxparse.bot.agent import QueryBot
from rxparse.config import load_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rxparse.bot", description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--json", action="store_true", help="Print the full answer record")
    args = parser.parse_args(argv)

    answer = QueryBot.from_settings(load_settings()).ask(args.question)
    if args.json:
        sys.stdout.write(json.dumps(asdict(answer), indent=2) + "\n")
    else:
        sys.stdout.write(answer.answer + "\n")
        if answer.unverified_citations:
            ids = ", ".join(f"Rx-{i}" for i in answer.unverified_citations)
            sys.stdout.write(f"[warning: not found in the looked-up records: {ids}]\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
