from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    parser = argparse.ArgumentParser(prog="decktools")
    sub = parser.add_subparsers(dest="cmd", required=True)

    cat = sub.add_parser("catalog", help="build the reference catalog")
    cat.add_argument("--out", type=Path, default=ROOT / "data/catalog")
    cat.add_argument("--sets", help="comma-separated set codes (default: all international sets)")
    cat.add_argument("--langs", default="en", help="comma-separated languages (en,de,fr,es,it,pt)")
    cat.add_argument("--workers", type=int, default=8)

    ds = sub.add_parser("dataset", help="render labeled ImgGen exports")
    ds.add_argument("--catalog", type=Path, default=ROOT / "data/catalog")
    ds.add_argument("--out", type=Path, required=True)
    ds.add_argument("--count", type=int, default=50)
    ds.add_argument("--lang", default="en")
    ds.add_argument("--seed", type=int, default=1)

    ev = sub.add_parser("evaluate", help="score the Rust recognizer on a dataset")
    ev.add_argument("dataset", type=Path)
    ev.add_argument("--index", type=Path, default=ROOT / "data/index.bin")
    ev.add_argument("--bin", type=Path, default=ROOT / "target/release/deckrec")
    ev.add_argument("-v", "--verbose", action="store_true")
    ev.add_argument("--roundtrip", type=int, default=0, metavar="N",
                    help="parse N recognized import texts with the Limitless parser")

    args = parser.parse_args()
    if args.cmd == "catalog":
        from .catalog import build

        build(args.out, args.sets.split(",") if args.sets else None,
              args.langs.split(","), args.workers)
    elif args.cmd == "dataset":
        from .dataset import generate

        generate(args.catalog, args.out, args.count, args.lang, args.seed)
    elif args.cmd == "evaluate":
        from .evaluate import run

        sys.exit(run(args.bin, args.index, args.dataset, args.verbose, args.roundtrip))
