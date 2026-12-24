"""Score the Rust recognizer against labeled ImgGen exports.

The Rust CLI is the only recognizer implementation; this module only runs it
and compares its JSON output with the stored truth.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path


def _variant(path: Path) -> str:
    return path.stem.split("@", 1)[1] if "@" in path.stem else "png"


def _truth_for(path: Path) -> dict:
    sample_id = path.stem.split("@", 1)[0]
    return json.loads((path.parent / f"{sample_id}.json").read_text(encoding="utf-8"))


def _tile_match(want: dict, got: dict) -> str | None:
    if want["qty"] != got["qty"]:
        return None
    if (want["set"], want["number"]) == (got["set"], got["number"]):
        return "exact"
    if want["name"] == got["name"] and want["category"] == got["category"]:
        return "equivalent"  # different printing of a same-named card
    return None


def classify(truth: dict, result: dict) -> tuple[str, list[str]]:
    if result["outcome"] != "recognized":
        kind = "correct_refusal" if truth["expect"] == "unreadable" else "refused"
        return kind, [result.get("reason", "")]
    if truth["expect"] == "unreadable":
        return "wrong_accepted", ["accepted an unreadable image"]
    want, got = truth["tiles"], result["tiles"]
    if len(want) != len(got):
        return "wrong_accepted", [f"tile count {len(got)} != {len(want)}"]
    notes, equivalent = [], False
    for i, (w, g) in enumerate(zip(want, got)):
        m = _tile_match(w, g)
        if m is None:
            notes.append(f"tile {i}: want {w['qty']} {w['name']} {w['set']} {w['number']}, "
                         f"got {g['qty']} {g['name']} {g['set']} {g['number']}")
        equivalent |= m == "equivalent"
    if notes:
        return "wrong_accepted", notes
    return ("correct_equivalent" if equivalent else "correct_exact"), []


def roundtrip(results: list[dict], limit: int) -> int:
    """Parse recognized import text with Limitless's parser; cards must match the tiles."""
    from .limitless import Limitless

    client = Limitless(min_interval=1.0)
    bad = 0
    try:
        for r in results[:limit]:
            parsed = sorted(client.parse_decklist(r["text"]))
            want = sorted((t["qty"], t["set"], t["number"]) for t in r["tiles"])
            if parsed != want:
                bad += 1
                missing = sorted(set(want) - set(parsed))
                print(f"roundtrip mismatch {Path(r['path']).name}: not parsed back {missing}")
    finally:
        client.close()
    print(f"roundtrip: {min(limit, len(results)) - bad}/{min(limit, len(results))} import texts parse back to the same cards")
    return bad


def run(binary: Path, index: Path, dataset: Path, verbose: bool, roundtrip_limit: int = 0) -> int:
    images = sorted(p for p in dataset.iterdir() if p.suffix in (".png", ".jpg"))
    if not images:
        raise SystemExit(f"no images in {dataset}")
    proc = subprocess.run(
        [str(binary), "recognize", "--index", str(index), "--json", *map(str, images)],
        check=True, capture_output=True, text=True,
    )
    results = {Path(r["path"]).name: r for r in map(json.loads, proc.stdout.splitlines())}

    table: dict[str, Counter] = defaultdict(Counter)
    reasons: Counter = Counter()
    timings: dict[str, list[float]] = defaultdict(list)
    failures = []
    for path in images:
        result = results[path.name]
        kind, notes = classify(_truth_for(path), result)
        variant = _variant(path)
        table[variant][kind] += 1
        timings[variant].append(result.get("millis", 0.0))
        if kind == "refused":
            reasons[result.get("reason", "")] += 1
        if kind in ("wrong_accepted", "refused"):
            failures.append((path.name, kind, notes))

    kinds = ("correct_exact", "correct_equivalent", "wrong_accepted", "refused", "correct_refusal")
    print(f"{'variant':<10}" + "".join(f"{k:>20}" for k in kinds) + f"{'p50 ms':>9}{'max ms':>9}")
    for variant in sorted(table):
        t = sorted(timings[variant])
        print(f"{variant:<10}" + "".join(f"{table[variant][k]:>20}" for k in kinds)
              + f"{t[len(t) // 2]:>9.0f}{t[-1]:>9.0f}")
    if reasons:
        print("refusal reasons on supported images:", dict(reasons))
    if verbose:
        for name, kind, notes in failures:
            print(f"{kind}: {name}", *notes, sep="\n    ")
    wrong = sum(c["wrong_accepted"] for c in table.values())
    bad_text = 0
    if roundtrip_limit:
        recognized = [r for r in results.values() if r["outcome"] == "recognized" and "@" not in r["path"]]
        bad_text = roundtrip(recognized, roundtrip_limit)
    return 1 if wrong or bad_text else 0


if __name__ == "__main__":
    sys.exit("use `decktools evaluate`")
