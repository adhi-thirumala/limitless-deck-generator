"""Build the reference catalog: card metadata plus cached SM card images.

Layout of the output directory:
    cards.jsonl                 one card per line (set, number, name, category, images)
    images/<lang>/<SET>/<file>  original SM PNGs from the Limitless CDN
    manifest.json               scope, counts, and per-image checksums summary
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .limitless import INT_LANGS, Limitless, ListedCard


def _download_all(client: Limitless, jobs: dict[Path, str], workers: int) -> int:
    def fetch(job: tuple[Path, str]) -> bool:
        dest, url = job
        if dest.exists():
            return True
        body = client.download(url)
        if body is None:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(body)
        tmp.replace(dest)
        return True

    missing = 0
    with ThreadPoolExecutor(workers) as pool:
        for i, ok in enumerate(pool.map(fetch, jobs.items()), 1):
            missing += not ok
            if i % 500 == 0:
                print(f"  images {i}/{len(jobs)}", file=sys.stderr)
    return missing


def _listing(client: Limitless, out: Path, code: str, lang: str) -> list[ListedCard]:
    """Set listing, cached under listings/ so an interrupted build resumes cheaply."""
    cache = out / "listings" / lang / f"{code}.json"
    if cache.exists():
        return [ListedCard(**c) for c in json.loads(cache.read_text(encoding="utf-8"))]
    listed = client.list_set(code, lang)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps([asdict(c) for c in listed], ensure_ascii=False), encoding="utf-8")
    return listed


def build(out: Path, sets: list[str] | None, langs: list[str], workers: int) -> None:
    unknown = [lang for lang in langs if lang not in INT_LANGS]
    if unknown:
        raise SystemExit(f"unsupported international languages: {unknown}")
    if "en" not in langs:
        langs = ["en", *langs]  # English listing supplies export names

    client = Limitless()
    try:
        set_codes = sets or client.international_sets()
        cards: dict[tuple[str, str], dict] = {}
        jobs: dict[Path, str] = {}  # keyed by file: set listings can repeat cards
        for i, code in enumerate(set_codes, 1):
            for lang in langs:
                listed = _listing(client, out, code, lang)
                for card in listed:
                    key = (card.set, card.number)
                    if lang == "en":
                        cards[key] = {
                            "set": card.set,
                            "number": card.number,
                            "name": card.name,
                            "category": card.category,
                            "type": card.type_line,
                            "images": {},
                        }
                    if key not in cards:
                        continue  # listed only in a translation; no English export name
                    rel = Path("images") / lang / card.set / card.image_sm.rsplit("/", 1)[1]
                    cards[key]["images"][lang] = rel.as_posix()
                    jobs[out / rel] = card.image_sm
            print(f"[{i}/{len(set_codes)}] {code}: {len(cards)} cards so far", file=sys.stderr)

        out.mkdir(parents=True, exist_ok=True)
        missing = _download_all(client, jobs, workers)
    finally:
        client.close()

    digests = hashlib.sha256()
    with (out / "cards.jsonl").open("w", encoding="utf-8") as fh:
        for card in cards.values():
            card["images"] = {
                lang: rel for lang, rel in card["images"].items() if (out / rel).exists()
            }
            for rel in sorted(card["images"].values()):
                digests.update(rel.encode())
                digests.update(hashlib.sha256((out / rel).read_bytes()).digest())
            fh.write(json.dumps(card, ensure_ascii=False) + "\n")

    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sets": set_codes,
        "languages": langs,
        "cards": len(cards),
        "images": sum(len(c["images"]) for c in cards.values()),
        "missing_images": missing,
        "content_sha256": digests.hexdigest(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest | {"sets": len(set_codes)}), file=sys.stderr)
