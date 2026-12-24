"""Generate labeled ImgGen exports from the catalog.

Each sample is rendered by the real Limitless renderer, so labels are exact.
Output per sample:
    <id>.png        original export
    <id>.json       truth: language, ordered tiles, expected outcome
    <id>@<v>.jpg    degraded variants (resize + JPEG), sharing the same truth
"""

from __future__ import annotations

import io
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

from .limitless import Limitless

# Largest layout fully inside the canvas holds 40 tiles; badges exist for 1..20.
MAX_TILES = 40
MAX_BADGE = 20

# (name, scale, jpeg quality): roughly what social media does to a 1280x720 PNG.
VARIANTS = (("j85", 1.0, 85), ("s1200j75", 1200 / 1280, 75), ("s680j80", 680 / 1280, 80))


def load_catalog(catalog: Path) -> list[dict]:
    with (catalog / "cards.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def _tile_count(rng: random.Random) -> int:
    roll = rng.random()
    if roll < 0.08:
        return rng.randint(41, 45)  # bottom row cut off by the renderer
    if roll < 0.25:
        return rng.randint(1, 16)
    return rng.randint(17, 40)


def _quantity(rng: random.Random, card: dict) -> int:
    if card["category"] == "energy" and "Basic" in card["type"]:
        roll = rng.random()
        if roll < 0.05:
            return rng.randint(21, 30)  # renderer draws no badge above 20
        return rng.randint(1, 14)
    return rng.choice((1, 1, 1, 2, 2, 3, 4, 4))


def sample_deck(rng: random.Random, cards: list[dict], by_name: dict[str, list[dict]]) -> list[dict]:
    k = _tile_count(rng)
    picked: dict[tuple[str, str], dict] = {}
    while len(picked) < k:
        card = rng.choice(cards)
        group = by_name[card["name"]]
        # Stress near-duplicates: often take several printings sharing a name.
        batch = rng.sample(group, min(len(group), rng.randint(1, 3))) if rng.random() < 0.3 else [card]
        for c in batch:
            if len(picked) < k:
                picked[(c["set"], c["number"])] = c
    deck = list(picked.values())
    if rng.random() < 0.5:
        order = {"pokemon": 0, "trainer": 1, "energy": 2}
        deck.sort(key=lambda c: order[c["category"]])
    else:
        rng.shuffle(deck)
    return [
        {"qty": _quantity(rng, c), "set": c["set"], "number": c["number"], "name": c["name"],
         "category": c["category"]}
        for c in deck
    ]


def generate(catalog: Path, out: Path, count: int, lang: str, seed: int) -> None:
    rng = random.Random(seed)
    cards = [c for c in load_catalog(catalog) if lang in c["images"]]
    if not cards:
        raise SystemExit(f"catalog has no {lang} images")
    by_name: dict[str, list[dict]] = defaultdict(list)
    for c in cards:
        by_name[c["name"]].append(c)

    out.mkdir(parents=True, exist_ok=True)
    client = Limitless(min_interval=1.0)
    try:
        for i in range(count):
            sample_id = f"{lang}-{seed}-{i:04d}"
            if (out / f"{sample_id}.json").exists():
                continue
            tiles = sample_deck(rng, cards, by_name)
            png = client.render([(t["qty"], t["set"], t["number"]) for t in tiles], lang)
            reasons = []
            if len(tiles) > MAX_TILES:
                reasons.append("layout_truncated")
            if any(t["qty"] > MAX_BADGE for t in tiles):
                reasons.append("quantity_without_badge")
            truth = {
                "id": sample_id,
                "lang": lang,
                "tiles": tiles,
                "expect": "unreadable" if reasons else "recognized",
                "reasons": reasons,
            }
            (out / f"{sample_id}.png").write_bytes(png)
            _write_variants(out, sample_id, png)
            (out / f"{sample_id}.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1))
            print(f"[{i + 1}/{count}] {sample_id}: {len(tiles)} tiles, {truth['expect']}", file=sys.stderr)
    finally:
        client.close()


def _write_variants(out: Path, sample_id: str, png: bytes) -> None:
    base = Image.open(io.BytesIO(png)).convert("RGB")
    for name, scale, quality in VARIANTS:
        img = base
        if scale != 1.0:
            img = base.resize((round(base.width * scale), round(base.height * scale)), Image.LANCZOS)
        img.save(out / f"{sample_id}@{name}.jpg", quality=quality)
