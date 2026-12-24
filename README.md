# limitless-deck-generator

Turns a Limitless TCG **ImgGen** deck image back into an importable decklist.

The recognizer is deterministic (no trained model): it recovers the renderer's
grid, matches every card against a reference catalog, reads each quantity badge
against the renderer's own badge images, and either returns the complete list or
refuses (`unreadable`). It never returns a partial or guessed list.

```
Pokémon: 19
4 Teal Mask Ogerpon ex TWM 25
...
Energy: 14
10 Grass Energy MEE 9
4 Prism Energy ASC 216
```

## Layout

| Path | What |
|---|---|
| `crates/deck-core` | Recognition library: layouts, resampling, reference index, matching, export text |
| `crates/deckrec` | CLI: build an index, recognize images |
| `tools/` | Python (uv) tooling: catalog download, labeled dataset rendering, evaluation |
| `data/` | Generated, git-ignored: catalog images, index, evaluation sets |

## Usage

```sh
# 1. Reference catalog (card metadata + SM card images from Limitless; resumable)
cd tools && uv run decktools catalog --langs en,de,fr,es,it,pt   # all international sets

# 2. Index (Rust does all image preprocessing, so indexing and recognition match)
cargo build --release
./target/release/deckrec index --catalog data/catalog --out data/index.bin --langs en,de,fr,es,it,pt

# 3. Recognize
./target/release/deckrec recognize --index data/index.bin deck.png
./target/release/deckrec recognize --index data/index.bin --json deck.png   # scores + timing
```

Indexing drops translated card images whose artwork does not match the English
image of the same print (upstream data errors, e.g. swapped files); it reports
each one. With all six languages the index holds ~98k references (~1 GB on
disk and in memory). On a 12-thread Ryzen 7640U a deck takes ~45 ms median
(~75 ms for 680px-wide inputs, which need extra blurring of candidates).

Matching speed comes from the rough pass: 8x8-cell vectors compared by sum of
absolute differences, scanned once per image for all tiles together. This was
chosen by benchmark over squared differences, per-tile scans, 4x4 cells, and
CPU-specific builds; it is 3.6x faster than the first version with identical
results on all evaluation sets.

## Evaluation

Labeled test images come from the real renderer: `decktools dataset` renders
random decks through ImgGen (including near-duplicate printings, layouts above 40
cards, and quantities above 20, which must be refused) and writes resized/JPEG
variants of each.

```sh
cd tools
uv run decktools dataset --out ../data/eval/en2 --count 200 --seed 2 [--lang de]
uv run decktools evaluate ../data/eval/en2 -v --roundtrip 20
```

`evaluate` reports whole-deck outcomes per variant: exact, equivalent printing
(same name), **wrong accepted** (must be 0; exit code 1 otherwise), refused, and
correctly refused. `--roundtrip N` parses recognized import text with the
Limitless decklist parser and checks it resolves to the same cards.

Thresholds in `deck-core/src/recognize.rs` were calibrated on one rendered set
and checked on held-out sets. Results with the six-language index (each deck
also as JPEG q85, 1200px q75, and 680px q80):

| Set | Decks | Wrong accepted | Readable decks refused |
|---|---|---|---|
| English held-out (`en2`) | 200 x 4 | 0 | Fairy Charm variants at 680px only |
| de / fr / es / it / pt | 40 x 4 each | 0 | 0 |
| Edited/invalid images (`neg`) | 10 | 0 | n/a (all refused) |

"Equivalent" results return a different printing with the same name; every one
observed was a reprint with identical card text.

## Renderer facts the recognizer relies on

Measured from ImgGen exports (1280x720, background RGB 20):

| Distinct cards | Columns | Tile | Notes |
|---|---|---|---|
| 1-8 / 9-16 / 17-24 | 8 | 138x192 | 1, 2, 3 rows |
| 25-27 | 9 | 122x170 | |
| 28-30 | 10 | 105x146 | |
| 31-40 | 10 | 110x153 | |
| 41+ | 10 | 110x153 | 5th row cut off by the canvas: refused |

- Card tiles are the Limitless `SM` card images resized to the tile.
- Quantity badges exist only for 1-20 (39x45, scaled to 33x38 on 10-column
  layouts); larger quantities render with no badge and are refused.
- European languages reuse international set numbers with per-language images.
  Japanese exports use separate `tpc` cards and are not supported yet.

## Known limits

- Cards missing from the catalog (e.g. a set released after the last catalog
  build) can only be rejected by the absolute score limit, which is weaker on
  small (680px) images. Rebuild the catalog when new sets release.
- Same-name printings are treated as interchangeable when their images are
  nearly identical; gameplay text is not compared.
- Import set codes are verified against the Limitless parser, not PTCGL itself.
