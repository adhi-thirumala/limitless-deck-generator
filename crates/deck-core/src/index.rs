//! Reference index: one compact descriptor per catalog image.
//!
//! A descriptor is a canonical 68x96 card thumbnail in YCbCr 4:2:0: luma per
//! pixel, chroma averaged over 2x2 blocks (JPEG stores chroma at that
//! resolution, so finer chroma would mostly measure compression).
//!
//! File format: `DECKIDX2`, u64 little-endian header length, JSON header,
//! then `refs.len()` descriptors of `DESC_LEN` bytes.

use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::imageops::{Img, resize};
use crate::layout::{BACKGROUND, PROFILES};

pub const CANON_W: usize = 68;
pub const CANON_H: usize = 96;
const CHROMA_W: usize = CANON_W / 2;
const CHROMA_H: usize = CANON_H / 2;
const LUMA_LEN: usize = CANON_W * CANON_H;
const CHROMA_LEN: usize = CHROMA_W * CHROMA_H;
pub const DESC_LEN: usize = LUMA_LEN + 2 * CHROMA_LEN;
/// Shortlist vectors average 8x8 luma pixels (= 4x4 chroma blocks). Chosen by
/// benchmark: 4x faster than 4x4 cells with identical results on the eval sets
/// (a shortlist of 16 already sufficed; `SHORTLIST` is 32).
const POOL: usize = 8;
const POOL_W: usize = CANON_W / POOL;
const POOL_H: usize = CANON_H / POOL;
const CHROMA_POOL: usize = POOL / 2;
const MAGIC: &[u8; 8] = b"DECKIDX2";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CardRef {
    pub set: String,
    pub number: String,
    pub name: String,
    pub category: String,
    pub lang: String,
}

#[derive(Serialize, Deserialize)]
struct Header {
    canon: [usize; 2],
    refs: Vec<CardRef>,
}

#[derive(Deserialize)]
struct CatalogCard {
    set: String,
    number: String,
    name: String,
    category: String,
    images: std::collections::BTreeMap<String, String>,
}

pub struct Index {
    pub refs: Vec<CardRef>,
    /// `DESC_LEN` bytes per reference.
    descs: Vec<u8>,
    /// Badge-masked pooled vectors, `mask.pooled_len()` bytes per reference.
    pub pooled: Vec<u8>,
    pub mask: CanonMask,
}

/// Canonical pixels that may be covered by a quantity badge in any layout.
pub struct CanonMask {
    luma_keep: Vec<bool>,   // CANON_W * CANON_H
    chroma_keep: Vec<bool>, // CHROMA_W * CHROMA_H: all four pixels kept
    pool_keep: Vec<bool>,   // POOL_W * POOL_H: all cell pixels kept
}

impl CanonMask {
    pub fn new() -> Self {
        let mut luma_keep = vec![true; LUMA_LEN];
        for p in PROFILES {
            let b = p.badge();
            let sx = CANON_W as f64 / p.tile_w as f64;
            let sy = CANON_H as f64 / p.tile_h as f64;
            let x0 = ((b.x as f64 * sx).floor() as usize).saturating_sub(1);
            let x1 = (((b.x + b.w) as f64 * sx).ceil() as usize + 1).min(CANON_W);
            let y0 = ((b.y as f64 * sy).floor() as usize).saturating_sub(1);
            let y1 = (((b.y + b.h) as f64 * sy).ceil() as usize + 1).min(CANON_H);
            for y in y0..y1 {
                luma_keep[y * CANON_W + x0..y * CANON_W + x1].fill(false);
            }
        }
        let block_kept = |bx: usize, by: usize, size: usize| {
            (0..size).all(|dy| (0..size).all(|dx| luma_keep[(by * size + dy) * CANON_W + bx * size + dx]))
        };
        let chroma_keep = (0..CHROMA_LEN).map(|i| block_kept(i % CHROMA_W, i / CHROMA_W, 2)).collect();
        let pool_keep = (0..POOL_W * POOL_H).map(|i| block_kept(i % POOL_W, i / POOL_W, POOL)).collect();
        Self { luma_keep, chroma_keep, pool_keep }
    }

    pub fn pooled_len(&self) -> usize {
        self.pool_keep.iter().filter(|k| **k).count() * 3
    }

    /// Shortlist vector: mean Y, Cb, Cr of every unmasked pool cell.
    pub fn pool(&self, desc: &[u8]) -> Vec<u8> {
        const LUMA_N: u32 = (POOL * POOL) as u32;
        const CHROMA_N: u32 = (CHROMA_POOL * CHROMA_POOL) as u32;
        let (luma, cb, cr) = planes(desc);
        let mut out = Vec::with_capacity(self.pooled_len());
        for (i, keep) in self.pool_keep.iter().enumerate() {
            if !keep {
                continue;
            }
            let (px, py) = (i % POOL_W, i / POOL_W);
            let mut y = 0u32;
            for dy in 0..POOL {
                for dx in 0..POOL {
                    y += u32::from(luma[(py * POOL + dy) * CANON_W + px * POOL + dx]);
                }
            }
            out.push(((y + LUMA_N / 2) / LUMA_N) as u8);
            for plane in [cb, cr] {
                let mut s = 0u32;
                for dy in 0..CHROMA_POOL {
                    for dx in 0..CHROMA_POOL {
                        s += u32::from(plane[(py * CHROMA_POOL + dy) * CHROMA_W + px * CHROMA_POOL + dx]);
                    }
                }
                out.push(((s + CHROMA_N / 2) / CHROMA_N) as u8);
            }
        }
        out
    }

    /// RMS distance between two descriptors over unmasked pixels; each chroma
    /// block's error counts once per pixel it covers, like luma.
    pub fn distance(&self, a: &[u8], b: &[u8]) -> f32 {
        let (ay, acb, acr) = planes(a);
        let (by, bcb, bcr) = planes(b);
        let (mut luma, mut n_luma) = (0u32, 0u32);
        for ((x, y), keep) in ay.iter().zip(by).zip(&self.luma_keep) {
            if *keep {
                let d = i32::from(*x) - i32::from(*y);
                luma += (d * d) as u32;
                n_luma += 1;
            }
        }
        let (mut chroma, mut n_blocks) = (0u32, 0u32);
        for i in 0..CHROMA_LEN {
            if self.chroma_keep[i] {
                let d1 = i32::from(acb[i]) - i32::from(bcb[i]);
                let d2 = i32::from(acr[i]) - i32::from(bcr[i]);
                chroma += (d1 * d1 + d2 * d2) as u32;
                n_blocks += 1;
            }
        }
        ((luma as f32 + 4.0 * chroma as f32) / (n_luma + 8 * n_blocks) as f32).sqrt()
    }
}

impl Default for CanonMask {
    fn default() -> Self {
        Self::new()
    }
}

fn planes(desc: &[u8]) -> (&[u8], &[u8], &[u8]) {
    let (luma, chroma) = desc.split_at(LUMA_LEN);
    let (cb, cr) = chroma.split_at(CHROMA_LEN);
    (luma, cb, cr)
}

#[inline]
fn quantize(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// Descriptor of a `CANON_W` x `CANON_H` RGB image.
pub fn describe(rgb: &Img) -> Vec<u8> {
    assert_eq!((rgb.w, rgb.h, rgb.c), (CANON_W, CANON_H, 3));
    let mut desc = vec![0u8; DESC_LEN];
    let mut cb = vec![0.0f32; CHROMA_LEN];
    let mut cr = vec![0.0f32; CHROMA_LEN];
    for (i, p) in rgb.px.as_chunks::<3>().0.iter().enumerate() {
        let (r, g, b) = (p[0], p[1], p[2]);
        desc[i] = quantize(0.299 * r + 0.587 * g + 0.114 * b);
        let block = (i / CANON_W / 2) * CHROMA_W + (i % CANON_W) / 2;
        cb[block] += -0.168_736 * r - 0.331_264 * g + 0.5 * b;
        cr[block] += 0.5 * r - 0.418_688 * g - 0.081_312 * b;
    }
    for i in 0..CHROMA_LEN {
        desc[LUMA_LEN + i] = quantize(cb[i] / 4.0 + 128.0);
        desc[LUMA_LEN + CHROMA_LEN + i] = quantize(cr[i] / 4.0 + 128.0);
    }
    desc
}

/// The descriptor as it would look if the card had been shown at `w` x `h`
/// pixels: each plane is resampled down to that resolution and back.
pub fn degrade(desc: &[u8], w: usize, h: usize) -> Vec<u8> {
    let (luma, cb, cr) = planes(desc);
    let blur = |plane: &[u8], pw: usize, ph: usize, lw: usize, lh: usize| -> Vec<u8> {
        let img = Img { w: pw, h: ph, c: 1, px: plane.iter().copied().map(f32::from).collect() };
        resize(&resize(&img, lw.max(1), lh.max(1)), pw, ph).px.into_iter().map(quantize).collect()
    };
    let mut out = blur(luma, CANON_W, CANON_H, w, h);
    out.extend(blur(cb, CHROMA_W, CHROMA_H, w / 2, h / 2));
    out.extend(blur(cr, CHROMA_W, CHROMA_H, w / 2, h / 2));
    out
}

/// Descriptor of a reference card image, composited like the renderer.
pub fn reference_descriptor(bytes: &[u8]) -> image::ImageResult<Vec<u8>> {
    let decoded = image::load_from_memory(bytes)?;
    let rgba = Img::premultiplied_rgba(&decoded);
    Ok(describe(&resize(&rgba, CANON_W, CANON_H).over(BACKGROUND)))
}

/// Build an index from a catalog directory produced by `decktools catalog`.
pub fn build(catalog: &Path, langs: &[String], out: &Path) -> io::Result<(usize, usize)> {
    let cards: Vec<CatalogCard> = fs::read_to_string(catalog.join("cards.jsonl"))?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let jobs: Vec<(CardRef, String)> = cards
        .iter()
        .flat_map(|c| {
            c.images.iter().filter(|(lang, _)| langs.contains(lang)).map(|(lang, rel)| {
                let r = CardRef {
                    set: c.set.clone(),
                    number: c.number.clone(),
                    name: c.name.clone(),
                    category: c.category.clone(),
                    lang: lang.clone(),
                };
                (r, rel.clone())
            })
        })
        .collect();

    let built: Vec<Option<(CardRef, Vec<u8>)>> = jobs
        .into_par_iter()
        .map(|(r, rel)| {
            let bytes = fs::read(catalog.join(&rel)).ok()?;
            match reference_descriptor(&bytes) {
                Ok(desc) => Some((r, desc)),
                Err(e) => {
                    eprintln!("skipping {rel}: {e}");
                    None
                }
            }
        })
        .collect();
    let skipped = built.iter().filter(|b| b.is_none()).count();
    let mut built: Vec<(CardRef, Vec<u8>)> = built.into_iter().flatten().collect();
    let inconsistent = drop_inconsistent_translations(&mut built);
    let (refs, descs): (Vec<CardRef>, Vec<Vec<u8>>) = built.into_iter().unzip();

    let header = serde_json::to_vec(&Header { canon: [CANON_W, CANON_H], refs })?;
    let mut f = BufWriter::new(fs::File::create(out)?);
    f.write_all(MAGIC)?;
    f.write_all(&(header.len() as u64).to_le_bytes())?;
    f.write_all(&header)?;
    for d in &descs {
        f.write_all(d)?;
    }
    f.flush()?;
    Ok((descs.len(), skipped + inconsistent))
}

/// Artwork window of a canonical card (below the name bar, above the attack
/// text). Translations share the artwork, so it should match across languages.
const ART_ROWS: std::ops::Range<usize> = 10..44;
const ART_COLS: std::ops::Range<usize> = 6..62;
/// Luma RMS above which a translated image is taken to show a different card.
/// Translations of the same print measure p50 1.8 / p99 13.4; dropping a
/// reference only makes that print unreadable, never misread.
const ART_MAX_RMS: f32 = 30.0;

fn art_distance(a: &[u8], b: &[u8]) -> f32 {
    let (mut sum, mut n) = (0u32, 0u32);
    for y in ART_ROWS {
        for x in ART_COLS {
            let d = i32::from(a[y * CANON_W + x]) - i32::from(b[y * CANON_W + x]);
            sum += (d * d) as u32;
            n += 1;
        }
    }
    (sum as f32 / n as f32).sqrt()
}

/// Remove translated references whose artwork does not match the English
/// image of the same print (upstream data errors such as swapped files).
/// Such an image would otherwise vouch for the wrong card. Returns the count removed.
fn drop_inconsistent_translations(built: &mut Vec<(CardRef, Vec<u8>)>) -> usize {
    let english: std::collections::HashMap<(&str, &str), usize> = built
        .iter()
        .enumerate()
        .filter(|(_, (r, _))| r.lang == "en")
        .map(|(i, (r, _))| ((r.set.as_str(), r.number.as_str()), i))
        .collect();
    let mut scored: Vec<(f32, usize)> = built
        .iter()
        .enumerate()
        .filter(|(_, (r, _))| r.lang != "en")
        .filter_map(|(i, (r, d))| {
            let en = english.get(&(r.set.as_str(), r.number.as_str()))?;
            Some((art_distance(d, &built[*en].1), i))
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    if !scored.is_empty() {
        let pct = |p: f64| scored[((scored.len() - 1) as f64 * (1.0 - p)) as usize].0;
        eprintln!(
            "translation artwork RMS vs English: p50 {:.1} p99 {:.1} p99.9 {:.1} max {:.1}",
            pct(0.5), pct(0.99), pct(0.999), scored[0].0
        );
    }
    let mut drop = vec![false; built.len()];
    for &(d, i) in scored.iter().take_while(|(d, _)| *d > ART_MAX_RMS) {
        let r = &built[i].0;
        eprintln!("  dropped {} {} {} {}: artwork differs from English (rms {d:.1})", r.set, r.number, r.lang, r.name);
        drop[i] = true;
    }
    let removed = drop.iter().filter(|d| **d).count();
    let mut i = 0;
    built.retain(|_| {
        i += 1;
        !drop[i - 1]
    });
    removed
}

impl Index {
    pub fn load(path: &Path) -> io::Result<Self> {
        let data = fs::read(path)?;
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if data.len() < 16 || &data[..8] != MAGIC {
            return Err(bad("not a deck index (or built by an older version; rebuild it)"));
        }
        let hlen = u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize;
        let header: Header = serde_json::from_slice(&data[16..16 + hlen])?;
        if header.canon != [CANON_W, CANON_H] {
            return Err(bad("index built with a different canonical size"));
        }
        let mut descs = data;
        descs.drain(..16 + hlen); // reuse the read buffer instead of copying the body
        if descs.len() != header.refs.len() * DESC_LEN {
            return Err(bad("index body size does not match header"));
        }
        let mask = CanonMask::new();
        let pooled = descs.par_chunks(DESC_LEN).flat_map_iter(|d| mask.pool(d)).collect();
        Ok(Self { refs: header.refs, descs, pooled, mask })
    }

    pub fn desc(&self, i: usize) -> &[u8] {
        &self.descs[i * DESC_LEN..(i + 1) * DESC_LEN]
    }
}
