//! Reference index: one compact descriptor per catalog image.
//!
//! A descriptor is a canonical 68x96 card thumbnail in YCbCr 4:2:0: luma per
//! pixel, chroma averaged over 2x2 blocks (JPEG stores chroma at that
//! resolution, so finer chroma would mostly measure compression).
//!
//! File format (integers little-endian): `DECKIDX3`, u64 header length, JSON
//! header, one shortlist vector per reference, `refs.len() + 1` u32 file
//! offsets, then one JPEG thumbnail per reference between those offsets. The
//! bytes all thumbnails start with are stored once, in the header.
//! Opening a file decodes no thumbnail; `Index::desc` decodes on demand.

use std::collections::HashMap;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use image::codecs::jpeg::JpegEncoder;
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
const MAGIC: &[u8; 8] = b"DECKIDX3";
/// Lower quality still names the right card, but more often another printing of
/// it, whose image differs by less than the compression error.
const JPEG_QUALITY: u8 = 70;

#[derive(Clone, Debug)]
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
    /// What every thumbnail file starts with (the JPEG tables).
    jpeg_prefix: Vec<u8>,
    /// Every distinct set, name, category and language.
    strings: Vec<String>,
    refs: Vec<PackedRef>,
}

/// `CardRef` with everything but the number as positions in `Header::strings`.
#[derive(Serialize, Deserialize)]
struct PackedRef(usize, String, usize, usize, usize);

fn pack_refs(refs: &[CardRef]) -> (Vec<String>, Vec<PackedRef>) {
    let mut strings = Vec::new();
    let mut ids = HashMap::new();
    let mut id = |s: &str| {
        *ids.entry(s.to_string()).or_insert_with(|| {
            strings.push(s.to_string());
            strings.len() - 1
        })
    };
    let packed =
        refs.iter().map(|r| PackedRef(id(&r.set), r.number.clone(), id(&r.name), id(&r.category), id(&r.lang))).collect();
    (strings, packed)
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
    file: Vec<u8>,
    /// Thumbnail `i` is `jpeg_prefix` plus `file[offsets[i]..offsets[i + 1]]`.
    jpeg_prefix: Vec<u8>,
    offsets: Vec<usize>,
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

/// Canonical thumbnail of a reference card image, composited like the renderer.
fn thumbnail(bytes: &[u8]) -> image::ImageResult<Img> {
    let decoded = image::load_from_memory(bytes)?;
    let rgba = Img::premultiplied_rgba(&decoded);
    Ok(resize(&rgba, CANON_W, CANON_H).over(BACKGROUND))
}

fn compress(thumb: &Img) -> Vec<u8> {
    let rgb: Vec<u8> = thumb.px.iter().copied().map(quantize).collect();
    let mut jpeg = Vec::new();
    JpegEncoder::new_with_quality(&mut jpeg, JPEG_QUALITY)
        .encode(&rgb, CANON_W as u32, CANON_H as u32, image::ExtendedColorType::Rgb8)
        .expect("valid dimensions");
    jpeg
}

/// How many leading bytes all files share.
fn common_prefix(files: &[&[u8]]) -> usize {
    let Some((first, rest)) = files.split_first() else { return 0 };
    rest.iter().fold(first.len(), |n, file| first[..n].iter().zip(*file).take_while(|(a, b)| a == b).count())
}

struct Reference {
    card: CardRef,
    desc: Vec<u8>,
    jpeg: Vec<u8>,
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

    let built: Vec<Option<Reference>> = jobs
        .into_par_iter()
        .map(|(card, rel)| {
            let bytes = fs::read(catalog.join(&rel)).ok()?;
            match thumbnail(&bytes) {
                Ok(thumb) => Some(Reference { card, desc: describe(&thumb), jpeg: compress(&thumb) }),
                Err(e) => {
                    eprintln!("skipping {rel}: {e}");
                    None
                }
            }
        })
        .collect();
    let skipped = built.iter().filter(|b| b.is_none()).count();
    let mut built: Vec<Reference> = built.into_iter().flatten().collect();
    let inconsistent = drop_inconsistent_translations(&mut built);

    // Vectors come from the uncompressed descriptors.
    let mask = CanonMask::new();
    let pooled: Vec<u8> = built.iter().flat_map(|r| mask.pool(&r.desc)).collect();
    let (refs, jpegs): (Vec<CardRef>, Vec<Vec<u8>>) = built.into_iter().map(|r| (r.card, r.jpeg)).unzip();
    let mut images: Vec<&[u8]> = jpegs.iter().map(Vec::as_slice).collect();
    let shared = common_prefix(&images);
    let jpeg_prefix = images.first().map_or_else(Vec::new, |first| first[..shared].to_vec());
    images.iter_mut().for_each(|image| *image = &image[shared..]);
    let (strings, refs) = pack_refs(&refs);
    let header = serde_json::to_vec(&Header { canon: [CANON_W, CANON_H], jpeg_prefix, strings, refs })?;

    let mut f = BufWriter::new(fs::File::create(out)?);
    f.write_all(MAGIC)?;
    f.write_all(&(header.len() as u64).to_le_bytes())?;
    f.write_all(&header)?;
    f.write_all(&pooled)?;
    let mut offset = 16 + header.len() + pooled.len() + (images.len() + 1) * 4;
    f.write_all(&(offset as u32).to_le_bytes())?;
    for image in &images {
        offset += image.len();
        f.write_all(&u32::try_from(offset).map_err(io::Error::other)?.to_le_bytes())?;
    }
    for image in &images {
        f.write_all(image)?;
    }
    f.flush()?;
    Ok((images.len(), skipped + inconsistent))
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
fn drop_inconsistent_translations(built: &mut Vec<Reference>) -> usize {
    let english: HashMap<(&str, &str), usize> = built
        .iter()
        .enumerate()
        .filter(|(_, r)| r.card.lang == "en")
        .map(|(i, r)| ((r.card.set.as_str(), r.card.number.as_str()), i))
        .collect();
    let mut scored: Vec<(f32, usize)> = built
        .iter()
        .enumerate()
        .filter(|(_, r)| r.card.lang != "en")
        .filter_map(|(i, r)| {
            let en = english.get(&(r.card.set.as_str(), r.card.number.as_str()))?;
            Some((art_distance(&r.desc, &built[*en].desc), i))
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
        let r = &built[i].card;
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
        Self::from_bytes(fs::read(path)?)
    }

    pub fn from_bytes(data: Vec<u8>) -> io::Result<Self> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if data.len() < 16 || &data[..8] != MAGIC {
            return Err(bad("not a deck index (or built by an older version; rebuild it)"));
        }
        let truncated = || bad("index is truncated");
        let hlen = u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize;
        let (header, body) = data[16..].split_at_checked(hlen).ok_or_else(truncated)?;
        let Header { canon, jpeg_prefix, strings, refs } = serde_json::from_slice(header)?;
        if canon != [CANON_W, CANON_H] {
            return Err(bad("index built with a different canonical size"));
        }
        let mask = CanonMask::new();
        let (pooled, body) = body.split_at_checked(refs.len() * mask.pooled_len()).ok_or_else(truncated)?;
        let offsets = body.get(..(refs.len() + 1) * 4).ok_or_else(truncated)?;
        let offsets: Vec<usize> = offsets.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b) as usize).collect();
        if offsets[refs.len()] != data.len() {
            return Err(bad("index body size does not match header"));
        }
        let refs = refs
            .into_iter()
            .map(|PackedRef(set, number, name, category, lang)| CardRef {
                set: strings[set].clone(),
                number,
                name: strings[name].clone(),
                category: strings[category].clone(),
                lang: strings[lang].clone(),
            })
            .collect();
        let pooled = pooled.to_vec();
        Ok(Self { refs, file: data, jpeg_prefix, offsets, pooled, mask })
    }

    /// Decodes the descriptor of reference `i`.
    pub fn desc(&self, i: usize) -> Vec<u8> {
        let jpeg = [&self.jpeg_prefix[..], &self.file[self.offsets[i]..self.offsets[i + 1]]].concat();
        let thumb = image::load_from_memory_with_format(&jpeg, image::ImageFormat::Jpeg).expect("thumbnail written by `build`");
        describe(&Img::rgb(&thumb))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cards of clearly different colors, so a reference paired with another
    /// card's thumbnail or vector is far off.
    #[test]
    fn built_index_returns_each_card_with_its_own_image() {
        let dir = std::env::temp_dir().join(format!("deck-index-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let color = |i: u32| image::Rgb([(i * 40) as u8, (255 - i * 40) as u8, (i % 2 * 200) as u8]);
        let mut cards = String::new();
        for i in 0..6 {
            // Different detail gives thumbnails of different compressed sizes.
            image::RgbImage::from_fn(136, 192, |x, y| if (x * y) % (40 * i + 7) == 0 { image::Rgb([128; 3]) } else { color(i) })
                .save(dir.join(format!("{i}.png")))
                .unwrap();
            let card = serde_json::json!({
                "set": format!("S{}", i / 2), "number": i.to_string(), "name": format!("Card {i}"),
                "category": "pokemon", "images": { "en": format!("{i}.png") },
            });
            cards += &format!("{card}\n");
        }
        fs::write(dir.join("cards.jsonl"), cards).unwrap();
        let out = dir.join("index.bin");
        assert_eq!(build(&dir, &["en".into()], &out).unwrap(), (6, 0));
        let index = Index::load(&out).unwrap();
        let bytes = fs::read(&out).unwrap();
        let originals: Vec<Vec<u8>> =
            (0..6).map(|i| describe(&thumbnail(&fs::read(dir.join(format!("{i}.png"))).unwrap()).unwrap())).collect();
        fs::remove_dir_all(&dir).unwrap();

        let plen = index.mask.pooled_len();
        for (i, r) in index.refs.iter().enumerate() {
            let want = (format!("S{}", i / 2), i.to_string(), format!("Card {i}"));
            assert_eq!((&r.set, &r.number, &r.name), (&want.0, &want.1, &want.2));
            assert_eq!((r.category.as_str(), r.lang.as_str()), ("pokemon", "en"));
            assert_eq!(index.pooled[i * plen..(i + 1) * plen], index.mask.pool(&originals[i]));
            let desc = index.desc(i);
            let nearest = (0..6)
                .min_by(|&a, &b| index.mask.distance(&desc, &originals[a]).total_cmp(&index.mask.distance(&desc, &originals[b])));
            assert_eq!(nearest, Some(i));
        }
        assert!(Index::from_bytes(bytes[..bytes.len() - 1].to_vec()).is_err());
    }
}
