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

#[cfg(feature = "build-index")]
use std::collections::HashMap;
use std::fs;
use std::io;
#[cfg(feature = "build-index")]
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::Path;

#[cfg(feature = "build-index")]
use jpeg_encoder::{ChromaSubsamplingMethod, Encoder, ImageBuffer, JpegColorType, QuantizationTableType, SamplingFactor};
#[cfg(all(feature = "build-index", feature = "parallel"))]
use rayon::prelude::*;
use serde::Deserialize;
#[cfg(feature = "build-index")]
use serde::Serialize;
use zune_core::bytestream::ZCursor;
use zune_jpeg::JpegDecoder;

use crate::imageops::{Img, Plan};
#[cfg(feature = "build-index")]
use crate::imageops::resize;
#[cfg(feature = "build-index")]
use crate::layout::BACKGROUND;
use crate::layout::{Bounds, PROFILES};

pub const CANON_W: usize = 68;
pub const CANON_H: usize = 96;
pub(crate) const CHROMA_W: usize = CANON_W / 2;
pub(crate) const CHROMA_H: usize = CANON_H / 2;
pub(crate) const LUMA_LEN: usize = CANON_W * CANON_H;
pub(crate) const CHROMA_LEN: usize = CHROMA_W * CHROMA_H;
pub const DESC_LEN: usize = LUMA_LEN + 2 * CHROMA_LEN;
/// Shortlist vectors average 8x8 luma pixels (= 4x4 chroma blocks). Chosen by
/// benchmark: 4x faster than 4x4 cells with identical results on the eval sets
/// (a shortlist of 16 already sufficed; `SHORTLIST` is 32).
const POOL: usize = 8;
const POOL_W: usize = CANON_W / POOL;
const POOL_H: usize = CANON_H / POOL;
const CHROMA_POOL: usize = POOL / 2;
const MAGIC: &[u8; 8] = b"DECKIDX3";
/// Luma quality for 4:2:0 JPEG thumbnails. Chroma uses half the luma step
/// (`1 / sqrt(4)`) to match `CanonMask::distance`'s 4x chroma block weight;
/// standard Annex K.2 chroma tables blur full-art cards and trigger refusals.
#[cfg(feature = "build-index")]
const JPEG_QUALITY: u8 = 40;

#[cfg(feature = "build-index")]
const ANNEX_K_LUMA: [u16; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardRef<'a> {
    pub set: &'a str,
    pub number: &'a str,
    pub name: &'a str,
    pub category: &'a str,
    pub lang: &'a str,
}

#[cfg(feature = "build-index")]
struct OwnedCard {
    set: String,
    number: String,
    name: String,
    category: String,
    lang: String,
}

#[cfg(feature = "build-index")]
#[derive(Serialize)]
struct HeaderWrite {
    canon: [usize; 2],
    /// What every thumbnail file starts with (the JPEG tables).
    jpeg_prefix: Vec<u8>,
    /// Every distinct set, name, category and language.
    strings: Vec<String>,
    refs: Vec<PackedRef>,
}

/// `OwnedCard` with everything but the number as positions in `HeaderWrite::strings`.
#[cfg(feature = "build-index")]
#[derive(Serialize)]
struct PackedRef(usize, String, usize, usize, usize);

/// Interned strings stored in one contiguous UTF-8 buffer plus byte offsets.
struct StringTable {
    buf: String,
    offsets: Vec<u32>,
}

impl StringTable {
    #[inline]
    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    fn get(&self, i: usize) -> &str {
        let start = self.offsets[i] as usize;
        let end = self.offsets[i + 1] as usize;
        &self.buf[start..end]
    }
}

struct PushStr<'a>(&'a mut String);

impl<'de> serde::de::DeserializeSeed<'de> for PushStr<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        struct StrVisitor<'a>(&'a mut String);
        impl serde::de::Visitor<'_> for StrVisitor<'_> {
            type Value = ();
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a string")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<(), E> {
                self.0.push_str(v);
                Ok(())
            }
        }
        deserializer.deserialize_str(StrVisitor(self.0))
    }
}

impl<'de> Deserialize<'de> for StringTable {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TableVisitor;
        impl<'de> serde::de::Visitor<'de> for TableVisitor {
            type Value = StringTable;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a sequence of strings")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<StringTable, A::Error> {
                let mut buf = String::new();
                let mut offsets = vec![0u32];
                while seq.next_element_seed(PushStr(&mut buf))?.is_some() {
                    let end = u32::try_from(buf.len()).map_err(serde::de::Error::custom)?;
                    offsets.push(end);
                }
                Ok(StringTable { buf, offsets })
            }
        }
        deserializer.deserialize_seq(TableVisitor)
    }
}

#[derive(Clone, Copy)]
struct PackedCard {
    set: u32,
    name: u32,
    category: u32,
    lang: u32,
    /// End byte offset of this card's `number` in `PackedCards::numbers`.
    number_end: u32,
}

struct PackedCards {
    cards: Vec<PackedCard>,
    numbers: String,
}

impl<'de> Deserialize<'de> for PackedCards {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct CardSeed<'a>(&'a mut String);
        impl<'de> serde::de::DeserializeSeed<'de> for CardSeed<'_> {
            type Value = PackedCard;
            fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<PackedCard, D::Error> {
                struct TupleVisitor<'a>(&'a mut String);
                impl<'de> serde::de::Visitor<'de> for TupleVisitor<'_> {
                    type Value = PackedCard;
                    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                        f.write_str("a 5-element packed card reference")
                    }
                    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<PackedCard, A::Error> {
                        let set = seq.next_element()?.ok_or_else(|| serde::de::Error::invalid_length(0, &self))?;
                        seq.next_element_seed(PushStr(self.0))?
                            .ok_or_else(|| serde::de::Error::invalid_length(1, &self))?;
                        let number_end = u32::try_from(self.0.len()).map_err(serde::de::Error::custom)?;
                        let name = seq.next_element()?.ok_or_else(|| serde::de::Error::invalid_length(2, &self))?;
                        let category = seq.next_element()?.ok_or_else(|| serde::de::Error::invalid_length(3, &self))?;
                        let lang = seq.next_element()?.ok_or_else(|| serde::de::Error::invalid_length(4, &self))?;
                        Ok(PackedCard { set, name, category, lang, number_end })
                    }
                }
                deserializer.deserialize_tuple(5, TupleVisitor(self.0))
            }
        }

        struct ListVisitor;
        impl<'de> serde::de::Visitor<'de> for ListVisitor {
            type Value = PackedCards;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a sequence of packed card references")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<PackedCards, A::Error> {
                let mut cards = Vec::new();
                let mut numbers = String::new();
                while let Some(card) = seq.next_element_seed(CardSeed(&mut numbers))? {
                    cards.push(card);
                }
                Ok(PackedCards { cards, numbers })
            }
        }
        deserializer.deserialize_seq(ListVisitor)
    }
}

#[derive(Deserialize)]
struct HeaderRead {
    canon: [usize; 2],
    jpeg_prefix: Vec<u8>,
    strings: StringTable,
    refs: PackedCards,
}

#[cfg(feature = "build-index")]
fn pack_refs(refs: &[OwnedCard]) -> (Vec<String>, Vec<PackedRef>) {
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

#[cfg(feature = "build-index")]
#[derive(Deserialize)]
struct CatalogCard {
    set: String,
    number: String,
    name: String,
    category: String,
    images: std::collections::BTreeMap<String, String>,
}

pub struct Index {
    strings: StringTable,
    cards: Vec<PackedCard>,
    numbers: String,
    file: Vec<u8>,
    /// Thumbnail `i` is `jpeg_prefix` plus `file[offset(i)..offset(i + 1)]`.
    jpeg_prefix: Vec<u8>,
    /// Byte start of `cards.len() + 1` little-endian `u32` offsets inside `file`.
    offsets_start: usize,
    /// Badge-masked pooled vectors, `mask.pooled_len()` bytes per reference.
    pooled: std::ops::Range<usize>,
    pub mask: CanonMask,
}

const _: () = assert!(LUMA_LEN % 32 == 0 && CHROMA_LEN % 32 == 0);

/// Canonical pixels that may be covered by a quantity badge in any layout.
pub struct CanonMask {
    /// Per-pixel mask bytes (0xFF = kept, 0x00 = masked by a quantity badge).
    luma_mask: Box<[u8; LUMA_LEN]>,
    chroma_mask: Box<[u8; CHROMA_LEN]>,
    /// 32-byte-aligned range containing every masked (0x00) byte in `luma_mask`.
    luma_masked: std::ops::Range<usize>,
    /// 32-byte-aligned range containing every masked (0x00) byte in `chroma_mask`.
    chroma_masked: std::ops::Range<usize>,
    /// Precomputed RMS denominator: `n_luma + 8 * n_blocks`.
    denom: f32,
    /// `sqrt(POOL^2 / (n_luma + 8 * n_blocks))`: converts pooled L2 to RMS.
    pool_scale: f32,
    pool_keep: Vec<bool>, // POOL_W * POOL_H: all cell pixels kept
    pooled_len: usize,
}

fn masked_range(mask: &[u8]) -> std::ops::Range<usize> {
    let Some(first) = mask.iter().position(|&m| m == 0) else {
        return 0..0;
    };
    let last = mask.iter().rposition(|&m| m == 0).unwrap();
    let start = first & !31;
    let end = ((last + 1) + 31) & !31;
    start..end.min(mask.len())
}

impl CanonMask {
    #[optimize(size)]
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
        let mut luma_mask = Box::new([0u8; LUMA_LEN]);
        let mut n_luma = 0u32;
        for (dst, &keep) in luma_mask.iter_mut().zip(&luma_keep) {
            if keep {
                *dst = 0xFF;
                n_luma += 1;
            }
        }
        let mut chroma_mask = Box::new([0u8; CHROMA_LEN]);
        let mut n_blocks = 0u32;
        for (i, dst) in chroma_mask.iter_mut().enumerate() {
            if block_kept(i % CHROMA_W, i / CHROMA_W, 2) {
                *dst = 0xFF;
                n_blocks += 1;
            }
        }
        let luma_masked = masked_range(&luma_mask[..]);
        let chroma_masked = masked_range(&chroma_mask[..]);
        let total_weight = n_luma + 8 * n_blocks;
        let denom = total_weight as f32;
        let pool_scale = ((POOL * POOL) as f64 / total_weight as f64).sqrt() as f32;
        let pool_keep: Vec<bool> = (0..POOL_W * POOL_H).map(|i| block_kept(i % POOL_W, i / POOL_W, POOL)).collect();
        let pooled_len = pool_keep.iter().filter(|k| **k).count() * 3;
        Self { luma_mask, chroma_mask, luma_masked, chroma_masked, denom, pool_scale, pool_keep, pooled_len }
    }

    #[inline]
    pub fn pooled_len(&self) -> usize {
        self.pooled_len
    }

    /// Shortlist vector: rounded mean Y, Cb, Cr of every unmasked pool cell.
    pub fn pool(&self, desc: &[u8]) -> Vec<u8> {
        // `POOL*POOL` (64) and `CHROMA_POOL*CHROMA_POOL` (16) are powers of two,
        // so `pool_exact` means are exact dyadic f32 values and `+ 0.5` matches
        // `(sum + N/2) / N` bit-for-bit.
        self.pool_exact(desc).into_iter().map(|v| (v + 0.5) as u8).collect()
    }

    /// Unrounded mean Y, Cb, Cr of every unmasked pool cell.
    pub fn pool_exact(&self, desc: &[u8]) -> Vec<f32> {
        const INV_LUMA: f32 = 1.0 / (POOL * POOL) as f32;
        const INV_CHROMA: f32 = 1.0 / (CHROMA_POOL * CHROMA_POOL) as f32;
        let (luma, cb, cr) = planes(desc);
        let mut out = Vec::with_capacity(self.pooled_len);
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
            out.push(y as f32 * INV_LUMA);
            for plane in [cb, cr] {
                let mut s = 0u32;
                for dy in 0..CHROMA_POOL {
                    for dx in 0..CHROMA_POOL {
                        s += u32::from(plane[(py * CHROMA_POOL + dy) * CHROMA_W + px * CHROMA_POOL + dx]);
                    }
                }
                out.push(s as f32 * INV_CHROMA);
            }
        }
        out
    }

    /// Cauchy-Schwarz lower bound on `distance(query, ref_uncompressed)` from
    /// unrounded query cell means (`pool_exact`) and a stored reference pooled
    /// vector (before the reference's own quantization / JPEG / blur drift).
    pub fn pooled_l2(&self, query_means: &[f32], ref_pooled: &[u8]) -> f32 {
        let sq: f32 = query_means
            .iter()
            .zip(ref_pooled)
            .map(|(&q, &r)| {
                let d = q - f32::from(r);
                d * d
            })
            .sum();
        self.pool_scale * sq.sqrt()
    }

    /// RMS distance between two descriptors over unmasked pixels; each chroma
    /// block's error counts once per pixel it covers, like luma.
    pub fn distance(&self, a: &[u8], b: &[u8]) -> f32 {
        let (ay, acb, acr) = planes(a);
        let (by, bcb, bcr) = planes(b);
        let (luma, chroma) = simd_dist::ssd_luma_chroma(
            ay,
            by,
            &self.luma_mask[..],
            self.luma_masked.clone(),
            acb,
            bcb,
            acr,
            bcr,
            &self.chroma_mask[..],
            self.chroma_masked.clone(),
        );
        ((luma as f32 + 4.0 * chroma as f32) / self.denom).sqrt()
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd_dist {
    use core::arch::wasm32::*;
    use std::ops::Range;

    #[inline(always)]
    unsafe fn step_unmasked(a: *const u8, b: *const u8, acc: v128) -> v128 {
        let va = unsafe { v128_load(a as *const v128) };
        let vb = unsafe { v128_load(b as *const v128) };
        let diff = v128_or(u8x16_sub_sat(va, vb), u8x16_sub_sat(vb, va));
        let lo = u16x8_extend_low_u8x16(diff);
        let hi = u16x8_extend_high_u8x16(diff);
        let sq = i32x4_add(i32x4_dot_i16x8(lo, lo), i32x4_dot_i16x8(hi, hi));
        i32x4_add(acc, sq)
    }

    #[inline(always)]
    unsafe fn step_masked(a: *const u8, b: *const u8, vm: v128, acc: v128) -> v128 {
        let va = unsafe { v128_load(a as *const v128) };
        let vb = unsafe { v128_load(b as *const v128) };
        let diff = v128_and(v128_or(u8x16_sub_sat(va, vb), u8x16_sub_sat(vb, va)), vm);
        let lo = u16x8_extend_low_u8x16(diff);
        let hi = u16x8_extend_high_u8x16(diff);
        let sq = i32x4_add(i32x4_dot_i16x8(lo, lo), i32x4_dot_i16x8(hi, hi));
        i32x4_add(acc, sq)
    }

    #[inline(always)]
    fn hsum_u32x4(v: v128) -> u32 {
        let s2 = i32x4_add(v, i32x4_shuffle::<2, 3, 0, 1>(v, v));
        let s1 = i32x4_add(s2, i32x4_shuffle::<1, 0, 3, 2>(s2, s2));
        u32x4_extract_lane::<0>(s1)
    }

    #[inline(always)]
    fn add_unmasked(a: &[u8], b: &[u8], mut acc0: v128, mut acc1: v128) -> (v128, v128) {
        for (ca, cb) in a.as_chunks::<32>().0.iter().zip(b.as_chunks::<32>().0) {
            unsafe {
                acc0 = step_unmasked(ca.as_ptr(), cb.as_ptr(), acc0);
                acc1 = step_unmasked(ca.as_ptr().add(16), cb.as_ptr().add(16), acc1);
            }
        }
        (acc0, acc1)
    }

    pub fn ssd_luma_chroma(
        ay: &[u8], by: &[u8], luma_mask: &[u8], lm: Range<usize>,
        acb: &[u8], bcb: &[u8], acr: &[u8], bcr: &[u8], chroma_mask: &[u8], cm: Range<usize>,
    ) -> (u32, u32) {
        assert!(ay.len() == by.len() && ay.len() == luma_mask.len() && ay.len() % 32 == 0);
        assert!(lm.start <= lm.end && lm.end <= ay.len() && lm.start % 32 == 0 && lm.end % 32 == 0);
        assert!(
            acb.len() == bcb.len()
                && acr.len() == bcr.len()
                && acb.len() == acr.len()
                && acb.len() == chroma_mask.len()
                && acb.len() % 32 == 0
        );
        assert!(cm.start <= cm.end && cm.end <= acb.len() && cm.start % 32 == 0 && cm.end % 32 == 0);
        let (mut a0, mut a1) = add_unmasked(&ay[..lm.start], &by[..lm.start], i32x4_splat(0), i32x4_splat(0));
        for ((ca, cb), cmask) in ay[lm.start..lm.end]
            .as_chunks::<32>()
            .0
            .iter()
            .zip(by[lm.start..lm.end].as_chunks::<32>().0)
            .zip(luma_mask[lm.start..lm.end].as_chunks::<32>().0)
        {
            unsafe {
                let m0 = v128_load(cmask.as_ptr() as *const v128);
                let m1 = v128_load(cmask.as_ptr().add(16) as *const v128);
                a0 = step_masked(ca.as_ptr(), cb.as_ptr(), m0, a0);
                a1 = step_masked(ca.as_ptr().add(16), cb.as_ptr().add(16), m1, a1);
            }
        }
        (a0, a1) = add_unmasked(&ay[lm.end..], &by[lm.end..], a0, a1);
        let luma = hsum_u32x4(i32x4_add(a0, a1));

        let (mut c0, mut c1) = add_unmasked(&acb[..cm.start], &bcb[..cm.start], i32x4_splat(0), i32x4_splat(0));
        (c0, c1) = add_unmasked(&acr[..cm.start], &bcr[..cm.start], c0, c1);
        for ((((cba, cbb), cra), crb), cmask) in acb[cm.start..cm.end]
            .as_chunks::<32>()
            .0
            .iter()
            .zip(bcb[cm.start..cm.end].as_chunks::<32>().0)
            .zip(acr[cm.start..cm.end].as_chunks::<32>().0)
            .zip(bcr[cm.start..cm.end].as_chunks::<32>().0)
            .zip(chroma_mask[cm.start..cm.end].as_chunks::<32>().0)
        {
            unsafe {
                let m0 = v128_load(cmask.as_ptr() as *const v128);
                let m1 = v128_load(cmask.as_ptr().add(16) as *const v128);
                c0 = step_masked(cba.as_ptr(), cbb.as_ptr(), m0, c0);
                c1 = step_masked(cra.as_ptr(), crb.as_ptr(), m0, c1);
                c0 = step_masked(cba.as_ptr().add(16), cbb.as_ptr().add(16), m1, c0);
                c1 = step_masked(cra.as_ptr().add(16), crb.as_ptr().add(16), m1, c1);
            }
        }
        (c0, c1) = add_unmasked(&acb[cm.end..], &bcb[cm.end..], c0, c1);
        (c0, c1) = add_unmasked(&acr[cm.end..], &bcr[cm.end..], c0, c1);
        let chroma = hsum_u32x4(i32x4_add(c0, c1));
        (luma, chroma)
    }
}

#[cfg(target_arch = "x86_64")]
mod simd_dist {
    use core::arch::x86_64::*;
    use std::ops::Range;

    #[inline(always)]
    unsafe fn hsum_epi32_sse2(v: __m128i) -> u32 {
        unsafe {
            let s2 = _mm_add_epi32(v, _mm_shuffle_epi32::<0b01_00_11_10>(v));
            let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0b10_11_00_01>(s2));
            _mm_cvtsi128_si32(s1) as u32
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn ssd_avx2(
        ay: &[u8], by: &[u8], luma_mask: &[u8], lm: Range<usize>,
        acb: &[u8], bcb: &[u8], acr: &[u8], bcr: &[u8], chroma_mask: &[u8], cm: Range<usize>,
    ) -> (u32, u32) {
        unsafe {
            let zero = _mm256_setzero_si256();
            macro_rules! step_avx2 {
                ($ap:expr, $bp:expr, $acc:expr) => {{
                    let va = _mm256_loadu_si256($ap as *const __m256i);
                    let vb = _mm256_loadu_si256($bp as *const __m256i);
                    let diff = _mm256_or_si256(_mm256_subs_epu8(va, vb), _mm256_subs_epu8(vb, va));
                    let lo = _mm256_unpacklo_epi8(diff, zero);
                    let hi = _mm256_unpackhi_epi8(diff, zero);
                    let sq = _mm256_add_epi32(_mm256_madd_epi16(lo, lo), _mm256_madd_epi16(hi, hi));
                    _mm256_add_epi32($acc, sq)
                }};
                ($ap:expr, $bp:expr, $vm:expr, $acc:expr) => {{
                    let va = _mm256_loadu_si256($ap as *const __m256i);
                    let vb = _mm256_loadu_si256($bp as *const __m256i);
                    let diff = _mm256_and_si256(_mm256_or_si256(_mm256_subs_epu8(va, vb), _mm256_subs_epu8(vb, va)), $vm);
                    let lo = _mm256_unpacklo_epi8(diff, zero);
                    let hi = _mm256_unpackhi_epi8(diff, zero);
                    let sq = _mm256_add_epi32(_mm256_madd_epi16(lo, lo), _mm256_madd_epi16(hi, hi));
                    _mm256_add_epi32($acc, sq)
                }};
            }

            let (ap, bp, mp) = (ay.as_ptr(), by.as_ptr(), luma_mask.as_ptr());
            let mut acc_y = _mm256_setzero_si256();
            let mut i = 0;
            while i < lm.start {
                acc_y = step_avx2!(ap.add(i), bp.add(i), acc_y);
                i += 32;
            }
            while i < lm.end {
                let vm = _mm256_loadu_si256(mp.add(i) as *const __m256i);
                acc_y = step_avx2!(ap.add(i), bp.add(i), vm, acc_y);
                i += 32;
            }
            while i < ay.len() {
                acc_y = step_avx2!(ap.add(i), bp.add(i), acc_y);
                i += 32;
            }
            let luma = hsum_epi32_sse2(_mm_add_epi32(
                _mm256_castsi256_si128(acc_y),
                _mm256_extracti128_si256::<1>(acc_y),
            ));

            let (cb_a, cb_b) = (acb.as_ptr(), bcb.as_ptr());
            let (cr_a, cr_b) = (acr.as_ptr(), bcr.as_ptr());
            let cmp = chroma_mask.as_ptr();
            let (mut c0, mut c1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            let mut j = 0;
            while j < cm.start {
                c0 = step_avx2!(cb_a.add(j), cb_b.add(j), c0);
                c1 = step_avx2!(cr_a.add(j), cr_b.add(j), c1);
                j += 32;
            }
            while j < cm.end {
                let vm = _mm256_loadu_si256(cmp.add(j) as *const __m256i);
                c0 = step_avx2!(cb_a.add(j), cb_b.add(j), vm, c0);
                c1 = step_avx2!(cr_a.add(j), cr_b.add(j), vm, c1);
                j += 32;
            }
            while j < acb.len() {
                c0 = step_avx2!(cb_a.add(j), cb_b.add(j), c0);
                c1 = step_avx2!(cr_a.add(j), cr_b.add(j), c1);
                j += 32;
            }
            let acc_c = _mm256_add_epi32(c0, c1);
            let chroma = hsum_epi32_sse2(_mm_add_epi32(
                _mm256_castsi256_si128(acc_c),
                _mm256_extracti128_si256::<1>(acc_c),
            ));
            (luma, chroma)
        }
    }

    unsafe fn ssd_sse2(
        ay: &[u8], by: &[u8], luma_mask: &[u8], lm: Range<usize>,
        acb: &[u8], bcb: &[u8], acr: &[u8], bcr: &[u8], chroma_mask: &[u8], cm: Range<usize>,
    ) -> (u32, u32) {
        unsafe {
            let zero = _mm_setzero_si128();
            macro_rules! step_sse2 {
                ($ap:expr, $bp:expr, $acc:expr) => {{
                    let va = _mm_loadu_si128($ap as *const __m128i);
                    let vb = _mm_loadu_si128($bp as *const __m128i);
                    let diff = _mm_or_si128(_mm_subs_epu8(va, vb), _mm_subs_epu8(vb, va));
                    let lo = _mm_unpacklo_epi8(diff, zero);
                    let hi = _mm_unpackhi_epi8(diff, zero);
                    let sq = _mm_add_epi32(_mm_madd_epi16(lo, lo), _mm_madd_epi16(hi, hi));
                    _mm_add_epi32($acc, sq)
                }};
                ($ap:expr, $bp:expr, $vm:expr, $acc:expr) => {{
                    let va = _mm_loadu_si128($ap as *const __m128i);
                    let vb = _mm_loadu_si128($bp as *const __m128i);
                    let diff = _mm_and_si128(_mm_or_si128(_mm_subs_epu8(va, vb), _mm_subs_epu8(vb, va)), $vm);
                    let lo = _mm_unpacklo_epi8(diff, zero);
                    let hi = _mm_unpackhi_epi8(diff, zero);
                    let sq = _mm_add_epi32(_mm_madd_epi16(lo, lo), _mm_madd_epi16(hi, hi));
                    _mm_add_epi32($acc, sq)
                }};
            }

            let (ap, bp, mp) = (ay.as_ptr(), by.as_ptr(), luma_mask.as_ptr());
            let mut acc_y = _mm_setzero_si128();
            let mut i = 0;
            while i < lm.start {
                acc_y = step_sse2!(ap.add(i), bp.add(i), acc_y);
                i += 16;
            }
            while i < lm.end {
                let vm = _mm_loadu_si128(mp.add(i) as *const __m128i);
                acc_y = step_sse2!(ap.add(i), bp.add(i), vm, acc_y);
                i += 16;
            }
            while i < ay.len() {
                acc_y = step_sse2!(ap.add(i), bp.add(i), acc_y);
                i += 16;
            }
            let luma = hsum_epi32_sse2(acc_y);

            let (cb_a, cb_b) = (acb.as_ptr(), bcb.as_ptr());
            let (cr_a, cr_b) = (acr.as_ptr(), bcr.as_ptr());
            let cmp = chroma_mask.as_ptr();
            let (mut c0, mut c1) = (_mm_setzero_si128(), _mm_setzero_si128());
            let mut j = 0;
            while j < cm.start {
                c0 = step_sse2!(cb_a.add(j), cb_b.add(j), c0);
                c1 = step_sse2!(cr_a.add(j), cr_b.add(j), c1);
                j += 16;
            }
            while j < cm.end {
                let vm = _mm_loadu_si128(cmp.add(j) as *const __m128i);
                c0 = step_sse2!(cb_a.add(j), cb_b.add(j), vm, c0);
                c1 = step_sse2!(cr_a.add(j), cr_b.add(j), vm, c1);
                j += 16;
            }
            while j < acb.len() {
                c0 = step_sse2!(cb_a.add(j), cb_b.add(j), c0);
                c1 = step_sse2!(cr_a.add(j), cr_b.add(j), c1);
                j += 16;
            }
            let chroma = hsum_epi32_sse2(_mm_add_epi32(c0, c1));
            (luma, chroma)
        }
    }

    pub fn ssd_luma_chroma(
        ay: &[u8], by: &[u8], luma_mask: &[u8], lm: Range<usize>,
        acb: &[u8], bcb: &[u8], acr: &[u8], bcr: &[u8], chroma_mask: &[u8], cm: Range<usize>,
    ) -> (u32, u32) {
        assert!(ay.len() == by.len() && ay.len() == luma_mask.len() && ay.len() % 32 == 0);
        assert!(lm.start <= lm.end && lm.end <= ay.len() && lm.start % 32 == 0 && lm.end % 32 == 0);
        assert!(
            acb.len() == bcb.len()
                && acr.len() == bcr.len()
                && acb.len() == acr.len()
                && acb.len() == chroma_mask.len()
                && acb.len() % 32 == 0
        );
        assert!(cm.start <= cm.end && cm.end <= acb.len() && cm.start % 32 == 0 && cm.end % 32 == 0);
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { ssd_avx2(ay, by, luma_mask, lm, acb, bcb, acr, bcr, chroma_mask, cm) }
        } else {
            unsafe { ssd_sse2(ay, by, luma_mask, lm, acb, bcb, acr, bcr, chroma_mask, cm) }
        }
    }
}

#[cfg(not(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
mod simd_dist {
    use std::ops::Range;

    fn ssd_unmasked(a: &[u8], b: &[u8]) -> u32 {
        a.iter().zip(b).map(|(&x, &y)| {
            let d = u32::from(x.abs_diff(y));
            d * d
        }).sum()
    }

    fn ssd_masked(a: &[u8], b: &[u8], mask: &[u8]) -> u32 {
        a.iter().zip(b).zip(mask).map(|((&x, &y), &m)| {
            let d = u32::from(x.abs_diff(y) & m);
            d * d
        }).sum()
    }

    pub fn ssd_luma_chroma(
        ay: &[u8], by: &[u8], luma_mask: &[u8], lm: Range<usize>,
        acb: &[u8], bcb: &[u8], acr: &[u8], bcr: &[u8], chroma_mask: &[u8], cm: Range<usize>,
    ) -> (u32, u32) {
        let luma = ssd_unmasked(&ay[..lm.start], &by[..lm.start])
            + ssd_masked(&ay[lm.start..lm.end], &by[lm.start..lm.end], &luma_mask[lm.start..lm.end])
            + ssd_unmasked(&ay[lm.end..], &by[lm.end..]);
        let chroma = ssd_unmasked(&acb[..cm.start], &bcb[..cm.start])
            + ssd_unmasked(&acr[..cm.start], &bcr[..cm.start])
            + ssd_masked(&acb[cm.start..cm.end], &bcb[cm.start..cm.end], &chroma_mask[cm.start..cm.end])
            + ssd_masked(&acr[cm.start..cm.end], &bcr[cm.start..cm.end], &chroma_mask[cm.start..cm.end])
            + ssd_unmasked(&acb[cm.end..], &bcb[cm.end..])
            + ssd_unmasked(&acr[cm.end..], &bcr[cm.end..]);
        (luma, chroma)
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
    (luma, cb, &cr[..CHROMA_LEN])
}

#[inline]
fn quantize(v: f32) -> u8 {
    // Cast through `u32` (single saturating `trunc_sat_f32_u` in WASM) then clamp,
    // avoiding the f64 promote + NaN/min/max sequence Rust emits for `f64 as u8`.
    ((v + 0.5) as u32).min(255) as u8
}

/// Encode two consecutive `CANON_W`-wide RGB float rows into 2 luma rows and 1 chroma row.
#[inline]
pub(crate) fn describe_row_pair(
    row0: &[f32],
    row1: &[f32],
    luma0: &mut [u8],
    luma1: &mut [u8],
    cb_row: &mut [u8],
    cr_row: &mut [u8],
) {
    let p0 = row0.as_chunks::<6>().0;
    let p1 = row1.as_chunks::<6>().0;
    for bx in 0..CHROMA_W {
        let a = p0[bx];
        let b = p1[bx];
        let (r00, g00, b00) = (a[0], a[1], a[2]);
        let (r01, g01, b01) = (a[3], a[4], a[5]);
        let (r10, g10, b10) = (b[0], b[1], b[2]);
        let (r11, g11, b11) = (b[3], b[4], b[5]);
        luma0[bx * 2] = quantize(0.299 * r00 + 0.587 * g00 + 0.114 * b00);
        luma0[bx * 2 + 1] = quantize(0.299 * r01 + 0.587 * g01 + 0.114 * b01);
        luma1[bx * 2] = quantize(0.299 * r10 + 0.587 * g10 + 0.114 * b10);
        luma1[bx * 2 + 1] = quantize(0.299 * r11 + 0.587 * g11 + 0.114 * b11);
        let sr = (r00 + r01 + r10 + r11) * 0.25;
        let sg = (g00 + g01 + g10 + g11) * 0.25;
        let sb = (b00 + b01 + b10 + b11) * 0.25;
        cb_row[bx] = quantize(-0.168_736 * sr - 0.331_264 * sg + 0.5 * sb + 128.0);
        cr_row[bx] = quantize(0.5 * sr - 0.418_688 * sg - 0.081_312 * sb + 128.0);
    }
}

/// Chroma cells (2x2 luma pixels) that the image still shows of a clipped tile.
pub(crate) struct Visible {
    cols: Range<usize>,
    rows: Range<usize>,
}

impl Visible {
    /// `None` when the image, `width` x `height` in tile units, shows the whole tile.
    pub fn new(tile: Bounds, width: f64, height: f64) -> Option<Self> {
        let axis = |start: f64, len: f64, limit: f64, cells: usize| {
            let cell = len / cells as f64;
            (-start / cell).ceil().max(0.0) as usize..(((limit - start) / cell) as usize).min(cells)
        };
        let cols = axis(tile.x, tile.w, width, CHROMA_W);
        let rows = axis(tile.y, tile.h, height, CHROMA_H);
        (cols.len() < CHROMA_W || rows.len() < CHROMA_H).then_some(Self { cols, rows })
    }

    /// Repeat the visible edge over the hidden cells. Doing this to both the
    /// photo and a reference compares only what the photo shows.
    #[optimize(size)]
    pub fn extend(&self, desc: &mut [u8]) {
        let (luma, chroma) = desc.split_at_mut(LUMA_LEN);
        let (cb, cr) = chroma.split_at_mut(CHROMA_LEN);
        for (plane, scale) in [(luma, 2), (cb, 1), (cr, 1)] {
            let width = CHROMA_W * scale;
            let (left, right) = (self.cols.start * scale, self.cols.end * scale);
            for row in plane.chunks_exact_mut(width) {
                let (first, last) = (row[left], row[right - 1]);
                row[..left].fill(first);
                row[right..].fill(last);
            }
            let (top, bottom) = (self.rows.start * scale * width, self.rows.end * scale * width);
            for y in (0..top).step_by(width) {
                plane.copy_within(top..top + width, y);
            }
            for y in (bottom..plane.len()).step_by(width) {
                plane.copy_within(bottom - width..bottom, y);
            }
        }
    }
}

/// Descriptor of a `CANON_W` x `CANON_H` RGB float image.
pub fn describe(rgb: &Img) -> Vec<u8> {
    assert_eq!((rgb.w, rgb.h, rgb.c), (CANON_W, CANON_H, 3));
    let mut desc = vec![0u8; DESC_LEN];
    let (luma, chroma) = desc.split_at_mut(LUMA_LEN);
    let (cb, cr) = chroma.split_at_mut(CHROMA_LEN);
    let row_floats = CANON_W * 3;
    for by in 0..CHROMA_H {
        let row0 = &rgb.px[(by * 2) * row_floats..(by * 2 + 1) * row_floats];
        let row1 = &rgb.px[(by * 2 + 1) * row_floats..(by * 2 + 2) * row_floats];
        let (l0, l1) = luma[(by * 2) * CANON_W..(by * 2 + 2) * CANON_W].split_at_mut(CANON_W);
        describe_row_pair(
            row0,
            row1,
            l0,
            l1,
            &mut cb[by * CHROMA_W..(by + 1) * CHROMA_W],
            &mut cr[by * CHROMA_W..(by + 1) * CHROMA_W],
        );
    }
    desc
}

#[derive(Clone, Copy)]
struct Tap4 {
    first: usize,
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    w: [f32; 4],
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    wq: [i16; 4],
}

enum PlaneKernel {
    Tap4 { mx: Vec<Tap4>, my: Vec<Tap4> },
    General { mx: Plan, my: Plan },
}

impl PlaneKernel {
    fn new(pw: usize, ph: usize, lw: usize, lh: usize) -> Self {
        let mx = Plan::round_trip(pw, lw);
        let my = Plan::round_trip(ph, lh);
        if let (Some(tx), Some(ty)) = (plan_to_tap4(&mx, pw), plan_to_tap4(&my, ph))
            && ty.windows(2).all(|w| w[0].first <= w[1].first)
            && ty.chunks_exact(8).all(|s| s[7].first + 4 - s[0].first <= 16)
        {
            Self::Tap4 { mx: tx, my: ty }
        } else {
            Self::General { mx, my }
        }
    }
}

fn plan_to_tap4(plan: &Plan, limit: usize) -> Option<Vec<Tap4>> {
    if plan.max_span_len() > 4 || limit < 4 {
        return None;
    }
    let mut taps = Vec::with_capacity(plan.len());
    for i in 0..plan.len() {
        let (first, ws) = plan.span(i);
        let base = first.min(limit - 4);
        let shift = first - base;
        let mut w = [0.0f32; 4];
        w[shift..shift + ws.len()].copy_from_slice(ws);
        taps.push(Tap4 {
            first: base,
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            w,
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            wq: w.map(|v| (v * 32768.0).round().clamp(0.0, 32767.0) as i16),
        });
    }
    Some(taps)
}

/// Precomputed separable degradation operator for a fixed tile size `(w, h)`.
/// Composes the down- and up-sampling 1D filters into two passes with zero per-call allocations.
pub struct Degrader {
    luma: PlaneKernel,
    chroma: PlaneKernel,
}

impl Degrader {
    #[optimize(size)]
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            luma: PlaneKernel::new(CANON_W, CANON_H, w, h),
            chroma: PlaneKernel::new(CHROMA_W, CHROMA_H, w / 2, h / 2),
        }
    }

    pub fn degrade_into(&self, desc: &[u8], out: &mut [u8; DESC_LEN]) {
        let (luma, cb, cr) = planes(desc);
        let (out_luma, out_chroma) = out.split_at_mut(LUMA_LEN);
        let (out_cb, out_cr) = out_chroma.split_at_mut(CHROMA_LEN);
        match &self.luma {
            PlaneKernel::Tap4 { mx, my } => blur_plane_tap4::<CANON_W, CANON_H, 9, 72>(luma, mx, my, out_luma),
            PlaneKernel::General { mx, my } => blur_plane_general(luma, CANON_W, CANON_H, mx, my, out_luma),
        }
        match &self.chroma {
            PlaneKernel::Tap4 { mx, my } => {
                blur_plane_tap4::<CHROMA_W, CHROMA_H, 5, 40>(cb, mx, my, out_cb);
                blur_plane_tap4::<CHROMA_W, CHROMA_H, 5, 40>(cr, mx, my, out_cr);
            }
            PlaneKernel::General { mx, my } => {
                blur_plane_general(cb, CHROMA_W, CHROMA_H, mx, my, out_cb);
                blur_plane_general(cr, CHROMA_W, CHROMA_H, mx, my, out_cr);
            }
        }
    }

    pub fn degrade(&self, desc: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; DESC_LEN];
        self.degrade_into(desc, (&mut out[..]).try_into().unwrap());
        out
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn load_row_i16x8_q7<const PW: usize, const NV8: usize>(
    src_row: &[u8],
    dst: &mut [core::arch::wasm32::v128; NV8],
) {
    use core::arch::wasm32::*;
    let mut x = 0usize;
    let mut vi = 0usize;
    let ptr = src_row.as_ptr();
    while x + 16 <= PW {
        let bytes = unsafe { v128_load(ptr.add(x).cast()) };
        dst[vi] = i16x8_shl(u16x8_extend_low_u8x16(bytes), 7);
        dst[vi + 1] = i16x8_shl(u16x8_extend_high_u8x16(bytes), 7);
        x += 16;
        vi += 2;
    }
    if x + 4 <= PW {
        let b4 = unsafe { v128_load32_zero(ptr.add(x).cast()) };
        dst[vi] = i16x8_shl(u16x8_extend_low_u8x16(b4), 7);
        x += 4;
        vi += 1;
    }
    if x < PW {
        let mut tail = [0i16; 8];
        for k in 0..(PW - x) {
            tail[k] = i16::from(src_row[x + k]) << 7;
        }
        dst[vi] = unsafe { v128_load(tail.as_ptr().cast()) };
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn blur_plane_tap4<const PW: usize, const PH: usize, const NV8: usize, const PW_PAD: usize>(
    src: &[u8],
    mx: &[Tap4],
    my: &[Tap4],
    out: &mut [u8],
) {
    use core::arch::wasm32::*;
    const { assert!(PH.is_multiple_of(8) && PW_PAD == NV8 * 8 && PW_PAD >= PW && PW_PAD < PW + 8) };
    assert_eq!(src.len(), PW * PH);
    assert_eq!(out.len(), PW * PH);
    assert_eq!(mx.len(), PW);
    assert_eq!(my.len(), PH);

    struct RowOp<'a, const NV8: usize> {
        p0: &'a [v128; NV8],
        p1: &'a [v128; NV8],
        p2: &'a [v128; NV8],
        p3: &'a [v128; NV8],
        w0: v128,
        w1: v128,
        w2: v128,
        w3: v128,
    }
    impl<'a, const NV8: usize> RowOp<'a, NV8> {
        #[inline(always)]
        fn new(ring: &'a [[v128; NV8]; 16], t: Tap4) -> Self {
            Self {
                p0: &ring[t.first & 15],
                p1: &ring[(t.first + 1) & 15],
                p2: &ring[(t.first + 2) & 15],
                p3: &ring[(t.first + 3) & 15],
                w0: i16x8_splat(t.wq[0]),
                w1: i16x8_splat(t.wq[1]),
                w2: i16x8_splat(t.wq[2]),
                w3: i16x8_splat(t.wq[3]),
            }
        }
        #[inline(always)]
        fn eval(&self, vx: usize) -> v128 {
            i16x8_add_sat(
                i16x8_add_sat(i16x8_q15mulr_sat(self.p0[vx], self.w0), i16x8_q15mulr_sat(self.p1[vx], self.w1)),
                i16x8_add_sat(i16x8_q15mulr_sat(self.p2[vx], self.w2), i16x8_q15mulr_sat(self.p3[vx], self.w3)),
            )
        }
    }

    let zero = i16x8_splat(0);
    let round64 = i16x8_splat(64);
    let mut ring = [[zero; NV8]; 16];
    let mut cols = [zero; PW_PAD];
    let mut next_sy = 0usize;

    for (by, out_strip) in out.chunks_exact_mut(8 * PW).enumerate() {
        let base_y = by * 8;
        let first_lo = my[base_y].first;
        let need_end = my[base_y + 7].first + 4;
        if next_sy < first_lo {
            next_sy = first_lo;
        }
        while next_sy < need_end {
            unsafe {
                load_row_i16x8_q7::<PW, NV8>(&src[next_sy * PW..(next_sy + 1) * PW], &mut ring[next_sy & 15]);
            }
            next_sy += 1;
        }

        let op0 = RowOp::new(&ring, my[base_y]);
        let op1 = RowOp::new(&ring, my[base_y + 1]);
        let op2 = RowOp::new(&ring, my[base_y + 2]);
        let op3 = RowOp::new(&ring, my[base_y + 3]);
        let op4 = RowOp::new(&ring, my[base_y + 4]);
        let op5 = RowOp::new(&ring, my[base_y + 5]);
        let op6 = RowOp::new(&ring, my[base_y + 6]);
        let op7 = RowOp::new(&ring, my[base_y + 7]);

        for vx in 0..NV8 {
            let r0 = op0.eval(vx);
            let r1 = op1.eval(vx);
            let r2 = op2.eval(vx);
            let r3 = op3.eval(vx);
            let r4 = op4.eval(vx);
            let r5 = op5.eval(vx);
            let r6 = op6.eval(vx);
            let r7 = op7.eval(vx);
            let t0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(r0, r1);
            let t1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(r0, r1);
            let t2 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(r2, r3);
            let t3 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(r2, r3);
            let t4 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(r4, r5);
            let t5 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(r4, r5);
            let t6 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(r6, r7);
            let t7 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(r6, r7);

            let u0 = i32x4_shuffle::<0, 4, 1, 5>(t0, t2);
            let u1 = i32x4_shuffle::<2, 6, 3, 7>(t0, t2);
            let u2 = i32x4_shuffle::<0, 4, 1, 5>(t1, t3);
            let u3 = i32x4_shuffle::<2, 6, 3, 7>(t1, t3);
            let u4 = i32x4_shuffle::<0, 4, 1, 5>(t4, t6);
            let u5 = i32x4_shuffle::<2, 6, 3, 7>(t4, t6);
            let u6 = i32x4_shuffle::<0, 4, 1, 5>(t5, t7);
            let u7 = i32x4_shuffle::<2, 6, 3, 7>(t5, t7);

            let b = vx * 8;
            cols[b] = i64x2_shuffle::<0, 2>(u0, u4);
            cols[b + 1] = i64x2_shuffle::<1, 3>(u0, u4);
            cols[b + 2] = i64x2_shuffle::<0, 2>(u1, u5);
            cols[b + 3] = i64x2_shuffle::<1, 3>(u1, u5);
            cols[b + 4] = i64x2_shuffle::<0, 2>(u2, u6);
            cols[b + 5] = i64x2_shuffle::<1, 3>(u2, u6);
            cols[b + 6] = i64x2_shuffle::<0, 2>(u3, u7);
            cols[b + 7] = i64x2_shuffle::<1, 3>(u3, u7);
        }

        let p = out_strip.as_mut_ptr();
        for ox in 0..PW {
            let t = mx[ox];
            let f = t.first;
            // SAFETY: `plan_to_tap4` guarantees `f + 4 <= PW <= PW_PAD`, and `out_strip.len() == 8 * PW`.
            unsafe {
                let c0 = *cols.get_unchecked(f);
                let c1 = *cols.get_unchecked(f + 1);
                let c2 = *cols.get_unchecked(f + 2);
                let c3 = *cols.get_unchecked(f + 3);
                let acc = i16x8_add_sat(
                    i16x8_add_sat(i16x8_q15mulr_sat(c0, i16x8_splat(t.wq[0])), i16x8_q15mulr_sat(c1, i16x8_splat(t.wq[1]))),
                    i16x8_add_sat(i16x8_q15mulr_sat(c2, i16x8_splat(t.wq[2])), i16x8_q15mulr_sat(c3, i16x8_splat(t.wq[3]))),
                );
                let q = i16x8_shr(i16x8_add_sat(acc, round64), 7);
                let bytes = u8x16_narrow_i16x8(q, q);
                v128_store8_lane::<0>(bytes, p.add(ox));
                v128_store8_lane::<1>(bytes, p.add(PW + ox));
                v128_store8_lane::<2>(bytes, p.add(2 * PW + ox));
                v128_store8_lane::<3>(bytes, p.add(3 * PW + ox));
                v128_store8_lane::<4>(bytes, p.add(4 * PW + ox));
                v128_store8_lane::<5>(bytes, p.add(5 * PW + ox));
                v128_store8_lane::<6>(bytes, p.add(6 * PW + ox));
                v128_store8_lane::<7>(bytes, p.add(7 * PW + ox));
            }
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn blur_plane_tap4<const PW: usize, const PH: usize, const NV8: usize, const PW_PAD: usize>(
    src: &[u8],
    mx: &[Tap4],
    my: &[Tap4],
    out: &mut [u8],
) {
    const { assert!(PH.is_multiple_of(8) && PW_PAD == NV8 * 8 && PW_PAD >= PW) };
    assert_eq!(src.len(), PW * PH);
    assert_eq!(out.len(), PW * PH);
    assert_eq!(mx.len(), PW);
    assert_eq!(my.len(), PH);

    let mut ring = [[0.0f32; PW]; 16];
    let mut cols = [[0.0f32; 4]; PW];
    let mut next_sy = 0usize;

    for (by, out_strip) in out.chunks_exact_mut(4 * PW).enumerate() {
        let t0 = my[by * 4];
        let t1 = my[by * 4 + 1];
        let t2 = my[by * 4 + 2];
        let t3 = my[by * 4 + 3];
        let need_end = t3.first + 4;
        if next_sy < t0.first {
            next_sy = t0.first;
        }
        while next_sy < need_end {
            let s = &src[next_sy * PW..(next_sy + 1) * PW];
            let d = &mut ring[next_sy & 15];
            for x in 0..PW {
                d[x] = f32::from(s[x]);
            }
            next_sy += 1;
        }

        let taps = [t0, t1, t2, t3];
        for (j, t) in taps.iter().enumerate() {
            let p0 = &ring[t.first & 15];
            let p1 = &ring[(t.first + 1) & 15];
            let p2 = &ring[(t.first + 2) & 15];
            let p3 = &ring[(t.first + 3) & 15];
            let [w0, w1, w2, w3] = t.w;
            for x in 0..PW {
                cols[x][j] = (p0[x] * w0 + p1[x] * w1) + (p2[x] * w2 + p3[x] * w3);
            }
        }

        let (r0, rest) = out_strip.split_at_mut(PW);
        let (r1, rest) = rest.split_at_mut(PW);
        let (r2, r3) = rest.split_at_mut(PW);
        for ox in 0..PW {
            let t = mx[ox];
            let c = &cols[t.first..t.first + 4];
            let [w0, w1, w2, w3] = t.w;
            r0[ox] = quantize((c[0][0] * w0 + c[1][0] * w1) + (c[2][0] * w2 + c[3][0] * w3));
            r1[ox] = quantize((c[0][1] * w0 + c[1][1] * w1) + (c[2][1] * w2 + c[3][1] * w3));
            r2[ox] = quantize((c[0][2] * w0 + c[1][2] * w1) + (c[2][2] * w2 + c[3][2] * w3));
            r3[ox] = quantize((c[0][3] * w0 + c[1][3] * w1) + (c[2][3] * w2 + c[3][3] * w3));
        }
    }
}

fn blur_plane_general(src: &[u8], pw: usize, ph: usize, mx: &Plan, my: &Plan, out: &mut [u8]) {
    assert_eq!(src.len(), pw * ph);
    assert_eq!(out.len(), pw * ph);

    let mut row = vec![0.0f32; pw];
    for oy in 0..ph {
        let (first, weights) = my.span(oy);
        let w0 = weights[0];
        let s0 = &src[first * pw..(first + 1) * pw];
        for x in 0..pw {
            row[x] = f32::from(s0[x]) * w0;
        }
        for (k, &w) in weights[1..].iter().enumerate() {
            let s = &src[(first + 1 + k) * pw..(first + 2 + k) * pw];
            for x in 0..pw {
                row[x] += f32::from(s[x]) * w;
            }
        }
        let dst = &mut out[oy * pw..(oy + 1) * pw];
        for (ox, d) in dst.iter_mut().enumerate() {
            let (xf, xw) = mx.span(ox);
            let mut sum = 0.0f32;
            for (&p, &w) in row[xf..xf + xw.len()].iter().zip(xw) {
                sum += p * w;
            }
            *d = quantize(sum);
        }
    }
}

/// The descriptor as it would look if the card had been shown at `w` x `h`
/// pixels: each plane is resampled down to that resolution and back.
pub fn degrade(desc: &[u8], w: usize, h: usize) -> Vec<u8> {
    Degrader::new(w, h).degrade(desc)
}

/// Canonical thumbnail of a reference card image, composited like the renderer.
#[cfg(feature = "build-index")]
fn thumbnail(bytes: &[u8]) -> Result<Img, String> {
    let rgba = crate::imageops::decode_premultiplied_rgba(bytes)?;
    Ok(resize(&rgba, CANON_W, CANON_H).over(BACKGROUND))
}

#[cfg(feature = "build-index")]
fn qtables() -> ([u16; 64], [u16; 64]) {
    let q = u32::from(JPEG_QUALITY.clamp(1, 100));
    let scale = if q < 50 { 5000 / q } else { 200 - q * 2 };
    let mut luma = [0u16; 64];
    let mut chroma = [0u16; 64];
    for i in 0..64 {
        let y = ((u32::from(ANNEX_K_LUMA[i]) * scale + 50) / 100).clamp(1, 255) as u16;
        luma[i] = y;
        chroma[i] = (y / 2).max(1);
    }
    (luma, chroma)
}

#[cfg(feature = "build-index")]
struct Desc420<'a>(&'a [u8]);

#[cfg(feature = "build-index")]
impl ImageBuffer for Desc420<'_> {
    fn get_jpeg_color_type(&self) -> JpegColorType {
        JpegColorType::Ycbcr
    }

    fn width(&self) -> u16 {
        CANON_W as u16
    }

    fn height(&self) -> u16 {
        CANON_H as u16
    }

    fn fill_buffers(&self, y: u16, buffers: &mut [Vec<u8>; 4]) {
        let yi = y as usize;
        buffers[0].extend_from_slice(&self.0[yi * CANON_W..(yi + 1) * CANON_W]);
        let cy = yi / 2;
        let cb = &self.0[LUMA_LEN + cy * CHROMA_W..LUMA_LEN + (cy + 1) * CHROMA_W];
        let cr = &self.0[LUMA_LEN + CHROMA_LEN + cy * CHROMA_W..LUMA_LEN + CHROMA_LEN + (cy + 1) * CHROMA_W];
        for x in 0..CANON_W {
            buffers[1].push(cb[x / 2]);
            buffers[2].push(cr[x / 2]);
        }
    }
}

#[cfg(feature = "build-index")]
fn compress(desc: &[u8]) -> Vec<u8> {
    let (luma_q, chroma_q) = qtables();
    let mut jpeg = Vec::with_capacity(2048);
    let mut enc = Encoder::new(&mut jpeg, JPEG_QUALITY);
    enc.set_sampling_factor(SamplingFactor::F_2_2);
    enc.set_chroma_subsampling_method(ChromaSubsamplingMethod::Nearest);
    enc.set_optimized_huffman_tables(false);
    enc.set_progressive(false);
    enc.set_quantization_tables(
        QuantizationTableType::Custom(Box::new(luma_q)),
        QuantizationTableType::Custom(Box::new(chroma_q)),
    );
    enc.encode_image(Desc420(desc)).expect("valid dimensions");
    jpeg
}

/// How many leading bytes all files share.
#[cfg(feature = "build-index")]
fn common_prefix(files: &[&[u8]]) -> usize {
    let Some((first, rest)) = files.split_first() else { return 0 };
    rest.iter().fold(first.len(), |n, file| first[..n].iter().zip(*file).take_while(|(a, b)| a == b).count())
}

#[cfg(feature = "build-index")]
struct Reference {
    card: OwnedCard,
    desc: Vec<u8>,
    jpeg: Vec<u8>,
}

/// Build an index from a catalog directory produced by `decktools catalog`.
#[cfg(feature = "build-index")]
pub fn build(catalog: &Path, langs: &[String], out: &Path) -> io::Result<(usize, usize)> {
    let cards: Vec<CatalogCard> = fs::read_to_string(catalog.join("cards.jsonl"))?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let jobs: Vec<(OwnedCard, String)> = cards
        .iter()
        .flat_map(|c| {
            c.images.iter().filter(|(lang, _)| langs.contains(lang)).map(|(lang, rel)| {
                let r = OwnedCard {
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

    let build_one = |(card, rel): (OwnedCard, String)| {
        let bytes = fs::read(catalog.join(&rel)).ok()?;
        match thumbnail(&bytes) {
            Ok(thumb) => {
                let desc = describe(&thumb);
                let jpeg = compress(&desc);
                Some(Reference { card, desc, jpeg })
            }
            Err(e) => {
                eprintln!("skipping {rel}: {e}");
                None
            }
        }
    };
    #[cfg(feature = "parallel")]
    let built: Vec<Option<Reference>> = jobs.into_par_iter().map(build_one).collect();
    #[cfg(not(feature = "parallel"))]
    let built: Vec<Option<Reference>> = jobs.into_iter().map(build_one).collect();
    let skipped = built.iter().filter(|b| b.is_none()).count();
    let mut built: Vec<Reference> = built.into_iter().flatten().collect();
    let inconsistent = drop_inconsistent_translations(&mut built);

    // Vectors come from the uncompressed descriptors.
    let mask = CanonMask::new();
    let pooled: Vec<u8> = built.iter().flat_map(|r| mask.pool(&r.desc)).collect();
    let (refs, jpegs): (Vec<OwnedCard>, Vec<Vec<u8>>) = built.into_iter().map(|r| (r.card, r.jpeg)).unzip();
    let mut images: Vec<&[u8]> = jpegs.iter().map(Vec::as_slice).collect();
    let shared = common_prefix(&images);
    let jpeg_prefix = images.first().map_or_else(Vec::new, |first| first[..shared].to_vec());
    images.iter_mut().for_each(|image| *image = &image[shared..]);
    let (strings, refs) = pack_refs(&refs);
    let header = serde_json::to_vec(&HeaderWrite { canon: [CANON_W, CANON_H], jpeg_prefix, strings, refs })?;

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
#[cfg(feature = "build-index")]
const ART_ROWS: std::ops::Range<usize> = 10..44;
#[cfg(feature = "build-index")]
const ART_COLS: std::ops::Range<usize> = 6..62;
/// Luma RMS above which a translated image is taken to show a different card.
/// Translations of the same print measure p50 1.8 / p99 13.4; dropping a
/// reference only makes that print unreadable, never misread.
#[cfg(feature = "build-index")]
const ART_MAX_RMS: f32 = 30.0;

#[cfg(feature = "build-index")]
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
#[cfg(feature = "build-index")]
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

    #[optimize(size)]
    pub fn from_bytes(data: Vec<u8>) -> io::Result<Self> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if data.len() < 16 || &data[..8] != MAGIC {
            return Err(bad("not a deck index (or built by an older version; rebuild it)"));
        }
        let truncated = || bad("index is truncated");
        let hlen = u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize;
        let (header, _) = data[16..].split_at_checked(hlen).ok_or_else(truncated)?;
        let HeaderRead { canon, jpeg_prefix, mut strings, refs: PackedCards { mut cards, mut numbers } } =
            serde_json::from_slice(header)?;
        strings.buf.shrink_to_fit();
        strings.offsets.shrink_to_fit();
        cards.shrink_to_fit();
        numbers.shrink_to_fit();
        if canon != [CANON_W, CANON_H] {
            return Err(bad("index built with a different canonical size"));
        }
        let n_strings = strings.len();
        for c in &cards {
            if (c.set as usize) >= n_strings
                || (c.name as usize) >= n_strings
                || (c.category as usize) >= n_strings
                || (c.lang as usize) >= n_strings
            {
                return Err(bad("index string table reference out of bounds"));
            }
        }
        let mask = CanonMask::new();
        let pooled_len = cards.len().checked_mul(mask.pooled_len()).ok_or_else(truncated)?;
        let pooled_start = 16 + hlen;
        let pooled_end = pooled_start.checked_add(pooled_len).ok_or_else(truncated)?;
        let offsets_start = pooled_end;
        let offsets_bytes_len = (cards.len() + 1).checked_mul(4).ok_or_else(truncated)?;
        let offsets_end = offsets_start.checked_add(offsets_bytes_len).ok_or_else(truncated)?;
        let offsets_bytes = data.get(offsets_start..offsets_end).ok_or_else(truncated)?;
        let mut prev = offsets_end;
        for b in offsets_bytes.as_chunks::<4>().0 {
            let off = u32::from_le_bytes(*b) as usize;
            if off < prev || off > data.len() {
                return Err(bad("index offsets are out of bounds or not monotonic"));
            }
            prev = off;
        }
        if prev != data.len() {
            return Err(bad("index body size does not match header"));
        }
        Ok(Self {
            strings,
            cards,
            numbers,
            file: data,
            jpeg_prefix,
            offsets_start,
            pooled: pooled_start..pooled_end,
            mask,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.cards.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cards.is_empty()
    }

    #[inline]
    pub fn same_card(&self, a: usize, b: usize) -> bool {
        let ca = self.cards[a];
        let cb = self.cards[b];
        ca.name == cb.name && ca.category == cb.category
    }

    #[inline]
    pub fn card(&self, i: usize) -> CardRef<'_> {
        let c = self.cards[i];
        let num_start = if i == 0 { 0 } else { self.cards[i - 1].number_end as usize };
        let num_end = c.number_end as usize;
        CardRef {
            set: self.strings.get(c.set as usize),
            number: &self.numbers[num_start..num_end],
            name: self.strings.get(c.name as usize),
            category: self.strings.get(c.category as usize),
            lang: self.strings.get(c.lang as usize),
        }
    }

    pub fn cards(&self) -> impl ExactSizeIterator<Item = CardRef<'_>> + '_ {
        (0..self.cards.len()).map(|i| self.card(i))
    }

    #[inline]
    fn offset(&self, i: usize) -> usize {
        let pos = self.offsets_start + i * 4;
        u32::from_le_bytes(self.file[pos..pos + 4].try_into().unwrap()) as usize
    }

    pub fn pooled(&self) -> &[u8] {
        &self.file[self.pooled.clone()]
    }

    /// Decodes the descriptor of reference `i` directly from JPEG YCbCr without RGB round-tripping.
    pub fn desc(&self, i: usize) -> Vec<u8> {
        let body = &self.file[self.offset(i)..self.offset(i + 1)];
        let total = self.jpeg_prefix.len() + body.len();
        let mut stack_jpeg = [0u8; 8192];
        let heap_jpeg;
        let jpeg: &[u8] = if total <= stack_jpeg.len() {
            stack_jpeg[..self.jpeg_prefix.len()].copy_from_slice(&self.jpeg_prefix);
            stack_jpeg[self.jpeg_prefix.len()..total].copy_from_slice(body);
            &stack_jpeg[..total]
        } else {
            let mut v = Vec::with_capacity(total);
            v.extend_from_slice(&self.jpeg_prefix);
            v.extend_from_slice(body);
            heap_jpeg = v;
            &heap_jpeg
        };

        let mut decoder = JpegDecoder::new(ZCursor::new(jpeg));
        decoder.decode_headers().expect("thumbnail written by `build`");
        let mut raw = decoder.raw_output();
        assert_eq!(raw.num_components(), Some(3));
        let layout = raw.layout().expect("valid thumbnail layout");
        assert_eq!((layout[0].width, layout[0].height), (CANON_W, CANON_H));

        let mut desc = vec![0u8; DESC_LEN];
        let (luma, chroma) = desc.split_at_mut(LUMA_LEN);
        let (cb_out, cr_out) = chroma.split_at_mut(CHROMA_LEN);
        if layout[1].width == CHROMA_W
            && layout[1].height == CHROMA_H
            && layout[2].width == CHROMA_W
            && layout[2].height == CHROMA_H
        {
            let mut planes = [luma, cb_out, cr_out];
            raw.decode_into_planes_strided(&mut planes, &[CANON_W, CHROMA_W, CHROMA_W])
                .expect("4:2:0 thumbnail written by `build`");
        } else {
            assert_eq!((layout[1].width, layout[1].height), (CANON_W, CANON_H));
            assert_eq!((layout[2].width, layout[2].height), (CANON_W, CANON_H));
            let mut cb_full = [0u8; LUMA_LEN];
            let mut cr_full = [0u8; LUMA_LEN];
            let mut planes = [luma, &mut cb_full[..], &mut cr_full[..]];
            raw.decode_into_planes_strided(&mut planes, &[CANON_W, CANON_W, CANON_W])
                .expect("4:4:4 thumbnail written by `build`");
            for (dst, src) in [(cb_out, &cb_full), (cr_out, &cr_full)] {
                for (rows, out_row) in
                    src.as_chunks::<{ CANON_W * 2 }>().0.iter().zip(dst.as_chunks_mut::<CHROMA_W>().0)
                {
                    let (r0, r1) = rows.split_at(CANON_W);
                    for ((a, b), o) in r0.as_chunks::<2>().0.iter().zip(r1.as_chunks::<2>().0).zip(out_row) {
                        let sum = u16::from(a[0]) + u16::from(a[1]) + u16::from(b[0]) + u16::from(b[1]);
                        *o = ((sum + 2) >> 2) as u8;
                    }
                }
            }
        }
        desc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw_index(header_json: &str, n_cards: usize, offsets: &[u32], tail: &[u8]) -> Vec<u8> {
        let mask = CanonMask::new();
        let header = header_json.as_bytes();
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header);
        out.resize(out.len() + n_cards * mask.pooled_len(), 42);
        for &off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(tail);
        out
    }

    #[test]
    fn from_bytes_validates_compact_table_and_offsets() {
        let mask = CanonMask::new();
        let header = format!(
            r#"{{"canon":[{CANON_W},{CANON_H}],"jpeg_prefix":[255,216],"strings":["TWM","Ogerpon","pokemon","en"],"refs":[[0,"25",1,2,3],[0,"",1,2,3]]}}"#
        );
        let base = (16 + header.len() + 2 * mask.pooled_len() + 3 * 4) as u32;
        let bytes = raw_index(&header, 2, &[base, base + 2, base + 5], &[1, 2, 3, 4, 5]);
        let idx = Index::from_bytes(bytes).unwrap();
        assert_eq!(idx.len(), 2);
        assert!(idx.same_card(0, 1));
        assert_eq!(idx.card(0), CardRef { set: "TWM", number: "25", name: "Ogerpon", category: "pokemon", lang: "en" });
        assert_eq!(idx.card(1), CardRef { set: "TWM", number: "", name: "Ogerpon", category: "pokemon", lang: "en" });

        // Non-monotonic offsets must fail cleanly during load, not panic later.
        let non_mono = raw_index(&header, 2, &[base, base + 4, base + 2], &[1, 2, 3, 4]);
        assert!(Index::from_bytes(non_mono).is_err());

        // Out-of-bounds string table reference must fail during load.
        let bad_str = format!(
            r#"{{"canon":[{CANON_W},{CANON_H}],"jpeg_prefix":[],"strings":["TWM"],"refs":[[0,"1",9,0,0]]}}"#
        );
        let base1 = (16 + bad_str.len() + mask.pooled_len() + 2 * 4) as u32;
        assert!(Index::from_bytes(raw_index(&bad_str, 1, &[base1, base1], &[])).is_err());
    }

    /// Cards of clearly different colors, so a reference paired with another
    /// card's thumbnail or vector is far off.
    #[cfg(feature = "build-index")]
    #[test]
    fn built_index_returns_each_card_with_its_own_image() {
        let dir = std::env::temp_dir().join(format!("deck-index-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let color = |i: u32| [(i * 40) as u8, (255 - i * 40) as u8, (i % 2 * 200) as u8];
        let mut cards = String::new();
        for i in 0..6 {
            let mut rgb = Vec::with_capacity(136 * 192 * 3);
            for y in 0..192u32 {
                for x in 0..136u32 {
                    rgb.extend_from_slice(&if (x * y) % (40 * i + 7) == 0 { [128; 3] } else { color(i) });
                }
            }
            crate::imageops::write_test_rgb_png(&dir.join(format!("{i}.png")), 136, 192, &rgb);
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

        // All 4:2:0 baseline thumbnails must share DQT/SOF0/DHT/SOS headers (~623 B).
        assert!(index.jpeg_prefix.len() > 500, "unexpectedly short jpeg_prefix: {}", index.jpeg_prefix.len());
        let first_jpeg = [&index.jpeg_prefix[..], &index.file[index.offset(0)..index.offset(1)]].concat();
        let mut probe = JpegDecoder::new(ZCursor::new(&first_jpeg));
        probe.decode_headers().unwrap();
        let layout = probe.raw_output().layout().unwrap();
        assert_eq!((layout[1].width, layout[1].height), (CHROMA_W, CHROMA_H));

        let plen = index.mask.pooled_len();
        for (i, r) in index.cards().enumerate() {
            let want = (format!("S{}", i / 2), i.to_string(), format!("Card {i}"));
            assert_eq!((r.set, r.number, r.name), (want.0.as_str(), want.1.as_str(), want.2.as_str()));
            assert_eq!((r.category, r.lang), ("pokemon", "en"));
            assert_eq!(index.pooled()[i * plen..(i + 1) * plen], index.mask.pool(&originals[i]));
            let desc = index.desc(i);
            let nearest = (0..6)
                .min_by(|&a, &b| index.mask.distance(&desc, &originals[a]).total_cmp(&index.mask.distance(&desc, &originals[b])));
            assert_eq!(nearest, Some(i));
        }
        assert!(Index::from_bytes(bytes[..bytes.len() - 1].to_vec()).is_err());

        // Legacy 4:4:4 DECKIDX3 thumbnails must remain readable through `Index::desc`.
        let mut jpeg444 = Vec::new();
        let mut enc = Encoder::new(&mut jpeg444, 70);
        enc.set_sampling_factor(SamplingFactor::F_1_1);
        enc.set_optimized_huffman_tables(false);
        enc.set_progressive(false);
        enc.encode_image(Desc420(&originals[0])).unwrap();
        let hdr = format!(
            r#"{{"canon":[{CANON_W},{CANON_H}],"jpeg_prefix":[],"strings":["S0","Card 0","pokemon","en"],"refs":[[0,"0",1,2,3]]}}"#
        );
        let base = (16 + hdr.len() + plen + 2 * 4) as u32;
        let legacy = Index::from_bytes(raw_index(&hdr, 1, &[base, base + jpeg444.len() as u32], &jpeg444)).unwrap();
        assert!(legacy.mask.distance(&legacy.desc(0), &originals[0]) < 8.0);
    }

    #[test]
    fn pooled_l2_lower_bounds_descriptor_distance() {
        let mask = CanonMask::new();
        let max_round_err = mask.pool_scale * (mask.pooled_len() as f32).sqrt() * 0.5;
        let make = |seed: u32| -> Vec<u8> {
            (0..DESC_LEN).map(|i| (((i as u32).wrapping_mul(seed).wrapping_add(seed * 17)) % 256) as u8).collect()
        };
        let descs: Vec<Vec<u8>> = [1, 7, 31, 97, 251].into_iter().map(make).collect();
        for a in &descs {
            let qa = mask.pool_exact(a);
            for b in &descs {
                let lb = mask.pooled_l2(&qa, &mask.pool(b));
                let exact = mask.distance(a, b);
                assert!(lb - max_round_err <= exact + 1e-4, "lb={lb} err={max_round_err} exact={exact}");
            }
        }
    }

    #[test]
    fn hidden_cells_do_not_affect_the_score() {
        // A tile cut 5% on the left and 6% at the bottom, over noise.
        let tile = Bounds { x: -5.0, y: 200.0, w: 100.0, h: 140.0 };
        let visible = Visible::new(tile, 800.0, 332.0).unwrap();
        let noise = |seed: u32| (0..DESC_LEN as u32).map(|i| (i.wrapping_mul(seed) >> 13) as u8).collect::<Vec<_>>();
        let (mut reference, mut photo) = (noise(0x9e37_79b9), noise(0x85eb_ca6b));
        for y in 0..90 {
            photo[y * CANON_W + 4..(y + 1) * CANON_W].copy_from_slice(&reference[y * CANON_W + 4..(y + 1) * CANON_W]);
        }
        for plane in [LUMA_LEN, LUMA_LEN + CHROMA_LEN] {
            for y in 0..45 {
                let row = plane + y * CHROMA_W;
                photo[row + 2..row + CHROMA_W].copy_from_slice(&reference[row + 2..row + CHROMA_W]);
            }
        }
        assert!(CanonMask::new().distance(&photo, &reference) > 5.0);
        visible.extend(&mut photo);
        visible.extend(&mut reference);
        assert_eq!(photo, reference);

        assert!(Visible::new(tile, 800.0, 340.0).is_some());
        assert!(Visible::new(Bounds { x: 0.0, ..tile }, 800.0, 340.0).is_none());
    }

    #[test]
    fn distance_matches_scalar_reference_bit_for_bit() {
        let mask = CanonMask::new();
        let scalar_distance = |a: &[u8], b: &[u8]| -> f32 {
            let (ay, acb, acr) = planes(a);
            let (by, bcb, bcr) = planes(b);
            let (mut luma, mut n_luma) = (0u32, 0u32);
            for ((&x, &y), &m) in ay.iter().zip(by).zip(mask.luma_mask.iter()) {
                if m != 0 {
                    let d = i32::from(x) - i32::from(y);
                    luma += (d * d) as u32;
                    n_luma += 1;
                }
            }
            let (mut chroma, mut n_blocks) = (0u32, 0u32);
            for i in 0..CHROMA_LEN {
                if mask.chroma_mask[i] != 0 {
                    let d1 = i32::from(acb[i]) - i32::from(bcb[i]);
                    let d2 = i32::from(acr[i]) - i32::from(bcr[i]);
                    chroma += (d1 * d1 + d2 * d2) as u32;
                    n_blocks += 1;
                }
            }
            ((luma as f32 + 4.0 * chroma as f32) / (n_luma + 8 * n_blocks) as f32).sqrt()
        };

        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || -> u8 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        let cases: Vec<(Vec<u8>, Vec<u8>)> = vec![
            (vec![0; DESC_LEN], vec![0; DESC_LEN]),
            (vec![0; DESC_LEN], vec![255; DESC_LEN]),
            (vec![255; DESC_LEN], vec![0; DESC_LEN]),
            ((0..DESC_LEN).map(|_| next()).collect(), (0..DESC_LEN).map(|_| next()).collect()),
            ((0..DESC_LEN).map(|_| next()).collect(), (0..DESC_LEN).map(|_| next()).collect()),
        ];
        for (a, b) in &cases {
            let got = mask.distance(a, b);
            let want = scalar_distance(a, b);
            assert_eq!(got.to_bits(), want.to_bits(), "got {got} vs want {want}");
        }
        let mut b_mod = cases[3].1.clone();
        for i in 0..LUMA_LEN {
            if mask.luma_mask[i] == 0 {
                b_mod[i] ^= 0xFF;
            }
        }
        for i in 0..CHROMA_LEN {
            if mask.chroma_mask[i] == 0 {
                b_mod[LUMA_LEN + i] ^= 0xFF;
                b_mod[LUMA_LEN + CHROMA_LEN + i] ^= 0xFF;
            }
        }
        assert_eq!(mask.distance(&cases[3].0, &cases[3].1).to_bits(), mask.distance(&cases[3].0, &b_mod).to_bits());
    }

    #[test]
    fn composed_degrader_matches_two_step_resize() {
        let mut desc = vec![0u8; DESC_LEN];
        for (i, b) in desc.iter_mut().enumerate() {
            *b = ((i * 73 + (i / 17) * 29) % 256) as u8;
        }
        let ref_degrade = |d: &[u8], w: usize, h: usize| -> Vec<u8> {
            let (luma, cb, cr) = planes(d);
            let blur = |plane: &[u8], pw: usize, ph: usize, lw: usize, lh: usize| -> Vec<u8> {
                let img = Img { w: pw, h: ph, c: 1, px: plane.iter().copied().map(f32::from).collect() };
                crate::imageops::resize(&crate::imageops::resize(&img, lw.max(1), lh.max(1)), pw, ph)
                    .px
                    .into_iter()
                    .map(quantize)
                    .collect()
            };
            let mut out = blur(luma, CANON_W, CANON_H, w, h);
            out.extend(blur(cb, CHROMA_W, CHROMA_H, w / 2, h / 2));
            out.extend(blur(cr, CHROMA_W, CHROMA_H, w / 2, h / 2));
            out
        };
        for &(w, h) in &[(58, 81), (73, 102), (34, 48), (1, 1)] {
            let got = Degrader::new(w, h).degrade(&desc);
            let want = ref_degrade(&desc, w, h);
            let max_diff = got.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
            let diffs = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert!(max_diff <= 1 && diffs <= 10, "({w}x{h}): max_diff={max_diff}, diffs={diffs}");
        }
    }
}
