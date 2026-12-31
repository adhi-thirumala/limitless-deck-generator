//! Reflowed exports have no fixed canvas. Find whole rows first, since the
//! last row can be centered independently of the others.

use std::ops::Range;

use super::{BACKGROUND, Bounds, CANON_W, RgbImg};

const BG_LUMA: u8 = BACKGROUND[0] as u8;
const CONTRAST_FLOOR: u8 = 14;

// Use luma so JPEG chroma bleed doesn't fill the narrow gaps between cards.
#[inline(always)]
fn contrast([r, g, b]: [u8; 3]) -> u32 {
    let luma = (5 * u32::from(r) + 9 * u32::from(g) + 2 * u32::from(b)) >> 4;
    luma.abs_diff(u32::from(BG_LUMA)).saturating_sub(u32::from(CONTRAST_FLOOR))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn contrast16_simd128(a: std::arch::wasm32::v128, b: std::arch::wasm32::v128, c: std::arch::wasm32::v128) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    // Deinterleave 16 RGB pixels (48 bytes) packed across 3 v128 vectors.
    // a: 0..16, b: 16..32, c: 32..48
    // r: [0,3,6,9,12,15 | 18,21,24,27,30 | 33,36,39,42,45]
    let r_ab = i8x16_shuffle::<0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 0, 0, 0, 0, 0>(a, b);
    let r = i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 20, 23, 26, 29>(r_ab, c);
    // g: [1,4,7,10,13 | 16,19,22,25,28,31 | 34,37,40,43,46]
    let g_ab = i8x16_shuffle::<1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 0, 0, 0, 0, 0>(a, b);
    let g = i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 18, 21, 24, 27, 30>(g_ab, c);
    // b: [2,5,8,11,14 | 17,20,23,26,29 | 32,35,38,41,44,47]
    let b_ab = i8x16_shuffle::<2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 0, 0, 0, 0, 0, 0>(a, b);
    let bl = i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 19, 22, 25, 28, 31>(b_ab, c);

    let w5 = i16x8_splat(5);
    let w9 = i16x8_splat(9);
    let r_lo = u16x8_extend_low_u8x16(r);
    let g_lo = u16x8_extend_low_u8x16(g);
    let b_lo = u16x8_extend_low_u8x16(bl);
    let l_lo = u16x8_shr(
        i16x8_add(i16x8_add(i16x8_mul(r_lo, w5), i16x8_mul(g_lo, w9)), i16x8_shl(b_lo, 1)),
        4,
    );

    let r_hi = u16x8_extend_high_u8x16(r);
    let g_hi = u16x8_extend_high_u8x16(g);
    let b_hi = u16x8_extend_high_u8x16(bl);
    let l_hi = u16x8_shr(
        i16x8_add(i16x8_add(i16x8_mul(r_hi, w5), i16x8_mul(g_hi, w9)), i16x8_shl(b_hi, 1)),
        4,
    );

    let luma = u8x16_narrow_i16x8(l_lo, l_hi);
    let bg = u8x16_splat(BG_LUMA);
    let floor = u8x16_splat(CONTRAST_FLOOR);
    let diff = i8x16_sub(u8x16_max(luma, bg), u8x16_min(luma, bg));
    u8x16_sub_sat(diff, floor)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn row_contrast_sum(line: &[[u8; 3]]) -> u32 {
    use std::arch::wasm32::*;
    let bytes: &[u8] = line.as_flattened();
    let mut acc = i32x4_splat(0);
    let mut chunks = bytes.chunks_exact(48);
    for ch in &mut chunks {
        let ptr = ch.as_ptr();
        let a = unsafe { v128_load(ptr.cast()) };
        let b = unsafe { v128_load(ptr.add(16).cast()) };
        let c = unsafe { v128_load(ptr.add(32).cast()) };
        let cv = contrast16_simd128(a, b, c);
        let p16 = u16x8_extadd_pairwise_u8x16(cv);
        acc = i32x4_add(acc, u32x4_extadd_pairwise_u16x8(p16));
    }
    let mut sum = (i32x4_extract_lane::<0>(acc) as u32)
        + (i32x4_extract_lane::<1>(acc) as u32)
        + (i32x4_extract_lane::<2>(acc) as u32)
        + (i32x4_extract_lane::<3>(acc) as u32);
    for &px in chunks.remainder().as_chunks::<3>().0 {
        sum += contrast(px);
    }
    sum
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn add_row_contrast(line: &[[u8; 3]], projection: &mut [u32]) {
    use std::arch::wasm32::*;
    let bytes: &[u8] = line.as_flattened();
    let n16 = line.len() / 16;
    let bptr = bytes.as_ptr();
    let pptr = projection.as_mut_ptr();
    for i in 0..n16 {
        let off = i * 48;
        let a = unsafe { v128_load(bptr.add(off).cast()) };
        let b = unsafe { v128_load(bptr.add(off + 16).cast()) };
        let c = unsafe { v128_load(bptr.add(off + 32).cast()) };
        let cv = contrast16_simd128(a, b, c);
        let lo16 = u16x8_extend_low_u8x16(cv);
        let hi16 = u16x8_extend_high_u8x16(cv);
        let base = i * 16;
        unsafe {
            let p0 = pptr.add(base).cast();
            v128_store(p0, i32x4_add(v128_load(p0), u32x4_extend_low_u16x8(lo16)));
            let p1 = pptr.add(base + 4).cast();
            v128_store(p1, i32x4_add(v128_load(p1), u32x4_extend_high_u16x8(lo16)));
            let p2 = pptr.add(base + 8).cast();
            v128_store(p2, i32x4_add(v128_load(p2), u32x4_extend_low_u16x8(hi16)));
            let p3 = pptr.add(base + 12).cast();
            v128_store(p3, i32x4_add(v128_load(p3), u32x4_extend_high_u16x8(hi16)));
        }
    }
    let tail = n16 * 16;
    for (sum, &pixel) in projection[tail..].iter_mut().zip(&line[tail..]) {
        *sum += contrast(pixel);
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
fn row_contrast_sum(line: &[[u8; 3]]) -> u32 {
    line.iter().copied().map(contrast).sum()
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
fn add_row_contrast(line: &[[u8; 3]], projection: &mut [u32]) {
    for (sum, &pixel) in projection.iter_mut().zip(line) {
        *sum += contrast(pixel);
    }
}

/// Largest part of an outer row or column that a hand crop may cut off. Badge
/// digits start further in, so they stay whole.
const MAX_CLIP: f64 = 0.1;
/// Largest difference between opposite margins, relative to a card. Full-size
/// images have margins above 0.28, so cropping whole rows off one stands out.
const MAX_SKEW: f64 = 0.15;

/// A projection must consist entirely of regular, separated bands. Never
/// discard a short band as noise: it could be a clipped row or card.
/// Slightly clipped outer bands extend past the image to their full size,
/// taken from a whole band unless already known.
#[optimize(size)]
fn bands(projection: &[u32], depth: usize, size: Option<f64>) -> Option<Vec<Range<f64>>> {
    let threshold = 2 * depth as u32;
    let mut spans = Vec::new();
    let mut end = 0;
    for run in projection.chunk_by(|a, b| (*a < threshold) == (*b < threshold)) {
        let start = end;
        end += run.len();
        if run[0] < threshold {
            continue;
        }
        if run.len() < CANON_W / 2 {
            return None;
        }
        // The outer two pixels can be partially covered after resizing.
        // Measure the missing coverage against the first solid border pixel.
        let inset = |a, b, c| (2.0 - f64::from(a + b) / f64::from(c)).max(0.0);
        let n = run.len();
        let left = inset(run[0], run[1], run[2]);
        let right = inset(run[n - 1], run[n - 2], run[n - 3]);
        // The image edge hides where a clipped band really starts or ends.
        let from = if start == 0 { f64::NEG_INFINITY } else { start as f64 + left };
        let to = if end == projection.len() { f64::INFINITY } else { end as f64 - right };
        spans.push(from..to);
    }

    let size = size.or_else(|| spans.iter().map(|s| s.end - s.start).find(|s| s.is_finite()))?;
    let tolerance = (0.01 * size).max(1.5);
    let clip = -tolerance..=MAX_CLIP * size;
    let first = spans.first_mut()?;
    if first.start.is_infinite() {
        first.start = first.end - size;
        if !clip.contains(&-first.start) {
            return None;
        }
    }
    let last = spans.last_mut()?;
    if last.end.is_infinite() {
        last.end = last.start + size;
        if !clip.contains(&(last.end - projection.len() as f64)) {
            return None;
        }
    }

    let first = spans.first()?;
    let pitch = (spans.last()?.start - first.start) / (spans.len() - 1).max(1) as f64;
    if pitch > 1.1 * size || spans.iter().enumerate().any(|(i, span)| {
        (span.end - span.start - size).abs() > tolerance
            || (span.start - first.start - pitch * i as f64).abs() > tolerance
    }) {
        return None;
    }
    Some(spans)
}

pub(super) fn detect(img: &RgbImg) -> Option<Vec<Bounds>> {
    if img.w < CANON_W {
        return None;
    }
    let pixels = img.px.as_chunks::<3>().0;
    let lines = pixels.chunks_exact(img.w);
    let mut projection: Vec<u32> = lines.clone().map(row_contrast_sum).collect();
    let rows = bands(&projection, img.w, None)?;
    let height = rows[0].end - rows[0].start;
    if rows.len() < 2 || (rows[0].start + rows.last()?.end - img.h as f64).abs() > MAX_SKEW * height {
        return None;
    }

    let mut tiles: Vec<Bounds> = Vec::new();
    let mut cols = 0;
    // Left plus right edge of the first row: twice the center of the grid.
    let mut middle = 0.0;
    projection.resize(img.w, 0);
    for (r, row) in rows.iter().enumerate() {
        let top = row.start.floor() as usize;
        let bottom = row.end.ceil() as usize;
        projection.fill(0);
        for line in lines.clone().skip(top).take(bottom - top) {
            add_row_contrast(line, &mut projection);
        }
        let cards = bands(&projection, bottom - top, tiles.first().map(|t| t.w))?;
        let (left, right) = (cards[0].start, cards.last()?.end);
        let width = cards[0].end - left;
        if r == 0 {
            cols = cards.len();
            middle = left + right;
            if (middle - img.w as f64).abs() > MAX_SKEW * width {
                return None;
            }
        }
        let short = cards.len() < cols;
        if cols < 2 || cards.len() > cols || tiles.len() + cards.len() > 40 || (short && r + 1 != rows.len()) {
            return None;
        }
        let tolerance = (0.01 * width).max(1.5);
        let centered = (left + right - middle).abs() <= tolerance;
        if !centered && (!short || (left - tiles[0].x).abs() > tolerance) {
            return None;
        }

        for (i, card) in cards.iter().enumerate() {
            let w = card.end - card.start;
            let h = row.end - row.start;
            if !(1.36..=1.43).contains(&(h / w)) {
                return None;
            }
            if r > 0 && ((w - tiles[0].w).abs() > tolerance
                || (card.start - left - (tiles[i].x - tiles[0].x)).abs() > tolerance) {
                return None;
            }
            tiles.push(Bounds { x: card.start, y: row.start, w, h });
        }
    }
    Some(tiles)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(last_x: usize) -> RgbImg {
        let mut img = RgbImg::new(236, 320);
        img.px.fill(20);
        for (x, y) in [(6, 6), (82, 6), (158, 6), (6, 110), (82, 110), (158, 110), (last_x, 214)] {
            for line in img.px.chunks_exact_mut(3 * img.w).skip(y).take(100) {
                // Half-covered pixels on both sides of a 71-pixel-wide card.
                line[x * 3..(x + 72) * 3].fill(110);
                line[(x + 1) * 3..(x + 71) * 3].fill(200);
            }
        }
        img
    }

    #[test]
    fn keeps_fractional_edges_and_both_last_row_alignments() {
        for last in [6, 82] {
            let tiles = detect(&draw(last)).unwrap();
            assert_eq!(tiles.len(), 7);
            for (i, x) in [6, 82, 158, 6, 82, 158, last].into_iter().enumerate() {
                let tile = tiles[i];
                assert!((tile.x - (x as f64 + 0.5)).abs() < 0.2);
                assert!((tile.y - (6 + 104 * (i / 3)) as f64).abs() < 0.2);
                assert!((tile.w - 71.0).abs() < 0.2 && (tile.h - 100.0).abs() < 0.2);
            }
        }
    }

    #[test]
    fn accepts_margins_wider_than_a_card() {
        let (deck, pad_x, pad_y) = (draw(82), 100, 120);
        let mut img = RgbImg::new(deck.w + 2 * pad_x, deck.h + 2 * pad_y);
        img.px.fill(20);
        for (from, to) in deck.px.chunks_exact(3 * deck.w).zip(img.px.chunks_exact_mut(3 * img.w).skip(pad_y)) {
            to[3 * pad_x..3 * (pad_x + deck.w)].copy_from_slice(from);
        }
        let tiles = detect(&img).unwrap();
        assert_eq!(tiles.len(), 7);
        assert!((tiles[0].x - 106.5).abs() < 0.2 && (tiles[0].y - 126.0).abs() < 0.2);
    }

    fn crop(img: &RgbImg, x: Range<usize>, y: Range<usize>) -> RgbImg {
        let mut out = RgbImg::new(x.len(), y.len());
        for (to, from) in out.px.chunks_exact_mut(3 * x.len()).zip(img.px.chunks_exact(3 * img.w).skip(y.start)) {
            to.copy_from_slice(&from[3 * x.start..3 * x.end]);
        }
        out
    }

    #[test]
    fn completes_slightly_clipped_outer_cards() {
        // Cut 5.5 px off the left column, 7 off the top row and 8 off the bottom row.
        for last in [6, 82] {
            let deck = draw(last);
            let whole = detect(&deck).unwrap();
            let tiles = detect(&crop(&deck, 12..232, 13..306)).unwrap();
            assert_eq!(tiles.len(), whole.len());
            for (tile, whole) in tiles.iter().zip(whole) {
                assert!((tile.x + 12.0 - whole.x).abs() < 0.3 && (tile.y + 13.0 - whole.y).abs() < 0.3);
                assert!((tile.w - whole.w).abs() < 0.3 && (tile.h - whole.h).abs() < 0.3);
            }
        }
    }

    #[test]
    fn refuses_missing_rows_and_cards_cut_deeper() {
        let deck = draw(82);
        assert!(detect(&crop(&deck, 0..236, 0..245)).is_none());
        assert!(detect(&crop(&deck, 0..236, 0..300)).is_none());
        assert!(detect(&crop(&deck, 16..236, 0..320)).is_none());
        // Without its last row, a wide top margin has no counterpart below.
        let mut framed = RgbImg::new(deck.w, deck.h + 30);
        framed.px.fill(20);
        framed.px[3 * deck.w * 30..].copy_from_slice(&deck.px);
        assert!(detect(&crop(&framed, 0..236, 0..242)).is_none());
    }
}
