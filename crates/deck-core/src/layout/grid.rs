//! Reflowed exports have no fixed canvas. Find whole rows first, since the
//! last row can be centered independently of the others.

use std::ops::Range;

use super::{BACKGROUND, Bounds, CANON_W, RgbImg};

// Use luma so JPEG chroma bleed doesn't fill the narrow gaps between cards.
fn contrast([r, g, b]: [u8; 3]) -> u32 {
    let luma = (5 * u32::from(r) + 9 * u32::from(g) + 2 * u32::from(b)) / 16;
    luma.abs_diff(BACKGROUND[0] as u32).saturating_sub(14)
}

/// A projection must consist entirely of regular, separated bands. Never
/// discard a short band as noise: it could be a clipped row or card.
fn bands(projection: &[u32], depth: usize) -> Option<Vec<Range<f64>>> {
    let threshold = 2 * depth as u32;
    let mut spans = Vec::new();
    let mut end = 0;
    for run in projection.chunk_by(|a, b| (*a < threshold) == (*b < threshold)) {
        let start = end;
        end += run.len();
        if run[0] < threshold {
            continue;
        }
        if start == 0 || end == projection.len() || run.len() < CANON_W / 2 {
            return None;
        }
        // The outer two pixels can be partially covered after resizing.
        // Measure the missing coverage against the first solid border pixel.
        let inset = |a, b, c| (2.0 - f64::from(a + b) / f64::from(c)).max(0.0);
        let n = run.len();
        let left = inset(run[0], run[1], run[2]);
        let right = inset(run[n - 1], run[n - 2], run[n - 3]);
        spans.push(start as f64 + left..end as f64 - right);
    }

    let first = spans.first()?;
    let size = first.end - first.start;
    let pitch = (spans.last()?.start - first.start) / (spans.len() - 1).max(1) as f64;
    let tolerance = (0.01 * size).max(1.5);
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
    let mut projection: Vec<u32> = lines.clone().map(|line| line.iter().copied().map(contrast).sum()).collect();
    let rows = bands(&projection, img.w)?;
    let height = rows[0].end - rows[0].start;
    if rows.len() < 2 || rows[0].start > height || (rows[0].start + rows.last()?.end - img.h as f64).abs() > 0.03 * height {
        return None;
    }

    let mut tiles: Vec<Bounds> = Vec::new();
    let mut cols = 0;
    projection.resize(img.w, 0);
    for (r, row) in rows.iter().enumerate() {
        let top = row.start.floor() as usize;
        let bottom = row.end.ceil() as usize;
        projection.fill(0);
        for line in lines.clone().skip(top).take(bottom - top) {
            for (sum, &pixel) in projection.iter_mut().zip(line) {
                *sum += contrast(pixel);
            }
        }
        let cards = bands(&projection, bottom - top)?;
        if r == 0 {
            cols = cards.len();
        }
        let short = cards.len() < cols;
        if cols < 2 || cards.len() > cols || tiles.len() + cards.len() > 40 || (short && r + 1 != rows.len()) {
            return None;
        }
        let left = cards[0].start;
        let width = cards[0].end - left;
        let tolerance = (0.01 * width).max(1.5);
        let centered = (left + cards.last()?.end - img.w as f64).abs() <= tolerance;
        if (!short && left > width) || (!centered && (!short || (left - tiles[0].x).abs() > tolerance)) {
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
    fn refuses_a_truncated_row() {
        let mut cropped = draw(6);
        cropped.h = 245;
        cropped.px.truncate(3 * cropped.w * cropped.h);
        assert!(detect(&cropped).is_none());
    }
}
