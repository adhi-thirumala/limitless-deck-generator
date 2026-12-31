use std::sync::LazyLock;

use super::{LARGE_BADGES, PackedBadges};
use crate::imageops::{Plan, RgbImg, horiz_rgb_u8};
use crate::layout::Bounds;

// Match screenshot blur at the small badge resolution. Exclude the outer
// three pixels where resampling mixes the bevel with the underlying card.
static BLURRED: LazyLock<PackedBadges> = LazyLock::new(|| LARGE_BADGES.degraded(33, 38, 3));

/// Newer images draw the same white digits on a darker red: (164, 28, 51)
/// instead of (187, 18, 53). Scale each channel's distance from white.
static DARKER: LazyLock<PackedBadges> = LazyLock::new(|| {
    const GAIN: [f32; 3] = [91.0 / 68.0, 227.0 / 237.0, 204.0 / 202.0];
    let mut badges = BLURRED.clone();
    let pixels = badges.opaque_idx.len();
    for badge in badges.rgb.chunks_exact_mut(badges.stride) {
        for px in badge.as_chunks_mut::<3>().0.iter_mut().take(pixels) {
            for (v, gain) in px.iter_mut().zip(GAIN) {
                *v = 255.0 - gain * (255.0 - *v);
            }
        }
    }
    badges
});

/// Resample only the tight opaque bounding box of `BLURRED`, factoring the
/// shared vertical pass across the 5 x-shifts and the shared horizontal pass
/// across the 4 y-shifts, using contiguous SIMD-friendly row loops and reused
/// plan/scratch buffers.
#[inline(never)]
pub(super) fn read(img: &RgbImg, tile: Bounds) -> ((u32, f32), (u32, f32)) {
    let (tw, th) = (LARGE_BADGES.w, LARGE_BADGES.h);
    // Both palettes sample the same pixels in the same order.
    let palettes = [&*BLURRED, &*DARKER];
    let badges = palettes[0];
    let (x0, y0, bw, bh) = badges.bbox;
    let box_stride = bw * 3;
    let mut best = (0u32, f32::INFINITY);
    let mut second = best;

    let mut obs_buf = [0.0f32; 2400];
    let mut obs_fallback = Vec::new();
    let obs_slice: &mut [f32] = if badges.stride <= obs_buf.len() {
        &mut obs_buf[..badges.stride]
    } else {
        obs_fallback.resize(badges.stride, 0.0);
        &mut obs_fallback
    };

    // Contiguous L1-resident bbox buffer (`31 * 35 * 3 = 3,255` floats = 13 KB).
    let mut box_buf = [0.0f32; 39 * 45 * 3];
    let obs_box = &mut box_buf[..bh * box_stride];
    let mut v_strip = Vec::new();
    let mut h_strip = Vec::new();
    let mut yt0 = Plan::empty();
    let mut xts: [Plan; 5] = std::array::from_fn(|_| Plan::empty());
    let mut yts: [Plan; 4] = std::array::from_fn(|_| Plan::empty());

    const X_SHIFTS: [f64; 5] = [0.0, -0.5, 0.5, -1.0, 1.0];
    const Y_SHIFTS: [f64; 4] = [-0.5, 0.5, -1.0, 1.0];

    let gather = |obs_box: &[f32], obs_slice: &mut [f32]| {
        for (k, &idx) in badges.opaque_box_idx.iter().enumerate() {
            let s = idx as usize * 3;
            obs_slice[k * 3] = obs_box[s];
            obs_slice[k * 3 + 1] = obs_box[s + 1];
            obs_slice[k * 3 + 2] = obs_box[s + 2];
        }
    };

    // Try the badge proportions of the two large-tile profiles.
    for (width, height) in [(138.0, 192.0), (122.0, 170.0)] {
        let scale = tile.w / width;
        let bottom = tile.y + tile.h * (1.0 - 6.0 / height);
        let (w, h) = (tw as f64 * scale, th as f64 * scale);
        let x_box = tile.x + (tile.w - w) * 0.5 + x0 as f64 * scale;
        let y_box = bottom - h + y0 as f64 * scale;
        let (bw_src, bh_src) = (bw as f64 * scale, bh as f64 * scale);

        // Phase 1: all 5 x-shifts share `yt0` (dy = 0.0). Run one contiguous
        // vertical pass over the union source-column span, then 5 contiguous
        // horizontal passes over the 31x35 bbox.
        yt0.rebuild(y_box, bh_src, bh, img.h);
        let mut sx_lo = img.w;
        let mut sx_hi = 0usize;
        for (i, xt) in xts.iter_mut().enumerate() {
            xt.rebuild(x_box + X_SHIFTS[i] * scale, bw_src, bw, img.w);
            let (lo, hi) = xt.row_range();
            sx_lo = sx_lo.min(lo);
            sx_hi = sx_hi.max(hi);
        }
        let v_cols = sx_hi - sx_lo;
        let v_stride = v_cols * 3;
        v_strip.resize(bh * v_stride, 0.0f32);
        for oy in 0..bh {
            let (first, weights) = yt0.span(oy);
            let dst = &mut v_strip[oy * v_stride..(oy + 1) * v_stride];
            let w0 = weights[0];
            let s0 = &img.px[(first * img.w + sx_lo) * 3..(first * img.w + sx_hi) * 3];
            for (d, &v) in dst.iter_mut().zip(s0) {
                *d = f32::from(v) * w0;
            }
            for (k, &wgt) in weights[1..].iter().enumerate() {
                let sy = first + 1 + k;
                let s = &img.px[(sy * img.w + sx_lo) * 3..(sy * img.w + sx_hi) * 3];
                for (d, &v) in dst.iter_mut().zip(s) {
                    *d += f32::from(v) * wgt;
                }
            }
        }

        let mut best_dx_idx = 0usize;
        let mut best_dx_sum = f32::INFINITY;
        for (idx, xt) in xts.iter().enumerate() {
            for oy in 0..bh {
                let src_row = &v_strip[oy * v_stride..(oy + 1) * v_stride];
                let dst_row = &mut obs_box[oy * box_stride..(oy + 1) * box_stride];
                for (ox, dst) in dst_row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let (first, weights) = xt.span(ox);
                    let pixels = &src_row[(first - sx_lo) * 3..(first - sx_lo + weights.len()) * 3];
                    let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                    for (px, &wgt) in pixels.as_chunks::<3>().0.iter().zip(weights) {
                        r += px[0] * wgt;
                        g += px[1] * wgt;
                        b += px[2] * wgt;
                    }
                    *dst = [r, g, b];
                }
            }
            gather(obs_box, obs_slice);
            for palette in palettes {
                let sum = palette.score_packed(obs_slice, &mut best, &mut second, true);
                if sum < best_dx_sum {
                    best_dx_sum = sum;
                    best_dx_idx = idx;
                }
            }
        }

        // Phase 2: all 4 y-shifts share the winning horizontal plan `xt`.
        // Run one horizontal pass over the union source-row span, then 4
        // contiguous SIMD-vectorizable vertical passes over the 31x35 bbox.
        let xt = &xts[best_dx_idx];
        let mut sy_lo = img.h;
        let mut sy_hi = 0usize;
        for (i, yt) in yts.iter_mut().enumerate() {
            yt.rebuild(y_box + Y_SHIFTS[i] * scale, bh_src, bh, img.h);
            let (lo, hi) = yt.row_range();
            sy_lo = sy_lo.min(lo);
            sy_hi = sy_hi.max(hi);
        }
        let h_rows = sy_hi - sy_lo;
        h_strip.resize(h_rows * box_stride, 0.0f32);
        for r in 0..h_rows {
            let src_row = &img.px[(sy_lo + r) * img.w * 3..(sy_lo + r + 1) * img.w * 3];
            let dst_row = &mut h_strip[r * box_stride..(r + 1) * box_stride];
            horiz_rgb_u8(src_row, xt, dst_row);
        }

        for yt in &yts {
            for oy in 0..bh {
                let (first, weights) = yt.span(oy);
                let dst_row = &mut obs_box[oy * box_stride..(oy + 1) * box_stride];
                let w0 = weights[0];
                let s0 = &h_strip[(first - sy_lo) * box_stride..(first - sy_lo + 1) * box_stride];
                for (d, &v) in dst_row.iter_mut().zip(s0) {
                    *d = v * w0;
                }
                for (k, &wgt) in weights[1..].iter().enumerate() {
                    let r = first + 1 + k - sy_lo;
                    let s = &h_strip[r * box_stride..(r + 1) * box_stride];
                    for (d, &v) in dst_row.iter_mut().zip(s) {
                        *d += v * wgt;
                    }
                }
            }
            gather(obs_box, obs_slice);
            for palette in palettes {
                palette.score_packed(obs_slice, &mut best, &mut second, false);
            }
        }
    }

    (
        (best.0, (best.1 / badges.denom).sqrt()),
        (second.0, (second.1 / badges.denom).sqrt()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imageops::resample_rgb_u8;

    /// An 89 px wide card with a badge drawn in the given red.
    fn small_card(qty: usize, red: [f32; 3]) -> RgbImg {
        let mut card = RgbImg::new(122, 170);
        card.px.fill(200);
        for (i, px) in LARGE_BADGES.templates[qty - 1].px.as_chunks::<4>().0.iter().enumerate() {
            let alpha = px[3] / 255.0;
            let white = if alpha > 0.0 { ((px[1] / alpha - 18.0) / 237.0).clamp(0.0, 1.0) } else { 0.0 };
            let at = ((170 - 6 - 45 + i / 39) * 122 + (122 - 39) / 2 + i % 39) * 3;
            for (out, red) in card.px[at..at + 3].iter_mut().zip(red) {
                *out = (alpha * (red + white * (255.0 - red)) + (1.0 - alpha) * 200.0).round() as u8;
            }
        }
        let small = resample_rgb_u8(&card, 0.0, 0.0, 122.0, 170.0, 89, 124);
        RgbImg { w: 89, h: 124, px: small.px.into_iter().map(|v| v.round() as u8).collect() }
    }

    #[test]
    fn darker_badges_read_as_clearly_as_the_original_red() {
        for qty in 1..=20 {
            let [original, darker] = [[187.0, 18.0, 53.0], [164.0, 28.0, 51.0]].map(|red| {
                let tile = Bounds { x: 0.0, y: 0.0, w: 89.0, h: 124.0 };
                let ((best, rms), _) = read(&small_card(qty, red), tile);
                assert_eq!(best as usize, qty, "{red:?}");
                rms
            });
            assert!((darker - original).abs() < 1.0, "x{qty}: {darker} vs {original}");
        }
    }
}
