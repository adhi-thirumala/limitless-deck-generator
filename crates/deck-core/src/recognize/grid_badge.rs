use std::sync::LazyLock;

use super::{LARGE_BADGES, PackedBadges};
use crate::imageops::{RgbImg, resample_rgb_u8};
use crate::layout::Bounds;

// Match screenshot blur at the small badge resolution. Exclude the outer
// three pixels where resampling mixes the bevel with the underlying card.
static BLURRED: LazyLock<PackedBadges> = LazyLock::new(|| LARGE_BADGES.degraded(33, 38, 3));

pub(super) fn read(img: &RgbImg, tile: Bounds) -> ((u32, f32), (u32, f32)) {
    let (tw, th) = (LARGE_BADGES.w, LARGE_BADGES.h);
    let badges = &*BLURRED;
    let mut best = (0, f32::INFINITY);
    let mut second = best;

    // Try the badge proportions of the two large-tile profiles. The bottom
    // inset scales with the card, independently of the badge size.
    let bottom = tile.y + tile.h * (1.0 - 6.0 / 192.0);
    for width in [138.0, 122.0] {
        let scale = tile.w / width;
        let (w, h) = (tw as f64 * scale, th as f64 * scale);
        let x = tile.x + (tile.w - w) * 0.5;
        let mut score = |dx: f64, dy: f64| {
            let observed = resample_rgb_u8(img, x + dx * scale, bottom - h + dy * scale, w, h, tw, th);
            let (a, b) = badges.top2(&observed);
            // Two alignments of the same quantity cannot be competitors.
            for hit in [a, b] {
                if hit.1 < best.1 {
                    if hit.0 != best.0 {
                        second = best;
                    }
                    best = hit;
                } else if hit.0 != best.0 && hit.1 < second.1 {
                    second = hit;
                }
            }
            a.1
        };

        // Resolve fractional placement one axis at a time, in template pixels.
        const SHIFTS: [f64; 4] = [-0.5, 0.5, -1.0, 1.0];
        let mut dx = 0.0;
        let mut rms = score(dx, 0.0);
        for shift in SHIFTS {
            let candidate = score(shift, 0.0);
            if candidate < rms {
                dx = shift;
                rms = candidate;
            }
        }
        for dy in SHIFTS {
            score(dx, dy);
        }
    }
    (best, second)
}
