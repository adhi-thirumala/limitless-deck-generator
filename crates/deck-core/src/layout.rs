//! ImgGen export layouts, measured from real renders (1280x720 canvas).
//!
//! The renderer picks the layout from the number of distinct cards ("tiles").
//! Tiles fill rows left to right. Above 40 tiles the fifth row is cut off by
//! the canvas edge, so those exports cannot be read completely.

use crate::imageops::{Img, resample};

pub const CANVAS_W: usize = 1280;
pub const CANVAS_H: usize = 720;
/// Flat color of the export background (it carries a faint pattern of 20..24).
pub const BACKGROUND: [f32; 3] = [20.0, 20.0, 20.0];

#[derive(Debug)]
pub struct Profile {
    pub name: &'static str,
    pub cols: usize,
    pub tile_w: usize,
    pub tile_h: usize,
    pub x0: usize,
    pub step_x: usize,
    pub rows_y: &'static [usize],
    pub min_tiles: usize,
    pub max_tiles: usize,
    /// The last row extends past the canvas edge.
    pub truncated: bool,
}

pub const PROFILES: &[Profile] = &[
    Profile { name: "8x1", cols: 8, tile_w: 138, tile_h: 192, x0: 67, step_x: 144, rows_y: &[165], min_tiles: 1, max_tiles: 8, truncated: false },
    Profile { name: "8x2", cols: 8, tile_w: 138, tile_h: 192, x0: 67, step_x: 144, rows_y: &[165, 363], min_tiles: 9, max_tiles: 16, truncated: false },
    Profile { name: "8x3", cols: 8, tile_w: 138, tile_h: 192, x0: 67, step_x: 144, rows_y: &[66, 264, 462], min_tiles: 17, max_tiles: 24, truncated: false },
    Profile { name: "9x3", cols: 9, tile_w: 122, tile_h: 170, x0: 67, step_x: 128, rows_y: &[99, 275, 451], min_tiles: 25, max_tiles: 27, truncated: false },
    Profile { name: "10x3", cols: 10, tile_w: 105, tile_h: 146, x0: 88, step_x: 111, rows_y: &[135, 287, 439], min_tiles: 28, max_tiles: 30, truncated: false },
    Profile { name: "10x4", cols: 10, tile_w: 110, tile_h: 153, x0: 63, step_x: 116, rows_y: &[45, 204, 363, 522], min_tiles: 31, max_tiles: 40, truncated: false },
    Profile { name: "10x5", cols: 10, tile_w: 110, tile_h: 153, x0: 63, step_x: 116, rows_y: &[45, 204, 363, 522, 681], min_tiles: 41, max_tiles: 50, truncated: true },
];

/// Quantity badge rectangle inside a tile: 39x45 on large tiles, scaled to
/// 33x38 on the 10-column layouts; centered, 6 px above the tile bottom.
#[derive(Clone, Copy, Debug)]
pub struct BadgeRect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

impl Profile {
    pub fn badge(&self) -> BadgeRect {
        let (w, h) = if self.tile_w >= 122 { (39, 45) } else { (33, 38) };
        BadgeRect { x: (self.tile_w - w) / 2, y: self.tile_h - h - 6, w, h }
    }

    /// Top-left canvas position of tile `i` (row-major).
    pub fn tile_origin(&self, i: usize) -> (usize, usize) {
        (self.x0 + (i % self.cols) * self.step_x, self.rows_y[i / self.cols])
    }
}

/// Scale-independent view of an input image in 1280x720 canvas coordinates.
pub struct Canvas<'a> {
    pub img: &'a Img,
    pub sx: f64,
    pub sy: f64,
}

impl<'a> Canvas<'a> {
    /// Accept only 16:9 images (allowing rounding from resizing).
    pub fn new(img: &'a Img) -> Option<Self> {
        let aspect = img.w as f64 / img.h as f64;
        let expected = CANVAS_W as f64 / CANVAS_H as f64;
        if (aspect / expected - 1.0).abs() > 0.01 || img.w < 320 {
            return None;
        }
        Some(Self { img, sx: img.w as f64 / CANVAS_W as f64, sy: img.h as f64 / CANVAS_H as f64 })
    }

    /// Resample a canvas-coordinate rectangle to `ow` x `oh`.
    pub fn sample(&self, x: f64, y: f64, w: f64, h: f64, ow: usize, oh: usize) -> Img {
        resample(self.img, x * self.sx, y * self.sy, w * self.sx, h * self.sy, ow, oh)
    }
}

#[derive(Debug)]
pub struct LayoutFit {
    pub profile: &'static Profile,
    pub tiles: usize,
    /// Fraction of canvas cells disagreeing with the hypothesis.
    pub mismatch: f64,
    /// Mismatch of the best hypothesis with a different tile count or layout.
    pub runner_up: f64,
    /// Tiles of the chosen hypothesis that are mostly background.
    pub empty_tiles: usize,
}

const GRID: usize = 2; // fit on a 640x360 foreground map; 6 px gaps keep whole cells
/// Cells near tile corners are skipped in the border check (cards have rounded corners).
const CORNER_CELLS: usize = 4;

/// Find the layout and tile count whose tile rectangles best explain the canvas.
///
/// A hypothesis is charged for: foreground cells lying entirely outside its
/// tiles (gaps and margins must be background), tiles that are mostly
/// background, and background cells on a tile's outer ring (cards have a
/// border). Dark pixels inside a card are not charged: art can be as dark as
/// the background.
pub fn fit(canvas: &Canvas) -> LayoutFit {
    let (gw, gh) = (CANVAS_W / GRID, CANVAS_H / GRID);
    let small = canvas.sample(0.0, 0.0, CANVAS_W as f64, CANVAS_H as f64, gw, gh);
    let fg: Vec<bool> = small
        .px
        .as_chunks::<3>().0.iter()
        .map(|p| p.iter().zip(BACKGROUND).any(|(v, b)| (v - b).abs() > 14.0))
        .collect();

    let mut scored: Vec<(f64, &'static Profile, usize, usize)> = Vec::new();
    let mut touched = vec![false; gw * gh];
    for profile in PROFILES {
        for tiles in profile.min_tiles..=profile.max_tiles {
            touched.fill(false);
            let (mut penalty, mut empty) = (0usize, 0usize);
            for i in 0..tiles {
                let (x, y) = profile.tile_origin(i);
                let (x1, y1) = (x + profile.tile_w, y + profile.tile_h);
                // Cells overlapping the tile at all: never counted as unexplained.
                let (tx0, tx1) = (x / GRID, x1.div_ceil(GRID).min(gw));
                let (ty0, ty1) = (y / GRID, y1.div_ceil(GRID).min(gh));
                for gy in ty0..ty1 {
                    touched[gy * gw + tx0..gy * gw + tx1].fill(true);
                }
                // Cells entirely inside the visible part of the tile.
                let (ix0, ix1) = (x.div_ceil(GRID), (x1 / GRID).min(gw));
                let (iy0, iy1) = (y.div_ceil(GRID), (y1 / GRID).min(gh));
                if ix1 <= ix0 || iy1 <= iy0 {
                    continue;
                }
                let mut inside = 0usize;
                for gy in iy0..iy1 {
                    inside += fg[gy * gw + ix0..gy * gw + ix1].iter().filter(|f| **f).count();
                }
                let area = (ix1 - ix0) * (iy1 - iy0);
                if inside * 2 < area {
                    penalty += area;
                    empty += 1;
                    continue;
                }
                let full_height = y1 / GRID <= gh;
                let ring = |gx: usize, gy: usize| !fg[gy * gw + gx];
                for gx in ix0 + CORNER_CELLS..ix1.saturating_sub(CORNER_CELLS) {
                    penalty += usize::from(ring(gx, iy0));
                    if full_height {
                        penalty += usize::from(ring(gx, iy1 - 1));
                    }
                }
                for gy in iy0 + CORNER_CELLS..iy1.saturating_sub(CORNER_CELLS) {
                    penalty += usize::from(ring(ix0, gy)) + usize::from(ring(ix1 - 1, gy));
                }
            }
            penalty += fg.iter().zip(&touched).filter(|(f, t)| **f && !**t).count();
            scored.push((penalty as f64 / (gw * gh) as f64, profile, tiles, empty));
        }
    }
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mismatch, profile, tiles, empty_tiles) = scored[0];
    LayoutFit { profile, tiles, mismatch, runner_up: scored[1].0, empty_tiles }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imageops::resize;
    use crate::recognize::Thresholds;

    /// Canvas with `n` card-like tiles: bright border, dark interior.
    fn render(profile: &Profile, n: usize) -> Img {
        let mut img = Img::new(CANVAS_W, CANVAS_H, 3);
        img.px.chunks_exact_mut(3).for_each(|p| p.copy_from_slice(&BACKGROUND));
        for i in 0..n {
            let (x0, y0) = profile.tile_origin(i);
            for y in y0..(y0 + profile.tile_h).min(CANVAS_H) {
                for x in x0..x0 + profile.tile_w {
                    let border = x < x0 + 4 || x >= x0 + profile.tile_w - 4 || y < y0 + 4 || y >= y0 + profile.tile_h - 4;
                    let color = if border { [210.0, 190.0, 70.0] } else { [60.0, 50.0, 90.0] };
                    img.px[(y * CANVAS_W + x) * 3..][..3].copy_from_slice(&color);
                }
            }
        }
        img
    }

    #[test]
    fn fit_recovers_layout_and_tile_count_at_every_size() {
        let t = Thresholds::default();
        for profile in PROFILES {
            for n in profile.min_tiles..=profile.max_tiles {
                let full = render(profile, n);
                for img in [resize(&full, 680, 383), full] {
                    let fit = fit(&Canvas::new(&img).unwrap());
                    let at = format!("{} tiles at {}px", n, img.w);
                    assert_eq!((fit.profile.name, fit.tiles), (profile.name, n), "{at}");
                    assert_eq!(fit.empty_tiles, 0, "{at}");
                    assert!(fit.mismatch <= t.layout_max_mismatch, "{at}: mismatch {}", fit.mismatch);
                    assert!(fit.runner_up - fit.mismatch >= t.layout_min_margin, "{at}: margin {}", fit.runner_up - fit.mismatch);
                }
            }
        }
    }

    #[test]
    fn layouts_above_forty_tiles_are_truncated() {
        for profile in PROFILES {
            assert_eq!(profile.truncated, profile.max_tiles > 40, "{}", profile.name);
        }
    }
}
