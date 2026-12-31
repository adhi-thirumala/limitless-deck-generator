//! ImgGen exports use a fixed 1280x720 canvas. Screenshots can reflow cards
//! into a different number of columns and center the last row.

mod grid;

use crate::imageops::{Img, Plan, RgbImg, horiz_rgb_u8, resample_rgb_u8};
use crate::index::{CANON_H, CANON_W, CHROMA_H, CHROMA_LEN, CHROMA_W, DESC_LEN, LUMA_LEN, describe_row_pair};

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
    pub img: &'a RgbImg,
    pub sx: f64,
    pub sy: f64,
}

impl<'a> Canvas<'a> {
    /// Accept only 16:9 images (allowing rounding from resizing).
    pub fn new(img: &'a RgbImg) -> Option<Self> {
        let aspect = img.w as f64 / img.h as f64;
        let expected = CANVAS_W as f64 / CANVAS_H as f64;
        if (aspect / expected - 1.0).abs() > 0.01 || img.w < 320 {
            return None;
        }
        Some(Self { img, sx: img.w as f64 / CANVAS_W as f64, sy: img.h as f64 / CANVAS_H as f64 })
    }

    /// Resample a canvas-coordinate rectangle to `ow` x `oh`.
    pub fn sample(&self, x: f64, y: f64, w: f64, h: f64, ow: usize, oh: usize) -> Img {
        resample_rgb_u8(self.img, x * self.sx, y * self.sy, w * self.sx, h * self.sy, ow, oh)
    }

    /// Resample a canvas-coordinate tile directly into a canonical YCbCr 4:2:0 descriptor,
    /// streaming through a small rolling row ring so no intermediate full-tile image is allocated.
    pub fn sample_desc(&self, x: f64, y: f64, w: f64, h: f64) -> Vec<u8> {
        const ROW_FLOATS: usize = CANON_W * 3;
        const STACK_RING_ROWS: usize = 8;

        let xt = Plan::new(x * self.sx, w * self.sx, CANON_W, self.img.w);
        let yt = Plan::new(y * self.sy, h * self.sy, CANON_H, self.img.h);
        let ring_cap = yt.max_span_len().max(1);
        let mut stack_ring = [0.0f32; STACK_RING_ROWS * ROW_FLOATS];
        let mut heap_ring = if ring_cap > STACK_RING_ROWS {
            vec![0.0f32; ring_cap * ROW_FLOATS]
        } else {
            Vec::new()
        };
        let ring: &mut [f32] = if ring_cap > STACK_RING_ROWS {
            &mut heap_ring
        } else {
            &mut stack_ring[..ring_cap * ROW_FLOATS]
        };

        let mut desc = vec![0u8; DESC_LEN];
        let (luma, chroma) = desc.split_at_mut(LUMA_LEN);
        let (cb, cr) = chroma.split_at_mut(CHROMA_LEN);
        let mut next_sy = yt.row_range().0;
        let mut row0 = [0.0f32; ROW_FLOATS];
        let mut row1 = [0.0f32; ROW_FLOATS];

        let mut fill_row = |oy: usize, out_row: &mut [f32; ROW_FLOATS]| {
            let (first, weights) = yt.span(oy);
            let end = first + weights.len();
            if next_sy < first {
                next_sy = first;
            }
            while next_sy < end {
                let slot = next_sy % ring_cap;
                let src_row = &self.img.px[next_sy * self.img.w * 3..(next_sy + 1) * self.img.w * 3];
                horiz_rgb_u8(src_row, &xt, &mut ring[slot * ROW_FLOATS..(slot + 1) * ROW_FLOATS]);
                next_sy += 1;
            }
            let w0 = weights[0];
            let slot0 = first % ring_cap;
            let s0 = &ring[slot0 * ROW_FLOATS..(slot0 + 1) * ROW_FLOATS];
            for (d, &v) in out_row.iter_mut().zip(s0) {
                *d = v * w0;
            }
            for (k, &wgt) in weights[1..].iter().enumerate() {
                let slot = (first + 1 + k) % ring_cap;
                let s = &ring[slot * ROW_FLOATS..(slot + 1) * ROW_FLOATS];
                for (d, &v) in out_row.iter_mut().zip(s) {
                    *d += v * wgt;
                }
            }
        };

        for by in 0..CHROMA_H {
            fill_row(by * 2, &mut row0);
            fill_row(by * 2 + 1, &mut row1);
            let (l0, l1) = luma[(by * 2) * CANON_W..(by * 2 + 2) * CANON_W].split_at_mut(CANON_W);
            describe_row_pair(
                &row0,
                &row1,
                l0,
                l1,
                &mut cb[by * CHROMA_W..(by + 1) * CHROMA_W],
                &mut cr[by * CHROMA_W..(by + 1) * CHROMA_W],
            );
        }
        desc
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

impl LayoutFit {
    /// Whether tiles measured in source pixels lie where this layout puts them.
    fn agrees(&self, canvas: &Canvas, tiles: &[Bounds]) -> bool {
        self.tiles == tiles.len()
            && tiles.iter().enumerate().all(|(i, tile)| {
                let (x, y) = self.profile.tile_origin(i);
                let tolerance = 0.03 * tile.w;
                (x as f64 * canvas.sx - tile.x).abs() <= tolerance && (y as f64 * canvas.sy - tile.y).abs() <= tolerance
            })
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Bounds {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

pub(crate) enum Layout {
    Export(LayoutFit),
    Grid(Vec<Bounds>),
}

impl Layout {
    pub fn detect(img: &RgbImg, max_mismatch: f64) -> Option<Self> {
        let export = Canvas::new(img).map(|canvas| (fit(&canvas), canvas));
        // A newer 16:9 layout is close enough to pass as an export with shifted
        // tiles. A complete measured grid wins over an export it disagrees with.
        if let Some(tiles) = grid::detect(img)
            && export.as_ref().is_none_or(|(fit, canvas)| fit.mismatch > max_mismatch || !fit.agrees(canvas, &tiles))
        {
            return Some(Self::Grid(tiles));
        }
        export.map(|(fit, _)| Self::Export(fit))
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Export(fit) => fit.tiles,
            Self::Grid(tiles) => tiles.len(),
        }
    }

    pub fn canvas<'a>(&self, img: &'a RgbImg) -> Canvas<'a> {
        match self {
            Self::Export(_) => Canvas::new(img).expect("checked export"),
            Self::Grid(_) => Canvas { img, sx: 1.0, sy: 1.0 },
        }
    }

    /// Coordinates in this layout's canvas units, source pixels for a detected grid.
    pub fn bounds(&self, i: usize) -> Bounds {
        match self {
            Self::Export(fit) => {
                let p = fit.profile;
                let (x, y) = p.tile_origin(i);
                Bounds { x: x as f64, y: y as f64, w: p.tile_w as f64, h: p.tile_h as f64 }
            }
            Self::Grid(tiles) => tiles[i],
        }
    }
}

const GRID: usize = 2; // fit on a 640x360 foreground map; 6 px gaps keep whole cells
/// Cells near tile corners are skipped in the border check (cards have rounded corners).
const CORNER_CELLS: usize = 4;

/// Build the 2D summed-area table (`(gw + 1) x (gh + 1)`) of foreground cells
/// directly from `img` without materializing the intermediate float image.
#[optimize(size)]
fn build_fg_sat(img: &RgbImg, gw: usize, gh: usize) -> Vec<u32> {
    if img.w == gw * 2 && img.h == gh * 2 {
        return build_fg_sat_2x(img, gw, gh);
    }
    let stride = gw + 1;
    let mut sat = vec![0u32; stride * (gh + 1)];
    let xt = Plan::new(0.0, img.w as f64, gw, img.w);
    let yt = Plan::new(0.0, img.h as f64, gh, img.h);
    let row_floats = gw * 3;
    let ring_cap = yt.max_span_len().max(1);
    let mut ring = vec![0.0f32; ring_cap * row_floats];
    let mut row_rgb = vec![0.0f32; row_floats];
    let mut next_sy = yt.row_range().0;

    for oy in 0..gh {
        let (first, weights) = yt.span(oy);
        let end = first + weights.len();
        if next_sy < first {
            next_sy = first;
        }
        while next_sy < end {
            let slot = next_sy % ring_cap;
            let src_row = &img.px[next_sy * img.w * 3..(next_sy + 1) * img.w * 3];
            horiz_rgb_u8(src_row, &xt, &mut ring[slot * row_floats..(slot + 1) * row_floats]);
            next_sy += 1;
        }
        let w0 = weights[0];
        let slot0 = first % ring_cap;
        let s0 = &ring[slot0 * row_floats..(slot0 + 1) * row_floats];
        for (d, &v) in row_rgb.iter_mut().zip(s0) {
            *d = v * w0;
        }
        for (k, &wgt) in weights[1..].iter().enumerate() {
            let slot = (first + 1 + k) % ring_cap;
            let s = &ring[slot * row_floats..(slot + 1) * row_floats];
            for (d, &v) in row_rgb.iter_mut().zip(s) {
                *d += v * wgt;
            }
        }
        let (prev, curr) = sat[oy * stride..(oy + 2) * stride].split_at_mut(stride);
        let mut row_sum = 0u32;
        for (x, p) in row_rgb.as_chunks::<3>().0.iter().enumerate() {
            let is_fg = (p[0] - BACKGROUND[0]).abs() > 14.0
                || (p[1] - BACKGROUND[1]).abs() > 14.0
                || (p[2] - BACKGROUND[2]).abs() > 14.0;
            row_sum += u32::from(is_fg);
            curr[x + 1] = prev[x + 1] + row_sum;
        }
    }
    sat
}

/// Exact integer fast path for native 2x downscale (`1280x720 -> 640x360`):
/// triangle filter `filt = 2.0` has exact `[1, 3, 3, 1]/8` interior weights and `[3, 3, 1]/7` border weights.
#[inline(never)]
#[optimize(speed)]
fn build_fg_sat_2x(img: &RgbImg, gw: usize, gh: usize) -> Vec<u32> {
    let stride = gw + 1;
    let row_vals = gw * 3;
    let mut sat = vec![0u32; stride * (gh + 1)];
    let mut ring = vec![0u16; 4 * row_vals];

    let horiz_2x = |sy: usize, dst: &mut [u16]| {
        let src = &img.px[sy * img.w * 3..(sy + 1) * img.w * 3];
        // x = 0: weights [3, 3, 1] (sum 7)
        for c in 0..3 {
            dst[c] = 3 * (u16::from(src[c]) + u16::from(src[3 + c])) + u16::from(src[6 + c]);
        }
        // interior x = 1..gw-1: weights [1, 3, 3, 1] (sum 8), reading each input pixel once.
        let mut p0 = [u16::from(src[3]), u16::from(src[4]), u16::from(src[5])];
        let mut p1 = [u16::from(src[6]), u16::from(src[7]), u16::from(src[8])];
        for (d, next) in dst[3..(gw - 1) * 3].as_chunks_mut::<3>().0.iter_mut().zip(src[9..].as_chunks::<6>().0) {
            let n0 = [u16::from(next[0]), u16::from(next[1]), u16::from(next[2])];
            let n1 = [u16::from(next[3]), u16::from(next[4]), u16::from(next[5])];
            d[0] = p0[0] + 3 * (p1[0] + n0[0]) + n1[0];
            d[1] = p0[1] + 3 * (p1[1] + n0[1]) + n1[1];
            d[2] = p0[2] + 3 * (p1[2] + n0[2]) + n1[2];
            p0 = n0;
            p1 = n1;
        }
        // x = gw - 1: weights [1, 3, 3] (sum 7)
        let s = &src[(img.w - 3) * 3..img.w * 3];
        let d = &mut dst[(gw - 1) * 3..gw * 3];
        for c in 0..3 {
            d[c] = u16::from(s[c]) + 3 * (u16::from(s[3 + c]) + u16::from(s[6 + c]));
        }
    };

    // |v / denom - 20| > 14  <=>  v < 6 * denom || v > 34 * denom  <=>  v.wrapping_sub(6 * denom) > 28 * denom
    #[inline]
    fn outside(v: u16, lo: u16, span: u16) -> bool {
        v.wrapping_sub(lo) > span
    }

    // Prime rows 0, 1, 2 for oy = 0.
    for sy in 0..3 {
        horiz_2x(sy, &mut ring[sy * row_vals..(sy + 1) * row_vals]);
    }
    let mut next_sy = 3usize;

    // oy = 0: vertical weights [3, 3, 1] (sum 7) on rows 0, 1, 2.
    {
        let r0 = &ring[0..row_vals];
        let r1 = &ring[row_vals..2 * row_vals];
        let r2 = &ring[2 * row_vals..3 * row_vals];
        let curr = &mut sat[stride..2 * stride];
        let mut row_sum = 0u32;
        for x in 0..gw {
            let (lo, span) = if x == 0 || x == gw - 1 { (6 * 49, 28 * 49) } else { (6 * 56, 28 * 56) };
            let i = x * 3;
            let v0 = 3 * (r0[i] + r1[i]) + r2[i];
            let v1 = 3 * (r0[i + 1] + r1[i + 1]) + r2[i + 1];
            let v2 = 3 * (r0[i + 2] + r1[i + 2]) + r2[i + 2];
            row_sum += u32::from(outside(v0, lo, span) || outside(v1, lo, span) || outside(v2, lo, span));
            curr[x + 1] = row_sum;
        }
    }

    // Interior rows oy = 1..gh-1: vertical weights [1, 3, 3, 1] (sum 8) on rows 2*oy-1 ..= 2*oy+2.
    for oy in 1..gh - 1 {
        let end = 2 * oy + 3;
        while next_sy < end {
            let slot = next_sy & 3;
            horiz_2x(next_sy, &mut ring[slot * row_vals..(slot + 1) * row_vals]);
            next_sy += 1;
        }
        let s0 = (2 * oy - 1) & 3;
        let s1 = (2 * oy) & 3;
        let s2 = (2 * oy + 1) & 3;
        let s3 = (2 * oy + 2) & 3;
        let r0 = &ring[s0 * row_vals..(s0 + 1) * row_vals];
        let r1 = &ring[s1 * row_vals..(s1 + 1) * row_vals];
        let r2 = &ring[s2 * row_vals..(s2 + 1) * row_vals];
        let r3 = &ring[s3 * row_vals..(s3 + 1) * row_vals];
        let (prev, curr) = sat[oy * stride..(oy + 2) * stride].split_at_mut(stride);
        let mut row_sum = 0u32;

        // x = 0 (denom = 56)
        {
            let v0 = r0[0] + 3 * (r1[0] + r2[0]) + r3[0];
            let v1 = r0[1] + 3 * (r1[1] + r2[1]) + r3[1];
            let v2 = r0[2] + 3 * (r1[2] + r2[2]) + r3[2];
            row_sum += u32::from(outside(v0, 6 * 56, 28 * 56) || outside(v1, 6 * 56, 28 * 56) || outside(v2, 6 * 56, 28 * 56));
            curr[1] = prev[1] + row_sum;
        }
        // interior x = 1..gw-1 (denom = 64: lo = 384, span = 1792)
        for x in 1..gw - 1 {
            let i = x * 3;
            let v0 = r0[i] + 3 * (r1[i] + r2[i]) + r3[i];
            let v1 = r0[i + 1] + 3 * (r1[i + 1] + r2[i + 1]) + r3[i + 1];
            let v2 = r0[i + 2] + 3 * (r1[i + 2] + r2[i + 2]) + r3[i + 2];
            row_sum += u32::from(outside(v0, 384, 1792) || outside(v1, 384, 1792) || outside(v2, 384, 1792));
            curr[x + 1] = prev[x + 1] + row_sum;
        }
        // x = gw - 1 (denom = 56)
        {
            let i = (gw - 1) * 3;
            let v0 = r0[i] + 3 * (r1[i] + r2[i]) + r3[i];
            let v1 = r0[i + 1] + 3 * (r1[i + 1] + r2[i + 1]) + r3[i + 1];
            let v2 = r0[i + 2] + 3 * (r1[i + 2] + r2[i + 2]) + r3[i + 2];
            row_sum += u32::from(outside(v0, 6 * 56, 28 * 56) || outside(v1, 6 * 56, 28 * 56) || outside(v2, 6 * 56, 28 * 56));
            curr[gw] = prev[gw] + row_sum;
        }
    }

    // oy = gh - 1: vertical weights [1, 3, 3] (sum 7) on rows 2*gh-3 ..= 2*gh-1.
    {
        let oy = gh - 1;
        while next_sy < img.h {
            let slot = next_sy & 3;
            horiz_2x(next_sy, &mut ring[slot * row_vals..(slot + 1) * row_vals]);
            next_sy += 1;
        }
        let s0 = (img.h - 3) & 3;
        let s1 = (img.h - 2) & 3;
        let s2 = (img.h - 1) & 3;
        let r0 = &ring[s0 * row_vals..(s0 + 1) * row_vals];
        let r1 = &ring[s1 * row_vals..(s1 + 1) * row_vals];
        let r2 = &ring[s2 * row_vals..(s2 + 1) * row_vals];
        let (prev, curr) = sat[oy * stride..(oy + 2) * stride].split_at_mut(stride);
        let mut row_sum = 0u32;
        for x in 0..gw {
            let (lo, span) = if x == 0 || x == gw - 1 { (6 * 49, 28 * 49) } else { (6 * 56, 28 * 56) };
            let i = x * 3;
            let v0 = r0[i] + 3 * (r1[i] + r2[i]);
            let v1 = r0[i + 1] + 3 * (r1[i + 1] + r2[i + 1]);
            let v2 = r0[i + 2] + 3 * (r1[i + 2] + r2[i + 2]);
            row_sum += u32::from(outside(v0, lo, span) || outside(v1, lo, span) || outside(v2, lo, span));
            curr[x + 1] = prev[x + 1] + row_sum;
        }
    }
    sat
}

/// Find the layout and tile count whose tile rectangles best explain the canvas.
///
/// A hypothesis is charged for: foreground cells lying entirely outside its
/// tiles (gaps and margins must be background), tiles that are mostly
/// background, and background cells on a tile's outer ring (cards have a
/// border). Dark pixels inside a card are not charged: art can be as dark as
/// the background.
#[optimize(size)]
pub fn fit(canvas: &Canvas) -> LayoutFit {
    let (gw, gh) = (CANVAS_W / GRID, CANVAS_H / GRID);
    let stride = gw + 1;
    let sat = build_fg_sat(canvas.img, gw, gh);
    let rect_sum = |x0: usize, y0: usize, x1: usize, y1: usize| -> usize {
        (sat[y1 * stride + x1] + sat[y0 * stride + x0] - sat[y0 * stride + x1] - sat[y1 * stride + x0]) as usize
    };
    let foreground = sat[gh * stride + gw] as usize;

    let mut best = (f64::INFINITY, &PROFILES[0], 0usize, 0usize);
    let mut runner_up = f64::INFINITY;
    for profile in PROFILES {
        // Each longer layout adds a suffix of tiles. Their gaps are wider
        // than a grid cell, so no foreground cell is subtracted twice.
        let (mut penalty, mut empty) = (foreground, 0usize);
        let mut previous = 0;
        for tiles in profile.min_tiles..=profile.max_tiles {
            for i in previous..tiles {
                let (x, y) = profile.tile_origin(i);
                let (x1, y1) = (x + profile.tile_w, y + profile.tile_h);
                // Cells overlapping the tile at all: never counted as unexplained.
                let (tx0, tx1) = (x / GRID, x1.div_ceil(GRID).min(gw));
                let (ty0, ty1) = (y / GRID, y1.div_ceil(GRID).min(gh));
                penalty -= rect_sum(tx0, ty0, tx1, ty1);

                // Cells entirely inside the visible part of the tile.
                let (ix0, ix1) = (x.div_ceil(GRID), (x1 / GRID).min(gw));
                let (iy0, iy1) = (y.div_ceil(GRID), (y1 / GRID).min(gh));
                if ix1 <= ix0 || iy1 <= iy0 {
                    continue;
                }
                let inside = rect_sum(ix0, iy0, ix1, iy1);
                let area = (ix1 - ix0) * (iy1 - iy0);
                if inside * 2 < area {
                    penalty += area;
                    empty += 1;
                    continue;
                }
                let full_height = y1 / GRID <= gh;
                let (rx0, rx1) = (ix0 + CORNER_CELLS, ix1.saturating_sub(CORNER_CELLS));
                if rx0 < rx1 {
                    penalty += (rx1 - rx0) - rect_sum(rx0, iy0, rx1, iy0 + 1);
                    if full_height {
                        penalty += (rx1 - rx0) - rect_sum(rx0, iy1 - 1, rx1, iy1);
                    }
                }
                let (ry0, ry1) = (iy0 + CORNER_CELLS, iy1.saturating_sub(CORNER_CELLS));
                if ry0 < ry1 {
                    penalty += (ry1 - ry0) - rect_sum(ix0, ry0, ix0 + 1, ry1);
                    penalty += (ry1 - ry0) - rect_sum(ix1 - 1, ry0, ix1, ry1);
                }
            }
            previous = tiles;
            let mismatch = penalty as f64 / (gw * gh) as f64;
            if mismatch < best.0 {
                runner_up = best.0;
                best = (mismatch, profile, tiles, empty);
            } else if mismatch < runner_up {
                runner_up = mismatch;
            }
        }
    }
    LayoutFit { profile: best.1, tiles: best.2, mismatch: best.0, runner_up, empty_tiles: best.3 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recognize::Thresholds;

    /// Canvas with `n` card-like tiles: bright border, dark interior.
    fn render(profile: &Profile, n: usize) -> RgbImg {
        let mut img = RgbImg::new(CANVAS_W, CANVAS_H);
        let bg = [BACKGROUND[0] as u8, BACKGROUND[1] as u8, BACKGROUND[2] as u8];
        img.px.chunks_exact_mut(3).for_each(|p| p.copy_from_slice(&bg));
        for i in 0..n {
            let (x0, y0) = profile.tile_origin(i);
            for y in y0..(y0 + profile.tile_h).min(CANVAS_H) {
                for x in x0..x0 + profile.tile_w {
                    let border = x < x0 + 4 || x >= x0 + profile.tile_w - 4 || y < y0 + 4 || y >= y0 + profile.tile_h - 4;
                    let color = if border { [210u8, 190, 70] } else { [60, 50, 90] };
                    img.px[(y * CANVAS_W + x) * 3..][..3].copy_from_slice(&color);
                }
            }
        }
        img
    }

    fn resize_u8(src: &RgbImg, ow: usize, oh: usize) -> RgbImg {
        let f = resample_rgb_u8(src, 0.0, 0.0, src.w as f64, src.h as f64, ow, oh);
        RgbImg { w: ow, h: oh, px: f.px.into_iter().map(|v| (f64::from(v) + 0.5) as u8).collect() }
    }

    #[test]
    fn fit_recovers_layout_and_tile_count_at_every_size() {
        let t = Thresholds::default();
        for profile in PROFILES {
            for n in profile.min_tiles..=profile.max_tiles {
                let full = render(profile, n);
                for img in [resize_u8(&full, 680, 383), full] {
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
    fn measured_grid_wins_over_a_shifted_export() {
        let newer = Profile { name: "", cols: 8, tile_w: 142, tile_h: 199, x0: 58, step_x: 146, rows_y: &[159, 362], min_tiles: 9, max_tiles: 16, truncated: false };
        let img = render(&newer, 16);
        let max_mismatch = Thresholds::default().layout_max_mismatch;
        assert!(fit(&Canvas::new(&img).unwrap()).mismatch <= max_mismatch);
        let Some(Layout::Grid(tiles)) = Layout::detect(&img, max_mismatch) else { panic!("expected a grid") };
        assert_eq!(tiles.len(), 16);
        assert!((tiles[15].x - 1080.0).abs() < 0.5 && (tiles[15].y - 362.0).abs() < 0.5);

        let export = render(&PROFILES[1], 16);
        assert!(matches!(Layout::detect(&export, max_mismatch), Some(Layout::Export(fit)) if fit.tiles == 16));
    }

    #[test]
    fn layouts_above_forty_tiles_are_truncated() {
        for profile in PROFILES {
            assert_eq!(profile.truncated, profile.max_tiles > 40, "{}", profile.name);
        }
    }

    #[test]
    fn fast_2x_sat_and_sample_desc_match_reference() {
        // Synthetic 1280x720 image with varied colors, border edges, and boundary values around 6 and 34.
        let mut img = RgbImg::new(CANVAS_W, CANVAS_H);
        for y in 0..CANVAS_H {
            for x in 0..CANVAS_W {
                let i = (y * CANVAS_W + x) * 3;
                img.px[i] = ((x * 7 + y * 13) % 256) as u8;
                img.px[i + 1] = ((x * 3 + y * 5) % 45) as u8;
                img.px[i + 2] = if (x + y) % 11 == 0 { 6 } else { 20 };
            }
        }
        let (gw, gh) = (CANVAS_W / GRID, CANVAS_H / GRID);
        let sat = build_fg_sat(&img, gw, gh);
        let small = resample_rgb_u8(&img, 0.0, 0.0, CANVAS_W as f64, CANVAS_H as f64, gw, gh);
        let stride = gw + 1;
        for y in 0..gh {
            for x in 0..gw {
                let cell = sat[(y + 1) * stride + (x + 1)] + sat[y * stride + x]
                    - sat[y * stride + (x + 1)]
                    - sat[(y + 1) * stride + x];
                let p = &small.px[(y * gw + x) * 3..(y * gw + x + 1) * 3];
                let ref_fg = u32::from(p.iter().zip(BACKGROUND).any(|(v, b)| (v - b).abs() > 14.0));
                if x > 0 && x < gw - 1 && y > 0 && y < gh - 1 {
                    assert_eq!(cell, ref_fg, "interior mismatch at ({x}, {y}): p={p:?}");
                }
            }
        }

        // Verify streaming sample_desc matches resample_rgb_u8 + index::describe.
        let canvas = Canvas::new(&img).unwrap();
        let profile = &PROFILES[5]; // 10x4
        let (tx, ty) = profile.tile_origin(17);
        let streamed = canvas.sample_desc(tx as f64, ty as f64, profile.tile_w as f64, profile.tile_h as f64);
        let ref_img = canvas.sample(tx as f64, ty as f64, profile.tile_w as f64, profile.tile_h as f64, CANON_W, CANON_H);
        let ref_desc = crate::index::describe(&ref_img);
        assert_eq!(streamed, ref_desc);
    }
}
