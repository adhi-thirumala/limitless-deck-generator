//! Float images and antialiased resampling.
//!
//! Resampling uses a triangle filter whose support widens with the
//! downscale factor (the same scheme as PIL's antialiased resize), and accepts
//! fractional source rectangles so a tile can be cut from any input size in a
//! single resampling step.

use image::DynamicImage;

/// Interleaved float image with `c` channels, values in 0..=255.
#[derive(Clone, Debug)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub px: Vec<f32>,
}

impl Img {
    pub fn new(w: usize, h: usize, c: usize) -> Self {
        Self { w, h, c, px: vec![0.0; w * h * c] }
    }

    pub fn rgb(img: &DynamicImage) -> Self {
        let rgb = img.to_rgb8();
        let (w, h) = rgb.dimensions();
        Self {
            w: w as usize,
            h: h as usize,
            c: 3,
            px: rgb.into_raw().into_iter().map(f32::from).collect(),
        }
    }

    /// RGBA with color premultiplied by alpha, so resampling does not bleed
    /// the color of transparent pixels into edges.
    pub fn premultiplied_rgba(img: &DynamicImage) -> Self {
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let mut px = Vec::with_capacity(w as usize * h as usize * 4);
        for p in rgba.pixels() {
            let a = f32::from(p[3]) / 255.0;
            px.extend([f32::from(p[0]) * a, f32::from(p[1]) * a, f32::from(p[2]) * a, f32::from(p[3])]);
        }
        Self { w: w as usize, h: h as usize, c: 4, px }
    }

    /// Composite a premultiplied RGBA image over a flat background color.
    pub fn over(&self, bg: [f32; 3]) -> Img {
        assert_eq!(self.c, 4);
        let mut out = Img::new(self.w, self.h, 3);
        for (src, dst) in self.px.as_chunks::<4>().0.iter().zip(out.px.as_chunks_mut::<3>().0) {
            let inv = 1.0 - src[3] / 255.0;
            for k in 0..3 {
                dst[k] = src[k] + bg[k] * inv;
            }
        }
        out
    }

    #[inline]
    pub fn at(&self, x: usize, y: usize) -> &[f32] {
        let i = (y * self.w + x) * self.c;
        &self.px[i..i + self.c]
    }
}

struct Taps {
    first: usize,
    weights: Vec<f32>,
}

fn taps(start: f64, len: f64, out: usize, limit: usize) -> Vec<Taps> {
    let scale = len / out as f64;
    let filt = scale.max(1.0);
    (0..out)
        .map(|i| {
            let center = start + (i as f64 + 0.5) * scale;
            let lo = ((center - filt).floor().max(0.0) as usize).min(limit - 1);
            let hi = ((center + filt).ceil() as usize).clamp(lo + 1, limit);
            let mut weights: Vec<f32> = (lo..hi)
                .map(|j| (1.0 - ((j as f64 + 0.5 - center) / filt).abs()).max(0.0) as f32)
                .collect();
            let sum: f32 = weights.iter().sum();
            if sum > 0.0 {
                weights.iter_mut().for_each(|w| *w /= sum);
                Taps { first: lo, weights }
            } else {
                let nearest = (center.floor().max(0.0) as usize).min(limit - 1);
                Taps { first: nearest, weights: vec![1.0] }
            }
        })
        .collect()
}

/// Resample the source rectangle (x, y, w, h), in source pixels, to `ow` x `oh`.
pub fn resample(src: &Img, x: f64, y: f64, w: f64, h: f64, ow: usize, oh: usize) -> Img {
    let c = src.c;
    let xt = taps(x, w, ow, src.w);
    let yt = taps(y, h, oh, src.h);
    let row_lo = yt.iter().map(|t| t.first).min().unwrap_or(0);
    let row_hi = yt.iter().map(|t| t.first + t.weights.len()).max().unwrap_or(0);

    // Horizontal pass over only the rows the vertical pass will read.
    let rows = row_hi - row_lo;
    let mut tmp = vec![0.0f32; rows * ow * c];
    for r in 0..rows {
        let src_row = &src.px[(row_lo + r) * src.w * c..(row_lo + r + 1) * src.w * c];
        let dst_row = &mut tmp[r * ow * c..(r + 1) * ow * c];
        for (ox, t) in xt.iter().enumerate() {
            let dst = &mut dst_row[ox * c..(ox + 1) * c];
            for (k, &wgt) in t.weights.iter().enumerate() {
                let s = &src_row[(t.first + k) * c..(t.first + k + 1) * c];
                for ch in 0..c {
                    dst[ch] += s[ch] * wgt;
                }
            }
        }
    }

    let mut out = Img::new(ow, oh, c);
    for (oy, t) in yt.iter().enumerate() {
        let dst_row = &mut out.px[oy * ow * c..(oy + 1) * ow * c];
        for (k, &wgt) in t.weights.iter().enumerate() {
            let r = t.first + k - row_lo;
            let s = &tmp[r * ow * c..(r + 1) * ow * c];
            for (d, v) in dst_row.iter_mut().zip(s) {
                *d += v * wgt;
            }
        }
    }
    out
}

/// Resample a whole image.
pub fn resize(src: &Img, ow: usize, oh: usize) -> Img {
    resample(src, 0.0, 0.0, src.w as f64, src.h as f64, ow, oh)
}
