//! Images, direct decoding, and antialiased resampling.
//!
//! Resampling uses a triangle filter whose support widens with the
//! downscale factor (the same scheme as PIL's antialiased resize), and accepts
//! fractional source rectangles so a tile can be cut from any input size in a
//! single resampling step.

use std::io::Cursor;

use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;

/// Interleaved 8-bit RGB image.
#[derive(Clone, Debug)]
pub struct RgbImg {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

impl RgbImg {
    pub fn new(w: usize, h: usize) -> Self {
        Self { w, h, px: vec![0; w * h * 3] }
    }

    #[optimize(size)]
    fn from_rgba8(w: usize, h: usize, rgba: &[u8]) -> Self {
        let mut px = Vec::with_capacity(w * h * 3);
        for p in rgba.as_chunks::<4>().0 {
            px.extend([p[0], p[1], p[2]]);
        }
        Self { w, h, px }
    }

    #[optimize(size)]
    fn from_luma8(w: usize, h: usize, luma: &[u8]) -> Self {
        let mut px = Vec::with_capacity(w * h * 3);
        for &y in luma {
            px.extend([y, y, y]);
        }
        Self { w, h, px }
    }

    #[optimize(size)]
    fn from_luma_alpha8(w: usize, h: usize, la: &[u8]) -> Self {
        let mut px = Vec::with_capacity(w * h * 3);
        for p in la.as_chunks::<2>().0 {
            px.extend([p[0], p[0], p[0]]);
        }
        Self { w, h, px }
    }
}

/// Interleaved float image with `c` channels, values in 0..=255.
#[derive(Clone, Debug)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub px: Vec<f32>,
}

#[derive(Debug)]
pub enum DecodeError {
    Decode(String),
    TooLarge(u32, u32),
}

enum Format {
    Png,
    Jpeg,
    WebP,
}

fn sniff_format(bytes: &[u8]) -> Option<Format> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(Format::Png)
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some(Format::Jpeg)
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some(Format::WebP)
    } else {
        None
    }
}

impl Img {
    pub fn new(w: usize, h: usize, c: usize) -> Self {
        Self { w, h, c, px: vec![0.0; w * h * c] }
    }

    /// RGBA with color premultiplied by alpha, so resampling does not bleed
    /// the color of transparent pixels into edges.
    #[optimize(size)]
    fn from_rgba8_premultiplied(w: usize, h: usize, rgba: &[u8]) -> Self {
        let mut px = Vec::with_capacity(w * h * 4);
        for p in rgba.as_chunks::<4>().0 {
            let a = f32::from(p[3]) / 255.0;
            px.extend([f32::from(p[0]) * a, f32::from(p[1]) * a, f32::from(p[2]) * a, f32::from(p[3])]);
        }
        Self { w, h, c: 4, px }
    }

    #[optimize(size)]
    fn from_luma_alpha8_premultiplied(w: usize, h: usize, la: &[u8]) -> Self {
        let mut px = Vec::with_capacity(w * h * 4);
        for p in la.as_chunks::<2>().0 {
            let a = f32::from(p[1]) / 255.0;
            let v = f32::from(p[0]) * a;
            px.extend([v, v, v, f32::from(p[1])]);
        }
        Self { w, h, c: 4, px }
    }

    #[cfg(feature = "build-index")]
    fn from_rgb8_opaque_rgba(w: usize, h: usize, rgb: &[u8]) -> Self {
        let mut px = Vec::with_capacity(w * h * 4);
        for p in rgb.as_chunks::<3>().0 {
            px.extend([f32::from(p[0]), f32::from(p[1]), f32::from(p[2]), 255.0]);
        }
        Self { w, h, c: 4, px }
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

/// Flat 1D resampling plan: one contiguous weight array plus `(first, offset, len)` per output.
#[derive(Clone, Debug)]
pub struct Plan {
    spans: Vec<(u32, u32, u32)>,
    weights: Vec<f32>,
    row_lo: usize,
    row_hi: usize,
    max_len: usize,
}

impl Plan {
    pub fn empty() -> Self {
        Self { spans: Vec::new(), weights: Vec::new(), row_lo: 0, row_hi: 0, max_len: 0 }
    }

    pub fn new(start: f64, len: f64, out: usize, limit: usize) -> Self {
        let mut plan = Self::empty();
        plan.rebuild(start, len, out, limit);
        plan
    }

    pub fn rebuild(&mut self, start: f64, len: f64, out: usize, limit: usize) {
        let scale = len / out as f64;
        let filt = scale.max(1.0);
        let approx_taps = (2.0 * filt).ceil() as usize + 2;
        self.spans.clear();
        self.spans.reserve(out);
        self.weights.clear();
        self.weights.reserve(out * approx_taps);
        let mut row_lo = limit;
        let mut row_hi = 0usize;
        let mut max_len = 0usize;

        for i in 0..out {
            let center = start + (i as f64 + 0.5) * scale;
            let lo = ((center - filt).floor().max(0.0) as usize).min(limit - 1);
            let hi = ((center + filt).ceil() as usize).clamp(lo + 1, limit);
            let off = self.weights.len();
            let mut sum = 0.0f32;
            let mut first = lo;
            let mut started = false;
            for j in lo..hi {
                let w = (1.0 - ((j as f64 + 0.5 - center) / filt).abs()).max(0.0) as f32;
                if !started {
                    if w == 0.0 {
                        continue;
                    }
                    first = j;
                    started = true;
                }
                self.weights.push(w);
                sum += w;
            }
            if sum > 0.0 {
                while self.weights.len() > off + 1 && *self.weights.last().unwrap() == 0.0 {
                    self.weights.pop();
                }
                for w in &mut self.weights[off..] {
                    *w /= sum;
                }
                let wlen = self.weights.len() - off;
                row_lo = row_lo.min(first);
                row_hi = row_hi.max(first + wlen);
                max_len = max_len.max(wlen);
                self.spans.push((first as u32, off as u32, wlen as u32));
            } else {
                self.weights.truncate(off);
                let nearest = (center.floor().max(0.0) as usize).min(limit - 1);
                self.weights.push(1.0);
                row_lo = row_lo.min(nearest);
                row_hi = row_hi.max(nearest + 1);
                max_len = max_len.max(1);
                self.spans.push((nearest as u32, off as u32, 1));
            }
        }
        if out == 0 {
            row_lo = 0;
        }
        self.row_lo = row_lo;
        self.row_hi = row_hi;
        self.max_len = max_len;
    }

    /// Compose two 1D plans: applying `down` then `up` as a single linear pass (`up * down`).
    #[optimize(size)]
    pub fn compose(up: &Plan, down: &Plan) -> Self {
        let out = up.len();
        let mut spans = Vec::with_capacity(out);
        let mut weights = Vec::with_capacity(out * 6);
        let mut acc = Vec::new();
        let mut row_lo = usize::MAX;
        let mut row_hi = 0usize;
        let mut max_len = 0usize;

        for o in 0..out {
            let (u_first, u_weights) = up.span(o);
            let mut lo = usize::MAX;
            let mut hi = 0usize;
            for m in u_first..u_first + u_weights.len() {
                let (d_first, d_weights) = down.span(m);
                lo = lo.min(d_first);
                hi = hi.max(d_first + d_weights.len());
            }
            let width = hi - lo;
            acc.clear();
            acc.resize(width, 0.0f64);
            for (k, &uw) in u_weights.iter().enumerate() {
                let (d_first, d_weights) = down.span(u_first + k);
                let uw = f64::from(uw);
                let base = d_first - lo;
                for (j, &dw) in d_weights.iter().enumerate() {
                    acc[base + j] += uw * f64::from(dw);
                }
            }
            let mut trim_l = 0;
            while trim_l + 1 < width && acc[trim_l] == 0.0 {
                trim_l += 1;
            }
            let mut trim_r = width;
            while trim_r > trim_l + 1 && acc[trim_r - 1] == 0.0 {
                trim_r -= 1;
            }
            let first = lo + trim_l;
            let off = weights.len();
            for &w in &acc[trim_l..trim_r] {
                weights.push(w as f32);
            }
            let wlen = trim_r - trim_l;
            row_lo = row_lo.min(first);
            row_hi = row_hi.max(first + wlen);
            max_len = max_len.max(wlen);
            spans.push((first as u32, off as u32, wlen as u32));
        }
        if out == 0 {
            row_lo = 0;
        }
        Self { spans, weights, row_lo, row_hi, max_len }
    }

    /// Composed plan for resizing `size -> mid.max(1) -> size`.
    #[optimize(size)]
    pub fn round_trip(size: usize, mid: usize) -> Self {
        let mid = mid.max(1);
        let down = Plan::new(0.0, size as f64, mid, size);
        let up = Plan::new(0.0, mid as f64, size, mid);
        Plan::compose(&up, &down)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    #[inline]
    pub fn row_range(&self) -> (usize, usize) {
        (self.row_lo, self.row_hi)
    }

    #[inline]
    pub fn max_span_len(&self) -> usize {
        self.max_len
    }

    #[inline]
    pub fn span(&self, i: usize) -> (usize, &[f32]) {
        let (first, off, len) = self.spans[i];
        (first as usize, &self.weights[off as usize..off as usize + len as usize])
    }
}

/// Horizontal resampling pass on a single 8-bit RGB row into `xt.len() * 3` floats.
#[inline]
pub fn horiz_rgb_u8(src_row: &[u8], xt: &Plan, dst_row: &mut [f32]) {
    for (ox, dst) in dst_row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (first, weights) = xt.span(ox);
        let pixels = &src_row[first * 3..(first + weights.len()) * 3];
        let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
        for (px, &wgt) in pixels.as_chunks::<3>().0.iter().zip(weights) {
            r += f32::from(px[0]) * wgt;
            g += f32::from(px[1]) * wgt;
            b += f32::from(px[2]) * wgt;
        }
        *dst = [r, g, b];
    }
}

/// Resample a float image using precomputed 1D plans.
#[optimize(size)]
pub fn resample_with_plans(src: &Img, xt: &Plan, yt: &Plan) -> Img {
    let c = src.c;
    let ow = xt.len();
    let oh = yt.len();
    let (row_lo, row_hi) = yt.row_range();
    let rows = row_hi - row_lo;
    let mut tmp = vec![0.0f32; rows * ow * c];

    for r in 0..rows {
        let src_row = &src.px[(row_lo + r) * src.w * c..(row_lo + r + 1) * src.w * c];
        let dst_row = &mut tmp[r * ow * c..(r + 1) * ow * c];
        match c {
            1 => {
                for (ox, dst) in dst_row.iter_mut().enumerate() {
                    let (first, weights) = xt.span(ox);
                    let mut sum = 0.0f32;
                    for (&p, &w) in src_row[first..first + weights.len()].iter().zip(weights) {
                        sum += p * w;
                    }
                    *dst = sum;
                }
            }
            3 => {
                for (ox, dst) in dst_row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let (first, weights) = xt.span(ox);
                    let pixels = &src_row[first * 3..(first + weights.len()) * 3];
                    let (mut c0, mut c1, mut c2) = (0.0f32, 0.0f32, 0.0f32);
                    for (px, &w) in pixels.as_chunks::<3>().0.iter().zip(weights) {
                        c0 += px[0] * w;
                        c1 += px[1] * w;
                        c2 += px[2] * w;
                    }
                    *dst = [c0, c1, c2];
                }
            }
            4 => {
                for (ox, dst) in dst_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let (first, weights) = xt.span(ox);
                    let pixels = &src_row[first * 4..(first + weights.len()) * 4];
                    let (mut c0, mut c1, mut c2, mut c3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for (px, &w) in pixels.as_chunks::<4>().0.iter().zip(weights) {
                        c0 += px[0] * w;
                        c1 += px[1] * w;
                        c2 += px[2] * w;
                        c3 += px[3] * w;
                    }
                    *dst = [c0, c1, c2, c3];
                }
            }
            _ => {
                for ox in 0..ow {
                    let (first, weights) = xt.span(ox);
                    let dst = &mut dst_row[ox * c..(ox + 1) * c];
                    for (k, &wgt) in weights.iter().enumerate() {
                        let s = &src_row[(first + k) * c..(first + k + 1) * c];
                        for ch in 0..c {
                            dst[ch] += s[ch] * wgt;
                        }
                    }
                }
            }
        }
    }

    let mut out = Img::new(ow, oh, c);
    let stride = ow * c;
    for oy in 0..oh {
        let (first, weights) = yt.span(oy);
        let dst_row = &mut out.px[oy * stride..(oy + 1) * stride];
        let w0 = weights[0];
        let s0 = &tmp[(first - row_lo) * stride..(first - row_lo + 1) * stride];
        for (d, &v) in dst_row.iter_mut().zip(s0) {
            *d = v * w0;
        }
        for (k, &wgt) in weights[1..].iter().enumerate() {
            let r = first + 1 + k - row_lo;
            let s = &tmp[r * stride..(r + 1) * stride];
            for (d, &v) in dst_row.iter_mut().zip(s) {
                *d += v * wgt;
            }
        }
    }
    out
}

/// Resample only the RGB channels of a 4-channel float image into reusable `tmp` and `out` buffers.
#[optimize(size)]
pub fn resample_rgba_to_rgb_into(src: &Img, xt: &Plan, yt: &Plan, tmp: &mut [f32], out: &mut [f32]) {
    assert_eq!(src.c, 4);
    let ow = xt.len();
    let oh = yt.len();
    let (row_lo, row_hi) = yt.row_range();
    let rows = row_hi - row_lo;
    let stride = ow * 3;
    assert!(tmp.len() >= rows * stride);
    assert!(out.len() >= oh * stride);

    for r in 0..rows {
        let src_row = &src.px[(row_lo + r) * src.w * 4..(row_lo + r + 1) * src.w * 4];
        let dst_row = &mut tmp[r * stride..(r + 1) * stride];
        for (ox, dst) in dst_row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let (first, weights) = xt.span(ox);
            let pixels = &src_row[first * 4..(first + weights.len()) * 4];
            let (mut c0, mut c1, mut c2) = (0.0f32, 0.0f32, 0.0f32);
            for (px, &w) in pixels.as_chunks::<4>().0.iter().zip(weights) {
                c0 += px[0] * w;
                c1 += px[1] * w;
                c2 += px[2] * w;
            }
            *dst = [c0, c1, c2];
        }
    }

    for oy in 0..oh {
        let (first, weights) = yt.span(oy);
        let dst_row = &mut out[oy * stride..(oy + 1) * stride];
        let w0 = weights[0];
        let s0 = &tmp[(first - row_lo) * stride..(first - row_lo + 1) * stride];
        for (d, &v) in dst_row.iter_mut().zip(s0) {
            *d = v * w0;
        }
        for (k, &wgt) in weights[1..].iter().enumerate() {
            let r = first + 1 + k - row_lo;
            let s = &tmp[r * stride..(r + 1) * stride];
            for (d, &v) in dst_row.iter_mut().zip(s) {
                *d += v * wgt;
            }
        }
    }
}

/// Resample a rectangle `(x, y, w, h)` from an 8-bit RGB image directly to `ow` x `oh` float RGB.
pub fn resample_rgb_u8(src: &RgbImg, x: f64, y: f64, w: f64, h: f64, ow: usize, oh: usize) -> Img {
    let xt = Plan::new(x, w, ow, src.w);
    let yt = Plan::new(y, h, oh, src.h);
    let (row_lo, row_hi) = yt.row_range();
    let rows = row_hi - row_lo;
    let stride = ow * 3;
    let mut tmp = vec![0.0f32; rows * stride];

    for r in 0..rows {
        let src_row = &src.px[(row_lo + r) * src.w * 3..(row_lo + r + 1) * src.w * 3];
        let dst_row = &mut tmp[r * stride..(r + 1) * stride];
        horiz_rgb_u8(src_row, &xt, dst_row);
    }

    let mut out = Img::new(ow, oh, 3);
    for oy in 0..oh {
        let (first, weights) = yt.span(oy);
        let dst_row = &mut out.px[oy * stride..(oy + 1) * stride];
        let w0 = weights[0];
        let s0 = &tmp[(first - row_lo) * stride..(first - row_lo + 1) * stride];
        for (d, &v) in dst_row.iter_mut().zip(s0) {
            *d = v * w0;
        }
        for (k, &wgt) in weights[1..].iter().enumerate() {
            let r = first + 1 + k - row_lo;
            let s = &tmp[r * stride..(r + 1) * stride];
            for (d, &v) in dst_row.iter_mut().zip(s) {
                *d += v * wgt;
            }
        }
    }
    out
}

/// Resample the source rectangle (x, y, w, h), in source pixels, to `ow` x `oh`.
pub fn resample(src: &Img, x: f64, y: f64, w: f64, h: f64, ow: usize, oh: usize) -> Img {
    let xt = Plan::new(x, w, ow, src.w);
    let yt = Plan::new(y, h, oh, src.h);
    resample_with_plans(src, &xt, &yt)
}

/// Resample a whole image.
pub fn resize(src: &Img, ow: usize, oh: usize) -> Img {
    resample(src, 0.0, 0.0, src.w as f64, src.h as f64, ow, oh)
}

type Icc = Option<Vec<u8>>;

fn decode_jpeg_raw(bytes: &[u8], max_dim: Option<u32>) -> Result<(usize, usize, Vec<u8>, Icc), DecodeError> {
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_strict_mode(false)
        .set_max_width(usize::MAX)
        .set_max_height(usize::MAX);
    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers().map_err(|e| DecodeError::Decode(e.to_string()))?;
    let (w, h) = decoder.dimensions().ok_or_else(|| DecodeError::Decode("missing JPEG dimensions".into()))?;
    if let Some(max) = max_dim
        && (w > max as usize || h > max as usize)
    {
        return Err(DecodeError::TooLarge(w as u32, h as u32));
    }
    let rgb = decoder.decode().map_err(|e| DecodeError::Decode(e.to_string()))?;
    if rgb.len() != w * h * 3 {
        return Err(DecodeError::Decode("unexpected decoded JPEG buffer size".into()));
    }
    Ok((w, h, rgb, decoder.icc_profile()))
}

fn decode_png_raw(
    bytes: &[u8],
    max_dim: Option<u32>,
    alpha: bool,
) -> Result<(usize, usize, png::ColorType, Vec<u8>, Icc), DecodeError> {
    let max_bytes = max_dim.map_or(usize::MAX, |_| 128 * 1024 * 1024);
    let mut decoder = png::Decoder::new_with_limits(Cursor::new(bytes), png::Limits { bytes: max_bytes });
    decoder.set_ignore_text_chunk(true);
    let info = decoder.read_header_info().map_err(|e| DecodeError::Decode(e.to_string()))?;
    let (w, h) = (info.width, info.height);
    if let Some(max) = max_dim
        && (w > max || h > max)
    {
        return Err(DecodeError::TooLarge(w, h));
    }
    let mut transforms = png::Transformations::EXPAND | png::Transformations::STRIP_16;
    if alpha {
        transforms |= png::Transformations::ALPHA;
    }
    decoder.set_transformations(transforms);
    let mut reader = decoder.read_info().map_err(|e| DecodeError::Decode(e.to_string()))?;
    let buf_len = reader.output_buffer_size().ok_or_else(|| DecodeError::Decode("PNG size overflow".into()))?;
    let mut buf = vec![0u8; buf_len];
    let out = reader.next_frame(&mut buf).map_err(|e| DecodeError::Decode(e.to_string()))?;
    buf.truncate(out.buffer_size());
    let icc = reader.info().icc_profile.as_deref().map(<[u8]>::to_vec);
    Ok((w as usize, h as usize, out.color_type, buf, icc))
}

#[inline(never)]
#[optimize(size)]
fn decode_webp_raw(bytes: &[u8], max_dim: Option<u32>) -> Result<(usize, usize, bool, Vec<u8>, Icc), DecodeError> {
    let mut decoder = image_webp::WebPDecoder::new(Cursor::new(bytes)).map_err(|e| DecodeError::Decode(e.to_string()))?;
    let (w, h) = decoder.dimensions();
    if let Some(max) = max_dim
        && (w > max || h > max)
    {
        return Err(DecodeError::TooLarge(w, h));
    }
    let has_alpha = decoder.has_alpha();
    let buf_len = decoder.output_buffer_size().ok_or_else(|| DecodeError::Decode("WebP size overflow".into()))?;
    let mut buf = vec![0u8; buf_len];
    decoder.read_image(&mut buf).map_err(|e| DecodeError::Decode(e.to_string()))?;
    let icc = decoder.icc_profile().ok().flatten();
    Ok((w as usize, h as usize, has_alpha, buf, icc))
}

/// The catalog and badge templates are sRGB, but screenshots can be tagged with
/// a wider space such as Display P3. Like browsers, ignore an unusable profile.
fn convert_to_srgb(rgb: &mut [u8], icc: &[u8]) {
    crate::icc::convert_rgb_to_srgb(rgb, icc);
}

/// Decode a PNG directly to premultiplied RGBA float pixels (used for embedded badges).
#[optimize(size)]
pub fn decode_png_premultiplied_rgba(bytes: &[u8]) -> Result<Img, String> {
    let (w, h, ct, buf, _) = decode_png_raw(bytes, None, true).map_err(|e| match e {
        DecodeError::Decode(s) => s,
        DecodeError::TooLarge(w, h) => format!("image {w}x{h} too large"),
    })?;
    match ct {
        png::ColorType::Rgba => Ok(Img::from_rgba8_premultiplied(w, h, &buf)),
        png::ColorType::GrayscaleAlpha => Ok(Img::from_luma_alpha8_premultiplied(w, h, &buf)),
        other => Err(format!("unexpected PNG color type: {other:?}")),
    }
}

/// Decode a PNG, JPEG, or WebP image to 8-bit sRGB, rejecting dimensions over `max_dim`.
pub fn decode_rgb_u8(bytes: &[u8], max_dim: u32) -> Result<RgbImg, DecodeError> {
    let (mut img, icc) = match sniff_format(bytes).ok_or_else(|| DecodeError::Decode("unsupported image format".into()))? {
        Format::Jpeg => {
            let (w, h, px, icc) = decode_jpeg_raw(bytes, Some(max_dim))?;
            (RgbImg { w, h, px }, icc)
        }
        Format::Png => {
            let (w, h, ct, buf, icc) = decode_png_raw(bytes, Some(max_dim), false)?;
            let img = match ct {
                png::ColorType::Rgb => RgbImg { w, h, px: buf },
                png::ColorType::Rgba => RgbImg::from_rgba8(w, h, &buf),
                png::ColorType::Grayscale => RgbImg::from_luma8(w, h, &buf),
                png::ColorType::GrayscaleAlpha => RgbImg::from_luma_alpha8(w, h, &buf),
                other => return Err(DecodeError::Decode(format!("unexpected PNG color type: {other:?}"))),
            };
            (img, icc)
        }
        Format::WebP => {
            let (w, h, has_alpha, buf, icc) = decode_webp_raw(bytes, Some(max_dim))?;
            (if has_alpha { RgbImg::from_rgba8(w, h, &buf) } else { RgbImg { w, h, px: buf } }, icc)
        }
    };
    if let Some(icc) = icc {
        convert_to_srgb(&mut img.px, &icc);
    }
    Ok(img)
}

/// Decode a PNG, JPEG, or WebP image to premultiplied RGBA float pixels (used by `index::build`).
#[cfg(feature = "build-index")]
pub fn decode_premultiplied_rgba(bytes: &[u8]) -> Result<Img, String> {
    let map_err = |e| match e {
        DecodeError::Decode(s) => s,
        DecodeError::TooLarge(w, h) => format!("image {w}x{h} too large"),
    };
    match sniff_format(bytes).ok_or_else(|| "unsupported image format".to_string())? {
        Format::Png => decode_png_premultiplied_rgba(bytes),
        Format::Jpeg => {
            let (w, h, rgb, _) = decode_jpeg_raw(bytes, None).map_err(map_err)?;
            Ok(Img::from_rgb8_opaque_rgba(w, h, &rgb))
        }
        Format::WebP => {
            let (w, h, has_alpha, buf, _) = decode_webp_raw(bytes, None).map_err(map_err)?;
            if has_alpha {
                Ok(Img::from_rgba8_premultiplied(w, h, &buf))
            } else {
                Ok(Img::from_rgb8_opaque_rgba(w, h, &buf))
            }
        }
    }
}

#[cfg(all(test, feature = "build-index"))]
pub(crate) fn write_test_rgb_png(path: &std::path::Path, w: u32, h: u32, rgb: &[u8]) {
    let mut enc = png::Encoder::new(std::fs::File::create(path).unwrap(), w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(rgb).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_rgb_enforces_dimension_limit_and_rejects_garbage() {
        assert!(matches!(decode_rgb_u8(b"not an image", 4096), Err(DecodeError::Decode(_))));
        let badge = include_bytes!("../assets/badges/1.png");
        let img = decode_rgb_u8(badge, 4096).unwrap();
        assert_eq!((img.w, img.h, img.px.len()), (39, 45, 39 * 45 * 3));
        assert!(matches!(decode_rgb_u8(badge, 40), Err(DecodeError::TooLarge(39, 45))));
    }

    #[test]
    fn decode_rgb_converts_tagged_images_to_srgb() {
        let decode = |icc: Vec<u8>| {
            let mut info = png::Info::with_size(3, 1);
            info.color_type = png::ColorType::Rgb;
            info.icc_profile = Some(icc.into());
            let mut png = Vec::new();
            let mut writer = png::Encoder::with_info(&mut png, info).unwrap().write_header().unwrap();
            writer.write_image_data(&[200, 60, 60, 60, 160, 90, 128, 128, 128]).unwrap();
            writer.finish().unwrap();
            decode_rgb_u8(&png, 4096).unwrap().px
        };
        // Expected values from LittleCMS.
        let p3 = decode(crate::icc::display_p3_test_icc());
        for (got, want) in p3.iter().zip([217u8, 42, 52, 0, 163, 82, 128, 128, 128]) {
            assert!(got.abs_diff(want) <= 2, "{p3:?}");
        }
        assert_eq!(decode(b"not a profile".to_vec()), [200, 60, 60, 60, 160, 90, 128, 128, 128]);
    }
}
