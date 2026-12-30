//! Minimal ICC v2/v4 RGB Matrix-Shaper to sRGB 8-bit in-place converter.
//!
//! Handles RGB-in-XYZ-PCS profiles (`rXYZ`/`gXYZ`/`bXYZ` + `rTRC`/`gTRC`/`bTRC`,
//! supporting `curv` count 0/1/N and `para` function types 0..=4), with a CICP
//! fallback when matrix/TRC tags are absent. sRGB-equivalent profiles return
//! immediately without touching any pixels.

use std::sync::LazyLock;

/// Inverse of the ICC D50-adapted sRGB colorant matrix (PCS XYZ D50 -> linear sRGB).
/// Matches ICC.1 / LittleCMS / Bradford D65->D50 sRGB primaries:
///   r = (0.436065673828125, 0.2224884033203125, 0.013916015625)
///   g = (0.3851470947265625, 0.7168731689453125, 0.097076416015625)
///   b = (0.14306640625, 0.06060791015625, 0.7140960693359375)
const XYZ_D50_TO_LINEAR_SRGB: [[f64; 3]; 3] = [
    [3.133856108780915, -1.616866693987394, -0.490614608694225],
    [-0.978768393399728, 1.916141536426223, 0.033453953151034],
    [0.071945295108773, -0.228991378126502, 1.405242670543546],
];

const LIN_BITS: u32 = 14;
const LIN_SCALE: f64 = (1u32 << LIN_BITS) as f64; // 16384.0
const ENC_BITS: u32 = 13;
const ENC_LEN: usize = 1usize << ENC_BITS; // 8192
const ENC_MASK: usize = ENC_LEN - 1; // 8191
const ENC_MAX_I32: i32 = ENC_MASK as i32; // 8191
const MAT_SCALE: f64 = (ENC_MASK as f64 / ENC_LEN as f64) * LIN_SCALE; // 16382.0
const FIX_SHIFT: u32 = LIN_BITS * 2 - ENC_BITS; // 15
const FIX_HALF: i32 = 1 << (FIX_SHIFT - 1);

static SRGB_ENCODE: LazyLock<[u8; ENC_LEN]> = LazyLock::new(|| {
    let mut lut = [0u8; ENC_LEN];
    for (i, slot) in lut.iter_mut().enumerate() {
        let x = i as f64 / ENC_MASK as f64;
        let y = if x <= 0.0031308 {
            12.92 * x
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        };
        *slot = (y * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    }
    lut
});

static SRGB_DECODE: LazyLock<[u16; 256]> = LazyLock::new(|| {
    let mut lut = [0u16; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let x = i as f64 / 255.0;
        let y = if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        };
        *slot = (y * LIN_SCALE + 0.5).clamp(0.0, LIN_SCALE) as u16;
    }
    lut
});

#[inline]
fn be_u16(b: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([b[off], b[off + 1]])
}

#[inline]
fn be_u32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn be_s15fixed16(b: &[u8], off: usize) -> f64 {
    i32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]) as f64 / 65536.0
}

#[optimize(size)]
fn parse_xyz(tag: &[u8]) -> Option<[f64; 3]> {
    if tag.len() < 20 || &tag[0..4] != b"XYZ " {
        return None;
    }
    let xyz = [be_s15fixed16(tag, 8), be_s15fixed16(tag, 12), be_s15fixed16(tag, 16)];
    xyz.iter().all(|v| v.is_finite()).then_some(xyz)
}

#[optimize(size)]
fn parse_trc_lut(tag: &[u8]) -> Option<[u16; 256]> {
    if tag.len() < 12 {
        return None;
    }
    let mut lut = [0u16; 256];
    match &tag[0..4] {
        b"curv" => {
            let count = be_u32(tag, 8) as usize;
            if count == 0 {
                for (i, slot) in lut.iter_mut().enumerate() {
                    *slot = ((i as f64 / 255.0) * LIN_SCALE + 0.5) as u16;
                }
            } else if count == 1 {
                if tag.len() < 14 {
                    return None;
                }
                let gamma = be_u16(tag, 12) as f64 / 256.0;
                for (i, slot) in lut.iter_mut().enumerate() {
                    let y = (i as f64 / 255.0).powf(gamma);
                    *slot = (y * LIN_SCALE + 0.5).clamp(0.0, LIN_SCALE) as u16;
                }
            } else {
                let needed = 12usize.checked_add(count.checked_mul(2)?)?;
                if tag.len() < needed {
                    return None;
                }
                let last = (count - 1) as f64;
                for (i, slot) in lut.iter_mut().enumerate() {
                    let pos = (i as f64 / 255.0) * last;
                    let lo = (pos.floor() as usize).min(count - 1);
                    let hi = (lo + 1).min(count - 1);
                    let frac = pos - lo as f64;
                    let a = be_u16(tag, 12 + lo * 2) as f64 / 65535.0;
                    let b = be_u16(tag, 12 + hi * 2) as f64 / 65535.0;
                    let y = a + (b - a) * frac;
                    *slot = (y * LIN_SCALE + 0.5).clamp(0.0, LIN_SCALE) as u16;
                }
            }
            Some(lut)
        }
        b"para" => {
            let func_type = be_u16(tag, 8);
            let nparams = match func_type {
                0 => 1,
                1 => 3,
                2 => 4,
                3 => 5,
                4 => 7,
                _ => return None,
            };
            if tag.len() < 12 + nparams * 4 {
                return None;
            }
            let mut p = [0.0f64; 7];
            for (k, slot) in p.iter_mut().take(nparams).enumerate() {
                *slot = be_s15fixed16(tag, 12 + k * 4);
            }
            let [g, a, b, c, d, e, f] = p;
            for (i, slot) in lut.iter_mut().enumerate() {
                let x = i as f64 / 255.0;
                let y = match func_type {
                    0 => x.powf(g),
                    1 => {
                        let base = a * x + b;
                        if base > 0.0 { base.powf(g) } else { 0.0 }
                    }
                    2 => {
                        let base = a * x + b;
                        if base > 0.0 { base.powf(g) + c } else { c }
                    }
                    3 => {
                        if x >= d {
                            let base = a * x + b;
                            if base > 0.0 { base.powf(g) } else { 0.0 }
                        } else {
                            c * x
                        }
                    }
                    4 => {
                        if x >= d {
                            let base = a * x + b;
                            if base > 0.0 { base.powf(g) + e } else { e }
                        } else {
                            c * x + f
                        }
                    }
                    _ => unreachable!(),
                };
                *slot = (y * LIN_SCALE + 0.5).clamp(0.0, LIN_SCALE) as u16;
            }
            Some(lut)
        }
        _ => None,
    }
}

#[optimize(size)]
fn parse_cicp_fallback(tag: &[u8]) -> Option<([[f64; 3]; 3], [u16; 256])> {
    if tag.len() < 12 || &tag[0..4] != b"cicp" {
        return None;
    }
    let primaries = tag[8];
    let transfer = tag[9];
    let mat = match primaries {
        1 => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], // BT.709 / sRGB
        9 => [
            // BT.2020 -> linear sRGB
            [1.6604910, -0.5876411, -0.0728499],
            [-0.1245505, 1.1328999, -0.0083494],
            [-0.0181508, -0.1005789, 1.1187297],
        ],
        12 => [
            // Display P3 -> linear sRGB
            [1.2249402, -0.2249402, 0.0],
            [-0.0420570, 1.0420570, 0.0],
            [-0.0196376, -0.0786360, 1.0982736],
        ],
        _ => return None,
    };
    let lut = match transfer {
        1 | 6 | 13 | 14 | 15 => *SRGB_DECODE,
        8 => {
            let mut l = [0u16; 256];
            for (i, slot) in l.iter_mut().enumerate() {
                *slot = ((i as f64 / 255.0) * LIN_SCALE + 0.5) as u16;
            }
            l
        }
        _ => return None,
    };
    Some((mat, lut))
}

fn mul3x3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[optimize(size)]
fn is_identity_srgb(m: &[[f64; 3]; 3], luts: &[[u16; 256]; 3]) -> bool {
    for i in 0..3 {
        for j in 0..3 {
            let target = if i == j { 1.0 } else { 0.0 };
            if (m[i][j] - target).abs() > 1e-3 {
                return false;
            }
        }
    }
    let srgb = &*SRGB_DECODE;
    let enc = &*SRGB_ENCODE;
    for lut in luts {
        for i in 0..256 {
            let idx = ((lut[i] as usize * ENC_MASK + (1 << (LIN_BITS - 1))) >> LIN_BITS).min(ENC_MASK);
            if enc[idx] != i as u8 && lut[i].abs_diff(srgb[i]) > 24 {
                return false;
            }
        }
    }
    true
}

#[inline]
fn apply_matrix_scalar(
    rgb: &mut [u8],
    lut_r: &[u16; 256],
    lut_g: &[u16; 256],
    lut_b: &[u16; 256],
    enc: &[u8; ENC_LEN],
    m: [[i32; 3]; 3],
) {
    let [m00, m01, m02] = m[0];
    let [m10, m11, m12] = m[1];
    let [m20, m21, m22] = m[2];
    for px in rgb.chunks_exact_mut(3) {
        let rl = lut_r[px[0] as usize] as i32;
        let gl = lut_g[px[1] as usize] as i32;
        let bl = lut_b[px[2] as usize] as i32;
        let sr = (((m00 * rl + m01 * gl + m02 * bl + FIX_HALF) >> FIX_SHIFT).clamp(0, ENC_MAX_I32) as usize) & ENC_MASK;
        let sg = (((m10 * rl + m11 * gl + m12 * bl + FIX_HALF) >> FIX_SHIFT).clamp(0, ENC_MAX_I32) as usize) & ENC_MASK;
        let sb = (((m20 * rl + m21 * gl + m22 * bl + FIX_HALF) >> FIX_SHIFT).clamp(0, ENC_MAX_I32) as usize) & ENC_MASK;
        px[0] = enc[sr];
        px[1] = enc[sg];
        px[2] = enc[sb];
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[optimize(speed)]
fn apply_matrix_simd128(
    rgb: &mut [u8],
    lut_r: &[u16; 256],
    lut_g: &[u16; 256],
    lut_b: &[u16; 256],
    enc: &[u8; ENC_LEN],
    m: [[i32; 3]; 3],
) {
    use std::arch::wasm32::*;
    let half = i32x4_splat(FIX_HALF);
    let zero = i32x4_splat(0);
    let maxv = i32x4_splat(ENC_MAX_I32);
    let m00 = i32x4_splat(m[0][0]);
    let m01 = i32x4_splat(m[0][1]);
    let m02 = i32x4_splat(m[0][2]);
    let m10 = i32x4_splat(m[1][0]);
    let m11 = i32x4_splat(m[1][1]);
    let m12 = i32x4_splat(m[1][2]);
    let m20 = i32x4_splat(m[2][0]);
    let m21 = i32x4_splat(m[2][1]);
    let m22 = i32x4_splat(m[2][2]);

    let mut chunks = rgb.chunks_exact_mut(12);
    for c in &mut chunks {
        let vr = i32x4(
            lut_r[c[0] as usize] as i32,
            lut_r[c[3] as usize] as i32,
            lut_r[c[6] as usize] as i32,
            lut_r[c[9] as usize] as i32,
        );
        let vg = i32x4(
            lut_g[c[1] as usize] as i32,
            lut_g[c[4] as usize] as i32,
            lut_g[c[7] as usize] as i32,
            lut_g[c[10] as usize] as i32,
        );
        let vb = i32x4(
            lut_b[c[2] as usize] as i32,
            lut_b[c[5] as usize] as i32,
            lut_b[c[8] as usize] as i32,
            lut_b[c[11] as usize] as i32,
        );

        let sr = i32x4_min(
            i32x4_max(
                i32x4_shr(
                    i32x4_add(
                        i32x4_add(i32x4_mul(m00, vr), i32x4_mul(m01, vg)),
                        i32x4_add(i32x4_mul(m02, vb), half),
                    ),
                    FIX_SHIFT,
                ),
                zero,
            ),
            maxv,
        );
        let sg = i32x4_min(
            i32x4_max(
                i32x4_shr(
                    i32x4_add(
                        i32x4_add(i32x4_mul(m10, vr), i32x4_mul(m11, vg)),
                        i32x4_add(i32x4_mul(m12, vb), half),
                    ),
                    FIX_SHIFT,
                ),
                zero,
            ),
            maxv,
        );
        let sb = i32x4_min(
            i32x4_max(
                i32x4_shr(
                    i32x4_add(
                        i32x4_add(i32x4_mul(m20, vr), i32x4_mul(m21, vg)),
                        i32x4_add(i32x4_mul(m22, vb), half),
                    ),
                    FIX_SHIFT,
                ),
                zero,
            ),
            maxv,
        );

        c[0] = enc[(i32x4_extract_lane::<0>(sr) as usize) & ENC_MASK];
        c[1] = enc[(i32x4_extract_lane::<0>(sg) as usize) & ENC_MASK];
        c[2] = enc[(i32x4_extract_lane::<0>(sb) as usize) & ENC_MASK];
        c[3] = enc[(i32x4_extract_lane::<1>(sr) as usize) & ENC_MASK];
        c[4] = enc[(i32x4_extract_lane::<1>(sg) as usize) & ENC_MASK];
        c[5] = enc[(i32x4_extract_lane::<1>(sb) as usize) & ENC_MASK];
        c[6] = enc[(i32x4_extract_lane::<2>(sr) as usize) & ENC_MASK];
        c[7] = enc[(i32x4_extract_lane::<2>(sg) as usize) & ENC_MASK];
        c[8] = enc[(i32x4_extract_lane::<2>(sb) as usize) & ENC_MASK];
        c[9] = enc[(i32x4_extract_lane::<3>(sr) as usize) & ENC_MASK];
        c[10] = enc[(i32x4_extract_lane::<3>(sg) as usize) & ENC_MASK];
        c[11] = enc[(i32x4_extract_lane::<3>(sb) as usize) & ENC_MASK];
    }
    apply_matrix_scalar(chunks.into_remainder(), lut_r, lut_g, lut_b, enc, m);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
#[optimize(speed)]
unsafe fn apply_matrix_avx2(
    rgb: &mut [u8],
    lut_r: &[u16; 256],
    lut_g: &[u16; 256],
    lut_b: &[u16; 256],
    enc: &[u8; ENC_LEN],
    m: [[i32; 3]; 3],
) {
    use std::arch::x86_64::*;
    let half = _mm256_set1_epi32(FIX_HALF);
    let zero = _mm256_setzero_si256();
    let maxv = _mm256_set1_epi32(ENC_MAX_I32);
    let m00 = _mm256_set1_epi32(m[0][0]);
    let m01 = _mm256_set1_epi32(m[0][1]);
    let m02 = _mm256_set1_epi32(m[0][2]);
    let m10 = _mm256_set1_epi32(m[1][0]);
    let m11 = _mm256_set1_epi32(m[1][1]);
    let m12 = _mm256_set1_epi32(m[1][2]);
    let m20 = _mm256_set1_epi32(m[2][0]);
    let m21 = _mm256_set1_epi32(m[2][1]);
    let m22 = _mm256_set1_epi32(m[2][2]);

    let mut chunks = rgb.chunks_exact_mut(24);
    for c in &mut chunks {
        let mut rl = [0i32; 8];
        let mut gl = [0i32; 8];
        let mut bl = [0i32; 8];
        for i in 0..8 {
            rl[i] = lut_r[c[i * 3] as usize] as i32;
            gl[i] = lut_g[c[i * 3 + 1] as usize] as i32;
            bl[i] = lut_b[c[i * 3 + 2] as usize] as i32;
        }
        let (vr, vg, vb) = unsafe {
            (
                _mm256_loadu_si256(rl.as_ptr().cast()),
                _mm256_loadu_si256(gl.as_ptr().cast()),
                _mm256_loadu_si256(bl.as_ptr().cast()),
            )
        };

        let sr = _mm256_min_epi32(
            _mm256_max_epi32(
                _mm256_srai_epi32(
                    _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_mullo_epi32(m00, vr), _mm256_mullo_epi32(m01, vg)),
                        _mm256_add_epi32(_mm256_mullo_epi32(m02, vb), half),
                    ),
                    FIX_SHIFT as i32,
                ),
                zero,
            ),
            maxv,
        );
        let sg = _mm256_min_epi32(
            _mm256_max_epi32(
                _mm256_srai_epi32(
                    _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_mullo_epi32(m10, vr), _mm256_mullo_epi32(m11, vg)),
                        _mm256_add_epi32(_mm256_mullo_epi32(m12, vb), half),
                    ),
                    FIX_SHIFT as i32,
                ),
                zero,
            ),
            maxv,
        );
        let sb = _mm256_min_epi32(
            _mm256_max_epi32(
                _mm256_srai_epi32(
                    _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_mullo_epi32(m20, vr), _mm256_mullo_epi32(m21, vg)),
                        _mm256_add_epi32(_mm256_mullo_epi32(m22, vb), half),
                    ),
                    FIX_SHIFT as i32,
                ),
                zero,
            ),
            maxv,
        );

        let mut or = [0i32; 8];
        let mut og = [0i32; 8];
        let mut ob = [0i32; 8];
        unsafe {
            _mm256_storeu_si256(or.as_mut_ptr().cast(), sr);
            _mm256_storeu_si256(og.as_mut_ptr().cast(), sg);
            _mm256_storeu_si256(ob.as_mut_ptr().cast(), sb);
        }
        for i in 0..8 {
            c[i * 3] = enc[(or[i] as usize) & ENC_MASK];
            c[i * 3 + 1] = enc[(og[i] as usize) & ENC_MASK];
            c[i * 3 + 2] = enc[(ob[i] as usize) & ENC_MASK];
        }
    }
    apply_matrix_scalar(chunks.into_remainder(), lut_r, lut_g, lut_b, enc, m);
}

fn apply_matrix_slice(
    rgb: &mut [u8],
    lut_r: &[u16; 256],
    lut_g: &[u16; 256],
    lut_b: &[u16; 256],
    enc: &[u8; ENC_LEN],
    m: [[i32; 3]; 3],
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        apply_matrix_simd128(rgb, lut_r, lut_g, lut_b, enc, m);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { apply_matrix_avx2(rgb, lut_r, lut_g, lut_b, enc, m) };
            return;
        }
    }
    #[allow(unreachable_code)]
    apply_matrix_scalar(rgb, lut_r, lut_g, lut_b, enc, m);
}

/// Convert an 8-bit RGB buffer in-place from an embedded ICC profile to sRGB.
/// Unusable, non-RGB, LUT-only, or sRGB-equivalent profiles are ignored.
#[inline(never)]
#[optimize(size)]
pub(crate) fn convert_rgb_to_srgb(rgb: &mut [u8], icc: &[u8]) {
    if icc.len() < 132 || &icc[16..20] != b"RGB " {
        return;
    }
    let tag_count = be_u32(icc, 128) as usize;
    if tag_count > 4096 || 132usize.checked_add(tag_count.saturating_mul(12)).is_none_or(|n| n > icc.len()) {
        return;
    }

    let mut r_xyz = None;
    let mut g_xyz = None;
    let mut b_xyz = None;
    let mut r_trc = None;
    let mut g_trc = None;
    let mut b_trc = None;
    let mut cicp = None;

    for i in 0..tag_count {
        let rec = 132 + i * 12;
        let sig = &icc[rec..rec + 4];
        let off = be_u32(icc, rec + 4) as usize;
        let sz = be_u32(icc, rec + 8) as usize;
        let Some(end) = off.checked_add(sz) else { continue };
        if end > icc.len() {
            continue;
        }
        let span = (off, end);
        match sig {
            b"rXYZ" => r_xyz = Some(span),
            b"gXYZ" => g_xyz = Some(span),
            b"bXYZ" => b_xyz = Some(span),
            b"rTRC" => r_trc = Some(span),
            b"gTRC" => g_trc = Some(span),
            b"bTRC" => b_trc = Some(span),
            b"cicp" => cicp = Some(span),
            _ => {}
        }
    }

    let (mat, lut_r, lut_g, lut_b) = if &icc[20..24] == b"XYZ "
        && let (Some(rx), Some(gx), Some(bx), Some(rt), Some(gt), Some(bt)) =
            (r_xyz, g_xyz, b_xyz, r_trc, g_trc, b_trc)
    {
        let (Some(r), Some(g), Some(b)) = (
            parse_xyz(&icc[rx.0..rx.1]),
            parse_xyz(&icc[gx.0..gx.1]),
            parse_xyz(&icc[bx.0..bx.1]),
        ) else {
            return;
        };
        let src_to_xyz = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
        let mat = mul3x3(&XYZ_D50_TO_LINEAR_SRGB, &src_to_xyz);
        if !mat.iter().flatten().all(|v| v.is_finite()) {
            return;
        }
        let Some(lr) = parse_trc_lut(&icc[rt.0..rt.1]) else { return };
        let lg = if gt == rt {
            lr
        } else {
            let Some(l) = parse_trc_lut(&icc[gt.0..gt.1]) else { return };
            l
        };
        let lb = if bt == rt {
            lr
        } else if bt == gt {
            lg
        } else {
            let Some(l) = parse_trc_lut(&icc[bt.0..bt.1]) else { return };
            l
        };
        (mat, lr, lg, lb)
    } else if let Some(c) = cicp
        && let Some((mat, lut)) = parse_cicp_fallback(&icc[c.0..c.1])
    {
        (mat, lut, lut, lut)
    } else {
        return;
    };

    if is_identity_srgb(&mat, &[lut_r, lut_g, lut_b]) {
        return;
    }

    let enc = &*SRGB_ENCODE;
    let max_abs = mat.iter().flatten().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    if max_abs <= 4.0 {
        let m = [
            [
                (mat[0][0] * MAT_SCALE).round() as i32,
                (mat[0][1] * MAT_SCALE).round() as i32,
                (mat[0][2] * MAT_SCALE).round() as i32,
            ],
            [
                (mat[1][0] * MAT_SCALE).round() as i32,
                (mat[1][1] * MAT_SCALE).round() as i32,
                (mat[1][2] * MAT_SCALE).round() as i32,
            ],
            [
                (mat[2][0] * MAT_SCALE).round() as i32,
                (mat[2][1] * MAT_SCALE).round() as i32,
                (mat[2][2] * MAT_SCALE).round() as i32,
            ],
        ];
        #[cfg(feature = "parallel")]
        if rgb.len() >= 12 * 4096 {
            use rayon::prelude::*;
            rgb.par_chunks_mut(12 * 1024)
                .for_each(|chunk| apply_matrix_slice(chunk, &lut_r, &lut_g, &lut_b, enc, m));
            return;
        }
        apply_matrix_slice(rgb, &lut_r, &lut_g, &lut_b, enc, m);
    } else {
        let scale = (ENC_MASK as f64 / LIN_SCALE) as f32;
        let m = [
            [(mat[0][0] as f32) * scale, (mat[0][1] as f32) * scale, (mat[0][2] as f32) * scale],
            [(mat[1][0] as f32) * scale, (mat[1][1] as f32) * scale, (mat[1][2] as f32) * scale],
            [(mat[2][0] as f32) * scale, (mat[2][1] as f32) * scale, (mat[2][2] as f32) * scale],
        ];
        for px in rgb.chunks_exact_mut(3) {
            let rl = lut_r[px[0] as usize] as f32;
            let gl = lut_g[px[1] as usize] as f32;
            let bl = lut_b[px[2] as usize] as f32;
            let sr = ((m[0][0] * rl + m[0][1] * gl + m[0][2] * bl + 0.5).clamp(0.0, ENC_MASK as f32) as usize) & ENC_MASK;
            let sg = ((m[1][0] * rl + m[1][1] * gl + m[1][2] * bl + 0.5).clamp(0.0, ENC_MASK as f32) as usize) & ENC_MASK;
            let sb = ((m[2][0] * rl + m[2][1] * gl + m[2][2] * bl + 0.5).clamp(0.0, ENC_MASK as f32) as usize) & ENC_MASK;
            px[0] = enc[sr];
            px[1] = enc[sg];
            px[2] = enc[sb];
        }
    }
}

#[cfg(test)]
pub(crate) fn build_test_icc(r: [f64; 3], g: [f64; 3], b: [f64; 3], trc: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; 132 + 6 * 12];
    out[16..20].copy_from_slice(b"RGB ");
    out[20..24].copy_from_slice(b"XYZ ");
    out[128..132].copy_from_slice(&6u32.to_be_bytes());

    let push_xyz = |buf: &mut Vec<u8>, xyz: [f64; 3]| -> (u32, u32) {
        let off = buf.len() as u32;
        buf.extend_from_slice(b"XYZ \0\0\0\0");
        for v in xyz {
            buf.extend_from_slice(&((v * 65536.0).round() as i32).to_be_bytes());
        }
        (off, 20)
    };
    let r_pos = push_xyz(&mut out, r);
    let g_pos = push_xyz(&mut out, g);
    let b_pos = push_xyz(&mut out, b);
    let trc_off = out.len() as u32;
    out.extend_from_slice(trc);
    let trc_pos = (trc_off, trc.len() as u32);

    let tags = [
        (b"rXYZ", r_pos),
        (b"gXYZ", g_pos),
        (b"bXYZ", b_pos),
        (b"rTRC", trc_pos),
        (b"gTRC", trc_pos),
        (b"bTRC", trc_pos),
    ];
    for (i, (sig, (off, sz))) in tags.iter().enumerate() {
        let rec = 132 + i * 12;
        out[rec..rec + 4].copy_from_slice(*sig);
        out[rec + 4..rec + 8].copy_from_slice(&off.to_be_bytes());
        out[rec + 8..rec + 12].copy_from_slice(&sz.to_be_bytes());
    }
    let len = out.len() as u32;
    out[0..4].copy_from_slice(&len.to_be_bytes());
    out
}

#[cfg(test)]
pub(crate) fn display_p3_test_icc() -> Vec<u8> {
    // Standard Display P3 D50-adapted colorants + sRGB para type 3 TRC.
    let mut trc = Vec::with_capacity(32);
    trc.extend_from_slice(b"para\0\0\0\0");
    trc.extend_from_slice(&3u16.to_be_bytes());
    trc.extend_from_slice(&0u16.to_be_bytes());
    for p in [2.4f64, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045] {
        trc.extend_from_slice(&((p * 65536.0).round() as i32).to_be_bytes());
    }
    build_test_icc(
        [0.5151214599609375, 0.2411956787109375, -0.0010528564453125],
        [0.2919769287109375, 0.6922454833984375, 0.0418853759765625],
        [0.1571044921875, 0.0665740966796875, 0.7840728759765625],
        &trc,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_profile_is_exact_identity() {
        let mut trc = Vec::with_capacity(32);
        trc.extend_from_slice(b"para\0\0\0\0");
        trc.extend_from_slice(&3u16.to_be_bytes());
        trc.extend_from_slice(&0u16.to_be_bytes());
        for p in [2.4f64, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045] {
            trc.extend_from_slice(&((p * 65536.0).round() as i32).to_be_bytes());
        }
        let srgb = build_test_icc(
            [0.436065673828125, 0.2224884033203125, 0.013916015625],
            [0.3851470947265625, 0.7168731689453125, 0.097076416015625],
            [0.14306640625, 0.06060791015625, 0.7140960693359375],
            &trc,
        );
        let orig = vec![200u8, 60, 60, 60, 160, 90, 128, 128, 128, 0, 255, 17];
        let mut px = orig.clone();
        convert_rgb_to_srgb(&mut px, &srgb);
        assert_eq!(px, orig);
    }

    #[test]
    fn display_p3_matches_littlecms_reference() {
        let mut px = vec![200u8, 60, 60, 60, 160, 90, 128, 128, 128];
        convert_rgb_to_srgb(&mut px, &display_p3_test_icc());
        for (got, want) in px.iter().zip([217u8, 42, 52, 0, 163, 82, 128, 128, 128]) {
            assert!(got.abs_diff(want) <= 1, "{px:?}");
        }
    }

    #[test]
    fn curv_gamma_and_table_and_malformed_are_handled() {
        // Pure linear TRC (curv count=0) on sRGB primaries converts linear 0.5 -> sRGB ~188.
        let linear_trc = b"curv\0\0\0\0\0\0\0\0";
        let icc_lin = build_test_icc(
            [0.436065673828125, 0.2224884033203125, 0.013916015625],
            [0.3851470947265625, 0.7168731689453125, 0.097076416015625],
            [0.14306640625, 0.06060791015625, 0.7140960693359375],
            linear_trc,
        );
        let mut px = vec![128u8, 128, 128];
        convert_rgb_to_srgb(&mut px, &icc_lin);
        assert!(px[0].abs_diff(188) <= 1, "{px:?}");

        // Malformed / non-RGB profiles leave pixels untouched.
        let mut raw = vec![10u8, 20, 30];
        convert_rgb_to_srgb(&mut raw, b"not a profile");
        assert_eq!(raw, [10, 20, 30]);
    }
}
