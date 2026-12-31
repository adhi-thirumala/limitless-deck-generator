//! Image -> complete deck, or an explicit refusal.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::{Arc, LazyLock, OnceLock};

#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::export::{self, DeckLine};
use crate::imageops::{self, DecodeError, Img, Plan, RgbImg};
use crate::index::{CANON_H, CANON_W, DESC_LEN, Degrader, Index, Visible};
use crate::layout::{self, Canvas, Layout, Profile};

mod grid_badge;

const BADGES: [&[u8]; 20] = [
    include_bytes!("../assets/badges/1.png"), include_bytes!("../assets/badges/2.png"),
    include_bytes!("../assets/badges/3.png"), include_bytes!("../assets/badges/4.png"),
    include_bytes!("../assets/badges/5.png"), include_bytes!("../assets/badges/6.png"),
    include_bytes!("../assets/badges/7.png"), include_bytes!("../assets/badges/8.png"),
    include_bytes!("../assets/badges/9.png"), include_bytes!("../assets/badges/10.png"),
    include_bytes!("../assets/badges/11.png"), include_bytes!("../assets/badges/12.png"),
    include_bytes!("../assets/badges/13.png"), include_bytes!("../assets/badges/14.png"),
    include_bytes!("../assets/badges/15.png"), include_bytes!("../assets/badges/16.png"),
    include_bytes!("../assets/badges/17.png"), include_bytes!("../assets/badges/18.png"),
    include_bytes!("../assets/badges/19.png"), include_bytes!("../assets/badges/20.png"),
];

/// Largest accepted input dimension; ImgGen exports are 1280x720.
const MAX_DIMENSION: u32 = 4096;
const SHORTLIST: usize = 32;
const BLOCK: usize = 1024;

/// Acceptance thresholds, calibrated on ImgGen renders (see `decktools evaluate`).
/// Card errors are luma/chroma RMS on a 0..255 scale; quantity errors are RGB RMS.
#[derive(Clone, Debug, Serialize)]
pub struct Thresholds {
    pub layout_max_mismatch: f64,
    pub layout_min_margin: f64,
    pub card_max_rms: f32,
    /// Absolute limit when the input tile has fewer pixels than the canonical
    /// size (e.g. 680 px wide previews); blur raises the error of correct matches.
    pub card_max_rms_low_res: f32,
    /// Required ratio between the best differently named candidate and the best match.
    pub card_min_ratio: f32,
    pub qty_max_rms: f32,
    pub qty_min_ratio: f32,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            layout_max_mismatch: 0.05,
            layout_min_margin: 0.003,
            card_max_rms: 11.0,
            card_max_rms_low_res: 15.0,
            card_min_ratio: 1.5,
            qty_max_rms: 25.0,
            qty_min_ratio: 1.5,
        }
    }
}

/// How far the closest match can be trusted.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Verdict {
    Certain,
    /// Good enough on its own, but the runner-up is about as good.
    Ambiguous,
    Unreadable,
}

fn judge(best: f32, runner_up: Option<f32>, max_rms: f32, min_ratio: f32) -> Verdict {
    if best > max_rms {
        Verdict::Unreadable
    } else if runner_up.is_some_and(|r| r < best * min_ratio) {
        Verdict::Ambiguous
    } else {
        Verdict::Certain
    }
}

impl Thresholds {
    fn card(&self, best: f32, competitor: Option<f32>, low_res: bool) -> Verdict {
        let max_rms = if low_res { self.card_max_rms_low_res } else { self.card_max_rms };
        judge(best, competitor, max_rms, self.card_min_ratio)
    }

    fn quantity(&self, best: f32, runner_up: f32) -> Verdict {
        judge(best, Some(runner_up), self.qty_max_rms, self.qty_min_ratio)
    }

    /// Reason and refusal for a fitted layout that cannot be read.
    fn layout_problem(&self, layout: &Layout) -> Option<(&'static str, Refusal)> {
        let Layout::Export(fit) = layout else { return None };
        if fit.mismatch > self.layout_max_mismatch || fit.empty_tiles > 0 {
            Some(("layout_not_recognized", Refusal::NotADeck))
        } else if fit.runner_up - fit.mismatch < self.layout_min_margin {
            Some(("layout_ambiguous", Refusal::NotADeck))
        } else if fit.profile.truncated {
            Some(("layout_truncated", Refusal::TooManyCards))
        } else {
            None
        }
    }
}

/// A deck image with every remaining choice spelled out, or why there is none.
/// Serializes to the types of the same names in `extension/lib/deck.ts`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum DeckRead {
    Deck { tiles: Vec<Tile> },
    Refused { reason: Refusal },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Refusal {
    BadImage,
    NotADeck,
    TooManyCards,
    UnreadableCard,
    UnreadableQuantity,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Tile {
    pub rect: Rect,
    /// Closest match first; a single option is certain.
    pub options: Vec<Line>,
}

/// Tile rectangle normalized to a 1280x720 coordinate space, regardless of aspect ratio.
/// Tiles clipped by the image edge extend past it, so positions can be negative.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Line {
    pub qty: u32,
    pub card: Card,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Card {
    pub set: String,
    pub number: String,
    pub name: String,
    pub category: String,
}

#[derive(Debug)]
pub enum InputError {
    Decode(String),
    TooLarge(u32, u32),
}

impl std::fmt::Display for InputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InputError::Decode(e) => write!(f, "cannot decode image: {e}"),
            InputError::TooLarge(w, h) => write!(f, "image {w}x{h} exceeds {MAX_DIMENSION}px"),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Candidate {
    pub set: String,
    pub number: String,
    pub name: String,
    #[serde(skip)]
    pub category: String,
    pub lang: String,
    pub rms: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct TileResult {
    pub qty: u32,
    pub set: String,
    pub number: String,
    pub name: String,
    pub category: String,
    pub lang: String,
    pub card_rms: f32,
    /// Best differently named candidate evaluated (always exact when ambiguous).
    pub competitor: Option<Candidate>,
    pub qty_rms: f32,
    pub qty_runner_up_rms: f32,
    #[serde(skip)]
    qty_runner_up: u32,
    #[serde(skip)]
    card_verdict: Verdict,
    #[serde(skip)]
    qty_verdict: Verdict,
}

impl TileResult {
    /// Why this tile keeps the deck from being recognized outright.
    fn problem(&self, i: usize) -> Option<String> {
        let best = format!("{} {} {}", self.name, self.set, self.number);
        match (self.card_verdict, &self.competitor) {
            (Verdict::Unreadable, _) => {
                return Some(format!("card_ambiguous: tile {i}: best match {best} rms {:.1}", self.card_rms));
            }
            (Verdict::Ambiguous, Some(c)) => {
                return Some(format!(
                    "card_ambiguous: tile {i}: {best} ({:.1}) vs {} {} {} ({:.1})",
                    self.card_rms, c.name, c.set, c.number, c.rms
                ));
            }
            _ => {}
        }
        (self.qty_verdict != Verdict::Certain).then(|| {
            format!(
                "quantity_unreadable: tile {i}: best {} ({:.1}), next {} ({:.1})",
                self.qty, self.qty_rms, self.qty_runner_up, self.qty_runner_up_rms
            )
        })
    }

    /// Every reading the scores leave open, closest match first.
    fn options(&self) -> Result<Vec<Line>, Refusal> {
        if self.card_verdict == Verdict::Unreadable {
            return Err(Refusal::UnreadableCard);
        }
        if self.qty_verdict == Verdict::Unreadable {
            return Err(Refusal::UnreadableQuantity);
        }
        let mut cards = vec![Card {
            set: self.set.clone(),
            number: self.number.clone(),
            name: self.name.clone(),
            category: self.category.clone(),
        }];
        if self.card_verdict == Verdict::Ambiguous {
            cards.extend(self.competitor.iter().map(|c| Card {
                set: c.set.clone(),
                number: c.number.clone(),
                name: c.name.clone(),
                category: c.category.clone(),
            }));
        }
        let mut quantities = vec![self.qty];
        if self.qty_verdict == Verdict::Ambiguous {
            quantities.push(self.qty_runner_up);
        }
        Ok(cards
            .into_iter()
            .flat_map(|card| quantities.iter().map(move |&qty| Line { qty, card: card.clone() }))
            .collect())
    }
}

#[derive(Debug, Serialize)]
pub struct Recognition {
    pub outcome: &'static str, // "recognized" | "unreadable"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub layout: Option<&'static str>,
    pub layout_mismatch: f64,
    pub layout_runner_up: f64,
    pub tiles: Vec<TileResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

/// Packed opaque pixels of all 20 badge templates for SIMD + early-exit ranking.
#[derive(Clone)]
struct PackedBadges {
    /// Opaque pixel indices sorted by descending inter-badge variance so digit
    /// pixels diverge first and lossless branch-and-bound aborts early.
    opaque_idx: Vec<u32>,
    /// Flat pixel indices inside the tight `bbox` matching `opaque_idx`.
    opaque_box_idx: Vec<u16>,
    /// Tight opaque bounding box `(x0, y0, bw, bh)` within `(w, h)`.
    bbox: (usize, usize, usize, usize),
    stride: usize,
    rgb: Vec<f32>,
    denom: f32,
}

impl PackedBadges {
    #[inline(never)]
    #[optimize(size)]
    fn pack(w: usize, h: usize, mut opaque_idx: Vec<u32>, planes: &[&[f32]], ch: usize) -> Self {
        let n_templates = planes.len();
        // Order pixels by descending RGB variance across the 20 templates so
        // non-matching quantities exceed the runner-up cutoff in the first block.
        let inv_n = 1.0f32 / n_templates as f32;
        let mut scored: Vec<(f32, u32)> = opaque_idx
            .drain(..)
            .map(|idx| {
                let off = idx as usize * ch;
                let (mut mr, mut mg, mut mb) = (0.0f32, 0.0f32, 0.0f32);
                for px in planes {
                    mr += px[off];
                    mg += px[off + 1];
                    mb += px[off + 2];
                }
                mr *= inv_n;
                mg *= inv_n;
                mb *= inv_n;
                let mut var = 0.0f32;
                for px in planes {
                    let dr = px[off] - mr;
                    let dg = px[off + 1] - mg;
                    let db = px[off + 2] - mb;
                    var += dr * dr + dg * dg + db * db;
                }
                (var, idx)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let opaque_idx: Vec<u32> = scored.into_iter().map(|(_, idx)| idx).collect();

        let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0usize, 0usize);
        for &idx in &opaque_idx {
            let x = idx as usize % w;
            let y = idx as usize / w;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        let bbox = if opaque_idx.is_empty() {
            (0, 0, 0, 0)
        } else {
            (min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)
        };
        let opaque_box_idx: Vec<u16> = opaque_idx
            .iter()
            .map(|&idx| ((idx as usize / w - bbox.1) * bbox.2 + (idx as usize % w - bbox.0)) as u16)
            .collect();

        let vals = opaque_idx.len() * 3;
        let stride = vals.next_multiple_of(4);
        let mut rgb = vec![0.0f32; n_templates * stride];
        for (q, px) in planes.iter().enumerate() {
            let dst = &mut rgb[q * stride..q * stride + vals];
            for (k, &idx) in opaque_idx.iter().enumerate() {
                let s = idx as usize * ch;
                dst[k * 3] = px[s];
                dst[k * 3 + 1] = px[s + 1];
                dst[k * 3 + 2] = px[s + 2];
            }
        }
        Self { opaque_idx, opaque_box_idx, bbox, stride, rgb, denom: vals as f32 }
    }

    #[optimize(size)]
    fn from_rgba(w: usize, h: usize, templates: &[Img], opaque: &[bool]) -> Self {
        let opaque_idx: Vec<u32> = opaque.iter().enumerate().filter_map(|(i, &o)| o.then_some(i as u32)).collect();
        let planes: Vec<&[f32]> = templates.iter().map(|t| t.px.as_slice()).collect();
        Self::pack(w, h, opaque_idx, &planes, 4)
    }

    /// Squared L2 distance over `obs` and `tmpl` (length divisible by 4), aborting
    /// as soon as the partial sum reaches or exceeds `cutoff`.
    #[inline]
    fn ssd_bounded(obs: &[f32], tmpl: &[f32], cutoff: f32) -> f32 {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return Self::ssd_bounded_simd128(obs, tmpl, cutoff);
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { Self::ssd_bounded_avx2(obs, tmpl, cutoff) };
            }
        }
        #[allow(unreachable_code)]
        Self::ssd_bounded_scalar(obs, tmpl, cutoff)
    }

    #[inline]
    fn ssd_bounded_scalar(obs: &[f32], tmpl: &[f32], cutoff: f32) -> f32 {
        let mut total = 0.0f32;
        let obs_blocks = obs.chunks(64);
        let tmpl_blocks = tmpl.chunks(64);
        for (ob, tb) in obs_blocks.zip(tmpl_blocks) {
            let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for (a, b) in ob.as_chunks::<4>().0.iter().zip(tb.as_chunks::<4>().0) {
                let d0 = a[0] - b[0];
                let d1 = a[1] - b[1];
                let d2 = a[2] - b[2];
                let d3 = a[3] - b[3];
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
            }
            total += (s0 + s1) + (s2 + s3);
            if total >= cutoff {
                return total;
            }
        }
        total
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    fn ssd_bounded_simd128(obs: &[f32], tmpl: &[f32], cutoff: f32) -> f32 {
        use std::arch::wasm32::*;
        let n = obs.len();
        let op = obs.as_ptr();
        let tp = tmpl.as_ptr();
        let mut i = 0usize;
        let mut total = 0.0f32;
        while i < n {
            let end = (i + 64).min(n);
            let mut acc0 = f32x4_splat(0.0);
            let mut acc1 = f32x4_splat(0.0);
            while i + 8 <= end {
                let a0 = unsafe { v128_load(op.add(i).cast()) };
                let b0 = unsafe { v128_load(tp.add(i).cast()) };
                let d0 = f32x4_sub(a0, b0);
                acc0 = f32x4_add(acc0, f32x4_mul(d0, d0));

                let a1 = unsafe { v128_load(op.add(i + 4).cast()) };
                let b1 = unsafe { v128_load(tp.add(i + 4).cast()) };
                let d1 = f32x4_sub(a1, b1);
                acc1 = f32x4_add(acc1, f32x4_mul(d1, d1));
                i += 8;
            }
            if i + 4 <= end {
                let a0 = unsafe { v128_load(op.add(i).cast()) };
                let b0 = unsafe { v128_load(tp.add(i).cast()) };
                let d0 = f32x4_sub(a0, b0);
                acc0 = f32x4_add(acc0, f32x4_mul(d0, d0));
                i += 4;
            }
            let sum4 = f32x4_add(acc0, acc1);
            total += (f32x4_extract_lane::<0>(sum4) + f32x4_extract_lane::<1>(sum4))
                + (f32x4_extract_lane::<2>(sum4) + f32x4_extract_lane::<3>(sum4));
            if total >= cutoff {
                return total;
            }
        }
        total
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn ssd_bounded_avx2(obs: &[f32], tmpl: &[f32], cutoff: f32) -> f32 {
        use std::arch::x86_64::*;
        let n = obs.len();
        let op = obs.as_ptr();
        let tp = tmpl.as_ptr();
        let mut i = 0usize;
        let mut total = 0.0f32;
        while i < n {
            let end = (i + 64).min(n);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            while i + 16 <= end {
                let a0 = unsafe { _mm256_loadu_ps(op.add(i)) };
                let b0 = unsafe { _mm256_loadu_ps(tp.add(i)) };
                let d0 = _mm256_sub_ps(a0, b0);
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(d0, d0));

                let a1 = unsafe { _mm256_loadu_ps(op.add(i + 8)) };
                let b1 = unsafe { _mm256_loadu_ps(tp.add(i + 8)) };
                let d1 = _mm256_sub_ps(a1, b1);
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(d1, d1));
                i += 16;
            }
            while i + 8 <= end {
                let a0 = unsafe { _mm256_loadu_ps(op.add(i)) };
                let b0 = unsafe { _mm256_loadu_ps(tp.add(i)) };
                let d0 = _mm256_sub_ps(a0, b0);
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(d0, d0));
                i += 8;
            }
            let sum8 = _mm256_add_ps(acc0, acc1);
            let hi = _mm256_extractf128_ps::<1>(sum8);
            let lo = _mm256_castps256_ps128(sum8);
            let sum4 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(sum4);
            let sums = _mm_add_ps(sum4, shuf);
            let shuf2 = _mm_movehl_ps(shuf, sums);
            total += _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
            while i < end {
                let d = unsafe { *op.add(i) - *tp.add(i) };
                total += d * d;
                i += 1;
            }
            if total >= cutoff {
                return total;
            }
        }
        total
    }

    /// Update running global `(best, second)` squared-error sums across shifts
    /// using lossless early-exit. When `need_local_best` is true, returns the
    /// exact minimum squared error at this shift (for axis shift selection).
    pub(crate) fn score_packed(
        &self,
        obs: &[f32],
        best: &mut (u32, f32),
        second: &mut (u32, f32),
        need_local_best: bool,
    ) -> f32 {
        let mut local_best = f32::INFINITY;
        // Evaluate the current best quantity first so `local_best` tightens
        // immediately on subsequent shifts and aborts the remaining 19 early.
        let hint = if best.0 > 0 { (best.0 - 1) as usize } else { 0 };
        let mut eval = |q: usize| {
            let cutoff = if need_local_best { second.1.max(local_best) } else { second.1 };
            let tmpl = &self.rgb[q * self.stride..(q + 1) * self.stride];
            let sum = Self::ssd_bounded(obs, tmpl, cutoff);
            if sum < local_best {
                local_best = sum;
            }
            if sum < second.1 {
                let qty = q as u32 + 1;
                if sum < best.1 {
                    if qty != best.0 {
                        *second = *best;
                    }
                    *best = (qty, sum);
                } else if qty != best.0 {
                    *second = (qty, sum);
                }
            }
        };
        eval(hint);
        for q in 0..BADGES.len() {
            if q != hint {
                eval(q);
            }
        }
        local_best
    }

    /// Top two `(quantity, rms)` matches (best, runner_up).
    fn top2(&self, observed: &Img) -> ((u32, f32), (u32, f32)) {
        // Largest badge is 39x45; gather opaque observed pixels once for contiguous SIMD.
        let mut obs_buf = [0.0f32; 39 * 45 * 3 + 3];
        let obs = &mut obs_buf[..self.stride];
        for (k, &idx) in self.opaque_idx.iter().enumerate() {
            let s = idx as usize * 3;
            obs[k * 3] = observed.px[s];
            obs[k * 3 + 1] = observed.px[s + 1];
            obs[k * 3 + 2] = observed.px[s + 2];
        }
        let mut best = (0u32, f32::INFINITY);
        let mut second = (0u32, f32::INFINITY);
        self.score_packed(obs, &mut best, &mut second, false);
        ((best.0, (best.1 / self.denom).sqrt()), (second.0, (second.1 / self.denom).sqrt()))
    }
}

struct BadgeSet {
    w: usize,
    h: usize,
    /// Per quantity: premultiplied RGBA template (retained for resizing/degradation).
    templates: Vec<Img>,
    /// Pixels fully covered by every template (independent of the card below).
    opaque: Vec<bool>,
    packed: PackedBadges,
}

#[optimize(size)]
fn init_large_badges() -> BadgeSet {
    let templates: Vec<Img> = BADGES
        .iter()
        .map(|bytes| imageops::decode_png_premultiplied_rgba(bytes).expect("embedded badge"))
        .collect();
    let (w, h) = (39, 45);
    debug_assert!(templates.iter().all(|t| (t.w, t.h) == (w, h)));
    let opaque: Vec<bool> = (0..w * h).map(|i| templates.iter().all(|t| t.px[i * 4 + 3] >= 254.0)).collect();
    let packed = PackedBadges::from_rgba(w, h, &templates, &opaque);
    BadgeSet { w, h, templates, opaque, packed }
}

#[optimize(size)]
fn init_small_badges() -> BadgeSet {
    let large = &*LARGE_BADGES;
    let (w, h) = (33, 38);
    let xt = Plan::new(0.0, large.w as f64, w, large.w);
    let yt = Plan::new(0.0, large.h as f64, h, large.h);
    let templates: Vec<Img> = large.templates.iter().map(|t| imageops::resample_with_plans(t, &xt, &yt)).collect();
    let opaque: Vec<bool> = (0..w * h).map(|i| templates.iter().all(|t| t.px[i * 4 + 3] >= 254.0)).collect();
    let packed = PackedBadges::from_rgba(w, h, &templates, &opaque);
    BadgeSet { w, h, templates, opaque, packed }
}

static LARGE_BADGES: LazyLock<BadgeSet> = LazyLock::new(init_large_badges);
static SMALL_BADGES: LazyLock<BadgeSet> = LazyLock::new(init_small_badges);

impl BadgeSet {
    /// Templates as they look after the input was scaled to `lw` x `lh`: blurred
    /// down to that resolution and back. Opaque pixels near the badge edge
    /// now mix with the card below, so the opaque mask is eroded by radius `r`.
    #[optimize(size)]
    fn degraded(&self, lw: usize, lh: usize, r: isize) -> PackedBadges {
        let (w, h) = (self.w as isize, self.h as isize);
        let opaque_idx: Vec<u32> = (0..self.w * self.h)
            .filter(|&i| {
                let (x, y) = ((i % self.w) as isize, (i / self.w) as isize);
                (-r..=r).all(|dy| {
                    (-r..=r).all(|dx| {
                        let (nx, ny) = (x + dx, y + dy);
                        nx >= 0 && ny >= 0 && nx < w && ny < h && self.opaque[(ny * w + nx) as usize]
                    })
                })
            })
            .map(|i| i as u32)
            .collect();
        let px = Plan::round_trip(self.w, lw);
        let py = Plan::round_trip(self.h, lh);
        let mut tmp = vec![0.0f32; self.h * self.w * 3];
        let mut out = vec![0.0f32; self.h * self.w * 3];
        let plane = self.w * self.h * 3;
        let mut degraded_rgb = vec![0.0f32; self.templates.len() * plane];
        for (q, t) in self.templates.iter().enumerate() {
            imageops::resample_rgba_to_rgb_into(t, &px, &py, &mut tmp, &mut out);
            degraded_rgb[q * plane..(q + 1) * plane].copy_from_slice(&out);
        }
        let planes: Vec<&[f32]> = degraded_rgb.chunks_exact(plane).collect();
        PackedBadges::pack(self.w, self.h, opaque_idx, &planes, 3)
    }
}

pub struct Recognizer {
    index: Index,
    descriptors: HashMap<usize, OnceLock<Vec<u8>>>,
    degraded_badges: Option<((usize, usize, usize, isize), Arc<PackedBadges>)>,
    pub thresholds: Thresholds,
}

fn decode(bytes: &[u8]) -> Result<RgbImg, InputError> {
    imageops::decode_rgb_u8(bytes, MAX_DIMENSION).map_err(|e| match e {
        DecodeError::Decode(msg) => InputError::Decode(msg),
        DecodeError::TooLarge(w, h) => InputError::TooLarge(w, h),
    })
}

/// The index and the last deck's descriptor cache outlive individual reads.
pub struct DeckReader {
    recognizer: Option<Recognizer>,
    job: Job,
}

impl Default for DeckReader {
    fn default() -> Self {
        Self::new()
    }
}

pub enum ReadStep {
    More,
    NeedsCards,
    Done(DeckRead),
}

#[derive(Default)]
enum Job {
    #[default]
    Idle,
    Fit(RgbImg),
    Sample(PreparedDeck, Vec<Vec<u8>>),
    Scan(PreparedDeck, Scan),
    Score(PreparedDeck, Candidates, Vec<Tile>),
}

struct PreparedDeck {
    img: RgbImg,
    layout: Layout,
}

impl PreparedDeck {
    fn canvas(&self) -> Canvas<'_> {
        self.layout.canvas(&self.img)
    }

    fn rect(&self, i: usize) -> Rect {
        let b = self.layout.bounds(i);
        let (sx, sy) = match self.layout {
            Layout::Export(_) => (1.0, 1.0),
            Layout::Grid(_) => (layout::CANVAS_W as f64 / self.img.w as f64, layout::CANVAS_H as f64 / self.img.h as f64),
        };
        Rect {
            x: (b.x * sx).round() as i32,
            y: (b.y * sy).round() as i32,
            w: (b.w * sx).round() as i32,
            h: (b.h * sy).round() as i32,
        }
    }
}

impl DeckReader {
    pub const fn new() -> Self {
        Self { recognizer: None, job: Job::Idle }
    }

    /// Start a new read, replacing any unfinished image before decoding this one.
    pub fn read(&mut self, bytes: &[u8]) -> ReadStep {
        self.cancel();
        match decode(bytes) {
            Ok(img) => {
                self.job = Job::Fit(img);
                ReadStep::More
            }
            Err(_) => ReadStep::Done(DeckRead::Refused { reason: Refusal::BadImage }),
        }
    }

    pub fn cancel(&mut self) {
        self.job = Job::Idle;
    }

    /// Resume a checked layout after `NeedsCards`.
    #[optimize(size)]
    pub fn load_cards(&mut self, bytes: Vec<u8>) -> std::io::Result<()> {
        if self.recognizer.is_some() || !matches!(self.job, Job::Sample(..)) {
            return Err(std::io::Error::other("card data was not requested"));
        }
        let pending = std::mem::take(&mut self.job);
        let index = Index::from_bytes(bytes)?;
        if index.is_empty() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "index has no cards"));
        }
        self.recognizer = Some(Recognizer::new(index));
        self.job = pending;
        Ok(())
    }

    /// Advance once after `More` or a successful `load_cards`. The first
    /// unreadable tile decides the refusal, in the same order as the CLI.
    pub fn step(&mut self) -> ReadStep {
        match std::mem::take(&mut self.job) {
            Job::Idle => panic!("expected a pending read"),
            Job::Fit(img) => {
                let thresholds = Thresholds::default();
                let Some(layout) = Layout::detect(&img, thresholds.layout_max_mismatch) else {
                    return ReadStep::Done(DeckRead::Refused { reason: Refusal::NotADeck });
                };
                if let Some((_, reason)) = thresholds.layout_problem(&layout) {
                    return ReadStep::Done(DeckRead::Refused { reason });
                }
                let queries = Vec::with_capacity(layout.len());
                self.job = Job::Sample(PreparedDeck { img, layout }, queries);
                if self.recognizer.is_none() {
                    return ReadStep::NeedsCards;
                }
            }
            Job::Sample(deck, mut queries) => {
                let Some(recognizer) = &self.recognizer else {
                    self.job = Job::Sample(deck, queries);
                    return ReadStep::NeedsCards;
                };
                let canvas = deck.canvas();
                let end = (queries.len() + 5).min(deck.layout.len());
                queries.extend((queries.len()..end).map(|i| query(&canvas, &deck.layout, i)));
                self.job = if end == deck.layout.len() {
                    Job::Scan(deck, Scan::new(&recognizer.index, queries))
                } else {
                    Job::Sample(deck, queries)
                };
            }
            Job::Scan(deck, mut scan) => {
                let recognizer = self.recognizer.as_mut().expect("loaded index");
                self.job = if scan.advance(&recognizer.index, 3) {
                    let candidates = recognizer.prepare(&deck.canvas(), &deck.layout, scan);
                    let tiles = Vec::with_capacity(deck.layout.len());
                    Job::Score(deck, candidates, tiles)
                } else {
                    Job::Scan(deck, scan)
                };
            }
            Job::Score(deck, candidates, mut tiles) => {
                let recognizer = self.recognizer.as_ref().expect("loaded index");
                let i = tiles.len();
                let tile = recognizer.tile(&deck.canvas(), &deck.layout, &candidates, i);
                let options = match tile.options() {
                    Ok(options) => options,
                    Err(reason) => return ReadStep::Done(DeckRead::Refused { reason }),
                };
                tiles.push(Tile { rect: deck.rect(i), options });
                if tiles.len() == deck.layout.len() {
                    return ReadStep::Done(DeckRead::Deck { tiles });
                }
                self.job = Job::Score(deck, candidates, tiles);
            }
        }
        ReadStep::More
    }
}

fn query(canvas: &Canvas, layout: &Layout, i: usize) -> Vec<u8> {
    let b = layout.bounds(i);
    let mut desc = canvas.sample_desc(b.x, b.y, b.w, b.h);
    if let Some(visible) = visible(canvas, layout, i) {
        visible.extend(&mut desc);
    }
    desc
}

fn visible(canvas: &Canvas, layout: &Layout, i: usize) -> Option<Visible> {
    let (w, h) = (canvas.img.w as f64, canvas.img.h as f64);
    Visible::new(layout.bounds(i), w / canvas.sx, h / canvas.sy)
}

/// Fixed-capacity running top-`SHORTLIST` smallest `(distance, ref_idx)` pairs.
/// Ordering by packed `(d, ref_idx)` makes merging associative and commutative,
/// so results are deterministic across yield boundaries and parallel blocks.
#[derive(Clone)]
struct TopK {
    /// Max distance currently in a full heap, or `u32::MAX` until `len == SHORTLIST`.
    worst_d: u32,
    len: usize,
    /// Binary max-heap of `((d as u64) << 32) | (ref_idx as u64)`.
    heap: [u64; SHORTLIST],
}

impl TopK {
    fn new() -> Self {
        Self { worst_d: u32::MAX, len: 0, heap: [0; SHORTLIST] }
    }

    #[inline(always)]
    fn push(&mut self, d: u32, ref_idx: usize) {
        if d <= self.worst_d {
            self.insert(d, ref_idx);
        }
    }

    #[cold]
    #[inline(never)]
    fn insert(&mut self, d: u32, ref_idx: usize) {
        debug_assert!(ref_idx <= u32::MAX as usize);
        let key = ((d as u64) << 32) | (ref_idx as u64);
        if self.len < SHORTLIST {
            let mut i = self.len;
            self.len += 1;
            while i > 0 {
                let p = (i - 1) >> 1;
                if self.heap[p] >= key {
                    break;
                }
                self.heap[i] = self.heap[p];
                i = p;
            }
            self.heap[i] = key;
            if self.len == SHORTLIST {
                self.worst_d = (self.heap[0] >> 32) as u32;
            }
        } else if key < self.heap[0] {
            let mut i = 0;
            loop {
                let left = (i << 1) + 1;
                if left >= SHORTLIST {
                    break;
                }
                let right = left + 1;
                let max_child = if right < SHORTLIST && self.heap[right] > self.heap[left] { right } else { left };
                if key >= self.heap[max_child] {
                    break;
                }
                self.heap[i] = self.heap[max_child];
                i = max_child;
            }
            self.heap[i] = key;
            self.worst_d = (self.heap[0] >> 32) as u32;
        }
    }

    #[cfg(any(feature = "parallel", test))]
    fn merge(&mut self, other: &Self) {
        for &key in &other.heap[..other.len] {
            let d = (key >> 32) as u32;
            if d <= self.worst_d {
                self.insert(d, (key & 0xFFFF_FFFF) as usize);
            }
        }
    }

    fn into_sorted_refs(mut self) -> Vec<usize> {
        let slice = &mut self.heap[..self.len];
        slice.sort_unstable();
        slice.iter().map(|&k| (k & 0xFFFF_FFFF) as usize).collect()
    }
}

/// Compare each reference block with every tile, reading the pooled table
/// once per image. Deterministic tie-breaking on `(distance, ref_idx)`.
struct Scan {
    queries: Vec<Vec<u8>>,
    pooled_exact_q: Vec<Vec<f32>>,
    /// Contiguous pooled query vectors (`queries.len() * plen` bytes).
    pooled_q: Vec<u8>,
    plen: usize,
    next_block: usize,
    top: Vec<TopK>,
}

impl Scan {
    fn new(idx: &Index, queries: Vec<Vec<u8>>) -> Self {
        let plen = idx.mask.pooled_len();
        let pooled_exact_q: Vec<Vec<f32>> = queries.iter().map(|q| idx.mask.pool_exact(q)).collect();
        let mut pooled_q = Vec::with_capacity(queries.len() * plen);
        for v in &pooled_exact_q {
            pooled_q.extend(v.iter().map(|&x| (x + 0.5) as u8));
        }
        let top = vec![TopK::new(); queries.len()];
        Self { queries, pooled_exact_q, pooled_q, plen, next_block: 0, top }
    }

    fn advance(&mut self, idx: &Index, blocks: usize) -> bool {
        let plen = self.plen;
        let n_refs = idx.len();
        let total = n_refs.div_ceil(BLOCK);
        let start = self.next_block;
        let end = (start + blocks).min(total);
        self.next_block = end;
        if start == end || self.top.is_empty() {
            return end == total;
        }
        let pooled = idx.pooled();
        #[cfg(not(feature = "parallel"))]
        {
            let first = start * BLOCK;
            let last = (end * BLOCK).min(n_refs);
            simd_scan::scan_range(&pooled[first * plen..last * plen], first, &self.pooled_q, plen, &mut self.top);
        }
        #[cfg(feature = "parallel")]
        {
            if end - start == 1 {
                let first = start * BLOCK;
                let last = (first + BLOCK).min(n_refs);
                simd_scan::scan_range(&pooled[first * plen..last * plen], first, &self.pooled_q, plen, &mut self.top);
            } else {
                let n_tiles = self.top.len();
                let pooled_q = &self.pooled_q;
                let merged = (start..end)
                    .into_par_iter()
                    .fold(
                        || vec![TopK::new(); n_tiles],
                        |mut acc, b| {
                            let first = b * BLOCK;
                            let last = (first + BLOCK).min(n_refs);
                            simd_scan::scan_range(&pooled[first * plen..last * plen], first, pooled_q, plen, &mut acc);
                            acc
                        },
                    )
                    .reduce(
                        || vec![TopK::new(); n_tiles],
                        |mut a, b| {
                            for (ta, tb) in a.iter_mut().zip(&b) {
                                ta.merge(tb);
                            }
                            a
                        },
                    );
                for (dst, src) in self.top.iter_mut().zip(&merged) {
                    dst.merge(src);
                }
            }
        }
        end == total
    }

    fn shortlists(self) -> (Vec<Vec<u8>>, Vec<Vec<f32>>, Vec<Vec<usize>>) {
        let shortlists = self.top.into_iter().map(TopK::into_sorted_refs).collect();
        (self.queries, self.pooled_exact_q, shortlists)
    }
}

mod simd_scan {
    use super::TopK;

    /// Production pooled vector length (`80` unmasked cells x 3 channels).
    const PLEN_FAST: usize = 240;
    /// Sub-block of references kept hot in L2 cache.
    const SUB_BLOCK: usize = 1024;

    pub fn scan_range(block: &[u8], first_ref: usize, pooled_q: &[u8], plen: usize, top: &mut [TopK]) {
        if plen == 0 {
            let n_refs = if block.is_empty() { 0 } else { block.len() };
            for t in top {
                for r in 0..n_refs {
                    t.push(0, first_ref + r);
                }
            }
            return;
        }
        assert_eq!(block.len() % plen, 0);
        assert_eq!(pooled_q.len(), top.len() * plen);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            wasm::scan_range(block, first_ref, pooled_q, plen, top);
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { x86::scan_range_avx2(block, first_ref, pooled_q, plen, top) };
            } else {
                unsafe { x86::scan_range_sse2(block, first_ref, pooled_q, plen, top) };
            }
        }
        #[cfg(not(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
        {
            scalar::scan_range(block, first_ref, pooled_q, plen, top);
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    mod wasm {
        use core::arch::wasm32::*;
        use super::{PLEN_FAST, SUB_BLOCK, TopK};

        #[inline(always)]
        fn sad_acc_16(acc: v128, v: v128, q: v128) -> v128 {
            let diff = v128_or(u8x16_sub_sat(v, q), u8x16_sub_sat(q, v));
            u16x8_add(acc, u16x8_extadd_pairwise_u8x16(diff))
        }

        /// Sums four `u16x8` accumulators (each lane <= `i16::MAX`) into `[d0, d1, d2, d3]`.
        #[inline(always)]
        fn hsum4_i16x8(a0: v128, a1: v128, a2: v128, a3: v128) -> v128 {
            let s0 = i32x4_extadd_pairwise_i16x8(a0);
            let s1 = i32x4_extadd_pairwise_i16x8(a1);
            let s2 = i32x4_extadd_pairwise_i16x8(a2);
            let s3 = i32x4_extadd_pairwise_i16x8(a3);
            let m01 = i32x4_add(i32x4_shuffle::<0, 2, 4, 6>(s0, s1), i32x4_shuffle::<1, 3, 5, 7>(s0, s1));
            let m23 = i32x4_add(i32x4_shuffle::<0, 2, 4, 6>(s2, s3), i32x4_shuffle::<1, 3, 5, 7>(s2, s3));
            i32x4_add(i32x4_shuffle::<0, 2, 4, 6>(m01, m23), i32x4_shuffle::<1, 3, 5, 7>(m01, m23))
        }

        #[inline(always)]
        fn hsum1_i16x8(a: v128) -> u32 {
            let s4 = i32x4_extadd_pairwise_i16x8(a);
            let s2 = i32x4_add(s4, i32x4_shuffle::<2, 3, 0, 1>(s4, s4));
            let s1 = i32x4_add(s2, i32x4_shuffle::<1, 0, 3, 2>(s2, s2));
            u32x4_extract_lane::<0>(s1)
        }

        #[inline(always)]
        fn sad_first_16(v: v128, q: v128) -> v128 {
            let diff = v128_or(u8x16_sub_sat(v, q), u8x16_sub_sat(q, v));
            u16x8_extadd_pairwise_u8x16(diff)
        }

        #[inline(always)]
        fn sad8_240(
            v: &[u8; PLEN_FAST],
            q0: &[u8; PLEN_FAST], q1: &[u8; PLEN_FAST], q2: &[u8; PLEN_FAST], q3: &[u8; PLEN_FAST],
            q4: &[u8; PLEN_FAST], q5: &[u8; PLEN_FAST], q6: &[u8; PLEN_FAST], q7: &[u8; PLEN_FAST],
        ) -> (v128, v128) {
            let vp = v.as_ptr();
            let (p0, p1, p2, p3) = (q0.as_ptr(), q1.as_ptr(), q2.as_ptr(), q3.as_ptr());
            let (p4, p5, p6, p7) = (q4.as_ptr(), q5.as_ptr(), q6.as_ptr(), q7.as_ptr());
            let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) = unsafe {
                let vv = v128_load(vp as *const v128);
                (
                    sad_first_16(vv, v128_load(p0 as *const v128)),
                    sad_first_16(vv, v128_load(p1 as *const v128)),
                    sad_first_16(vv, v128_load(p2 as *const v128)),
                    sad_first_16(vv, v128_load(p3 as *const v128)),
                    sad_first_16(vv, v128_load(p4 as *const v128)),
                    sad_first_16(vv, v128_load(p5 as *const v128)),
                    sad_first_16(vv, v128_load(p6 as *const v128)),
                    sad_first_16(vv, v128_load(p7 as *const v128)),
                )
            };
            macro_rules! step {
                ($off:expr) => {
                    unsafe {
                        let vv = v128_load(vp.add($off) as *const v128);
                        a0 = sad_acc_16(a0, vv, v128_load(p0.add($off) as *const v128));
                        a1 = sad_acc_16(a1, vv, v128_load(p1.add($off) as *const v128));
                        a2 = sad_acc_16(a2, vv, v128_load(p2.add($off) as *const v128));
                        a3 = sad_acc_16(a3, vv, v128_load(p3.add($off) as *const v128));
                        a4 = sad_acc_16(a4, vv, v128_load(p4.add($off) as *const v128));
                        a5 = sad_acc_16(a5, vv, v128_load(p5.add($off) as *const v128));
                        a6 = sad_acc_16(a6, vv, v128_load(p6.add($off) as *const v128));
                        a7 = sad_acc_16(a7, vv, v128_load(p7.add($off) as *const v128));
                    }
                };
            }
            step!(16); step!(32); step!(48); step!(64);
            step!(80); step!(96); step!(112); step!(128); step!(144);
            step!(160); step!(176); step!(192); step!(208); step!(224);
            (hsum4_i16x8(a0, a1, a2, a3), hsum4_i16x8(a4, a5, a6, a7))
        }

        #[inline(always)]
        fn sad4_240(v: &[u8; PLEN_FAST], q0: &[u8; PLEN_FAST], q1: &[u8; PLEN_FAST], q2: &[u8; PLEN_FAST], q3: &[u8; PLEN_FAST]) -> v128 {
            let (vp, p0, p1, p2, p3) = (v.as_ptr(), q0.as_ptr(), q1.as_ptr(), q2.as_ptr(), q3.as_ptr());
            let (mut a0, mut a1, mut a2, mut a3) = unsafe {
                let vv = v128_load(vp as *const v128);
                (
                    sad_first_16(vv, v128_load(p0 as *const v128)),
                    sad_first_16(vv, v128_load(p1 as *const v128)),
                    sad_first_16(vv, v128_load(p2 as *const v128)),
                    sad_first_16(vv, v128_load(p3 as *const v128)),
                )
            };
            macro_rules! step {
                ($off:expr) => {
                    unsafe {
                        let vv = v128_load(vp.add($off) as *const v128);
                        a0 = sad_acc_16(a0, vv, v128_load(p0.add($off) as *const v128));
                        a1 = sad_acc_16(a1, vv, v128_load(p1.add($off) as *const v128));
                        a2 = sad_acc_16(a2, vv, v128_load(p2.add($off) as *const v128));
                        a3 = sad_acc_16(a3, vv, v128_load(p3.add($off) as *const v128));
                    }
                };
            }
            step!(16); step!(32); step!(48); step!(64);
            step!(80); step!(96); step!(112); step!(128); step!(144);
            step!(160); step!(176); step!(192); step!(208); step!(224);
            hsum4_i16x8(a0, a1, a2, a3)
        }

        #[inline(always)]
        fn sad1_240(v: &[u8; PLEN_FAST], q0: &[u8; PLEN_FAST]) -> u32 {
            let (vp, p0) = (v.as_ptr(), q0.as_ptr());
            let mut a0 = unsafe { sad_first_16(v128_load(vp as *const v128), v128_load(p0 as *const v128)) };
            macro_rules! step {
                ($off:expr) => {
                    unsafe {
                        a0 = sad_acc_16(a0, v128_load(vp.add($off) as *const v128), v128_load(p0.add($off) as *const v128));
                    }
                };
            }
            step!(16); step!(32); step!(48); step!(64);
            step!(80); step!(96); step!(112); step!(128); step!(144);
            step!(160); step!(176); step!(192); step!(208); step!(224);
            hsum1_i16x8(a0)
        }

        #[inline(always)]
        unsafe fn sad4_generic(vp: *const u8, q0: *const u8, q1: *const u8, q2: *const u8, q3: *const u8, plen: usize) -> v128 {
            let simd_end = plen & !15;
            let mut off = 0usize;
            let mut total = u32x4_splat(0);
            while off < simd_end {
                let chunk_end = (off + 1024).min(simd_end);
                let mut a0 = u16x8_splat(0);
                let mut a1 = u16x8_splat(0);
                let mut a2 = u16x8_splat(0);
                let mut a3 = u16x8_splat(0);
                while off < chunk_end {
                    unsafe {
                        let vv = v128_load(vp.add(off) as *const v128);
                        a0 = sad_acc_16(a0, vv, v128_load(q0.add(off) as *const v128));
                        a1 = sad_acc_16(a1, vv, v128_load(q1.add(off) as *const v128));
                        a2 = sad_acc_16(a2, vv, v128_load(q2.add(off) as *const v128));
                        a3 = sad_acc_16(a3, vv, v128_load(q3.add(off) as *const v128));
                    }
                    off += 16;
                }
                total = u32x4_add(total, hsum4_i16x8(a0, a1, a2, a3));
            }
            if off < plen {
                let (mut r0, mut r1, mut r2, mut r3) = (0u32, 0u32, 0u32, 0u32);
                while off < plen {
                    unsafe {
                        let vb = *vp.add(off);
                        r0 += u32::from(vb.abs_diff(*q0.add(off)));
                        r1 += u32::from(vb.abs_diff(*q1.add(off)));
                        r2 += u32::from(vb.abs_diff(*q2.add(off)));
                        r3 += u32::from(vb.abs_diff(*q3.add(off)));
                    }
                    off += 1;
                }
                total = u32x4_add(total, u32x4(r0, r1, r2, r3));
            }
            total
        }

        #[inline(always)]
        unsafe fn sad1_generic(vp: *const u8, q0: *const u8, plen: usize) -> u32 {
            let simd_end = plen & !15;
            let mut off = 0usize;
            let mut total = 0u32;
            while off < simd_end {
                let chunk_end = (off + 1024).min(simd_end);
                let mut a0 = u16x8_splat(0);
                while off < chunk_end {
                    unsafe {
                        let vv = v128_load(vp.add(off) as *const v128);
                        a0 = sad_acc_16(a0, vv, v128_load(q0.add(off) as *const v128));
                    }
                    off += 16;
                }
                total += hsum1_i16x8(a0);
            }
            while off < plen {
                unsafe {
                    total += u32::from((*vp.add(off)).abs_diff(*q0.add(off)));
                }
                off += 1;
            }
            total
        }

        #[cold]
        #[inline(never)]
        fn update4(top: &mut [TopK], sums: v128, ref_idx: usize) {
            let d0 = u32x4_extract_lane::<0>(sums);
            let d1 = u32x4_extract_lane::<1>(sums);
            let d2 = u32x4_extract_lane::<2>(sums);
            let d3 = u32x4_extract_lane::<3>(sums);
            if d0 <= top[0].worst_d { top[0].insert(d0, ref_idx); }
            if d1 <= top[1].worst_d { top[1].insert(d1, ref_idx); }
            if d2 <= top[2].worst_d { top[2].insert(d2, ref_idx); }
            if d3 <= top[3].worst_d { top[3].insert(d3, ref_idx); }
        }

        pub fn scan_range(block: &[u8], first_ref: usize, pooled_q: &[u8], plen: usize, top: &mut [TopK]) {
            let n_refs = block.len() / plen;
            let n_tiles = top.len();
            if plen == PLEN_FAST {
                let refs = block.as_chunks::<PLEN_FAST>().0;
                let qs = pooled_q.as_chunks::<PLEN_FAST>().0;
                let mut r0 = 0;
                while r0 < n_refs {
                    let r1 = (r0 + SUB_BLOCK).min(n_refs);
                    let mut t = 0;
                    while t + 8 <= n_tiles {
                        let (q0, q1, q2, q3) = (&qs[t], &qs[t + 1], &qs[t + 2], &qs[t + 3]);
                        let (q4, q5, q6, q7) = (&qs[t + 4], &qs[t + 5], &qs[t + 6], &qs[t + 7]);
                        let mut w0 = u32x4(top[t].worst_d, top[t + 1].worst_d, top[t + 2].worst_d, top[t + 3].worst_d);
                        let mut w1 = u32x4(top[t + 4].worst_d, top[t + 5].worst_d, top[t + 6].worst_d, top[t + 7].worst_d);
                        for (j, v) in refs[r0..r1].iter().enumerate() {
                            let (s0, s1) = sad8_240(v, q0, q1, q2, q3, q4, q5, q6, q7);
                            if v128_any_true(v128_or(u32x4_le(s0, w0), u32x4_le(s1, w1))) {
                                let ref_idx = first_ref + r0 + j;
                                update4(&mut top[t..t + 4], s0, ref_idx);
                                update4(&mut top[t + 4..t + 8], s1, ref_idx);
                                w0 = u32x4(top[t].worst_d, top[t + 1].worst_d, top[t + 2].worst_d, top[t + 3].worst_d);
                                w1 = u32x4(top[t + 4].worst_d, top[t + 5].worst_d, top[t + 6].worst_d, top[t + 7].worst_d);
                            }
                        }
                        t += 8;
                    }
                    while t + 4 <= n_tiles {
                        let (q0, q1, q2, q3) = (&qs[t], &qs[t + 1], &qs[t + 2], &qs[t + 3]);
                        let mut worsts = u32x4(top[t].worst_d, top[t + 1].worst_d, top[t + 2].worst_d, top[t + 3].worst_d);
                        for (j, v) in refs[r0..r1].iter().enumerate() {
                            let sums = sad4_240(v, q0, q1, q2, q3);
                            if v128_any_true(u32x4_le(sums, worsts)) {
                                update4(&mut top[t..t + 4], sums, first_ref + r0 + j);
                                worsts = u32x4(top[t].worst_d, top[t + 1].worst_d, top[t + 2].worst_d, top[t + 3].worst_d);
                            }
                        }
                        t += 4;
                    }
                    while t < n_tiles {
                        let q0 = &qs[t];
                        let mut w = top[t].worst_d;
                        for (j, v) in refs[r0..r1].iter().enumerate() {
                            let d = sad1_240(v, q0);
                            if d <= w {
                                top[t].insert(d, first_ref + r0 + j);
                                w = top[t].worst_d;
                            }
                        }
                        t += 1;
                    }
                    r0 = r1;
                }
            } else {
                let bp = block.as_ptr();
                let qp = pooled_q.as_ptr();
                let mut r0 = 0;
                while r0 < n_refs {
                    let r1 = (r0 + SUB_BLOCK).min(n_refs);
                    let mut t = 0;
                    while t + 4 <= n_tiles {
                        unsafe {
                            let q0 = qp.add(t * plen);
                            let q1 = qp.add((t + 1) * plen);
                            let q2 = qp.add((t + 2) * plen);
                            let q3 = qp.add((t + 3) * plen);
                            let mut worsts = u32x4(top[t].worst_d, top[t + 1].worst_d, top[t + 2].worst_d, top[t + 3].worst_d);
                            let mut r = r0;
                            while r < r1 {
                                let sums = sad4_generic(bp.add(r * plen), q0, q1, q2, q3, plen);
                                if v128_any_true(u32x4_le(sums, worsts)) {
                                    update4(&mut top[t..t + 4], sums, first_ref + r);
                                    worsts = u32x4(top[t].worst_d, top[t + 1].worst_d, top[t + 2].worst_d, top[t + 3].worst_d);
                                }
                                r += 1;
                            }
                        }
                        t += 4;
                    }
                    while t < n_tiles {
                        unsafe {
                            let q0 = qp.add(t * plen);
                            let mut w = top[t].worst_d;
                            let mut r = r0;
                            while r < r1 {
                                let d = sad1_generic(bp.add(r * plen), q0, plen);
                                if d <= w {
                                    top[t].insert(d, first_ref + r);
                                    w = top[t].worst_d;
                                }
                                r += 1;
                            }
                        }
                        t += 1;
                    }
                    r0 = r1;
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod x86 {
        use core::arch::x86_64::*;
        use super::{PLEN_FAST, SUB_BLOCK, TopK};

        #[inline(always)]
        unsafe fn hsum4_epu64_sse2(s0: __m128i, s1: __m128i, s2: __m128i, s3: __m128i) -> __m128i {
            unsafe {
                let t01 = _mm_castps_si128(_mm_shuffle_ps::<0x88>(_mm_castsi128_ps(s0), _mm_castsi128_ps(s1)));
                let t23 = _mm_castps_si128(_mm_shuffle_ps::<0x88>(_mm_castsi128_ps(s2), _mm_castsi128_ps(s3)));
                let even = _mm_castps_si128(_mm_shuffle_ps::<0x88>(_mm_castsi128_ps(t01), _mm_castsi128_ps(t23)));
                let odd = _mm_castps_si128(_mm_shuffle_ps::<0xDD>(_mm_castsi128_ps(t01), _mm_castsi128_ps(t23)));
                _mm_add_epi32(even, odd)
            }
        }

        #[inline(always)]
        unsafe fn hsum1_epu64_sse2(s: __m128i) -> u32 {
            unsafe { _mm_cvtsi128_si32(_mm_add_epi64(s, _mm_srli_si128::<8>(s))) as u32 }
        }

        #[inline(always)]
        unsafe fn pack_worsts_i32(top: &[TopK]) -> __m128i {
            unsafe {
                _mm_setr_epi32(
                    top[0].worst_d.min(i32::MAX as u32) as i32,
                    top[1].worst_d.min(i32::MAX as u32) as i32,
                    top[2].worst_d.min(i32::MAX as u32) as i32,
                    top[3].worst_d.min(i32::MAX as u32) as i32,
                )
            }
        }

        #[cold]
        #[inline(never)]
        fn update4_arr(top: &mut [TopK], d: [u32; 4], ref_idx: usize) {
            if d[0] <= top[0].worst_d { top[0].insert(d[0], ref_idx); }
            if d[1] <= top[1].worst_d { top[1].insert(d[1], ref_idx); }
            if d[2] <= top[2].worst_d { top[2].insert(d[2], ref_idx); }
            if d[3] <= top[3].worst_d { top[3].insert(d[3], ref_idx); }
        }

        #[target_feature(enable = "avx2")]
        #[inline(always)]
        unsafe fn sad4_avx2_240(vp: *const u8, q0: *const u8, q1: *const u8, q2: *const u8, q3: *const u8) -> __m128i {
            unsafe {
                let vv0 = _mm256_loadu_si256(vp as *const __m256i);
                let mut a0 = _mm256_sad_epu8(vv0, _mm256_loadu_si256(q0 as *const __m256i));
                let mut a1 = _mm256_sad_epu8(vv0, _mm256_loadu_si256(q1 as *const __m256i));
                let mut a2 = _mm256_sad_epu8(vv0, _mm256_loadu_si256(q2 as *const __m256i));
                let mut a3 = _mm256_sad_epu8(vv0, _mm256_loadu_si256(q3 as *const __m256i));
                macro_rules! step {
                    ($off:expr) => {
                        let vv = _mm256_loadu_si256(vp.add($off) as *const __m256i);
                        a0 = _mm256_add_epi64(a0, _mm256_sad_epu8(vv, _mm256_loadu_si256(q0.add($off) as *const __m256i)));
                        a1 = _mm256_add_epi64(a1, _mm256_sad_epu8(vv, _mm256_loadu_si256(q1.add($off) as *const __m256i)));
                        a2 = _mm256_add_epi64(a2, _mm256_sad_epu8(vv, _mm256_loadu_si256(q2.add($off) as *const __m256i)));
                        a3 = _mm256_add_epi64(a3, _mm256_sad_epu8(vv, _mm256_loadu_si256(q3.add($off) as *const __m256i)));
                    };
                }
                step!(32); step!(64); step!(96); step!(128); step!(160); step!(192);
                let vv = _mm_loadu_si128(vp.add(224) as *const __m128i);
                let s0 = _mm_add_epi64(
                    _mm_add_epi64(_mm256_castsi256_si128(a0), _mm256_extracti128_si256::<1>(a0)),
                    _mm_sad_epu8(vv, _mm_loadu_si128(q0.add(224) as *const __m128i)),
                );
                let s1 = _mm_add_epi64(
                    _mm_add_epi64(_mm256_castsi256_si128(a1), _mm256_extracti128_si256::<1>(a1)),
                    _mm_sad_epu8(vv, _mm_loadu_si128(q1.add(224) as *const __m128i)),
                );
                let s2 = _mm_add_epi64(
                    _mm_add_epi64(_mm256_castsi256_si128(a2), _mm256_extracti128_si256::<1>(a2)),
                    _mm_sad_epu8(vv, _mm_loadu_si128(q2.add(224) as *const __m128i)),
                );
                let s3 = _mm_add_epi64(
                    _mm_add_epi64(_mm256_castsi256_si128(a3), _mm256_extracti128_si256::<1>(a3)),
                    _mm_sad_epu8(vv, _mm_loadu_si128(q3.add(224) as *const __m128i)),
                );
                hsum4_epu64_sse2(s0, s1, s2, s3)
            }
        }

        #[target_feature(enable = "avx2")]
        #[inline(always)]
        unsafe fn sad1_avx2_240(vp: *const u8, q0: *const u8) -> u32 {
            unsafe {
                let mut a0 = _mm256_setzero_si256();
                let mut off = 0usize;
                while off < 224 {
                    let vv = _mm256_loadu_si256(vp.add(off) as *const __m256i);
                    a0 = _mm256_add_epi64(a0, _mm256_sad_epu8(vv, _mm256_loadu_si256(q0.add(off) as *const __m256i)));
                    off += 32;
                }
                let vv = _mm_loadu_si128(vp.add(224) as *const __m128i);
                let s0 = _mm_add_epi64(
                    _mm_add_epi64(_mm256_castsi256_si128(a0), _mm256_extracti128_si256::<1>(a0)),
                    _mm_sad_epu8(vv, _mm_loadu_si128(q0.add(224) as *const __m128i)),
                );
                hsum1_epu64_sse2(s0)
            }
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn sad4_avx2_generic(
            vp: *const u8, q0: *const u8, q1: *const u8, q2: *const u8, q3: *const u8, plen: usize,
        ) -> [u32; 4] {
            unsafe {
                let mut a0 = _mm256_setzero_si256();
                let mut a1 = _mm256_setzero_si256();
                let mut a2 = _mm256_setzero_si256();
                let mut a3 = _mm256_setzero_si256();
                let mut off = 0usize;
                while off + 32 <= plen {
                    let vv = _mm256_loadu_si256(vp.add(off) as *const __m256i);
                    a0 = _mm256_add_epi64(a0, _mm256_sad_epu8(vv, _mm256_loadu_si256(q0.add(off) as *const __m256i)));
                    a1 = _mm256_add_epi64(a1, _mm256_sad_epu8(vv, _mm256_loadu_si256(q1.add(off) as *const __m256i)));
                    a2 = _mm256_add_epi64(a2, _mm256_sad_epu8(vv, _mm256_loadu_si256(q2.add(off) as *const __m256i)));
                    a3 = _mm256_add_epi64(a3, _mm256_sad_epu8(vv, _mm256_loadu_si256(q3.add(off) as *const __m256i)));
                    off += 32;
                }
                let mut s0 = _mm_add_epi64(_mm256_castsi256_si128(a0), _mm256_extracti128_si256::<1>(a0));
                let mut s1 = _mm_add_epi64(_mm256_castsi256_si128(a1), _mm256_extracti128_si256::<1>(a1));
                let mut s2 = _mm_add_epi64(_mm256_castsi256_si128(a2), _mm256_extracti128_si256::<1>(a2));
                let mut s3 = _mm_add_epi64(_mm256_castsi256_si128(a3), _mm256_extracti128_si256::<1>(a3));
                if off + 16 <= plen {
                    let vv = _mm_loadu_si128(vp.add(off) as *const __m128i);
                    s0 = _mm_add_epi64(s0, _mm_sad_epu8(vv, _mm_loadu_si128(q0.add(off) as *const __m128i)));
                    s1 = _mm_add_epi64(s1, _mm_sad_epu8(vv, _mm_loadu_si128(q1.add(off) as *const __m128i)));
                    s2 = _mm_add_epi64(s2, _mm_sad_epu8(vv, _mm_loadu_si128(q2.add(off) as *const __m128i)));
                    s3 = _mm_add_epi64(s3, _mm_sad_epu8(vv, _mm_loadu_si128(q3.add(off) as *const __m128i)));
                    off += 16;
                }
                let mut d = [
                    hsum1_epu64_sse2(s0),
                    hsum1_epu64_sse2(s1),
                    hsum1_epu64_sse2(s2),
                    hsum1_epu64_sse2(s3),
                ];
                while off < plen {
                    let vb = *vp.add(off);
                    d[0] += u32::from(vb.abs_diff(*q0.add(off)));
                    d[1] += u32::from(vb.abs_diff(*q1.add(off)));
                    d[2] += u32::from(vb.abs_diff(*q2.add(off)));
                    d[3] += u32::from(vb.abs_diff(*q3.add(off)));
                    off += 1;
                }
                d
            }
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn sad1_avx2_generic(vp: *const u8, q0: *const u8, plen: usize) -> u32 {
            unsafe {
                let mut a0 = _mm256_setzero_si256();
                let mut off = 0usize;
                while off + 32 <= plen {
                    let vv = _mm256_loadu_si256(vp.add(off) as *const __m256i);
                    a0 = _mm256_add_epi64(a0, _mm256_sad_epu8(vv, _mm256_loadu_si256(q0.add(off) as *const __m256i)));
                    off += 32;
                }
                let mut s0 = _mm_add_epi64(_mm256_castsi256_si128(a0), _mm256_extracti128_si256::<1>(a0));
                if off + 16 <= plen {
                    let vv = _mm_loadu_si128(vp.add(off) as *const __m128i);
                    s0 = _mm_add_epi64(s0, _mm_sad_epu8(vv, _mm_loadu_si128(q0.add(off) as *const __m128i)));
                    off += 16;
                }
                let mut d = hsum1_epu64_sse2(s0);
                while off < plen {
                    d += u32::from((*vp.add(off)).abs_diff(*q0.add(off)));
                    off += 1;
                }
                d
            }
        }

        #[target_feature(enable = "avx2")]
        pub unsafe fn scan_range_avx2(block: &[u8], first_ref: usize, pooled_q: &[u8], plen: usize, top: &mut [TopK]) {
            let n_refs = block.len() / plen;
            let n_tiles = top.len();
            let bp = block.as_ptr();
            let qp = pooled_q.as_ptr();
            if plen == PLEN_FAST {
                let mut r0 = 0;
                while r0 < n_refs {
                    let r1 = (r0 + SUB_BLOCK).min(n_refs);
                    let mut t = 0;
                    while t + 4 <= n_tiles {
                        unsafe {
                            let q0 = qp.add(t * PLEN_FAST);
                            let q1 = qp.add((t + 1) * PLEN_FAST);
                            let q2 = qp.add((t + 2) * PLEN_FAST);
                            let q3 = qp.add((t + 3) * PLEN_FAST);
                            let mut worsts = pack_worsts_i32(&top[t..t + 4]);
                            let mut r = r0;
                            while r < r1 {
                                let sums = sad4_avx2_240(bp.add(r * PLEN_FAST), q0, q1, q2, q3);
                                if _mm_movemask_epi8(_mm_cmpgt_epi32(sums, worsts)) != 0xFFFF {
                                    let mut arr = [0u32; 4];
                                    _mm_storeu_si128(arr.as_mut_ptr() as *mut __m128i, sums);
                                    update4_arr(&mut top[t..t + 4], arr, first_ref + r);
                                    worsts = pack_worsts_i32(&top[t..t + 4]);
                                }
                                r += 1;
                            }
                        }
                        t += 4;
                    }
                    while t < n_tiles {
                        unsafe {
                            let q0 = qp.add(t * PLEN_FAST);
                            let mut w = top[t].worst_d;
                            let mut r = r0;
                            while r < r1 {
                                let d = sad1_avx2_240(bp.add(r * PLEN_FAST), q0);
                                if d <= w {
                                    top[t].insert(d, first_ref + r);
                                    w = top[t].worst_d;
                                }
                                r += 1;
                            }
                        }
                        t += 1;
                    }
                    r0 = r1;
                }
            } else {
                let mut r0 = 0;
                while r0 < n_refs {
                    let r1 = (r0 + SUB_BLOCK).min(n_refs);
                    let mut t = 0;
                    while t + 4 <= n_tiles {
                        unsafe {
                            let q0 = qp.add(t * plen);
                            let q1 = qp.add((t + 1) * plen);
                            let q2 = qp.add((t + 2) * plen);
                            let q3 = qp.add((t + 3) * plen);
                            let mut r = r0;
                            while r < r1 {
                                let d = sad4_avx2_generic(bp.add(r * plen), q0, q1, q2, q3, plen);
                                if d[0] <= top[t].worst_d
                                    || d[1] <= top[t + 1].worst_d
                                    || d[2] <= top[t + 2].worst_d
                                    || d[3] <= top[t + 3].worst_d
                                {
                                    update4_arr(&mut top[t..t + 4], d, first_ref + r);
                                }
                                r += 1;
                            }
                        }
                        t += 4;
                    }
                    while t < n_tiles {
                        unsafe {
                            let q0 = qp.add(t * plen);
                            let mut w = top[t].worst_d;
                            let mut r = r0;
                            while r < r1 {
                                let d = sad1_avx2_generic(bp.add(r * plen), q0, plen);
                                if d <= w {
                                    top[t].insert(d, first_ref + r);
                                    w = top[t].worst_d;
                                }
                                r += 1;
                            }
                        }
                        t += 1;
                    }
                    r0 = r1;
                }
            }
        }

        pub unsafe fn scan_range_sse2(block: &[u8], first_ref: usize, pooled_q: &[u8], plen: usize, top: &mut [TopK]) {
            let n_refs = block.len() / plen;
            let n_tiles = top.len();
            let bp = block.as_ptr();
            let qp = pooled_q.as_ptr();
            let mut r0 = 0;
            while r0 < n_refs {
                let r1 = (r0 + SUB_BLOCK).min(n_refs);
                let mut t = 0;
                while t + 4 <= n_tiles {
                    unsafe {
                        let q0 = qp.add(t * plen);
                        let q1 = qp.add((t + 1) * plen);
                        let q2 = qp.add((t + 2) * plen);
                        let q3 = qp.add((t + 3) * plen);
                        let mut r = r0;
                        while r < r1 {
                            let vp = bp.add(r * plen);
                            let mut a0 = _mm_setzero_si128();
                            let mut a1 = _mm_setzero_si128();
                            let mut a2 = _mm_setzero_si128();
                            let mut a3 = _mm_setzero_si128();
                            let mut off = 0usize;
                            while off + 16 <= plen {
                                let vv = _mm_loadu_si128(vp.add(off) as *const __m128i);
                                a0 = _mm_add_epi64(a0, _mm_sad_epu8(vv, _mm_loadu_si128(q0.add(off) as *const __m128i)));
                                a1 = _mm_add_epi64(a1, _mm_sad_epu8(vv, _mm_loadu_si128(q1.add(off) as *const __m128i)));
                                a2 = _mm_add_epi64(a2, _mm_sad_epu8(vv, _mm_loadu_si128(q2.add(off) as *const __m128i)));
                                a3 = _mm_add_epi64(a3, _mm_sad_epu8(vv, _mm_loadu_si128(q3.add(off) as *const __m128i)));
                                off += 16;
                            }
                            let mut d = [
                                hsum1_epu64_sse2(a0),
                                hsum1_epu64_sse2(a1),
                                hsum1_epu64_sse2(a2),
                                hsum1_epu64_sse2(a3),
                            ];
                            while off < plen {
                                let vb = *vp.add(off);
                                d[0] += u32::from(vb.abs_diff(*q0.add(off)));
                                d[1] += u32::from(vb.abs_diff(*q1.add(off)));
                                d[2] += u32::from(vb.abs_diff(*q2.add(off)));
                                d[3] += u32::from(vb.abs_diff(*q3.add(off)));
                                off += 1;
                            }
                            if d[0] <= top[t].worst_d
                                || d[1] <= top[t + 1].worst_d
                                || d[2] <= top[t + 2].worst_d
                                || d[3] <= top[t + 3].worst_d
                            {
                                update4_arr(&mut top[t..t + 4], d, first_ref + r);
                            }
                            r += 1;
                        }
                    }
                    t += 4;
                }
                while t < n_tiles {
                    unsafe {
                        let q0 = qp.add(t * plen);
                        let mut w = top[t].worst_d;
                        let mut r = r0;
                        while r < r1 {
                            let vp = bp.add(r * plen);
                            let mut a0 = _mm_setzero_si128();
                            let mut off = 0usize;
                            while off + 16 <= plen {
                                let vv = _mm_loadu_si128(vp.add(off) as *const __m128i);
                                a0 = _mm_add_epi64(a0, _mm_sad_epu8(vv, _mm_loadu_si128(q0.add(off) as *const __m128i)));
                                off += 16;
                            }
                            let mut d = hsum1_epu64_sse2(a0);
                            while off < plen {
                                d += u32::from((*vp.add(off)).abs_diff(*q0.add(off)));
                                off += 1;
                            }
                            if d <= w {
                                top[t].insert(d, first_ref + r);
                                w = top[t].worst_d;
                            }
                            r += 1;
                        }
                    }
                    t += 1;
                }
                r0 = r1;
            }
        }
    }

    #[cfg(not(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
    mod scalar {
        use super::{SUB_BLOCK, TopK};

        pub fn scan_range(block: &[u8], first_ref: usize, pooled_q: &[u8], plen: usize, top: &mut [TopK]) {
            let n_refs = block.len() / plen;
            let n_tiles = top.len();
            let mut r0 = 0;
            while r0 < n_refs {
                let r1 = (r0 + SUB_BLOCK).min(n_refs);
                for t in 0..n_tiles {
                    let q = &pooled_q[t * plen..(t + 1) * plen];
                    for r in r0..r1 {
                        let v = &block[r * plen..(r + 1) * plen];
                        let d: u32 = v.iter().zip(q).map(|(&x, &y)| u32::from(x.abs_diff(y))).sum();
                        top[t].push(d, first_ref + r);
                    }
                }
                r0 = r1;
            }
        }
    }
}

struct Candidates {
    queries: Vec<Vec<u8>>,
    pooled_exact_q: Vec<Vec<f32>>,
    shortlists: Vec<Vec<usize>>,
    degraded_badges: Option<Arc<PackedBadges>>,
    degrader: Option<Degrader>,
    shared_degraded: HashMap<usize, OnceLock<Box<[u8; DESC_LEN]>>>,
    lb_slack: f32,
}

impl Recognizer {
    pub fn new(index: Index) -> Self {
        Self {
            index,
            descriptors: HashMap::new(),
            degraded_badges: None,
            thresholds: Thresholds::default(),
        }
    }

    pub fn index(&self) -> &Index {
        &self.index
    }

    pub fn recognize(&mut self, bytes: &[u8]) -> Result<Recognition, InputError> {
        Ok(self.recognize_image(&decode(bytes)?))
    }

    pub fn recognize_image(&mut self, img: &RgbImg) -> Recognition {
        let refuse = |reason: &str| Recognition {
            outcome: "unreadable",
            reason: Some(reason.to_string()),
            layout: None,
            layout_mismatch: 0.0,
            layout_runner_up: 0.0,
            tiles: Vec::new(),
            text: None,
        };
        let Some(layout) = Layout::detect(img, self.thresholds.layout_max_mismatch) else {
            return refuse("not_an_imggen_canvas");
        };
        let mut out = Recognition {
            outcome: "unreadable",
            reason: None,
            layout: None,
            layout_mismatch: 0.0,
            layout_runner_up: 0.0,
            tiles: Vec::new(),
            text: None,
        };
        match &layout {
            Layout::Export(fit) => {
                out.layout = Some(fit.profile.name);
                out.layout_mismatch = fit.mismatch;
                out.layout_runner_up = fit.runner_up;
            }
            Layout::Grid(_) => out.layout = Some("grid"),
        }
        if let Some((reason, _)) = self.thresholds.layout_problem(&layout) {
            out.reason = Some(reason.into());
            return out;
        }
        // Every tile is evaluated (its scores are reported even on refusal);
        // the first failing tile decides the refusal reason.
        out.tiles = self.tiles(&layout.canvas(img), &layout);
        out.reason = out.tiles.iter().enumerate().find_map(|(i, tile)| tile.problem(i));
        if out.reason.is_some() {
            return out;
        }
        let lines: Vec<DeckLine> = out
            .tiles
            .iter()
            .map(|t| DeckLine {
                qty: t.qty,
                name: &t.name,
                set: &t.set,
                number: &t.number,
                category: &t.category,
            })
            .collect();
        out.text = Some(export::ptcgl_text(&lines));
        out.outcome = "recognized";
        out
    }

    fn tiles(&mut self, canvas: &Canvas, layout: &Layout) -> Vec<TileResult> {
        let indices = 0..layout.len();
        #[cfg(feature = "parallel")]
        let indices = indices.into_par_iter();
        let queries = indices.clone().map(|i| query(canvas, layout, i)).collect();
        let mut scan = Scan::new(&self.index, queries);
        scan.advance(&self.index, self.index.len().div_ceil(BLOCK));
        let candidates = self.prepare(canvas, layout, scan);
        indices.map(|i| self.tile(canvas, layout, &candidates, i)).collect()
    }

    fn badges(profile: &Profile) -> &'static BadgeSet {
        if profile.badge().w == 39 { &LARGE_BADGES } else { &SMALL_BADGES }
    }

    #[optimize(size)]
    fn prepare(&mut self, canvas: &Canvas, layout: &Layout, scan: Scan) -> Candidates {
        let degraded_badges = if let Layout::Export(fit) = layout && canvas.sx < 0.95 {
            let base_badges = Self::badges(fit.profile);
            let lw = ((base_badges.w as f64 * canvas.sx).round() as usize).max(1);
            let lh = ((base_badges.h as f64 * canvas.sy).round() as usize).max(1);
            let r = (1.0 / canvas.sx.min(canvas.sy)).ceil() as isize;
            let key = (base_badges.w, lw, lh, r);
            let cached = match &self.degraded_badges {
                Some((k, b)) if *k == key => Arc::clone(b),
                _ => {
                    let b = Arc::new(base_badges.degraded(lw, lh, r));
                    self.degraded_badges = Some((key, Arc::clone(&b)));
                    b
                }
            };
            Some(cached)
        } else {
            None
        };

        // When the input tile is not comfortably sharper than the canonical
        // size, references are blurred the same way (down to the input's
        // resolution and back) so scores stay comparable.
        let first = layout.bounds(0);
        let src_w = (first.w * canvas.sx).round() as usize;
        let src_h = (first.h * canvas.sy).round() as usize;
        let degrade = src_w * 4 < CANON_W * 5;
        let degrader = degrade.then(|| Degrader::new(src_w, src_h));
        // Upper bound on `pooled_l2(query, ref_pooled) - distance(query, target_ref)`
        // from reference pooled-vector rounding, 4:2:0 JPEG thumbnail compression
        // (<= 1.05 across the catalog), and optional `degrade` resampling blur.
        let lb_slack = if degrade {
            let scale = (CANON_W as f32 / src_w.max(1) as f32).max(CANON_H as f32 / src_h.max(1) as f32);
            3.0 + 3.8 * (scale - 1.0).max(0.0)
        } else {
            1.35
        };

        let (queries, pooled_exact_q, shortlists) = scan.shortlists();

        // Tiles share candidates. Keep only this deck's references, reusing
        // unblurred descriptors even when the next photo has a different size.
        let mut current = HashMap::with_capacity(shortlists.len() * SHORTLIST);
        let mut shared_degraded = HashMap::new();
        for &r in shortlists.iter().flatten() {
            match current.entry(r) {
                Entry::Vacant(e) => {
                    e.insert(self.descriptors.remove(&r).unwrap_or_default());
                }
                Entry::Occupied(_) => {
                    if degrade {
                        shared_degraded.entry(r).or_insert_with(OnceLock::new);
                    }
                }
            }
        }
        self.descriptors = current;
        Candidates { queries, pooled_exact_q, shortlists, degraded_badges, degrader, shared_degraded, lb_slack }
    }

    fn tile(&self, canvas: &Canvas, layout: &Layout, candidates: &Candidates, i: usize) -> TileResult {
        let query = &candidates.queries[i];
        let short = &candidates.shortlists[i];
        let idx = &self.index;
        let degrade = candidates.degrader.is_some();
        let t = &self.thresholds;
        let max_rms = if degrade { t.card_max_rms_low_res } else { t.card_max_rms };
        let min_ratio = t.card_min_ratio;
        // The pooled bound still includes the hidden part of a clipped tile.
        let visible = visible(canvas, layout, i);
        let lb_slack = if visible.is_some() { f32::INFINITY } else { candidates.lb_slack };

        // Order shortlisted candidates by pooled L2 lower bound so exact
        // verification sees the closest matches first and stops once no
        // remaining candidate can improve `best` or alter the verdict.
        let query_means = &candidates.pooled_exact_q[i];
        let pooled = idx.pooled();
        let plen = idx.mask.pooled_len();
        let mut ranked_short = [(0.0f32, 0usize); SHORTLIST];
        let ranked_short = &mut ranked_short[..short.len()];
        for (slot, &r) in ranked_short.iter_mut().zip(short) {
            *slot = (idx.mask.pooled_l2(query_means, &pooled[r * plen..(r + 1) * plen]), r);
        }
        ranked_short.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut scratch = [0u8; DESC_LEN];
        let mut clipped = [0u8; DESC_LEN];
        let mut best: Option<(f32, usize)> = None;
        let mut competitor: Option<(f32, usize)> = None;
        for &(lb, r) in ranked_short.iter() {
            if let Some((best_rms, best_r)) = best {
                let stop_at = if best_rms > max_rms {
                    best_rms
                } else {
                    let ratio_limit = best_rms.max(best_rms * min_ratio);
                    match competitor {
                        Some((comp_rms, _)) if comp_rms < ratio_limit => comp_rms,
                        _ => ratio_limit,
                    }
                };
                let eff_lb = lb - lb_slack;
                if eff_lb > stop_at {
                    break;
                }
                if idx.same_card(r, best_r) && eff_lb > best_rms {
                    continue;
                }
            }
            let desc = self.descriptors[&r].get_or_init(|| idx.desc(r));
            let mut target: &[u8] = if let Some(degrader) = &candidates.degrader {
                if let Some(slot) = candidates.shared_degraded.get(&r) {
                    let deg = slot.get_or_init(|| {
                        let mut buf = Box::new([0u8; DESC_LEN]);
                        degrader.degrade_into(desc, &mut buf);
                        buf
                    });
                    &deg[..]
                } else {
                    degrader.degrade_into(desc, &mut scratch);
                    &scratch
                }
            } else {
                desc
            };
            if let Some(visible) = &visible {
                clipped.copy_from_slice(target);
                visible.extend(&mut clipped);
                target = &clipped;
            }
            let rms = idx.mask.distance(query, target);
            match best {
                None => best = Some((rms, r)),
                Some((best_rms, best_r)) => {
                    let same_card = idx.same_card(r, best_r);
                    if rms < best_rms {
                        if !same_card {
                            competitor = Some((best_rms, best_r));
                        }
                        best = Some((rms, r));
                    } else if !same_card && competitor.is_none_or(|(c_rms, _)| rms < c_rms) {
                        competitor = Some((rms, r));
                    }
                }
            }
        }

        let (best_rms, best) = best.expect("non-empty shortlist");
        let best_ref = idx.card(best);
        let competitor = competitor.map(|(rms, r)| {
            let c = idx.card(r);
            Candidate {
                set: c.set.to_owned(),
                number: c.number.to_owned(),
                name: c.name.to_owned(),
                category: c.category.to_owned(),
                lang: c.lang.to_owned(),
                rms,
            }
        });

        let ((qty, qty_rms), (qty_runner_up, qty_runner_up_rms)) = match layout {
            Layout::Export(fit) => {
                let badges = candidates.degraded_badges.as_deref().unwrap_or_else(|| &Self::badges(fit.profile).packed);
                let (x, y) = fit.profile.tile_origin(i);
                let b = fit.profile.badge();
                let observed = canvas.sample((x + b.x) as f64, (y + b.y) as f64, b.w as f64, b.h as f64, b.w, b.h);
                badges.top2(&observed)
            }
            Layout::Grid(tiles) => grid_badge::read(canvas.img, tiles[i]),
        };

        TileResult {
            qty,
            set: best_ref.set.to_owned(),
            number: best_ref.number.to_owned(),
            name: best_ref.name.to_owned(),
            category: best_ref.category.to_owned(),
            lang: best_ref.lang.to_owned(),
            card_rms: best_rms,
            card_verdict: t.card(best_rms, competitor.as_ref().map(|c| c.rms), degrade),
            competitor,
            qty_rms,
            qty_runner_up_rms,
            qty_runner_up,
            qty_verdict: t.quantity(qty_rms, qty_runner_up_rms),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{LayoutFit, PROFILES};

    fn card(name: &str) -> Card {
        Card { set: "TWM".into(), number: "25".into(), name: name.into(), category: "pokemon".into() }
    }

    /// A tile matching "Best" x4 with runner-ups "Other" and x1, scored with the default thresholds.
    fn tile((card_rms, other_rms): (f32, f32), (qty_rms, qty_runner_up_rms): (f32, f32), low_res: bool) -> TileResult {
        let t = Thresholds::default();
        let (best, other) = (card("Best"), card("Other"));
        TileResult {
            qty: 4,
            set: best.set,
            number: best.number,
            name: best.name,
            category: best.category,
            lang: "en".into(),
            card_rms,
            competitor: Some(Candidate {
                set: other.set,
                number: other.number,
                name: other.name,
                category: other.category,
                lang: "en".into(),
                rms: other_rms,
            }),
            qty_rms,
            qty_runner_up_rms,
            qty_runner_up: 1,
            card_verdict: t.card(card_rms, Some(other_rms), low_res),
            qty_verdict: t.quantity(qty_rms, qty_runner_up_rms),
        }
    }

    fn lines(options: &[(u32, &str)]) -> Result<Vec<Line>, Refusal> {
        Ok(options.iter().map(|&(qty, name)| Line { qty, card: card(name) }).collect())
    }

    const CLEAR: (f32, f32) = (2.0, 40.0);

    #[test]
    fn card_scores_map_to_one_option_two_options_or_refusal() {
        assert_eq!(tile((11.0, 16.5), CLEAR, false).options(), lines(&[(4, "Best")]));
        assert_eq!(tile((11.0, 16.5f32.next_down()), CLEAR, false).options(), lines(&[(4, "Best"), (4, "Other")]));
        assert_eq!(tile((11.0f32.next_up(), 90.0), CLEAR, false).options(), Err(Refusal::UnreadableCard));
        assert_eq!(tile((11.0f32.next_up(), 11.1), CLEAR, false).options(), Err(Refusal::UnreadableCard));

        assert_eq!(tile((15.0, 22.5), CLEAR, true).options(), lines(&[(4, "Best")]));
        assert_eq!(tile((15.0f32.next_up(), 90.0), CLEAR, true).options(), Err(Refusal::UnreadableCard));
    }

    #[test]
    fn quantity_scores_map_to_one_option_two_options_or_refusal() {
        assert_eq!(tile(CLEAR, (25.0, 37.5), false).options(), lines(&[(4, "Best")]));
        assert_eq!(tile(CLEAR, (25.0, 37.5f32.next_down()), false).options(), lines(&[(4, "Best"), (1, "Best")]));
        assert_eq!(tile(CLEAR, (25.0f32.next_up(), 90.0), false).options(), Err(Refusal::UnreadableQuantity));
    }

    #[test]
    fn unclear_card_and_quantity_offer_every_combination() {
        let both = tile((8.0, 9.0), (20.0, 21.0), false);
        assert_eq!(both.options(), lines(&[(4, "Best"), (1, "Best"), (4, "Other"), (1, "Other")]));
        assert_eq!(tile((8.0, 9.0), (26.0, 27.0), false).options(), Err(Refusal::UnreadableQuantity));
        assert_eq!(tile((12.0, 13.0), (26.0, 27.0), false).options(), Err(Refusal::UnreadableCard));
    }

    /// Whatever `recognize` refuses must never come out of `read` as certain, and vice versa.
    #[test]
    fn single_option_exactly_when_recognize_accepts() {
        let scores = [(2.0, 40.0), (10.0, 14.9), (10.0, 15.0), (11.0, 16.5), (11.1, 40.0), (25.0, 37.5), (25.1, 90.0)];
        for card in scores {
            for quantity in scores {
                let tile = tile(card, quantity, false);
                let certain = tile.options().is_ok_and(|o| o.len() == 1);
                assert_eq!(certain, tile.problem(0).is_none(), "card {card:?} quantity {quantity:?}");
            }
        }
    }

    #[test]
    fn layout_scores_map_to_refusals_at_the_limits() {
        let t = Thresholds::default();
        let refusal = |tiles: usize, mismatch: f64, runner_up: f64, empty_tiles: usize| {
            let profile = PROFILES.iter().find(|p| tiles <= p.max_tiles).unwrap();
            t.layout_problem(&Layout::Export(LayoutFit { profile, tiles, mismatch, runner_up, empty_tiles })).map(|(_, r)| r)
        };
        assert_eq!(refusal(40, 0.05, 0.9, 0), None);
        assert_eq!(refusal(40, 0.05f64.next_up(), 0.9, 0), Some(Refusal::NotADeck));
        assert_eq!(refusal(40, 0.0, 0.003, 0), None);
        assert_eq!(refusal(40, 0.0, 0.003f64.next_down(), 0), Some(Refusal::NotADeck));
        assert_eq!(refusal(40, 0.0, 0.9, 1), Some(Refusal::NotADeck));
        assert_eq!(refusal(41, 0.0, 0.9, 0), Some(Refusal::TooManyCards));
    }

    #[cfg(feature = "build-index")]
    #[test]
    fn shortlist_pruning_skips_distant_refs_but_keeps_ambiguous_competitors() {
        let dir = std::env::temp_dir().join(format!("deck-prune-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let specs = [
            ("Alpha", "1", [40u8, 80, 180]),
            ("Alpha", "2", [48u8, 88, 176]),
            ("Twin", "3", [43u8, 83, 183]),
            ("Far", "4", [220u8, 200, 40]),
        ];
        let mut catalog = String::new();
        for (i, (name, num, rgb)) in specs.iter().enumerate() {
            let px: Vec<u8> = std::iter::repeat_n(*rgb, 136 * 192).flatten().collect();
            crate::imageops::write_test_rgb_png(&dir.join(format!("{i}.png")), 136, 192, &px);
            let entry = serde_json::json!({
                "set": "TST", "number": num, "name": name, "category": "pokemon",
                "images": { "en": format!("{i}.png") },
            });
            catalog += &format!("{entry}\n");
        }
        std::fs::write(dir.join("cards.jsonl"), catalog).unwrap();
        let out = dir.join("index.bin");
        crate::index::build(&dir, &["en".into()], &out).unwrap();
        let index_bytes = std::fs::read(&out).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();

        let layout = Layout::Export(LayoutFit { profile: &PROFILES[0], tiles: 1, mismatch: 0.0, runner_up: 1.0, empty_tiles: 0 });
        let blank_canvas_img = RgbImg::new(1280, 720);
        let canvas = Canvas::new(&blank_canvas_img).unwrap();

        let run_query = |rgb: [f32; 3]| -> (TileResult, [bool; 4]) {
            let mut rec = Recognizer::new(Index::from_bytes(index_bytes.clone()).unwrap());
            let mut tile_img = Img::new(CANON_W, CANON_H, 3);
            for px in tile_img.px.as_chunks_mut::<3>().0 {
                *px = rgb;
            }
            let mut scan = Scan::new(&rec.index, vec![crate::index::describe(&tile_img)]);
            assert!(scan.advance(&rec.index, 1));
            let cands = rec.prepare(&canvas, &layout, scan);
            let res = rec.tile(&canvas, &layout, &cands, 0);
            let decoded = std::array::from_fn(|r| rec.descriptors[&r].get().is_some());
            (res, decoded)
        };

        let (far, decoded) = run_query([220.0, 200.0, 40.0]);
        assert_eq!((far.name.as_str(), far.card_verdict), ("Far", Verdict::Certain));
        assert_eq!(decoded, [false, false, false, true]);

        let (amb, decoded) = run_query([41.0, 81.0, 181.0]);
        assert_eq!((amb.name.as_str(), amb.card_verdict), ("Alpha", Verdict::Ambiguous));
        assert_eq!(amb.competitor.as_ref().map(|c| c.name.as_str()), Some("Twin"));
        assert!(!decoded[3], "distant candidate should have been pruned");

        let (bad, _) = run_query([128.0, 128.0, 128.0]);
        assert_eq!(bad.card_verdict, Verdict::Unreadable);
    }

    #[test]
    fn simd_scan_matches_scalar_reference_and_is_block_order_independent() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || -> u8 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };

        for &(plen, n_refs, n_tiles) in &[
            (240usize, 0usize, 5usize),
            (240, 12, 4),
            (240, 32, 7),
            (240, 33, 8),
            (240, 2100, 40),
            (1, 80, 9),
            (15, 80, 5),
            (16, 80, 4),
            (31, 80, 6),
            (241, 100, 9),
            (2500, 60, 5),
        ] {
            let mut pooled: Vec<u8> = (0..n_refs * plen).map(|_| next()).collect();
            let pooled_q: Vec<u8> = (0..n_tiles * plen).map(|_| next()).collect();
            if n_refs > 50 && plen > 0 {
                let src = pooled[10 * plen..11 * plen].to_vec();
                for dup in [11, 20, 40, 45] {
                    pooled[dup * plen..(dup + 1) * plen].copy_from_slice(&src);
                }
            }

            let expected: Vec<Vec<usize>> = (0..n_tiles)
                .map(|t| {
                    let q = &pooled_q[t * plen..(t + 1) * plen];
                    let mut scored: Vec<(u32, usize)> = (0..n_refs)
                        .map(|r| {
                            let v = &pooled[r * plen..(r + 1) * plen];
                            let d: u32 = v.iter().zip(q).map(|(&x, &y)| u32::from(x.abs_diff(y))).sum();
                            (d, r)
                        })
                        .collect();
                    scored.sort_unstable();
                    scored.truncate(SHORTLIST);
                    scored.into_iter().map(|(_, r)| r).collect()
                })
                .collect();

            let mut top_all = vec![TopK::new(); n_tiles];
            simd_scan::scan_range(&pooled, 0, &pooled_q, plen, &mut top_all);
            let got_all: Vec<Vec<usize>> = top_all.into_iter().map(TopK::into_sorted_refs).collect();
            assert_eq!(got_all, expected, "single-range mismatch for plen={plen} n_refs={n_refs} n_tiles={n_tiles}");

            let mut block_tops: Vec<Vec<TopK>> = Vec::new();
            let step = 37;
            let mut first = 0;
            while first < n_refs {
                let last = (first + step).min(n_refs);
                let mut acc = vec![TopK::new(); n_tiles];
                simd_scan::scan_range(&pooled[first * plen..last * plen], first, &pooled_q, plen, &mut acc);
                block_tops.push(acc);
                first = last;
            }
            let mut merged = vec![TopK::new(); n_tiles];
            for b in block_tops.into_iter().rev() {
                for (dst, src) in merged.iter_mut().zip(&b) {
                    dst.merge(src);
                }
            }
            let got_merged: Vec<Vec<usize>> = merged.into_iter().map(TopK::into_sorted_refs).collect();
            assert_eq!(got_merged, expected, "merged mismatch for plen={plen} n_refs={n_refs} n_tiles={n_tiles}");
        }
    }

    #[test]
    fn badge_top2_matches_scalar_rank() {
        let small = &*SMALL_BADGES;
        let degraded = small.degraded(18, 21, 2);
        let mut state = 0x1234_abcd_5678_ef90u64;
        let mut next = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) & 0xFF) as f32
        };
        let observed = Img { w: small.w, h: small.h, c: 3, px: (0..small.w * small.h * 3).map(|_| next()).collect() };
        let mut scalar: Vec<(u32, f32)> = small
            .templates
            .iter()
            .enumerate()
            .map(|(q, t)| {
                let (mut sum, mut n) = (0.0f32, 0usize);
                for i in 0..small.w * small.h {
                    if small.opaque[i] {
                        for ch in 0..3 {
                            let d = observed.px[i * 3 + ch] - t.px[i * 4 + ch];
                            sum += d * d;
                        }
                        n += 3;
                    }
                }
                (q as u32 + 1, (sum / n as f32).sqrt())
            })
            .collect();
        scalar.sort_by(|a, b| a.1.total_cmp(&b.1));
        let (best, second) = small.packed.top2(&observed);
        assert_eq!(best.0, scalar[0].0);
        assert_eq!(second.0, scalar[1].0);
        assert!((best.1 - scalar[0].1).abs() <= best.1 * 1e-5 + 1e-5, "best {} vs {}", best.1, scalar[0].1);
        assert!((second.1 - scalar[1].1).abs() <= second.1 * 1e-5 + 1e-5, "second {} vs {}", second.1, scalar[1].1);
        // Sanity check degraded packed badges produce valid ordered scores.
        let (db, ds) = degraded.top2(&observed);
        assert!((1..=20).contains(&db.0) && (1..=20).contains(&ds.0) && db.0 != ds.0 && db.1 <= ds.1);
    }
}
