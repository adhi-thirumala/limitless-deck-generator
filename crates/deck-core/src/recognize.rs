//! Image -> complete deck, or an explicit refusal.

use std::io::Cursor;

use rayon::prelude::*;
use serde::Serialize;

use crate::export::{self, DeckLine};
use crate::imageops::{Img, resize};
use crate::index::{self, CANON_H, CANON_W, Index};
use crate::layout::{self, Canvas, Profile};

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
    /// Best candidate with a different card name, if any was shortlisted.
    pub competitor: Option<Candidate>,
    pub qty_rms: f32,
    pub qty_runner_up_rms: f32,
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

struct BadgeSet {
    w: usize,
    h: usize,
    /// Per quantity: premultiplied RGBA template.
    templates: Vec<Img>,
    /// Pixels fully covered by every template (independent of the card below).
    opaque: Vec<bool>,
}

impl BadgeSet {
    fn new(w: usize, h: usize) -> Self {
        let templates: Vec<Img> = BADGES
            .iter()
            .map(|bytes| {
                let rgba = Img::premultiplied_rgba(&image::load_from_memory(bytes).expect("embedded badge"));
                if (rgba.w, rgba.h) == (w, h) { rgba } else { resize(&rgba, w, h) }
            })
            .collect();
        let opaque = (0..w * h).map(|i| templates.iter().all(|t| t.px[i * 4 + 3] >= 254.0)).collect();
        Self { w, h, templates, opaque }
    }

    /// Templates as they look after the input was scaled by (sx, sy): blurred
    /// down to that resolution and back. Opaque pixels near the badge edge
    /// now mix with the card below, so the opaque mask is eroded accordingly.
    fn degraded(&self, sx: f64, sy: f64) -> Self {
        let lw = ((self.w as f64 * sx).round() as usize).max(1);
        let lh = ((self.h as f64 * sy).round() as usize).max(1);
        let templates = self.templates.iter().map(|t| resize(&resize(t, lw, lh), self.w, self.h)).collect();
        let r = (1.0 / sx.min(sy)).ceil() as isize;
        let (w, h) = (self.w as isize, self.h as isize);
        let opaque = (0..self.w * self.h)
            .map(|i| {
                let (x, y) = ((i % self.w) as isize, (i / self.w) as isize);
                (-r..=r).all(|dy| {
                    (-r..=r).all(|dx| {
                        let (nx, ny) = (x + dx, y + dy);
                        nx >= 0 && ny >= 0 && nx < w && ny < h && self.opaque[(ny * w + nx) as usize]
                    })
                })
            })
            .collect();
        Self { w: self.w, h: self.h, templates, opaque }
    }

    /// (quantity, rms) sorted by error.
    fn rank(&self, observed: &Img) -> Vec<(u32, f32)> {
        let mut ranked: Vec<(u32, f32)> = self
            .templates
            .iter()
            .enumerate()
            .map(|(q, t)| {
                let (mut sum, mut n) = (0.0f32, 0usize);
                for i in 0..self.w * self.h {
                    if self.opaque[i] {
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
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
        ranked
    }
}

pub struct Recognizer {
    index: Index,
    large_badges: BadgeSet,
    small_badges: BadgeSet,
    pub thresholds: Thresholds,
}

enum TileError {
    Card(String),
    Quantity(String),
}

impl Recognizer {
    pub fn new(index: Index) -> Self {
        Self {
            index,
            large_badges: BadgeSet::new(39, 45),
            small_badges: BadgeSet::new(33, 38),
            thresholds: Thresholds::default(),
        }
    }

    pub fn index(&self) -> &Index {
        &self.index
    }

    pub fn recognize(&self, bytes: &[u8]) -> Result<Recognition, InputError> {
        let reader = image::ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|e| InputError::Decode(e.to_string()))?;
        let (w, h) = reader.into_dimensions().map_err(|e| InputError::Decode(e.to_string()))?;
        if w > MAX_DIMENSION || h > MAX_DIMENSION {
            return Err(InputError::TooLarge(w, h));
        }
        let decoded = image::load_from_memory(bytes).map_err(|e| InputError::Decode(e.to_string()))?;
        Ok(self.recognize_image(&Img::rgb(&decoded)))
    }

    pub fn recognize_image(&self, img: &Img) -> Recognition {
        let refuse = |reason: &str| Recognition {
            outcome: "unreadable",
            reason: Some(reason.to_string()),
            layout: None,
            layout_mismatch: 0.0,
            layout_runner_up: 0.0,
            tiles: Vec::new(),
            text: None,
        };
        let Some(canvas) = Canvas::new(img) else {
            return refuse("not_an_imggen_canvas");
        };
        let fit = layout::fit(&canvas);
        let t = &self.thresholds;
        let mut out = Recognition {
            outcome: "unreadable",
            reason: None,
            layout: Some(fit.profile.name),
            layout_mismatch: fit.mismatch,
            layout_runner_up: fit.runner_up,
            tiles: Vec::new(),
            text: None,
        };
        if fit.mismatch > t.layout_max_mismatch || fit.empty_tiles > 0 {
            out.reason = Some("layout_not_recognized".into());
            return out;
        }
        if fit.runner_up - fit.mismatch < t.layout_min_margin {
            out.reason = Some("layout_ambiguous".into());
            return out;
        }
        if fit.profile.truncated {
            out.reason = Some("layout_truncated".into());
            return out;
        }

        let full = if fit.profile.badge().w == self.large_badges.w { &self.large_badges } else { &self.small_badges };
        let degraded;
        let badges = if canvas.sx < 0.95 {
            degraded = full.degraded(canvas.sx, canvas.sy);
            &degraded
        } else {
            full
        };
        // Every tile is evaluated (its scores are reported even on refusal);
        // the first failing tile decides the refusal reason.
        let profile = fit.profile;
        let queries: Vec<Vec<u8>> = (0..fit.tiles)
            .into_par_iter()
            .map(|i| {
                let (x, y) = profile.tile_origin(i);
                let rect = (profile.tile_w as f64, profile.tile_h as f64);
                index::describe(&canvas.sample(x as f64, y as f64, rect.0, rect.1, CANON_W, CANON_H))
            })
            .collect();
        let shortlists = self.shortlist(&queries);
        let results: Vec<(TileResult, Option<TileError>)> = (0..fit.tiles)
            .into_par_iter()
            .map(|i| self.tile(&canvas, profile, badges, i, &queries[i], &shortlists[i]))
            .collect();

        let mut failure = None;
        for (i, (tile, err)) in results.into_iter().enumerate() {
            out.tiles.push(tile);
            if let (None, Some(err)) = (&failure, err) {
                failure = Some(match err {
                    TileError::Card(m) => format!("card_ambiguous: tile {i}: {m}"),
                    TileError::Quantity(m) => format!("quantity_unreadable: tile {i}: {m}"),
                });
            }
        }
        if let Some(reason) = failure {
            out.reason = Some(reason);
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

    /// For each tile query, the `SHORTLIST` references with the closest pooled
    /// vectors (sum of absolute differences, which compiles to SIMD byte ops).
    /// References are scanned in blocks, each block compared with every tile,
    /// so the pooled table is read once per image rather than once per tile.
    fn shortlist(&self, queries: &[Vec<u8>]) -> Vec<Vec<usize>> {
        const BLOCK: usize = 1024;
        let idx = &self.index;
        let pooled_q: Vec<Vec<u8>> = queries.iter().map(|q| idx.mask.pool(q)).collect();
        let plen = idx.mask.pooled_len();
        let top = |mut v: Vec<(u32, usize)>| -> Vec<(u32, usize)> {
            let k = SHORTLIST.min(v.len());
            if k > 0 {
                v.select_nth_unstable(k - 1);
            }
            v.truncate(k);
            v
        };
        let per_block: Vec<Vec<Vec<(u32, usize)>>> = idx
            .pooled
            .par_chunks(BLOCK * plen)
            .enumerate()
            .map(|(b, block)| {
                let mut found: Vec<Vec<(u32, usize)>> = vec![Vec::with_capacity(BLOCK); pooled_q.len()];
                for (j, v) in block.chunks_exact(plen).enumerate() {
                    for (t, q) in pooled_q.iter().enumerate() {
                        let d = v.iter().zip(q).map(|(x, y)| u32::from(x.abs_diff(*y))).sum();
                        found[t].push((d, b * BLOCK + j));
                    }
                }
                found.into_iter().map(top).collect()
            })
            .collect();
        (0..pooled_q.len())
            .map(|t| {
                let candidates = per_block.iter().flat_map(|b| b[t].iter().copied()).collect();
                top(candidates).into_iter().map(|(_, r)| r).collect()
            })
            .collect()
    }

    fn tile(
        &self,
        canvas: &Canvas,
        profile: &Profile,
        badges: &BadgeSet,
        i: usize,
        query: &[u8],
        short: &[usize],
    ) -> (TileResult, Option<TileError>) {
        let (x, y) = profile.tile_origin(i);
        let (tw, th) = (profile.tile_w as f64, profile.tile_h as f64);
        let idx = &self.index;

        // Verify on full descriptors. When the input tile is not comfortably
        // sharper than the canonical size, references are blurred the same way
        // (down to the input's resolution and back) so scores stay comparable,
        // and the low-resolution acceptance limit applies.
        let src_w = (tw * canvas.sx).round() as usize;
        let src_h = (th * canvas.sy).round() as usize;
        let degrade = src_w * 4 < CANON_W * 5;
        let mut verified: Vec<(f32, usize)> = short
            .iter()
            .map(|&r| {
                let rms = if degrade {
                    idx.mask.distance(query, &index::degrade(idx.desc(r), src_w, src_h))
                } else {
                    idx.mask.distance(query, idx.desc(r))
                };
                (rms, r)
            })
            .collect();
        verified.sort_by(|a, b| a.0.total_cmp(&b.0));

        let (best_rms, best) = verified[0];
        let best_ref = &idx.refs[best];
        let competitor = verified
            .iter()
            .find(|(_, r)| idx.refs[*r].name != best_ref.name || idx.refs[*r].category != best_ref.category)
            .map(|&(rms, r)| {
                let c = &idx.refs[r];
                Candidate { set: c.set.clone(), number: c.number.clone(), name: c.name.clone(), lang: c.lang.clone(), rms }
            });

        // Quantity badge.
        let b = profile.badge();
        let observed = canvas.sample((x + b.x) as f64, (y + b.y) as f64, b.w as f64, b.h as f64, b.w, b.h);
        let ranked = badges.rank(&observed);
        let (qty, qty_rms) = ranked[0];
        let qty_runner_up_rms = ranked[1].1;

        let tile = TileResult {
            qty,
            set: best_ref.set.clone(),
            number: best_ref.number.clone(),
            name: best_ref.name.clone(),
            category: best_ref.category.clone(),
            lang: best_ref.lang.clone(),
            card_rms: best_rms,
            competitor: competitor.clone(),
            qty_rms,
            qty_runner_up_rms,
        };
        let t = &self.thresholds;
        let max_rms = if degrade { t.card_max_rms_low_res } else { t.card_max_rms };
        if best_rms > max_rms {
            let m = format!("best match {} {} {} rms {best_rms:.1}", best_ref.name, best_ref.set, best_ref.number);
            return (tile, Some(TileError::Card(m)));
        }
        if let Some(c) = &competitor
            && c.rms < best_rms * t.card_min_ratio
        {
            let m = format!(
                "{} {} {} ({best_rms:.1}) vs {} {} {} ({:.1})",
                best_ref.name, best_ref.set, best_ref.number, c.name, c.set, c.number, c.rms
            );
            return (tile, Some(TileError::Card(m)));
        }
        if qty_rms > t.qty_max_rms || qty_runner_up_rms < qty_rms * t.qty_min_ratio {
            let m = format!("best {qty} ({qty_rms:.1}), next {} ({qty_runner_up_rms:.1})", ranked[1].0);
            return (tile, Some(TileError::Quantity(m)));
        }
        (tile, None)
    }
}
