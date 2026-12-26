//! Image -> complete deck, or an explicit refusal.

use std::io::Cursor;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::export::{self, DeckLine};
use crate::imageops::{Img, resize};
use crate::index::{self, CANON_H, CANON_W, Index};
use crate::layout::{self, Canvas, LayoutFit, Profile};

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
    fn layout_problem(&self, fit: &LayoutFit) -> Option<(&'static str, Refusal)> {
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

/// Tile rectangle in 1280x720 canvas units.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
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
    /// Best candidate with a different card name, if any was shortlisted.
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

fn decode(bytes: &[u8]) -> Result<Img, InputError> {
    let reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| InputError::Decode(e.to_string()))?;
    let (w, h) = reader.into_dimensions().map_err(|e| InputError::Decode(e.to_string()))?;
    if w > MAX_DIMENSION || h > MAX_DIMENSION {
        return Err(InputError::TooLarge(w, h));
    }
    let decoded = image::load_from_memory(bytes).map_err(|e| InputError::Decode(e.to_string()))?;
    Ok(Img::rgb(&decoded))
}

fn deck_layout<'a>(img: &'a Img, t: &Thresholds) -> Result<(Canvas<'a>, LayoutFit), Refusal> {
    let canvas = Canvas::new(img).ok_or(Refusal::NotADeck)?;
    let fit = layout::fit(&canvas);
    match t.layout_problem(&fit) {
        Some((_, refusal)) => Err(refusal),
        None => Ok((canvas, fit)),
    }
}

/// Whether the image is a complete deck export; needs no card data.
pub fn check_layout(bytes: &[u8], t: &Thresholds) -> Result<(), Refusal> {
    let img = decode(bytes).map_err(|_| Refusal::BadImage)?;
    deck_layout(&img, t).map(|_| ())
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
        Ok(self.recognize_image(&decode(bytes)?))
    }

    /// Like `recognize`, but tiles with two plausible readings list both
    /// instead of failing the whole deck.
    pub fn read(&self, bytes: &[u8]) -> DeckRead {
        self.try_read(bytes).map_or_else(|reason| DeckRead::Refused { reason }, |tiles| DeckRead::Deck { tiles })
    }

    fn try_read(&self, bytes: &[u8]) -> Result<Vec<Tile>, Refusal> {
        let img = decode(bytes).map_err(|_| Refusal::BadImage)?;
        let (canvas, fit) = deck_layout(&img, &self.thresholds)?;
        self.tiles(&canvas, &fit)
            .iter()
            .enumerate()
            .map(|(i, tile)| {
                let (x, y) = fit.profile.tile_origin(i);
                let rect = Rect { x, y, w: fit.profile.tile_w, h: fit.profile.tile_h };
                Ok(Tile { rect, options: tile.options()? })
            })
            .collect()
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
        let mut out = Recognition {
            outcome: "unreadable",
            reason: None,
            layout: Some(fit.profile.name),
            layout_mismatch: fit.mismatch,
            layout_runner_up: fit.runner_up,
            tiles: Vec::new(),
            text: None,
        };
        if let Some((reason, _)) = self.thresholds.layout_problem(&fit) {
            out.reason = Some(reason.into());
            return out;
        }
        // Every tile is evaluated (its scores are reported even on refusal);
        // the first failing tile decides the refusal reason.
        out.tiles = self.tiles(&canvas, &fit);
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

    fn tiles(&self, canvas: &Canvas, fit: &LayoutFit) -> Vec<TileResult> {
        let profile = fit.profile;
        let full = if profile.badge().w == self.large_badges.w { &self.large_badges } else { &self.small_badges };
        let degraded;
        let badges = if canvas.sx < 0.95 {
            degraded = full.degraded(canvas.sx, canvas.sy);
            &degraded
        } else {
            full
        };
        let queries: Vec<Vec<u8>> = (0..fit.tiles)
            .into_par_iter()
            .map(|i| {
                let (x, y) = profile.tile_origin(i);
                let rect = (profile.tile_w as f64, profile.tile_h as f64);
                index::describe(&canvas.sample(x as f64, y as f64, rect.0, rect.1, CANON_W, CANON_H))
            })
            .collect();
        let shortlists = self.shortlist(&queries);
        (0..fit.tiles)
            .into_par_iter()
            .map(|i| self.tile(canvas, profile, badges, i, &queries[i], &shortlists[i]))
            .collect()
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
    ) -> TileResult {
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
                    idx.mask.distance(query, &index::degrade(&idx.desc(r), src_w, src_h))
                } else {
                    idx.mask.distance(query, &idx.desc(r))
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
                Candidate {
                    set: c.set.clone(),
                    number: c.number.clone(),
                    name: c.name.clone(),
                    category: c.category.clone(),
                    lang: c.lang.clone(),
                    rms,
                }
            });

        // Quantity badge.
        let b = profile.badge();
        let observed = canvas.sample((x + b.x) as f64, (y + b.y) as f64, b.w as f64, b.h as f64, b.w, b.h);
        let ranked = badges.rank(&observed);
        let (qty, qty_rms) = ranked[0];
        let (qty_runner_up, qty_runner_up_rms) = ranked[1];

        let t = &self.thresholds;
        TileResult {
            qty,
            set: best_ref.set.clone(),
            number: best_ref.number.clone(),
            name: best_ref.name.clone(),
            category: best_ref.category.clone(),
            lang: best_ref.lang.clone(),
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
    use crate::layout::PROFILES;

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
        // Exactly on a limit is still accepted.
        assert_eq!(tile((11.0, 16.5), CLEAR, false).options(), lines(&[(4, "Best")]));
        assert_eq!(tile((11.0, 16.5f32.next_down()), CLEAR, false).options(), lines(&[(4, "Best"), (4, "Other")]));
        assert_eq!(tile((11.0f32.next_up(), 90.0), CLEAR, false).options(), Err(Refusal::UnreadableCard));
        // Over the limit there is no choice to offer, however close the runner-up.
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
        // An unreadable half refuses even when the other half would be a choice.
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
            t.layout_problem(&LayoutFit { profile, tiles, mismatch, runner_up, empty_tiles }).map(|(_, r)| r)
        };
        assert_eq!(refusal(40, 0.05, 0.9, 0), None);
        assert_eq!(refusal(40, 0.05f64.next_up(), 0.9, 0), Some(Refusal::NotADeck));
        assert_eq!(refusal(40, 0.0, 0.003, 0), None);
        assert_eq!(refusal(40, 0.0, 0.003f64.next_down(), 0), Some(Refusal::NotADeck));
        assert_eq!(refusal(40, 0.0, 0.9, 1), Some(Refusal::NotADeck));
        assert_eq!(refusal(41, 0.0, 0.9, 0), Some(Refusal::TooManyCards));
    }
}
