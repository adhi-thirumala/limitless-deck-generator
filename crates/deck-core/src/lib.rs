//! Deterministic recognizer for Limitless ImgGen deck images.

pub mod export;
mod icc;
pub mod imageops;
pub mod index;
pub mod layout;
pub mod recognize;

pub use index::Index;
pub use recognize::{DeckRead, DeckReader, ReadStep, Recognition, Recognizer};
