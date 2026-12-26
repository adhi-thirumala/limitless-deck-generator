//! Deterministic recognizer for Limitless ImgGen deck images.

pub mod export;
pub mod imageops;
pub mod index;
pub mod layout;
pub mod recognize;

pub use index::Index;
pub use recognize::{DeckRead, Recognition, Recognizer, check_layout};
