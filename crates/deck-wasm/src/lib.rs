//! C ABI over `deck-core` for the browser extension (`extension/lib/recognizer.ts`).
//!
//! Every call but `deck_alloc` and `deck_output` takes a buffer from
//! `deck_alloc`, frees it, and returns the length of a JSON text that stays
//! readable at `deck_output()` until the next call.

use std::sync::Mutex;

use deck_core::export::{DeckLine, ptcgl_text};
use deck_core::recognize::{Line, Thresholds};
use deck_core::{DeckRead, Index, Recognizer, check_layout};

static RECOGNIZER: Mutex<Option<Recognizer>> = Mutex::new(None);
static OUTPUT: Mutex<String> = Mutex::new(String::new());

#[unsafe(no_mangle)]
pub extern "C" fn deck_alloc(len: usize) -> *mut u8 {
    Box::into_raw(Box::<[u8]>::new_uninit_slice(len)).cast()
}

/// # Safety
/// `ptr` must come from `deck_alloc(len)`, be fully written, and not be used again.
unsafe fn take(ptr: *mut u8, len: usize) -> Vec<u8> {
    unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) }.into_vec()
}

fn output(json: String) -> usize {
    let len = json.len();
    *OUTPUT.lock().unwrap() = json;
    len
}

#[unsafe(no_mangle)]
pub extern "C" fn deck_output() -> *const u8 {
    OUTPUT.lock().unwrap().as_ptr()
}

/// `cards.bin` in; `null` or an error message out.
///
/// # Safety
/// See `take`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn deck_load_cards(ptr: *mut u8, len: usize) -> usize {
    let loaded = Index::from_bytes(unsafe { take(ptr, len) });
    let error = loaded.map(|index| *RECOGNIZER.lock().unwrap() = Some(Recognizer::new(index))).err();
    output(serde_json::json!(error.map(|e| e.to_string())).to_string())
}

/// Image in; `null` for a complete deck export, otherwise the refusing `DeckRead`.
///
/// # Safety
/// See `take`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn deck_check(ptr: *mut u8, len: usize) -> usize {
    let refused = check_layout(&unsafe { take(ptr, len) }, &Thresholds::default())
        .err()
        .map(|reason| DeckRead::Refused { reason });
    output(serde_json::to_string(&refused).expect("serializable"))
}

/// Image in, `DeckRead` out. Card data must be loaded.
///
/// # Safety
/// See `take`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn deck_read(ptr: *mut u8, len: usize) -> usize {
    let image = unsafe { take(ptr, len) };
    let read = RECOGNIZER.lock().unwrap().as_ref().expect("card data is loaded").read(&image);
    output(serde_json::to_string(&read).expect("serializable"))
}

/// `Line[]` JSON in, import text (as a JSON string) out.
///
/// # Safety
/// See `take`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn deck_format(ptr: *mut u8, len: usize) -> usize {
    let lines: Vec<Line> = serde_json::from_slice(&unsafe { take(ptr, len) }).expect("Line[] JSON");
    let lines: Vec<DeckLine> = lines
        .iter()
        .map(|l| DeckLine {
            qty: l.qty,
            name: &l.card.name,
            set: &l.card.set,
            number: &l.card.number,
            category: &l.card.category,
        })
        .collect();
    output(serde_json::json!(ptcgl_text(&lines)).to_string())
}
