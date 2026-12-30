//! C ABI over `deck-core` for the browser extension (`extension/lib/recognizer.ts`).
//!
//! `deck_read`, `deck_load_cards` and `deck_format` consume their input.
//! A zero result means yield and call `deck_step`. A positive result is
//! the length of the JSON at `deck_output()`, readable until the next call.

use std::mem::MaybeUninit;

use deck_core::export::{DeckLine, ptcgl_text};
use deck_core::recognize::Line;
use deck_core::{DeckReader, ReadStep};

#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
struct State<T>(std::cell::RefCell<T>);

// SAFETY: `wasm32` without `atomics` is strictly single-threaded.
#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
unsafe impl<T> Sync for State<T> {}

#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
impl<T> State<T> {
    const fn new(value: T) -> Self {
        Self(std::cell::RefCell::new(value))
    }

    #[inline]
    fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        f(&mut self.0.borrow_mut())
    }
}

#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
struct State<T>(std::sync::Mutex<T>);

#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
impl<T> State<T> {
    const fn new(value: T) -> Self {
        Self(std::sync::Mutex::new(value))
    }

    #[inline]
    fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        f(&mut self.0.lock().unwrap())
    }
}

static ENGINE: State<DeckReader> = State::new(DeckReader::new());
static OUTPUT: State<Vec<u8>> = State::new(Vec::new());

#[unsafe(no_mangle)]
pub extern "C" fn deck_alloc(len: usize) -> *mut u8 {
    Box::into_raw(Box::<[u8]>::new_uninit_slice(len)).cast()
}

/// Release an input that was never passed to a consuming call.
///
/// # Safety
/// `ptr` must come from `deck_alloc(len)` and not be used again. The buffer
/// need not be fully written.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn deck_free(ptr: *mut u8, len: usize) {
    let buf = std::ptr::slice_from_raw_parts_mut(ptr.cast::<MaybeUninit<u8>>(), len);
    drop(unsafe { Box::from_raw(buf) });
}

/// # Safety
/// `ptr` must come from `deck_alloc(len)`, be fully written, and not be used again.
unsafe fn take(ptr: *mut u8, len: usize) -> Vec<u8> {
    unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) }.into_vec()
}

fn output(write: impl FnOnce(&mut Vec<u8>)) -> usize {
    OUTPUT.with(|out| {
        out.clear();
        write(out);
        out.len()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn deck_output() -> *const u8 {
    OUTPUT.with(|out| out.as_ptr())
}

#[optimize(size)]
fn progress(step: ReadStep) -> usize {
    match step {
        ReadStep::More => 0,
        ReadStep::NeedsCards => output(|out| out.extend_from_slice(b"null")),
        ReadStep::Done(read) => output(|out| serde_json::to_writer(out, &read).expect("serializable")),
    }
}

/// Start a read. `null` requests card data after layout, never before.
///
/// # Safety
/// See `take`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn deck_read(ptr: *mut u8, len: usize) -> usize {
    progress(ENGINE.with(|engine| engine.read(&unsafe { take(ptr, len) })))
}

/// Advance a read after a zero result.
#[unsafe(no_mangle)]
pub extern "C" fn deck_step() -> usize {
    progress(ENGINE.with(DeckReader::step))
}

/// Discard only the current read, including a layout waiting for card data.
#[unsafe(no_mangle)]
pub extern "C" fn deck_cancel() {
    ENGINE.with(DeckReader::cancel);
}

/// `cards.bin` in; continue the pending read or return an index error message.
///
/// # Safety
/// See `take`.
#[unsafe(no_mangle)]
#[optimize(size)]
pub unsafe extern "C" fn deck_load_cards(ptr: *mut u8, len: usize) -> usize {
    match ENGINE.with(|engine| engine.load_cards(unsafe { take(ptr, len) })) {
        Ok(()) => 0,
        Err(e) => output(|out| serde_json::to_writer(out, &e.to_string()).expect("serializable")),
    }
}

/// `Line[]` JSON in, import text (as a JSON string) out.
///
/// # Safety
/// See `take`.
#[unsafe(no_mangle)]
#[optimize(size)]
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
    output(|out| serde_json::to_writer(out, &ptcgl_text(&lines)).expect("serializable"))
}
