//! Damaged and hostile archives must end in an error, never in a panic, a hang or a full memory.
//!     cargo +nightly fuzz run reader

#![no_main]

use libfuzzer_sys::fuzz_target;
use worldgauge_core::archive::{extract, scan};

fuzz_target!(|piece: &[u8]| {
    // From a place that is looked for, and from one that a wrong index might name.
    let _ = scan(piece, None);
    if let Some(&bit) = piece.first() {
        let _ = scan(piece, Some(u64::from(bit)));
        let _ = extract(piece, u64::from(bit), piece.len(), 1 << 16);
    }
});
