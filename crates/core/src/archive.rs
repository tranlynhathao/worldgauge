//! Finds and reads files in a piece cut from a .tar.gz.

use std::fmt;

use crate::deflate::{Inflated, NotDeflate, Symbol, WINDOW, find_block, inflate_from};

const HEADER: usize = 512;

/// A file whose tar header lies in the piece.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub name: String,
    pub size: u64,
    /// Where a block starts from which the file can be read.
    pub bit: u64,
    /// How many bytes come between that block and the file's first.
    pub skip: usize,
    /// How many come between the piece's first block and the file's first.
    pub ahead: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotDeflate(u64),
    /// The piece ends before the file does.
    Short,
    /// What the file repeats lies before the piece.
    Unknown,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::NotDeflate(bit) => write!(f, "not a deflate block at bit {bit}"),
            Self::Short => f.write_str("the piece ends before the file does"),
            Self::Unknown => f.write_str("the file copies from data before the piece"),
        }
    }
}

impl std::error::Error for Error {}

impl From<NotDeflate> for Error {
    fn from(NotDeflate(bit): NotDeflate) -> Self {
        Self::NotDeflate(bit)
    }
}

/// The files whose headers lie in the piece. The first block is looked for unless the bit it starts at is known.
pub fn scan(piece: &[u8], start: Option<u64>) -> Result<Vec<Found>, Error> {
    let Some(start) = start.or_else(|| find_block(piece, 0)) else { return Ok(Vec::new()) };
    // A few bytes can stand for gigabytes. Nothing worth indexing here is packed that tightly.
    let limit = piece.len().saturating_mul(64).saturating_add(1 << 20);
    let Inflated { symbols, blocks } = inflate_from(piece, start, limit)?;
    let found = headers(&symbols).map(|(at, name, size)| {
        let ahead = at + HEADER;
        // Far enough ahead that all the file may copy from has been read when it starts.
        let from = blocks[blocks.partition_point(|b| b.out + WINDOW <= ahead).saturating_sub(1)];
        Found { name, size, bit: from.bit, skip: ahead - from.out, ahead }
    });
    Ok(found.collect())
}

/// `size` bytes, from `skip` bytes after the block that starts at `bit`.
pub fn extract(piece: &[u8], bit: u64, skip: usize, size: usize) -> Result<Vec<u8>, Error> {
    let end = skip.checked_add(size).ok_or(Error::Short)?;
    let symbols = inflate_from(piece, bit, end)?.symbols;
    let file = symbols.get(skip..end).ok_or(Error::Short)?;
    if file.iter().any(|&s| s > 255) {
        return Err(Error::Unknown);
    }
    Ok(file.iter().map(|&s| s as u8).collect())
}

/// Place, name and size of every tar header among the symbols, known by its magic and its checksum.
fn headers(symbols: &[Symbol]) -> impl Iterator<Item = (usize, String, u64)> {
    const MAGIC: usize = 257;
    const USTAR: [Symbol; 5] = [b'u' as Symbol, b's' as Symbol, b't' as Symbol, b'a' as Symbol, b'r' as Symbol];
    let magics = symbols.get(MAGIC..).unwrap_or(&[]).windows(USTAR.len()).enumerate();
    magics.filter(|(_, w)| w[0] == USTAR[0] && *w == USTAR).filter_map(|(at, _)| {
        let mut header = [0_u8; HEADER];
        for (byte, &symbol) in header.iter_mut().zip(symbols.get(at..at + HEADER)?) {
            *byte = u8::try_from(symbol).ok()?;
        }
        let text = |from: usize, length: usize| {
            let field = &header[from..from + length];
            &field[..field.iter().position(|&b| b == 0).unwrap_or(length)]
        };
        let octal = |from, length| {
            let digits = text(from, length).iter().filter(|b| (b'0'..=b'7').contains(b));
            digits.fold(0_u64, |value, digit| value << 3 | u64::from(digit - b'0'))
        };
        // The checksum is taken as if its own field held spaces.
        let sum =
            header.iter().enumerate().map(|(i, &b)| u64::from(if (148..156).contains(&i) { b' ' } else { b }));
        if sum.sum::<u64>() != octal(148, 8) {
            return None;
        }
        let (prefix, name) = (String::from_utf8_lossy(text(345, 155)), String::from_utf8_lossy(text(0, 100)));
        let name = if prefix.is_empty() { name.into_owned() } else { format!("{prefix}/{name}") };
        Some((at, name, octal(124, 12)))
    })
}
