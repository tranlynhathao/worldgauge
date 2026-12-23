//! Reads a deflate stream from any point in it.
//!
//! Deflate has no marks to start from: blocks begin at any bit, and a block may copy from the 32 KiB before it.
//! So the reader tries every bit until one starts a block whose code tables are valid and whose successor is a
//! block too, and carries what it cannot know, a copy from before its start, as a placeholder. In an archive of
//! videos almost nothing is copied from far back, so the placeholders are gone after a few kilobytes.

/// How far back a block may copy from.
pub const WINDOW: usize = 32_768;

/// Below 256 a byte; from 256 up the byte that stood (value - 256) places into the unknown window.
pub type Symbol = u16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    /// Where it starts, in bits from the start of the input.
    pub bit: u64,
    /// How many symbols came before it.
    pub out: usize,
}

#[derive(Debug, Default)]
pub struct Inflated {
    pub symbols: Vec<Symbol>,
    /// Every block that was decoded, in order.
    pub blocks: Vec<Block>,
}

/// The data stops being deflate in the block that starts at this bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotDeflate(pub u64);

const PRECODE_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227,
    258,
];
const LENGTH_EXTRA: [u8; 29] =
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097,
    6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u8; 30] =
    [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const END_OF_BLOCK: usize = 256;
const MAX_BITS: usize = 15;

/// Why a block was not read to its end.
enum Stop {
    /// It runs past the end of the input.
    Truncated,
    /// The bits are not deflate.
    Invalid,
    /// As many symbols exist as were asked for.
    Enough,
}

struct Bits<'a> {
    input: &'a [u8],
    at: u64,
}

impl<'a> Bits<'a> {
    fn new(input: &'a [u8], at: u64) -> Self {
        Self { input, at }
    }

    /// At least 56 valid bits, zeros past the end.
    #[inline]
    fn peek(&self) -> u64 {
        let rest = self.input.get((self.at >> 3) as usize..).unwrap_or(&[]);
        let word = rest.first_chunk::<8>().map_or_else(
            || rest.iter().rev().fold(0, |word, &byte| word << 8 | u64::from(byte)),
            |bytes| u64::from_le_bytes(*bytes),
        );
        word >> (self.at & 7)
    }

    #[inline]
    fn skip(&mut self, n: u32) -> Result<(), Stop> {
        self.at += u64::from(n);
        if self.at > self.input.len() as u64 * 8 { Err(Stop::Truncated) } else { Ok(()) }
    }

    #[inline]
    fn take(&mut self, n: u32) -> Result<usize, Stop> {
        let value = self.peek() & ((1 << n) - 1);
        self.skip(n)?;
        Ok(value as usize)
    }

    fn align(&mut self) {
        self.at = self.at.next_multiple_of(8);
    }
}

/// A Huffman code as one table indexed by the next bits of the input: symbol << 4 | length.
struct Code {
    table: Box<[u16; 1 << MAX_BITS]>,
    mask: usize,
}

impl Code {
    fn new() -> Self {
        Self { table: Box::new([0; 1 << MAX_BITS]), mask: 0 }
    }

    /// False when the lengths do not make a complete code. One lone distance is allowed, as zlib does.
    fn build(&mut self, lengths: &[u8], allow_single: bool) -> bool {
        let mut count = [0_u32; MAX_BITS + 1];
        for &n in lengths {
            count[usize::from(n)] += 1;
        }
        count[0] = 0;
        let mut left = 1_i32;
        let mut next = [0_u32; MAX_BITS + 2];
        for n in 1..=MAX_BITS {
            left = left * 2 - count[n] as i32;
            if left < 0 {
                return false;
            }
            next[n + 1] = (next[n] + count[n]) << 1;
        }
        if left != 0 && !(allow_single && count.iter().sum::<u32>() <= 1) {
            return false;
        }
        let width = count.iter().rposition(|&c| c > 0).unwrap_or(1);
        let table = &mut self.table[..1 << width];
        self.mask = table.len() - 1;
        table.fill(0);
        for (symbol, &n) in lengths.iter().enumerate().filter(|&(_, &n)| n > 0) {
            let code = next[usize::from(n)];
            next[usize::from(n)] += 1;
            // Codes come with their first bit lowest.
            let reversed = (code.reverse_bits() >> (32 - u32::from(n))) as usize;
            for entry in table[reversed..].iter_mut().step_by(1 << n) {
                *entry = (symbol << 4) as u16 | u16::from(n);
            }
        }
        true
    }

    #[inline]
    fn read(&self, bits: &mut Bits) -> Result<usize, Stop> {
        let entry = self.table[bits.peek() as usize & self.mask & ((1 << MAX_BITS) - 1)];
        if entry == 0 {
            return Err(Stop::Invalid);
        }
        bits.skip(u32::from(entry & 15))?;
        Ok(usize::from(entry >> 4))
    }
}

struct Decoder {
    literal: Code,
    distance: Code,
    precode: Code,
}

impl Decoder {
    fn new() -> Self {
        Self { literal: Code::new(), distance: Code::new(), precode: Code::new() }
    }

    /// Reads the header of a block with codes of its own, after the 3 bits that say so.
    fn read_codes(&mut self, bits: &mut Bits) -> Result<(), Stop> {
        let literals = bits.take(5)? + 257;
        let distances = bits.take(5)? + 1;
        let precodes = bits.take(4)? + 4;
        if literals > 286 || distances > 30 {
            return Err(Stop::Invalid);
        }
        let mut short = [0_u8; 19];
        for &place in &PRECODE_ORDER[..precodes] {
            short[place] = bits.take(3)? as u8;
        }
        if !self.precode.build(&short, false) {
            return Err(Stop::Invalid);
        }
        let mut lengths = [0_u8; 286 + 30];
        let lengths = &mut lengths[..literals + distances];
        let mut i = 0;
        while i < lengths.len() {
            let (value, repeat) = match self.precode.read(bits)? {
                16 if i == 0 => return Err(Stop::Invalid),
                16 => (lengths[i - 1], 3 + bits.take(2)?),
                17 => (0, 3 + bits.take(3)?),
                18 => (0, 11 + bits.take(7)?),
                length => (length as u8, 1),
            };
            lengths.get_mut(i..i + repeat).ok_or(Stop::Invalid)?.fill(value);
            i += repeat;
        }
        let (literal, distance) = lengths.split_at(literals);
        if literal[END_OF_BLOCK] > 0 && self.literal.build(literal, false) && self.distance.build(distance, true) {
            Ok(())
        } else {
            Err(Stop::Invalid)
        }
    }

    fn fixed_codes(&mut self) {
        let mut literal = [8_u8; 288];
        literal[144..256].fill(9);
        literal[256..280].fill(7);
        self.literal.build(&literal, false);
        self.distance.build(&[5; 32], false);
    }

    /// Decodes one block and says whether it was the stream's last.
    fn read_block(&mut self, bits: &mut Bits, out: &mut Vec<Symbol>, limit: usize) -> Result<bool, Stop> {
        let last = bits.take(1)? == 1;
        match bits.take(2)? {
            0 => {
                read_stored(bits, out)?;
                return Ok(last);
            }
            1 => self.fixed_codes(),
            2 => self.read_codes(bits)?,
            _ => return Err(Stop::Invalid),
        }
        while out.len() < limit {
            let symbol = self.literal.read(bits)?;
            if symbol < END_OF_BLOCK {
                out.push(symbol as Symbol);
                continue;
            }
            if symbol == END_OF_BLOCK {
                return Ok(last);
            }
            let i = symbol - END_OF_BLOCK - 1;
            let base = *LENGTH_BASE.get(i).ok_or(Stop::Invalid)?;
            let length = usize::from(base) + bits.take(u32::from(LENGTH_EXTRA[i]))?;
            let i = self.distance.read(bits)?;
            let base = *DISTANCE_BASE.get(i).ok_or(Stop::Invalid)?;
            let distance = usize::from(base) + bits.take(u32::from(DISTANCE_EXTRA[i]))?;
            copy_back(out, distance, length);
        }
        Err(Stop::Enough)
    }
}

#[inline]
fn copy_back(out: &mut Vec<Symbol>, distance: usize, length: usize) {
    let size = out.len();
    if distance <= size && length <= distance {
        out.extend_from_within(size - distance..size - distance + length);
        return;
    }
    for to in size..size + length {
        // Distances end at the window's size, so a place before the start always lies in the window.
        out.push(if to >= distance { out[to - distance] } else { (256 + WINDOW + to - distance) as Symbol });
    }
}

fn read_stored(bits: &mut Bits, out: &mut Vec<Symbol>) -> Result<(), Stop> {
    bits.align();
    let length = bits.take(16)?;
    if bits.take(16)? != length ^ 0xffff {
        return Err(Stop::Invalid);
    }
    let start = (bits.at >> 3) as usize;
    let bytes = bits.input.get(start..start + length).ok_or(Stop::Truncated)?;
    out.extend(bytes.iter().map(|&byte| Symbol::from(byte)));
    bits.skip(length as u32 * 8)
}

/// Whether blocks start here. Chance matches decide how much proof that takes: a stored block shows only a 16-bit
/// check, a block with codes of its own three complete codes, and one with the fixed codes nothing, as almost any
/// bits decode with those. So a fixed block never counts, and reading starts after it.
fn starts_blocks(input: &[u8], bit: u64, decoder: &mut Decoder, scratch: &mut Vec<Symbol>) -> bool {
    const ENOUGH: u32 = 4;
    const LIMIT: usize = 1 << 24;
    scratch.clear();
    let mut bits = Bits::new(input, bit);
    let mut proof = 0;
    while proof < ENOUGH {
        let kind = (bits.peek() >> 1) & 3;
        if kind == 1 {
            return false;
        }
        match decoder.read_block(&mut bits, scratch, LIMIT) {
            Ok(true) => return proof > 0,
            Ok(false) => proof += if kind == 2 { 3 } else { 1 },
            Err(Stop::Invalid) => return false,
            Err(Stop::Truncated | Stop::Enough) => return proof > 1,
        }
    }
    true
}

/// Whether a block with codes of its own can start here, judged by its header alone: fast, and wrong for only one
/// in a few hundred places.
fn plausible(input: &[u8], bit: u64) -> bool {
    /// The share of all codes that one of each length takes, in 128ths. They must add up to the whole.
    const SHARE: [u32; 8] = [0, 64, 32, 16, 8, 4, 2, 1];
    let head = Bits::new(input, bit).peek();
    if (head >> 3) & 31 > 29 || (head >> 8) & 31 > 29 {
        return false;
    }
    let count = ((head >> 13) & 15) as u32 + 4;
    let taken = |lengths: u64, n: u32| (0..n).map(|i| SHARE[(lengths >> (3 * i)) as usize & 7]).sum::<u32>();
    // The first 13 are all that the 56 bits at hand hold.
    let first = taken(head >> 17, count.min(13));
    let rest = if count > 13 { taken(Bits::new(input, bit + 17 + 39).peek(), count - 13) } else { 0 };
    first + rest == 128
}

/// The first bit at or after `from` where a block starts, or nothing when the input holds none.
pub fn find_block(input: &[u8], from: u64) -> Option<u64> {
    let mut decoder = Decoder::new();
    let mut scratch = Vec::new();
    let end = (input.len() as u64 * 8).saturating_sub(100);
    (from..end).find(|&bit| {
        let possible = match Bits::new(input, bit).peek() & 7 {
            // Not the last, with codes of its own.
            4 => plausible(input, bit),
            // Not the last, stored: its length and the complement come on a byte boundary.
            0 => {
                let lengths = Bits::new(input, (bit + 3).next_multiple_of(8)).peek() as u32;
                let (length, complement) = (lengths as u16, (lengths >> 16) as u16);
                length == !complement && length != 0
            }
            _ => false,
        };
        possible && starts_blocks(input, bit, &mut decoder, &mut scratch)
    })
}

/// Decodes from the block at `bit` until the input runs out, the stream ends or `limit` symbols exist. A block that
/// the input holds only a part of is left out.
pub fn inflate_from(input: &[u8], bit: u64, limit: usize) -> Result<Inflated, NotDeflate> {
    let mut decoder = Decoder::new();
    let mut result = Inflated::default();
    if bit > input.len() as u64 * 8 {
        return Ok(result);
    }
    let out = &mut result.symbols;
    out.reserve(limit.min(input.len() + input.len() / 8).saturating_add(1 << 16));
    let mut bits = Bits::new(input, bit);
    while out.len() < limit {
        let block = Block { bit: bits.at, out: out.len() };
        let read = decoder.read_block(&mut bits, out, limit);
        match read {
            Ok(_) | Err(Stop::Enough) => result.blocks.push(block),
            Err(Stop::Truncated) => out.truncate(block.out),
            Err(Stop::Invalid) => return Err(NotDeflate(block.bit)),
        }
        if !matches!(read, Ok(false)) {
            break;
        }
    }
    Ok(result)
}
