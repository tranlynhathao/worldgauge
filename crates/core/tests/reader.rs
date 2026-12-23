//! The reader against archives made by a real gzip, whole and damaged.

use std::io::Write;

use flate2::{Compression, write::GzEncoder};
use worldgauge_core::archive::{Error, extract, scan};
use worldgauge_core::deflate::{find_block, inflate_from};

/// Marsaglia's xorshift, so that every run sees the same bytes.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn noise(&mut self, size: usize) -> Vec<u8> {
        (0..size).map(|_| self.next() as u8).collect()
    }

    fn text(&mut self, size: usize) -> Vec<u8> {
        const WORDS: [&str; 6] = ["road ", "car ", "lane ", "truck ", "person ", "rain "];
        let mut text = String::new();
        while text.len() < size {
            text += WORDS[self.below(WORDS.len())];
        }
        text.truncate(size);
        text.into_bytes()
    }
}

fn pack(files: &[Vec<u8>], level: u32) -> Vec<u8> {
    let mut gz = GzEncoder::new(Vec::new(), Compression::new(level));
    for (i, content) in files.iter().enumerate() {
        let mut header = [0_u8; 512];
        let mut put = |at: usize, text: &str| header[at..at + text.len()].copy_from_slice(text.as_bytes());
        put(0, &i.to_string());
        put(124, &format!("{:011o}", content.len()));
        put(148, "        ");
        put(257, "ustar");
        let sum: u32 = header.iter().map(|&b| u32::from(b)).sum();
        header[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
        gz.write_all(&header).unwrap();
        gz.write_all(content).unwrap();
        gz.write_all(&vec![0; content.len().next_multiple_of(512) - content.len()]).unwrap();
    }
    gz.finish().unwrap()
}

fn archives() -> Vec<(Vec<Vec<u8>>, Vec<u8>)> {
    let mut random = Random(1);
    let noise: Vec<_> = (0..6).map(|_| random.noise(90_000)).collect();
    let text: Vec<_> = (0..6).map(|_| random.text(90_000)).collect();
    [noise, text]
        .into_iter()
        .flat_map(|files| [1, 6, 9].map(|level| (files.clone(), pack(&files, level))))
        .collect()
}

#[test]
fn files_are_read_back_from_any_start() {
    for (files, whole) in archives() {
        for start in (0..whole.len()).step_by(whole.len() / 9) {
            let piece = &whole[start..];
            for found in scan(piece, None).unwrap() {
                let file = &files[found.name.parse::<usize>().unwrap()];
                match extract(piece, found.bit, found.skip, file.len()) {
                    Ok(content) => assert!(content == *file),
                    Err(error) => assert_eq!(error, Error::Unknown),
                }
            }
        }
    }
}

#[test]
fn a_piece_that_ends_early_is_an_error() {
    let whole = pack(&[Random(2).noise(100_000)], 6);
    let found = scan(&whole, None).unwrap().remove(0);
    assert_eq!(extract(&whole[..50_000], found.bit, found.skip, 100_000), Err(Error::Short));
    assert_eq!(extract(&whole, u64::MAX, usize::MAX, usize::MAX), Err(Error::Short));
}

#[test]
fn no_more_is_decoded_than_asked_for() {
    // A thousand to one: what a hostile archive would do to fill the memory.
    let whole = pack(&[vec![0; 50_000_000]], 9);
    assert!(inflate_from(&whole, 80, 10_000).unwrap().symbols.len() < 11_000);
    let room = whole.len() * 64 + (1 << 20) + 1000;
    assert!(scan(&whole, Some(80)).unwrap().iter().all(|f| f.ahead < room));
}

#[test]
fn damage_never_gets_past_an_error() {
    let (mut random, archives) = (Random(3), archives());
    for _ in 0..400 {
        let whole = &archives[random.below(archives.len())].1;
        let start = random.below(whole.len());
        let length = (1 + random.below(60_000)).min(whole.len() - start);
        let mut piece = whole[start..start + length].to_vec();
        for _ in 0..random.below(12) {
            let at = random.below(length);
            piece[at] ^= 1 << random.below(8);
        }
        // Any answer will do, as long as it is one.
        let bit = random.next() % (length as u64 * 8 + 9);
        let _ = (
            find_block(&piece, bit),
            scan(&piece, None),
            scan(&piece, Some(bit)),
            extract(&piece, bit, 100, 5000),
        );
    }
}
