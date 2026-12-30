// A tekken.json tokenizer (Mistral's format): byte-pair entries by rank, a split pattern, and the special ids in front
// of them, so an id is the entry's rank + the number of special ids. The special ids are written by name only
// (Tekken::encode, the text of a prompt's own markers); plain text never becomes one (Tekken::encode_plain).
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use ahash::RandomState;
use serde::Deserialize;
use tokenizers::utils::parallelism::MaybeParallelRefIterator;
use tokenizers::utils::SysRegex;

use crate::cut_points;

// How the files' pattern writes a run of digits: a first group of one to three, then groups of three. Its look-ahead
// reads the rest of the run at every group, so a run of LONG_RUN digits or more is grouped here (Tekken::shorten).
const DIGIT_GROUPS: &str = r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))";
const LONG_RUN: usize = 300;

#[derive(Deserialize)]
struct Entry {
    rank: usize,
    token_bytes: String,
}

#[derive(Deserialize)]
struct Special {
    rank: usize,
    token_str: String,
    is_control: bool,
}

#[derive(Deserialize)]
struct Config {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

#[derive(Deserialize)]
struct File {
    config: Config,
    vocab: Vec<Entry>,
    special_tokens: Vec<Special>,
}

pub struct Tekken {
    pattern: SysRegex,
    ranks: HashMap<Vec<u8>, u32, RandomState>,
    bytes: Vec<Vec<u8>>,                            // by rank
    specials: Vec<(String, bool)>,                  // by id: the name, and whether it is a control id
    special_ids: HashMap<String, u32, RandomState>,
    lengths: Vec<usize>,                            // the names' lengths in bytes, longest first
    begins: [bool; 256],                            // the bytes a name begins with
    digit_groups: bool,                             // the pattern holds DIGIT_GROUPS
    pieces: bool,                                   // a long text is encoded in pieces (cut_points)
}

impl Tekken {
    pub fn from_file(path: &str) -> Result<Tekken, String> {
        let text = std::fs::read(path).map_err(|e| e.to_string())?;
        let file: File = serde_json::from_slice(&text).map_err(|e| e.to_string())?;
        let n_special = file.config.default_num_special_tokens;
        let n_entries = file
            .config
            .default_vocab_size
            .checked_sub(n_special)
            .filter(|&n| n <= file.vocab.len())
            .ok_or("the vocabulary holds fewer entries than default_vocab_size - default_num_special_tokens")?;
        let mut bytes = vec![Vec::new(); n_entries];
        for e in file.vocab.iter().filter(|e| e.rank < n_entries) {
            bytes[e.rank] = base64::decode(&e.token_bytes).map_err(|e| e.to_string())?;
        }
        let ranks: HashMap<Vec<u8>, u32, RandomState> =
            bytes.iter().enumerate().map(|(rank, b)| (b.clone(), rank as u32)).collect();
        if ranks.len() != n_entries || (0..=255u8).any(|b| !ranks.contains_key(&vec![b])) {
            return Err("the vocabulary repeats an entry, leaves a rank out or lacks a single byte".into());
        }
        // an id the file does not name is a control id called <SPECIAL_n>
        let mut specials: Vec<(String, bool)> = (0..n_special).map(|i| (format!("<SPECIAL_{i}>"), true)).collect();
        for s in file.special_tokens {
            *specials.get_mut(s.rank).ok_or("a special token's rank is past default_num_special_tokens")? =
                (s.token_str, s.is_control);
        }
        let special_ids: HashMap<String, u32, RandomState> =
            specials.iter().enumerate().map(|(i, (name, _))| (name.clone(), i as u32)).collect();
        if special_ids.len() != n_special || special_ids.contains_key("") {
            return Err("two special tokens have one name, or one has none".into());
        }
        let mut lengths: Vec<usize> = specials.iter().map(|(name, _)| name.len()).collect();
        lengths.sort_unstable_by_key(|&n| Reverse(n));
        lengths.dedup();
        let mut begins = [false; 256];
        specials.iter().for_each(|(name, _)| begins[usize::from(name.as_bytes()[0])] = true);
        let digit_groups = file.config.pattern.contains(DIGIT_GROUPS);
        let pattern = SysRegex::new(&file.config.pattern).map_err(|e| e.to_string())?;
        let mut t = Tekken {
            pattern, ranks, bytes, specials, special_ids, lengths, begins, digit_groups, pieces: false,
        };
        t.pieces = crate::probe_holds(|s| Some(t.encode_plain(s)));
        Ok(t)
    }

    pub fn vocab_size(&self) -> usize {
        self.specials.len() + self.bytes.len()
    }

    pub fn n_special(&self) -> usize {
        self.specials.len()
    }

    pub fn longest_special(&self) -> usize {
        self.lengths.first().copied().unwrap_or(0)
    }

    pub fn serial(&mut self) {
        self.pieces = false;
    }

    // An id's bytes (a special id's name), None past the vocabulary.
    pub fn piece(&self, id: u32) -> Option<&[u8]> {
        let id = id as usize;
        match self.specials.get(id) {
            Some((name, _)) => Some(name.as_bytes()),
            None => self.bytes.get(id - self.specials.len()).map(Vec::as_slice),
        }
    }

    pub fn id_of(&self, piece: &str) -> Option<u32> {
        let entry = || self.ranks.get(piece.as_bytes()).map(|r| r + self.specials.len() as u32);
        self.special_ids.get(piece).copied().or_else(entry)
    }

    // The ids' bytes end to end; `skip_control`: without the control ids' names.
    pub fn decode(&self, ids: &[u32], skip_control: bool) -> Result<String, String> {
        let mut out = Vec::new();
        for &id in ids {
            if skip_control && self.specials.get(id as usize).is_some_and(|(_, control)| *control) {
                continue;
            }
            out.extend_from_slice(self.piece(id).ok_or_else(|| format!("id {id} is past the vocabulary"))?);
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }

    // The text's ids, with every special id's name in it read as that id (the longest name where two begin).
    // `special(id, end)` is told each one with the byte it ends at.
    pub fn encode(&self, text: &str, mut special: impl FnMut(usize, usize)) -> Vec<u32> {
        let mut ids = Vec::new();
        let (mut from, mut at) = (0, 0);
        while at < text.len() {
            let begins = self.begins[usize::from(text.as_bytes()[at])];
            let name = self.lengths.iter().filter(|_| begins).find_map(|&n| {
                let name = text.get(at..at + n)?;
                self.special_ids.get(name).map(|&id| (id, n))
            });
            let Some((id, n)) = name else {
                at += 1;
                continue;
            };
            ids.extend(self.encode_plain(&text[from..at]));
            ids.push(id);
            at += n;
            from = at;
            special(ids.len() - 1, at);
        }
        ids.extend(self.encode_plain(&text[from..]));
        ids
    }

    pub fn encode_plain(&self, text: &str) -> Vec<u32> {
        let cuts = if self.pieces { cut_points(text) } else { Vec::new() };
        if cuts.is_empty() {
            return self.encode_one(text);
        }
        let starts = std::iter::once(0).chain(cuts.iter().copied());
        let ends = cuts.iter().copied().chain(std::iter::once(text.len()));
        let parts: Vec<&str> = starts.zip(ends).map(|(a, b)| &text[a..b]).collect();
        let ids: Vec<Vec<u32>> = parts.maybe_par_iter().map(|p| self.encode_one(p)).collect();
        ids.concat()
    }

    fn encode_one(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3);
        let (short, runs) = self.shorten(text);
        let mut runs = runs.iter().peekable();
        for (start, end) in self.pattern.find_iter(&short) {
            self.merge(&short.as_bytes()[start..end], &mut ids);
            if let Some((_, digits)) = runs.next_if(|(at, _)| *at == end) {
                let ends: Vec<usize> = digits.char_indices().map(|(i, _)| i).step_by(3).chain([digits.len()]).collect();
                ends.windows(2).for_each(|g| self.merge(&digits.as_bytes()[g[0]..g[1]], &mut ids));
            }
        }
        ids
    }

    // `text` with every long run of digits cut to its first group and one of three, and what was cut from each: where
    // it stood in the short text, and its digits, whole groups of three.
    fn shorten<'t>(&self, text: &'t str) -> (Cow<'t, str>, Vec<(usize, &'t str)>) {
        let (mut short, mut runs, mut copied) = (String::new(), Vec::new(), 0);
        let mut run: Vec<usize> = Vec::new();   // where each digit of the run being read begins
        let mut end_run = |run: &mut Vec<usize>, end: usize| {
            if run.len() >= LONG_RUN {
                let from = run[run.len() % 3 + 3];
                short.push_str(&text[copied..from]);
                runs.push((short.len(), &text[from..end]));
                copied = end;
            }
            run.clear();
        };
        if self.digit_groups && text.len() >= LONG_RUN {
            for (i, c) in text.char_indices() {
                if c.is_numeric() {
                    run.push(i);
                } else if !run.is_empty() {
                    end_run(&mut run, i);
                }
            }
            end_run(&mut run, text.len());
        }
        if runs.is_empty() {
            return (Cow::Borrowed(text), runs);
        }
        short.push_str(&text[copied..]);
        (Cow::Owned(short), runs)
    }

    // Byte-pair merging: of all neighbours whose joined bytes are an entry the lowest rank is joined first, the
    // leftmost of equal ones, until none is left.
    fn merge(&self, piece: &[u8], ids: &mut Vec<u32>) {
        let n_special = self.specials.len() as u32;
        if let Some(rank) = self.ranks.get(piece) {
            ids.push(rank + n_special);
            return;
        }
        let n = piece.len();
        // the parts as a list over their first bytes: where the next one begins and the one before began
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let pair = |start: usize, next: &[usize]| {
            let end = *next.get(next[start])?;
            self.ranks.get(&piece[start..end]).map(|&rank| Reverse((rank, start, end)))
        };
        heap.extend((0..n).filter_map(|i| pair(i, &next)));
        while let Some(Reverse((_, start, end))) = heap.pop() {
            let mid = next[start];   // n at a part joined to the one before it, or the last part
            if mid >= n || next[mid] != end {
                continue;   // a neighbour was joined since
            }
            next[start] = end;
            next[mid] = n;
            if end < n {
                prev[end] = start;
            }
            heap.extend(pair(start, &next));
            if prev[start] < n {
                heap.extend(pair(prev[start], &next));
            }
        }
        let mut at = 0;
        while at < n {
            ids.push(self.ranks[&piece[at..next[at]]] + n_special);
            at = next[at];
        }
    }

    // Each id's first and last + 1 character in `text`, whose ids they are: a character an id holds a part of is its.
    pub fn char_offsets(&self, text: &str, ids: &[u32]) -> Vec<(u32, u32)> {
        let mut starts = vec![0u32; text.len() + 1];   // the characters begun before each byte
        for (i, b) in text.bytes().enumerate() {
            starts[i + 1] = starts[i] + u32::from(b & 0xC0 != 0x80);
        }
        let mut at = 0;
        ids.iter()
            .map(|&id| {
                let end = at + self.piece(id).map_or(0, <[u8]>::len);
                let first = starts[at + 1] - 1;
                at = end;
                (first, starts[end])
            })
            .collect()
    }
}
