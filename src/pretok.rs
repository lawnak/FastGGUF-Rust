// Pre-tokenizers: BPE merges never cross the borders of these pieces, so the split has to be the one
// the model was trained with (`tokenizer.ggml.pre`). Written by hand from the regexes in the comments.

use crate::unicode::{is_letter, is_mark};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pre {
    /// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    Llama3,
    /// the same with one digit at a time
    Qwen2,
    /// Qwen2, with combining marks counted as letters
    Qwen35,
    /// Mistral Nemo and later: no contractions, words also end where a capital follows a small letter
    Tekken,
    /// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
    Gpt2,
    /// every digit alone, then Gpt2 on what is between them (SmolLM, StarCoder)
    Gpt2Digits,
    /// Gemma 4: only runs of newlines are separated from the text
    Lines,
}

impl Pre {
    /// from `tokenizer.ggml.pre`; None = a name this program does not know
    pub fn from_name(name: &str) -> Option<Pre> {
        Some(match name {
            "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "lfm2" | "dbrx" | "smaug-bpe" => Pre::Llama3,
            "qwen2" | "deepseek-r1-qwen" | "stablelm2" | "hunyuan" => Pre::Qwen2,
            "qwen35" => Pre::Qwen35,
            "tekken" | "pixtral" => Pre::Tekken,
            "gpt-2" | "phi-2" | "olmo" | "mpt" => Pre::Gpt2,
            "smollm" | "starcoder" | "refact" | "command-r" => Pre::Gpt2Digits,
            "gemma4" => Pre::Lines,
            _ => return None,
        })
    }

    /// these tokenizers take a piece that is a token as a whole without looking at the merges
    pub fn whole_word_first(self) -> bool {
        matches!(self, Pre::Llama3 | Pre::Tekken)
    }

    /// calls f with each piece of the text, in order
    pub fn split(self, text: &str, mut f: impl FnMut(&str)) {
        let (at, c): (Vec<usize>, Vec<char>) = text.char_indices().unzip();
        let pos = |i: usize| at.get(i).copied().unwrap_or(text.len());
        let mut i = 0;
        // Gpt2Digits: the text between two digits is split as if it stood alone
        let mut seg_end = 0;
        while i < c.len() {
            let end = match self {
                Pre::Gpt2Digits => {
                    if c[i].is_numeric() {
                        i + 1
                    } else {
                        if seg_end <= i {
                            seg_end = run(&c, i, |ch| !ch.is_numeric());
                        }
                        gpt2(&c[..seg_end], i)
                    }
                }
                Pre::Gpt2 => gpt2(&c, i),
                Pre::Lines => run(&c, i, |ch| (ch == '\n') == (c[i] == '\n')),
                _ => self.modern(&c, i),
            };
            f(&text[pos(i)..pos(end)]);
            i = end;
        }
    }

    /// end of the piece that starts at i, for the Llama 3 / Qwen / Tekken family
    fn modern(self, c: &[char], i: usize) -> usize {
        let marks = self == Pre::Qwen35;
        let word = |ch: char| is_letter(ch) || (marks && is_mark(ch));
        let other = |ch: char| !ch.is_whitespace() && !ch.is_numeric() && !word(ch);
        let next = c.get(i + 1).copied();

        // [^\r\n\p{L}\p{N}]? in front of a word
        let prefix = !matches!(c[i], '\r' | '\n') && !is_letter(c[i]) && !c[i].is_numeric();
        if self == Pre::Tekken {
            for rule in [tekken_lower, tekken_upper] {
                if let Some(end) = (if prefix { rule(c, i + 1) } else { None }).or_else(|| rule(c, i)) {
                    return end;
                }
            }
        } else {
            if let Some(end) = contraction(c, i, true) {
                return end;
            }
            if word(c[i]) {
                return run(c, i, word);
            }
            if prefix && next.is_some_and(word) {
                return run(c, i + 1, word);
            }
        }
        if c[i].is_numeric() {
            let max = if self == Pre::Llama3 { 3 } else { 1 };
            return run(c, i, |ch| ch.is_numeric()).min(i + max);
        }
        let start = if c[i] == ' ' && next.is_some_and(other) { i + 1 } else { i };
        if other(c[start]) {
            let slash = self == Pre::Tekken;
            return run(c, run(c, start, other), |ch| matches!(ch, '\r' | '\n') || (slash && ch == '/'));
        }
        let ws = run(c, i, char::is_whitespace);
        match c[i..ws].iter().rposition(|ch| matches!(ch, '\r' | '\n')) {
            Some(last) => i + last + 1,
            None => spaces(c, i, ws),
        }
    }
}

/// first index from i on where the condition no longer holds
fn run(c: &[char], i: usize, ok: impl Fn(char) -> bool) -> usize {
    c[i..].iter().position(|&ch| !ok(ch)).map_or(c.len(), |n| i + n)
}

/// \s+(?!\S)|\s+ : the last space stays with the word that follows
fn spaces(c: &[char], i: usize, ws: usize) -> usize {
    if ws < c.len() && ws - i > 1 {
        ws - 1
    } else {
        ws.max(i + 1)
    }
}

/// 's 't 'm 'd 're 've 'll
fn contraction(c: &[char], i: usize, any_case: bool) -> Option<usize> {
    if c[i] != '\'' {
        return None;
    }
    let at = |k: usize| c.get(i + k).map(|ch| if any_case { ch.to_ascii_lowercase() } else { *ch });
    match (at(1)?, at(2)) {
        ('s' | 't' | 'm' | 'd', _) => Some(i + 2),
        ('r' | 'v', Some('e')) | ('l', Some('l')) => Some(i + 3),
        _ => None,
    }
}

fn gpt2(c: &[char], i: usize) -> usize {
    if let Some(end) = contraction(c, i, false) {
        return end;
    }
    let start = if c[i] == ' ' && i + 1 < c.len() { i + 1 } else { i };
    let other = |ch: char| !ch.is_whitespace() && !is_letter(ch) && !ch.is_numeric();
    if is_letter(c[start]) {
        run(c, start, is_letter)
    } else if c[start].is_numeric() {
        run(c, start, char::is_numeric)
    } else if other(c[start]) {
        run(c, start, other)
    } else {
        spaces(c, i, run(c, i, char::is_whitespace))
    }
}

// Tekken's word is letters and marks, "not a small a-z" (upper) then "not a capital A-Z" (lower);
// letters of other scripts are both
fn tekken_up(ch: char) -> bool {
    !ch.is_ascii_lowercase() && (is_letter(ch) || is_mark(ch))
}
fn tekken_low(ch: char) -> bool {
    !ch.is_ascii_uppercase() && (is_letter(ch) || is_mark(ch))
}

/// upper* lower+
fn tekken_lower(c: &[char], i: usize) -> Option<usize> {
    let up = run(c, i.min(c.len()), tekken_up);
    if c.get(up).is_some_and(|&ch| tekken_low(ch)) {
        return Some(run(c, up, tekken_low));
    }
    // give back upper letters until one of them can be the "lower" part
    c[i.min(up)..up].iter().rposition(|&ch| tekken_low(ch)).map(|k| i + k + 1)
}

/// upper+ lower*
fn tekken_upper(c: &[char], i: usize) -> Option<usize> {
    let up = run(c, i.min(c.len()), tekken_up);
    (up > i).then(|| run(c, up, tekken_low))
}
