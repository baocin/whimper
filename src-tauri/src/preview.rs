//! Short prefixes of transcripts for log lines.

/// At most the first `max_chars` characters of `text`.
pub fn preview(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((end, _)) => &text[..end],
        None => text,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multibyte_char_across_the_cut_does_not_panic() {
        // The cut points used by the three log lines.
        for n in [60, 80, 120] {
            // 'é' is two bytes, so byte `n` falls inside it.
            let text = format!("{}é tail", "a".repeat(n - 1));
            assert_eq!(preview(&text, n), format!("{}é", "a".repeat(n - 1)));
        }
        assert_eq!(preview("short 世界", 80), "short 世界");
        assert_eq!(preview("", 80), "");
    }
}
