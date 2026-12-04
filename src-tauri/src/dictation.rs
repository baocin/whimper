//! Live dictation: type text into the focused app while the user speaks,
//! then reconcile against the higher-quality full-buffer transcript on stop.
//!
//! Nemotron is RNNT and append-only — it never retracts a token mid-stream, so
//! nothing is deleted while speaking. The one place text can change is at the end:
//! the final pass runs GTCRN, spectral gate and VAD trim over the whole buffer,
//! which streaming cannot do, so it may disagree with what was typed live.
//! `finish` repairs that by backspacing only the divergent tail.

use crate::asr::NemotronAsr;
use crate::paste;
use std::sync::{Arc, Mutex};

/// 560ms at 16kHz — the model's streaming chunk size.
///
/// ponytail: the crate recomputes mel over its whole buffer on every call, so
/// feeding it the preprocessor's small batches directly would be quadratic.
const CHUNK_SAMPLES: usize = 8960;

/// Keystroke sink. The real one posts CGEvents; tests swap in a recorder.
pub trait Keys: Send {
    fn type_text(&mut self, text: &str) -> anyhow::Result<()>;
    fn backspace(&mut self, count: usize) -> anyhow::Result<()>;
}

struct RealKeys;

impl Keys for RealKeys {
    fn type_text(&mut self, text: &str) -> anyhow::Result<()> {
        paste::type_text(text)
    }
    fn backspace(&mut self, count: usize) -> anyhow::Result<()> {
        paste::press_backspace(count)
    }
}

/// Cut to at most `n` chars without splitting a UTF-8 sequence (for log lines).
pub fn truncate_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

/// Tracks what has actually been typed into the target app during one utterance.
///
/// ponytail: no focus tracking. Keystrokes go wherever focus happens to be —
/// switching apps mid-dictation types (and backspaces) into the new one.
pub struct LiveTypist {
    asr: Arc<Mutex<Option<NemotronAsr>>>,
    pending: Vec<f32>,
    typed: String,
    aborted: bool,
    keys: Box<dyn Keys>,
}

impl LiveTypist {
    pub fn new(asr: Arc<Mutex<Option<NemotronAsr>>>) -> Self {
        Self::with_keys(asr, Box::new(RealKeys))
    }

    pub fn with_keys(asr: Arc<Mutex<Option<NemotronAsr>>>, keys: Box<dyn Keys>) -> Self {
        if let Ok(guard) = asr.lock() {
            if let Some(a) = guard.as_ref() {
                let _ = a.reset_stream();
            }
        }

        Self {
            asr,
            pending: Vec::with_capacity(CHUNK_SAMPLES * 2),
            typed: String::new(),
            aborted: false,
            keys,
        }
    }

    /// Text typed into the target app so far.
    pub fn typed(&self) -> &str {
        &self.typed
    }

    /// True once typing has been abandoned (focus moved away).
    pub fn aborted(&self) -> bool {
        self.aborted
    }

    /// Feed enhanced audio. Transcribes and types whenever a full chunk is buffered.
    pub fn feed(&mut self, samples: &[f32]) {
        if self.aborted {
            return;
        }

        self.pending.extend_from_slice(samples);

        while self.pending.len() >= CHUNK_SAMPLES {
            let chunk: Vec<f32> = self.pending.drain(..CHUNK_SAMPLES).collect();
            self.emit(&chunk);
            if self.aborted {
                return;
            }
        }
    }

    /// Transcribe one chunk and type whatever it emitted.
    fn emit(&mut self, chunk: &[f32]) {
        let text = {
            let guard = match self.asr.lock() {
                Ok(g) => g,
                Err(e) => {
                    tracing::error!("ASR lock poisoned during dictation: {}", e);
                    return;
                }
            };
            let Some(asr) = guard.as_ref() else { return };

            match asr.transcribe_chunk(chunk) {
                Ok(t) => t,
                Err(e) => {
                    tracing::warn!("Streaming chunk failed: {}", e);
                    return;
                }
            }
        };

        tracing::info!("stream chunk emitted {:?}", text);

        // The model emits leading-space-delimited tokens, so the first chunk of an
        // utterance arrives as " Testing". The final pass returns "Testing ...", and
        // that one-character difference puts the common prefix at zero — forcing a
        // full delete-and-retype of otherwise correct text. Drop it at the start.
        let text = if self.typed.is_empty() {
            text.trim_start().to_string()
        } else {
            text
        };

        if text.is_empty() {
            return;
        }

        if let Err(e) = self.keys.type_text(&text) {
            tracing::error!("Live typing failed: {}", e);
            self.aborted = true;
            return;
        }

        self.typed.push_str(&text);
        tracing::info!(
            "typed {:?} (total {} chars)",
            text,
            self.typed.chars().count()
        );
    }

    /// Flush any partial chunk so the tail of the utterance is typed too.
    pub fn flush(&mut self) {
        if self.aborted || self.pending.is_empty() {
            return;
        }
        let chunk: Vec<f32> = std::mem::take(&mut self.pending);
        self.emit(&chunk);
    }

    /// Reconcile what was typed against the final full-buffer transcript.
    ///
    /// Returns true if the target app now holds `final_text`.
    pub fn finish(&mut self, final_text: &str) -> bool {
        let (to_delete, to_type) = paste::reconcile(&self.typed, final_text);

        if to_delete == 0 && to_type.is_empty() {
            tracing::info!("Live transcript already matched final pass — no correction");
            return true;
        }

        tracing::info!(
            "Reconciling: backspace {} char(s), type {:?}",
            to_delete,
            truncate_chars(&to_type, 60)
        );

        if let Err(e) = self.keys.backspace(to_delete) {
            tracing::error!("Backspace failed: {}", e);
            return false;
        }

        if let Err(e) = self.keys.type_text(&to_type) {
            tracing::error!("Correction typing failed: {}", e);
            return false;
        }

        self.typed = final_text.to_string();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Log(Arc<Mutex<Vec<String>>>);

    struct Fake {
        log: Arc<Mutex<Vec<String>>>,
        fail_backspace: bool,
    }

    impl Keys for Fake {
        fn type_text(&mut self, t: &str) -> anyhow::Result<()> {
            self.log.lock().unwrap().push(format!("type:{t}"));
            Ok(())
        }
        fn backspace(&mut self, n: usize) -> anyhow::Result<()> {
            if self.fail_backspace {
                anyhow::bail!("denied");
            }
            self.log.lock().unwrap().push(format!("bs:{n}"));
            Ok(())
        }
    }

    fn typist(initial: &str, fail_backspace: bool) -> (LiveTypist, Arc<Mutex<Vec<String>>>) {
        let log = Log::default().0;
        let mut t = LiveTypist::with_keys(
            Arc::new(Mutex::new(None)),
            Box::new(Fake {
                log: log.clone(),
                fail_backspace,
            }),
        );
        t.typed = initial.to_string();
        (t, log)
    }

    #[test]
    fn test_truncate_chars_is_char_safe() {
        let s = "é".repeat(100);
        assert_eq!(truncate_chars(&s, 60).chars().count(), 60);
        assert_eq!(truncate_chars("abc", 60), "abc");
        assert_eq!(truncate_chars("", 5), "");
    }

    #[test]
    fn test_finish_multibyte_does_not_panic() {
        // 40 two-byte chars: byte len 80 > 60 but the old slice split a char.
        let (mut t, log) = typist("", false);
        let text = "é".repeat(40);
        assert!(t.finish(&text));
        assert_eq!(
            log.lock().unwrap().as_slice(),
            ["bs:0".to_string(), format!("type:{text}")]
        );
    }

    #[test]
    fn test_finish_backspaces_divergent_tail() {
        let (mut t, log) = typist("hello wurld", false);
        assert!(t.finish("hello world"));
        assert_eq!(log.lock().unwrap().as_slice(), ["bs:4", "type:orld"]);
        assert_eq!(t.typed(), "hello world");
    }

    #[test]
    fn test_finish_noop_when_matching() {
        let (mut t, log) = typist("same", false);
        assert!(t.finish("same"));
        assert!(log.lock().unwrap().is_empty());
    }

    #[test]
    fn test_finish_failure_keeps_typed_and_reports_false() {
        let (mut t, _log) = typist("abc", true);
        assert!(!t.finish("abd"));
        assert_eq!(t.typed(), "abc");
    }
}
