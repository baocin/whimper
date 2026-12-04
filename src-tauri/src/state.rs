use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::asr::NemotronAsr;
use crate::audio::pipeline::{PipelineHandle, PreRollBuffer};
use crate::dictation::LiveTypist;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum ModelStatus {
    #[serde(rename = "not_downloaded")]
    NotDownloaded,
    #[serde(rename = "downloading")]
    Downloading { progress: f64, speed_mbps: f64 },
    #[serde(rename = "downloaded")]
    Downloaded,
    #[serde(rename = "loading")]
    Loading,
    #[serde(rename = "ready")]
    Ready,
    #[serde(rename = "error")]
    Error { message: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthStatus {
    pub microphone_available: bool,
    pub accessibility_granted: bool,
    pub model_files_present: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordingState {
    Idle,
    /// Hotkey accepted, mic is starting. The lock is NOT held in this state, so a
    /// second hotkey or ESC press is ignored instead of queueing behind the mic poll.
    Starting,
    Listening,
}

pub struct AppState {
    pub model_status: Mutex<ModelStatus>,
    pub recording_state: Mutex<RecordingState>,
    pub asr: Arc<std::sync::Mutex<Option<NemotronAsr>>>,
    pub cancel_download: AtomicBool,
    pub cancel_file_transcription: AtomicBool,
    /// PID of the app that was frontmost before we opened the overlay
    pub previous_app_pid: Mutex<Option<i32>>,
    /// Active audio pipeline — held here so it doesn't get dropped while recording
    pub mic_stream: std::sync::Mutex<Option<PipelineHandle>>,
    /// Pre-roll ring buffer: holds last 300ms of background mic audio
    pub preroll_buffer: Arc<PreRollBuffer>,
    /// Handle to the background pre-roll mic stream
    pub preroll_mic: std::sync::Mutex<Option<PipelineHandle>>,
    /// Live dictation session — shared with the audio processing thread while recording
    pub live_typist: std::sync::Mutex<Option<Arc<std::sync::Mutex<LiveTypist>>>>,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            model_status: Mutex::new(ModelStatus::NotDownloaded),
            recording_state: Mutex::new(RecordingState::Idle),
            asr: Arc::new(std::sync::Mutex::new(None)),
            cancel_download: AtomicBool::new(false),
            cancel_file_transcription: AtomicBool::new(false),
            previous_app_pid: Mutex::new(None),
            mic_stream: std::sync::Mutex::new(None),
            preroll_buffer: Arc::new(PreRollBuffer::new()),
            preroll_mic: std::sync::Mutex::new(None),
            live_typist: std::sync::Mutex::new(None),
        }
    }

    /// Idle -> Starting. False (and no change) in any other state.
    pub async fn begin_start(&self) -> bool {
        let mut r = self.recording_state.lock().await;
        if *r == RecordingState::Idle {
            *r = RecordingState::Starting;
            true
        } else {
            false
        }
    }

    /// Starting -> Listening when `ok`, otherwise Starting -> Idle.
    pub async fn finish_start(&self, ok: bool) {
        let mut r = self.recording_state.lock().await;
        if *r == RecordingState::Starting {
            *r = if ok {
                RecordingState::Listening
            } else {
                RecordingState::Idle
            };
        }
    }

    /// Listening -> Idle. True if it was Listening, so only one caller stops a session.
    pub async fn end_listening(&self) -> bool {
        let mut r = self.recording_state.lock().await;
        if *r == RecordingState::Listening {
            *r = RecordingState::Idle;
            true
        } else {
            false
        }
    }

    pub fn is_download_cancelled(&self) -> bool {
        self.cancel_download.load(Ordering::SeqCst)
    }

    pub fn set_cancel_download(&self, cancel: bool) {
        self.cancel_download.store(cancel, Ordering::SeqCst);
    }

    pub fn is_file_transcription_cancelled(&self) -> bool {
        self.cancel_file_transcription.load(Ordering::SeqCst)
    }

    pub fn set_cancel_file_transcription(&self, cancel: bool) {
        self.cancel_file_transcription
            .store(cancel, Ordering::SeqCst);
    }
}

/// Return the model directory path: ~/.whimper/models/nemotron-int4/
pub fn model_dir() -> std::path::PathBuf {
    let home = dirs::home_dir().unwrap_or_else(|| std::path::PathBuf::from("."));
    home.join(".whimper").join("models").join("nemotron-int4")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_status_serialization() {
        let status = ModelStatus::Downloading {
            progress: 0.5,
            speed_mbps: 10.2,
        };
        let json = serde_json::to_string(&status).unwrap();
        assert!(json.contains("downloading"));
        assert!(json.contains("0.5"));
    }

    #[test]
    fn test_model_dir_path() {
        let dir = model_dir();
        assert!(dir.ends_with(".whimper/models/nemotron-int4"));
    }

    #[tokio::test]
    async fn test_recording_start_stop_cycle() {
        let st = AppState::new();
        assert!(st.begin_start().await);
        assert_eq!(*st.recording_state.lock().await, RecordingState::Starting);
        assert!(
            !st.begin_start().await,
            "second hotkey while starting is ignored"
        );
        assert!(!st.end_listening().await, "stop while starting is ignored");
        st.finish_start(true).await;
        assert_eq!(*st.recording_state.lock().await, RecordingState::Listening);
        assert!(!st.begin_start().await);
        assert!(st.end_listening().await);
        assert!(!st.end_listening().await, "only one stop wins");
        assert_eq!(*st.recording_state.lock().await, RecordingState::Idle);
    }

    #[tokio::test]
    async fn test_failed_start_returns_to_idle() {
        let st = AppState::new();
        assert!(st.begin_start().await);
        st.finish_start(false).await;
        assert_eq!(*st.recording_state.lock().await, RecordingState::Idle);
        assert!(st.begin_start().await, "can retry after failure");
    }

    #[tokio::test]
    async fn test_lock_not_held_during_starting() {
        let st = AppState::new();
        assert!(st.begin_start().await);
        // Would hang if the lock were held across the mic poll.
        let r = tokio::time::timeout(
            std::time::Duration::from_millis(200),
            st.recording_state.lock(),
        )
        .await;
        assert!(r.is_ok());
    }

    #[test]
    fn test_app_state_cancel_download() {
        let state = AppState::new();
        assert!(!state.is_download_cancelled());
        state.set_cancel_download(true);
        assert!(state.is_download_cancelled());
    }
}
