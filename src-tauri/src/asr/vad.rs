//! Silero VAD (Voice Activity Detection) using ONNX Runtime
//!
//! Simplified port from timeline_app — macOS only, no Android/memory safety.
//! Detects speech in audio to gate ASR processing.

use anyhow::{Context, Result};

/// Embedded Silero VAD ONNX model (~2.3MB)
const MODEL_BYTES: &[u8] = include_bytes!("../../models/silero_vad.onnx");

/// Speech detection threshold (0.0-1.0)
const THRESHOLD: f32 = 0.35;

/// Silero VAD processor
pub struct SileroVad {
    session: Option<ort::session::Session>,
    /// LSTM hidden state persisted across process_chunk() calls [2, 1, 128] = 256 floats
    state: Vec<f32>,
}

impl SileroVad {
    pub fn new() -> Self {
        Self {
            session: None,
            state: vec![0.0f32; 256],
        }
    }

    /// Reset LSTM state (call on stream boundaries)
    pub fn reset_state(&mut self) {
        self.state.fill(0.0);
    }

    /// Load VAD model from embedded bytes
    pub fn load_embedded(&mut self) -> Result<()> {
        use ort::session::{builder::GraphOptimizationLevel, Session};

        let session = Session::builder()
            .context("Failed to create session builder")?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("Failed to set optimization level: {e}"))?
            .with_intra_threads(1)
            .map_err(|e| anyhow::anyhow!("Failed to set intra threads: {e}"))?
            .commit_from_memory(MODEL_BYTES)
            .map_err(|e| anyhow::anyhow!("Failed to load embedded Silero VAD model: {e}"))?;

        self.session = Some(session);
        tracing::info!("Silero VAD model loaded");
        Ok(())
    }

    pub fn is_loaded(&self) -> bool {
        self.session.is_some()
    }

    /// Process a single 512-sample chunk and return speech probability
    fn process_chunk(&mut self, samples: &[f32]) -> Result<f32> {
        use ort::value::Tensor;

        let input = Tensor::from_array(([1usize, samples.len()], samples.to_vec()))
            .context("Failed to create input tensor")?;

        let state = Tensor::from_array(([2usize, 1usize, 128usize], self.state.clone()))
            .context("Failed to create state tensor")?;

        let sr = Tensor::from_array(([1usize], vec![16000i64]))
            .context("Failed to create sr tensor")?;

        let session = self.session.as_mut().context("Silero VAD model not loaded")?;
        let outputs = session
            .run(ort::inputs![
                "input" => input,
                "state" => state,
                "sr" => sr
            ])
            .context("Silero VAD inference failed")?;

        // Persist output state for next call
        if let Some(state_out) = outputs.get("stateN") {
            if let Ok((_shape, state_data)) = state_out.try_extract_tensor::<f32>() {
                let new_state: Vec<f32> = state_data.iter().copied().collect();
                if new_state.len() == 256 {
                    self.state = new_state;
                }
            }
        }

        let output = outputs
            .get("output")
            .context("VAD model output 'output' not found")?;

        let (_shape, data) = output
            .try_extract_tensor::<f32>()
            .context("Failed to extract VAD output tensor")?;

        Ok(data.first().copied().unwrap_or(0.0))
    }

    /// Process a single 512-sample chunk and return true if speech probability exceeds threshold.
    pub fn process_chunk_threshold(&mut self, samples: &[f32]) -> bool {
        self.process_chunk(samples).unwrap_or(0.0) >= THRESHOLD
    }
}

impl Default for SileroVad {
    fn default() -> Self {
        Self::new()
    }
}
