# whimper design

## Purpose / read when
Whimper is a Tauri 2 dictation app for Apple Silicon Macs. It pairs a Rust backend with a React and TypeScript interface.
Option+Space starts or stops dictation. Nemotron Speech Streaming EN 0.6B transcribes on-device and types into the focused app.
Read before changing the hotkey, audio pipeline, transcription, or text logs. See `README.md` and `docs/PRD.md`.

## Find it here
| Task / term | File and symbol |
| --- | --- |
| App setup, health, hotkeys, mic pre-roll | `src-tauri/src/lib.rs` `run`, `check_health`, `handle_hotkey`, `start_preroll_mic` |
| Shared state and model directory | `src-tauri/src/state.rs` `AppState`, `model_dir` |
| ASR (automatic speech recognition) | `src-tauri/src/asr/nemotron.rs` `NemotronAsr::transcribe`, `transcribe_chunk` |
| Live typing and final transcript edits | `src-tauri/src/dictation.rs` `LiveTypist`; `src-tauri/src/paste/mod.rs` `type_text`, `press_backspace`, `reconcile` |
| Streaming audio filter and full preprocessing | `src-tauri/src/asr/{streaming,preprocess,gtcrn,stft,vad}.rs` |
| Mic capture, pre-roll, resampling | `src-tauri/src/audio/{microphone,pipeline}.rs` |
| File transcription | `src-tauri/src/lib.rs` `pick_and_transcribe_file`; `src-tauri/src/audio/file_decoder.rs` `decode_audio_file` |
| Model download (about 662 MB) | `src-tauri/src/download/mod.rs`; files under `$HOME/.whimper/models/` |
| Clipboard and paste | `src-tauri/src/paste/mod.rs` `write_to_pasteboard`, `paste_text` |
| Copied-text history | `src-tauri/src/copy_log.rs` `append`, `append_to`; UI Copy button calls `lib.rs` `log_copied_text` |
| Transcript prefixes in log lines (cuts on characters) | `src-tauri/src/preview.rs` `preview` |
| UI | `src/App.tsx`, `src/components/{DownloadScreen,Overlay}.tsx`, `src/hooks/useDownload.ts` |
| App permissions and packaging | `src-tauri/Info.plist`, `src-tauri/capabilities/`, `src-tauri/tauri.conf.json`, `.github/workflows/build.yml` |

## Contracts
- Wait for model load and microphone audio before showing the overlay. The mic keeps 300 ms of pre-roll.
- The model processes 560 ms chunks during live dictation. Live typing sends keys to the focused app. Changing focus can redirect typing and backspaces.
- Stopping keeps the live text by default. `WHIMPER_FINALIZE=1` runs noise reduction and silence trimming, then corrects the text already typed.
- Escape stops dictation and attempts to erase the text typed during that utterance.
- Models live under `$HOME/.whimper/models/`. Transcription runs locally after the model download.
- Completed dictation can appear in the macOS app data file `log.txt`. Clipboard writes append the complete text to `$HOME/.whimper/copied-text.jsonl`.
- The clipboard log uses mode 0600 when created. Log errors must allow paste to continue. Both logs contain private transcripts.
- The app needs macOS microphone and Accessibility permissions. The release workflow packages Apple Silicon builds.

## Checks
| Check | Command or limit |
| --- | --- |
| Frontend | `bun run test --run` uses Vitest with jsdom. The 2026-11-24 merge checks at `6d4bbd1` reported eight passing tests. |
| Type check and frontend build | `bun run build` passed at `6d4bbd1`. |
| Backend | CI runs `cargo test --locked --manifest-path src-tauri/Cargo.toml` on macOS. The macOS-only dependencies now use a target guard. |
| Linux backend | The enclosing `/home/aoi/kino/Cargo.toml` workspace blocked the merge check. Tauri also needs a frontend build in `dist/`. |
| Live behavior | Real microphone input, synthesized keys, and inference require macOS checks with the model. |

## Last verified
2026-11-25, `6d4bbd1`. Reviewed the Nemotron merge, local text logs, and test changes on `main`.
