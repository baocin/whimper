# whimper design

## Purpose / read when
Tauri 2 macOS app (Rust backend, React 18 + TypeScript + Vite + Tailwind front end): local
push-to-talk dictation. Option+Space records, Parakeet TDT 0.6B (ONNX Runtime) transcribes
on-device, text is pasted into the previously focused app. Read before changing the hotkey flow,
ASR pipeline, paste, or the copied-text log. Product notes: `README.md`, `docs/PRD.md`.
The app targets macOS only; this host (Linux) cannot run or build it as shipped.
Branch state (2026-11-23): local `main` (`c40a21f`, this map) and `origin/main` have diverged. `origin/main` replaces
Parakeet with Nemotron (`src-tauri/src/asr/nemotron.rs`, no `parakeet.rs`). Branch `main-reconcile-20261123`
(`f0b0797`) merges them but is not on `main`. Re-map the ASR rows when it lands.

## Find it here
| Task / term | File and symbol |
| --- | --- |
| App setup, commands, hotkey flow | `src-tauri/src/lib.rs` `run`, `handle_hotkey`, `start_preroll_mic`; commands `check_model_status`, `start_download`, `cancel_download`, `load_model`, `cancel_recording`, `hide_main_window` |
| Shared state | `src-tauri/src/state.rs` `AppState` |
| ASR (Parakeet TDT decode) | `src-tauri/src/asr/parakeet.rs` |
| Audio preprocessing, mel features, VAD | `src-tauri/src/asr/{preprocess,mel_features,vad}.rs` |
| Mic capture, pre-roll buffer, resample | `src-tauri/src/audio/{microphone,pipeline}.rs` |
| Model download (~662 MB to `~/.whimper/models/`) | `src-tauri/src/download/mod.rs` |
| Paste (NSPasteboard + CGEvent) | `src-tauri/src/paste/mod.rs` |
| Copied-text history | `src-tauri/src/copy_log.rs` `append`, `append_to` -> `~/.whimper/copied-text.jsonl` |
| Tauri config / capabilities | `src-tauri/tauri.conf.json`, `src-tauri/capabilities/` |
| UI | `src/App.tsx`, `src/components/{DownloadScreen,Overlay}.tsx`, `src/hooks/{useDownload,useTranscription}.ts` |
| CI | `.github/workflows/build.yml` (macOS runner, `bun run tauri build`) |

## Contracts
- Hotkey toggles record/stop; ESC cancels without pasting (`README.md`). No network after the
  initial model download.
- Mel features must match the NeMo pipeline (Slaney filterbank, log eps 2^-24, per-band
  normalization) or accuracy degrades (`README.md`, section "Making Parakeet TDT work").
- Every successful clipboard write appends the full transcript to `~/.whimper/copied-text.jsonl`
  (owner-only mode 0600, includes text even if paste then fails). This file is personal data:
  never read, print or commit it. Log failure must not block pasting.
- Needs macOS microphone and Accessibility permissions.
- Files are tracked in git; `src-tauri/target/` and `node_modules` are build outputs, skip them.
- Dependency pins are in `src-tauri/Cargo.lock` (openssl and quinn-proto advisories patched in 4cb99de, c40a21f).

## Checks
- Frontend: `bun run test --run` (`package.json` script `test` = `vitest`, jsdom, `tests/setup.ts`), same as
  `.github/workflows/build.yml`. `bun test` is Bun's own runner and fails all 8 unit tests (`document is not
  defined`). `tests/e2e/*.test.ts` are `it.todo` placeholders only; no tauri-driver setup exists.
- Backend: `cd src-tauri && cargo test`. On Linux it does not build as committed: `cocoa`, `objc`,
  `core-graphics`, `core-foundation` are unconditional dependencies (E0455 in `core-graphics-types`), and
  `generate_context!` needs `../dist` to exist. Branch `baocin/tests-whimper-cargo` (`d72ef12`) gates the crates;
  `mkdir -p dist` covers the second. With both: 39 pass, 0 fail, 3 ignored (model-dependent).
- Type check/build: `bun run build` (`tsc -b && vite build`).
- Results above are from Manager jobs `tests-whimper-run` and `tests-whimper-cargo` on 2026-11-23 against the
  `origin/main` line (base `c55b855`), not this checkout. Not re-run for this note: the checkout has no
  `node_modules` and its Cargo.toml still fails on Linux. Real audio, hotkey, paste and inference have no automated coverage.

## Last verified
2026-11-23 on top of `c40a21f` (local `main`). Every path and symbol in "Find it here" checked by grep; commits since
`db024b1` (4cb99de, c40a21f) touch only `src-tauri/Cargo.lock`. Uncommitted at inspection (unchanged since 2026-11-09):
modified `.gitignore`, `README.md`, `src-tauri/src/lib.rs`, `src-tauri/src/paste/mod.rs`; untracked
`src-tauri/src/copy_log.rs`, `AGENTS.md`, `.agent/`, `.factory/` (this file is not in git).
Check drift with `git log --oneline c40a21f..HEAD`.
