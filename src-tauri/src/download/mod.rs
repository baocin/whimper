//! Model download
//!
//! Downloads Nemotron Speech Streaming EN 0.6B INT4 model files (~662 MB total)
//! to ~/.whimper/models/nemotron-int4/
//!
//! Integrity rules:
//! - A file is only renamed into place after its size and SHA-256 match.
//! - A resumed download appends only when the server answers 206. A 200 restarts the file.
//! - Network stalls time out. Transient failures retry with backoff.
//! - `is_model_downloaded` checks exact sizes, so a truncated file is not "present".

use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::Duration;
use tauri::{AppHandle, Emitter};
use tokio::io::AsyncWriteExt;

use crate::state;

// ponytail: pulls straight from HuggingFace. Re-point at the R2 CDN if rate limits bite.
const MODEL_BASE_URL: &str =
    "https://huggingface.co/lokkju/nemotron-speech-streaming-en-0.6b-int4/resolve/main";

/// One model file with its exact size and SHA-256 (from the HuggingFace LFS index).
#[derive(Clone, Copy)]
pub struct ModelFile {
    pub name: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

pub const MODEL_FILES: &[ModelFile] = &[
    ModelFile {
        name: "encoder.onnx",
        size: 632_185_138,
        sha256: "541304b1f563b2ed772be6d4c1c342b5ef96170252e2c860e0d9cd364c23333a",
    },
    ModelFile {
        name: "decoder_joint.onnx",
        size: 29_817_886,
        sha256: "df20ba8ef87083231989fed74aefd79a72a2a95e5f4fac147fd716f2a5c71b87",
    },
    ModelFile {
        name: "tokenizer.model",
        size: 251_056,
        sha256: "07d4e5a63840a53ab2d4d106d2874768143fb3fbdd47938b3910d2da05bfb0a9",
    },
];

#[derive(Clone, serde::Serialize)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub speed_mbps: f64,
}

/// Retry, backoff and stall limits.
#[derive(Clone, Copy)]
pub struct Opts {
    pub attempts: u32,
    pub retry_delay: Duration,
    /// Longest wait for response headers or for the next body chunk.
    pub stall_timeout: Duration,
}

impl Default for Opts {
    fn default() -> Self {
        Self {
            attempts: 4,
            retry_delay: Duration::from_secs(2),
            stall_timeout: Duration::from_secs(30),
        }
    }
}

/// True when every file in `dir` exists with its exact expected size.
pub fn files_present(dir: &Path, files: &[ModelFile]) -> bool {
    files.iter().all(|f| {
        std::fs::metadata(dir.join(f.name))
            .map(|m| m.is_file() && m.len() == f.size)
            .unwrap_or(false)
    })
}

/// Check if model files exist on disk with the right size.
pub fn is_model_downloaded() -> bool {
    files_present(&state::model_dir(), MODEL_FILES)
}

/// Download all model files, emitting `download-progress` and `download-complete`.
pub async fn download_model(app_handle: AppHandle, state: &state::AppState) -> Result<()> {
    let client = build_client()?;
    let cancelled = || state.is_download_cancelled();
    let progress = |p: DownloadProgress| {
        let _ = app_handle.emit("download-progress", p);
    };
    download_files(
        &client,
        MODEL_BASE_URL,
        &state::model_dir(),
        MODEL_FILES,
        Opts::default(),
        &cancelled,
        &progress,
    )
    .await?;
    let _ = app_handle.emit("download-complete", ());
    Ok(())
}

fn build_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .build()
        .context("Failed to build HTTP client")
}

/// Download every missing file into `dir`. Testable core: no Tauri types.
pub async fn download_files(
    client: &reqwest::Client,
    base_url: &str,
    dir: &Path,
    files: &[ModelFile],
    opts: Opts,
    cancelled: &(dyn Fn() -> bool + Send + Sync),
    progress: &(dyn Fn(DownloadProgress) + Send + Sync),
) -> Result<()> {
    tokio::fs::create_dir_all(dir)
        .await
        .context("Failed to create model directory")?;

    let total_bytes: u64 = files.iter().map(|f| f.size).sum();
    let mut done: u64 = 0;

    for f in files {
        let dest = dir.join(f.name);

        // A file in place was verified before its rename, so a matching size is trusted.
        // Any other size is a leftover from an older version or a manual edit: replace it.
        match tokio::fs::metadata(&dest).await {
            Ok(m) if m.is_file() && m.len() == f.size => {
                done += f.size;
                continue;
            }
            Ok(_) => {
                let _ = tokio::fs::remove_file(&dest).await;
            }
            Err(_) => {}
        }

        let url = format!("{}/{}", base_url.trim_end_matches('/'), f.name);
        download_with_retry(
            client,
            &url,
            &dest,
            f,
            opts,
            done,
            total_bytes,
            cancelled,
            progress,
        )
        .await
        .with_context(|| format!("Failed to download {}", f.name))?;
        done += f.size;
    }
    Ok(())
}

enum Fail {
    Cancelled,
    Retry(anyhow::Error),
}

impl From<anyhow::Error> for Fail {
    fn from(e: anyhow::Error) -> Self {
        Fail::Retry(e)
    }
}
impl From<std::io::Error> for Fail {
    fn from(e: std::io::Error) -> Self {
        Fail::Retry(e.into())
    }
}

#[allow(clippy::too_many_arguments)]
async fn download_with_retry(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    file: &ModelFile,
    opts: Opts,
    base: u64,
    total: u64,
    cancelled: &(dyn Fn() -> bool + Send + Sync),
    progress: &(dyn Fn(DownloadProgress) + Send + Sync),
) -> Result<()> {
    let mut last = anyhow!("no attempt made");
    for attempt in 1..=opts.attempts.max(1) {
        match download_attempt(
            client, url, dest, file, opts, base, total, cancelled, progress,
        )
        .await
        {
            Ok(()) => return Ok(()),
            Err(Fail::Cancelled) => return Err(anyhow!("Download cancelled")),
            Err(Fail::Retry(e)) => {
                tracing::warn!(
                    "Download attempt {}/{} failed: {:#}",
                    attempt,
                    opts.attempts,
                    e
                );
                last = e;
                if attempt < opts.attempts {
                    tokio::time::sleep(opts.retry_delay * attempt).await;
                    if cancelled() {
                        return Err(anyhow!("Download cancelled"));
                    }
                }
            }
        }
    }
    Err(last)
}

#[allow(clippy::too_many_arguments)]
async fn download_attempt(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    file: &ModelFile,
    opts: Opts,
    base: u64,
    total: u64,
    cancelled: &(dyn Fn() -> bool + Send + Sync),
    progress: &(dyn Fn(DownloadProgress) + Send + Sync),
) -> Result<(), Fail> {
    tracing::info!("Downloading {} -> {:?}", url, dest);
    let tmp = dest.with_extension("part");

    let mut have = tokio::fs::metadata(&tmp)
        .await
        .map(|m| m.len())
        .unwrap_or(0);
    if have > file.size {
        // Cannot be a prefix of the real file.
        let _ = tokio::fs::remove_file(&tmp).await;
        have = 0;
    }

    let mut request = client.get(url);
    if have > 0 {
        request = request.header("Range", format!("bytes={}-", have));
    }
    let response = tokio::time::timeout(opts.stall_timeout, request.send())
        .await
        .map_err(|_| anyhow!("timed out waiting for response headers"))?
        .map_err(anyhow::Error::from)?;

    let status = response.status();
    let append = match status.as_u16() {
        206 => true,
        200 => false, // server ignored Range: restart, never append a full body
        416 => {
            // Our .part is not a valid prefix. Start over on the next attempt.
            let _ = tokio::fs::remove_file(&tmp).await;
            return Err(anyhow!("range not satisfiable, discarded partial file").into());
        }
        _ => return Err(anyhow!("unexpected HTTP status {}", status).into()),
    };
    if !append {
        have = 0;
    }

    let mut out = if append {
        tokio::fs::OpenOptions::new()
            .append(true)
            .open(&tmp)
            .await?
    } else {
        tokio::fs::File::create(&tmp).await?
    };

    let mut stream = response.bytes_stream();
    let mut got = have;
    let started = std::time::Instant::now();
    let mut last_emit = std::time::Instant::now();

    loop {
        if cancelled() {
            drop(out);
            let _ = tokio::fs::remove_file(&tmp).await;
            return Err(Fail::Cancelled);
        }
        let next = tokio::time::timeout(opts.stall_timeout, stream.next())
            .await
            .map_err(|_| anyhow!("download stalled for {:?}", opts.stall_timeout))?;
        let Some(chunk) = next else { break };
        let chunk = chunk.context("Stream error")?;
        out.write_all(&chunk).await?;
        got += chunk.len() as u64;

        if last_emit.elapsed().as_millis() >= 100 {
            let secs = started.elapsed().as_secs_f64();
            let speed_mbps = if secs > 0.0 {
                (got - have) as f64 / secs / 1_000_000.0
            } else {
                0.0
            };
            progress(DownloadProgress {
                downloaded_bytes: base + got,
                total_bytes: total,
                speed_mbps,
            });
            last_emit = std::time::Instant::now();
        }
    }

    out.flush().await?;
    drop(out);

    // Short: keep the .part so the next attempt resumes. Long: it is garbage.
    let len = tokio::fs::metadata(&tmp).await?.len();
    if len > file.size {
        let _ = tokio::fs::remove_file(&tmp).await;
        return Err(anyhow!("file too large: {} > {} bytes", len, file.size).into());
    }
    if len < file.size {
        return Err(anyhow!("truncated download: {} of {} bytes", len, file.size).into());
    }

    let tmp2 = tmp.clone();
    let digest = tokio::task::spawn_blocking(move || sha256_file(&tmp2))
        .await
        .map_err(|e| anyhow!("hash task failed: {}", e))??;
    if !digest.eq_ignore_ascii_case(file.sha256) {
        let _ = tokio::fs::remove_file(&tmp).await;
        return Err(anyhow!("checksum mismatch for {}: got {}", file.name, digest).into());
    }

    tokio::fs::rename(&tmp, dest).await?;
    Ok(())
}

fn sha256_file(path: &Path) -> std::io::Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[derive(Clone, Copy, PartialEq)]
    enum Mode {
        /// Honors Range with 206.
        Normal,
        /// Always answers 200 with the full body.
        IgnoreRange,
        /// First request: send half the body then close. Later: Normal.
        TruncateOnce,
        /// Never answers.
        Hang,
        /// Serves the wrong bytes with the right length.
        Corrupt,
        /// Always 500.
        ServerError,
    }

    struct Server {
        url: String,
        requests: Arc<Mutex<Vec<Option<String>>>>, // Range header per request
    }

    fn body() -> Vec<u8> {
        (0..200_000u32).map(|i| (i % 251) as u8).collect()
    }

    fn sha(b: &[u8]) -> &'static str {
        let mut h = Sha256::new();
        h.update(b);
        Box::leak(format!("{:x}", h.finalize()).into_boxed_str())
    }

    fn file(name: &'static str, b: &[u8]) -> ModelFile {
        ModelFile {
            name,
            size: b.len() as u64,
            sha256: sha(b),
        }
    }

    async fn serve(mode: Mode, body: Vec<u8>) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let reqs = requests.clone();
        let count = Arc::new(AtomicUsize::new(0));
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    return;
                };
                let (body, reqs, count) = (body.clone(), reqs.clone(), count.clone());
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let head = String::from_utf8_lossy(&buf[..n]).to_string();
                    let range = head.lines().find_map(|l| {
                        l.to_ascii_lowercase()
                            .strip_prefix("range: bytes=")
                            .map(|v| v.trim_end_matches('-').to_string())
                    });
                    reqs.lock().unwrap().push(range.clone());
                    let nth = count.fetch_add(1, Ordering::SeqCst);

                    let resp_mode = if mode == Mode::TruncateOnce && nth > 0 {
                        Mode::Normal
                    } else {
                        mode
                    };
                    match resp_mode {
                        Mode::Hang => {
                            tokio::time::sleep(Duration::from_secs(60)).await;
                        }
                        Mode::ServerError => {
                            let _ = sock
                                .write_all(b"HTTP/1.1 500 Oops\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                                .await;
                        }
                        Mode::Normal | Mode::IgnoreRange | Mode::Corrupt | Mode::TruncateOnce => {
                            let start = match (resp_mode, &range) {
                                (Mode::Normal | Mode::TruncateOnce, Some(r)) => {
                                    r.parse::<usize>().unwrap_or(0)
                                }
                                _ => 0,
                            };
                            let mut payload = body[start..].to_vec();
                            if resp_mode == Mode::Corrupt {
                                payload.iter_mut().for_each(|b| *b ^= 0xFF);
                            }
                            let status = if start > 0 {
                                "206 Partial Content"
                            } else {
                                "200 OK"
                            };
                            let head = format!(
                                "HTTP/1.1 {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                status,
                                payload.len()
                            );
                            let _ = sock.write_all(head.as_bytes()).await;
                            if resp_mode == Mode::TruncateOnce {
                                let _ = sock.write_all(&payload[..payload.len() / 2]).await;
                            } else {
                                let _ = sock.write_all(&payload).await;
                            }
                            let _ = sock.shutdown().await;
                        }
                    }
                });
            }
        });
        Server { url, requests }
    }

    fn fast() -> Opts {
        Opts {
            attempts: 3,
            retry_delay: Duration::from_millis(10),
            stall_timeout: Duration::from_millis(300),
        }
    }

    async fn run(
        srv: &Server,
        dir: &Path,
        files: &[ModelFile],
        cancelled: &(dyn Fn() -> bool + Send + Sync),
    ) -> Result<()> {
        let client = reqwest::Client::new();
        download_files(&client, &srv.url, dir, files, fast(), cancelled, &|_| {}).await
    }

    #[test]
    fn test_model_files_defined() {
        assert_eq!(MODEL_FILES.len(), 3);
        assert_eq!(MODEL_FILES[0].name, "encoder.onnx");
        assert_eq!(MODEL_FILES[2].name, "tokenizer.model");
        for f in MODEL_FILES {
            assert_eq!(f.sha256.len(), 64, "{}", f.name);
        }
    }

    #[test]
    fn test_files_present_requires_exact_size() {
        let dir = tempfile::tempdir().unwrap();
        let b = body();
        let files = [file("a.bin", &b)];
        assert!(!files_present(dir.path(), &files));
        std::fs::write(dir.path().join("a.bin"), &b[..10]).unwrap();
        assert!(
            !files_present(dir.path(), &files),
            "truncated file must not count"
        );
        std::fs::write(dir.path().join("a.bin"), &b).unwrap();
        assert!(files_present(dir.path(), &files));
    }

    #[tokio::test]
    async fn test_download_ok_verifies_and_renames() {
        let dir = tempfile::tempdir().unwrap();
        let b = body();
        let srv = serve(Mode::Normal, b.clone()).await;
        let files = [file("a.bin", &b)];
        run(&srv, dir.path(), &files, &|| false).await.unwrap();
        assert_eq!(std::fs::read(dir.path().join("a.bin")).unwrap(), b);
        assert!(!dir.path().join("a.part").exists());
    }

    #[tokio::test]
    async fn test_resume_206_appends() {
        let dir = tempfile::tempdir().unwrap();
        let b = body();
        let srv = serve(Mode::Normal, b.clone()).await;
        std::fs::write(dir.path().join("a.part"), &b[..1000]).unwrap();
        run(&srv, dir.path(), &[file("a.bin", &b)], &|| false)
            .await
            .unwrap();
        assert_eq!(std::fs::read(dir.path().join("a.bin")).unwrap(), b);
        assert_eq!(srv.requests.lock().unwrap()[0].as_deref(), Some("1000"));
    }

    #[tokio::test]
    async fn test_resume_200_restarts_instead_of_appending() {
        let dir = tempfile::tempdir().unwrap();
        let b = body();
        let srv = serve(Mode::IgnoreRange, b.clone()).await;
        std::fs::write(dir.path().join("a.part"), &b[..1000]).unwrap();
        run(&srv, dir.path(), &[file("a.bin", &b)], &|| false)
            .await
            .unwrap();
        // Appending a full body to the partial file would be 201000 bytes and fail the check.
        assert_eq!(std::fs::read(dir.path().join("a.bin")).unwrap(), b);
    }

    #[tokio::test]
    async fn test_truncated_response_retries_and_resumes() {
        let dir = tempfile::tempdir().unwrap();
        let b = body();
        let srv = serve(Mode::TruncateOnce, b.clone()).await;
        run(&srv, dir.path(), &[file("a.bin", &b)], &|| false)
            .await
            .unwrap();
        assert_eq!(std::fs::read(dir.path().join("a.bin")).unwrap(), b);
        let reqs = srv.requests.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert!(reqs[1].is_some(), "retry should resume with Range");
    }

    #[tokio::test]
    async fn test_checksum_mismatch_fails_and_deletes_part() {
        let dir = tempfile::tempdir().unwrap();
        let b = body();
        let srv = serve(Mode::Corrupt, b.clone()).await;
        let err = run(&srv, dir.path(), &[file("a.bin", &b)], &|| false)
            .await
            .unwrap_err();
        assert!(
            format!("{:#}", err).contains("checksum mismatch"),
            "{:#}",
            err
        );
        assert!(!dir.path().join("a.bin").exists());
        assert!(!dir.path().join("a.part").exists());
    }

    #[tokio::test]
    async fn test_server_error_retries_then_fails() {
        let dir = tempfile::tempdir().unwrap();
        let b = body();
        let srv = serve(Mode::ServerError, b.clone()).await;
        let err = run(&srv, dir.path(), &[file("a.bin", &b)], &|| false)
            .await
            .unwrap_err();
        assert!(format!("{:#}", err).contains("500"), "{:#}", err);
        assert_eq!(srv.requests.lock().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn test_stalled_server_times_out() {
        let dir = tempfile::tempdir().unwrap();
        let b = body();
        let srv = serve(Mode::Hang, b.clone()).await;
        let t = std::time::Instant::now();
        let err = run(&srv, dir.path(), &[file("a.bin", &b)], &|| false)
            .await
            .unwrap_err();
        assert!(format!("{:#}", err).contains("timed out"), "{:#}", err);
        assert!(t.elapsed() < Duration::from_secs(5));
    }

    #[tokio::test]
    async fn test_cancel_deletes_part_and_does_not_retry() {
        let dir = tempfile::tempdir().unwrap();
        let b = body();
        let srv = serve(Mode::Normal, b.clone()).await;
        let flag = AtomicBool::new(true);
        let err = run(&srv, dir.path(), &[file("a.bin", &b)], &|| {
            flag.load(Ordering::SeqCst)
        })
        .await
        .unwrap_err();
        assert!(format!("{:#}", err).contains("cancelled"));
        assert!(!dir.path().join("a.part").exists());
        assert!(!dir.path().join("a.bin").exists());
        assert_eq!(srv.requests.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn test_wrong_size_file_in_place_is_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let b = body();
        let srv = serve(Mode::Normal, b.clone()).await;
        std::fs::write(dir.path().join("a.bin"), b"junk").unwrap();
        run(&srv, dir.path(), &[file("a.bin", &b)], &|| false)
            .await
            .unwrap();
        assert_eq!(std::fs::read(dir.path().join("a.bin")).unwrap(), b);
    }

    #[tokio::test]
    async fn test_present_file_is_not_refetched() {
        let dir = tempfile::tempdir().unwrap();
        let b = body();
        let srv = serve(Mode::Normal, b.clone()).await;
        std::fs::write(dir.path().join("a.bin"), &b).unwrap();
        run(&srv, dir.path(), &[file("a.bin", &b)], &|| false)
            .await
            .unwrap();
        assert!(srv.requests.lock().unwrap().is_empty());
    }
}
