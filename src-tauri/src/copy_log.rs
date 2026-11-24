//! Persistent history of text copied by Whimper.

use anyhow::{anyhow, Result};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub fn append(text: &str) -> Result<()> {
    let home = dirs::home_dir().ok_or_else(|| anyhow!("Could not find home directory"))?;
    let directory = home.join(".whimper");
    fs::create_dir_all(&directory)?;
    append_to(&directory.join("copied-text.jsonl"), text)
}

fn append_to(path: &Path, text: &str) -> Result<()> {
    let entry = serde_json::json!({
        "timestamp_unix_ms": SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis(),
        "text": text,
    });
    let mut line = serde_json::to_vec(&entry)?;
    line.push(b'\n');

    let mut options = OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)?.write_all(&line)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn appends_complete_text_as_separate_records() {
        let path = std::env::temp_dir().join(format!(
            "whimper-copy-log-{}-{}.jsonl",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let text = format!("{}\n\"hello\"\t世界", "é".repeat(150));
        append_to(&path, &text).unwrap();
        append_to(&path, "second copy").unwrap();

        let contents = fs::read_to_string(&path).unwrap();
        let entries: Vec<serde_json::Value> = contents
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0]["text"], text);
        assert_eq!(entries[1]["text"], "second copy");
        assert!(entries[0]["timestamp_unix_ms"].as_u64().unwrap() > 0);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        fs::remove_file(path).unwrap();
    }
}
