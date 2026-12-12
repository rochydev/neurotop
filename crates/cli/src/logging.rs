//! File-based logging. Nothing is ever written to stdout or stderr, which belong to the UI.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use tracing_appender::non_blocking::WorkerGuard;
use tracing_appender::rolling::{RollingFileAppender, Rotation};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// A log file larger than this at start is emptied, so it holds the last run rather than every
/// run since the first.
const MAX_LOG_BYTES: u64 = 10 * 1024 * 1024;

/// Per-user log location: the XDG state directory on Linux, `~/Library/Logs` on macOS and
/// `%LOCALAPPDATA%` on Windows. Never a shared temp directory, which other users could pre-create.
pub fn default_log_path() -> Option<PathBuf> {
    let base = if cfg!(target_os = "macos") {
        dirs::home_dir().map(|home| home.join("Library").join("Logs"))
    } else {
        dirs::state_dir().or_else(dirs::data_local_dir)
    }?;
    Some(base.join("neurotop").join("neurotop.log"))
}

/// Installs the file logger at `path` (or [`default_log_path`]). Logging is a diagnostic aid, so a
/// setup failure prints one warning to stderr and the app carries on without logs.
///
/// The returned guard flushes pending log lines when dropped; keep it alive until exit.
pub fn try_init(path: Option<&Path>) -> Option<WorkerGuard> {
    // Only neurotop's own log is capped: a file the user names may be shared with other tools.
    let result = match path {
        Some(path) => init(path, None),
        None => default_log_path()
            .ok_or_else(|| anyhow!("no per-user directory found; pass --log-file"))
            .and_then(|path| init(&path, Some(MAX_LOG_BYTES))),
    };
    match result {
        Ok(guard) => Some(guard),
        Err(err) => {
            eprintln!("neurotop: logging disabled: {err:#}");
            None
        }
    }
}

/// Installs the global logger, writing to `path` with the level taken from `RUST_LOG`.
fn init(path: &Path, cap: Option<u64>) -> Result<WorkerGuard> {
    let filter = std::env::var(EnvFilter::DEFAULT_ENV).unwrap_or_default();
    let (subscriber, guard) = file_subscriber(path, &filter, cap)?;
    // `try_init` also forwards records from crates that log through `log` (e.g. tokenizers).
    subscriber
        .try_init()
        .context("a global logger is already installed")?;
    Ok(guard)
}

/// Builds a subscriber that appends plain-text events matching `filter` to `path`
/// (`filter` uses `RUST_LOG` syntax; empty or invalid directives mean INFO). A file already
/// larger than `cap` bytes is emptied first.
fn file_subscriber(
    path: &Path,
    filter: &str,
    cap: Option<u64>,
) -> Result<(
    impl tracing::Subscriber + Send + Sync + 'static,
    WorkerGuard,
)> {
    let file_name = path
        .file_name()
        .with_context(|| format!("log path `{}` has no file name", path.display()))?;
    let dir = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(dir)
        .with_context(|| format!("cannot create log directory `{}`", dir.display()))?;
    if let Some(cap) = cap
        && std::fs::metadata(path).is_ok_and(|meta| meta.len() > cap)
    {
        std::fs::File::create(path)
            .with_context(|| format!("cannot truncate log file `{}`", path.display()))?;
    }

    let appender = RollingFileAppender::builder()
        .rotation(Rotation::NEVER)
        .filename_prefix(file_name.to_string_lossy())
        .build(dir)
        .with_context(|| format!("cannot open log file `{}`", path.display()))?;
    let (writer, guard) = tracing_appender::non_blocking(appender);

    // Lossy on purpose: a `RUST_LOG` that is empty or written for another tool must not stop the
    // app. Unparsable directives are dropped, and an empty filter falls back to INFO.
    let filter = EnvFilter::builder()
        .with_default_directive(LevelFilter::INFO.into())
        .parse_lossy(filter);
    let subscriber = tracing_subscriber::registry().with(filter).with(
        tracing_subscriber::fmt::layer()
            .with_writer(writer)
            .with_ansi(false),
    );
    Ok((subscriber, guard))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_missing_directories_and_writes_events_to_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("logs").join("neurotop.log");

        let (subscriber, guard) = file_subscriber(&path, "info", Some(MAX_LOG_BYTES)).unwrap();
        tracing::subscriber::with_default(subscriber, || {
            tracing::info!("hello from the test");
            tracing::debug!("filtered out at info level");
        });
        drop(guard); // flushes the background writer

        let contents = std::fs::read_to_string(&path).unwrap();
        assert!(
            contents.contains("hello from the test"),
            "log was: {contents:?}"
        );
        assert!(!contents.contains("filtered out"), "log was: {contents:?}");
        assert!(
            !contents.contains('\u{1b}'),
            "log must not contain ANSI escapes"
        );
    }

    #[test]
    fn oversized_log_is_truncated_at_start() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("neurotop.log");
        std::fs::write(&path, vec![b'x'; 11 * 1024 * 1024]).unwrap();
        let (_subscriber, guard) = file_subscriber(&path, "info", Some(MAX_LOG_BYTES)).unwrap();
        drop(guard);
        assert!(std::fs::metadata(&path).unwrap().len() < 1024 * 1024);

        // A log under the cap keeps its earlier runs.
        std::fs::write(&path, "earlier run\n").unwrap();
        let (_subscriber, guard) = file_subscriber(&path, "info", Some(MAX_LOG_BYTES)).unwrap();
        drop(guard);
        assert!(
            std::fs::read_to_string(&path)
                .unwrap()
                .starts_with("earlier run")
        );
    }

    #[test]
    fn a_log_file_the_user_named_is_never_truncated() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shared.log");
        std::fs::write(&path, vec![b'x'; 11 * 1024 * 1024]).unwrap();
        let (_subscriber, guard) = file_subscriber(&path, "info", None).unwrap();
        drop(guard);
        assert!(std::fs::metadata(&path).unwrap().len() >= 11 * 1024 * 1024);
    }

    fn log_with_filter(filter: &str) -> String {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("neurotop.log");
        let (subscriber, guard) = file_subscriber(&path, filter, Some(MAX_LOG_BYTES)).unwrap();
        tracing::subscriber::with_default(subscriber, || tracing::info!("info event"));
        drop(guard);
        std::fs::read_to_string(&path).unwrap()
    }

    #[test]
    fn empty_filter_falls_back_to_info() {
        assert!(log_with_filter("").contains("info event"));
    }

    #[test]
    fn invalid_filter_falls_back_to_info() {
        assert!(log_with_filter("foo=notalevel").contains("info event"));
    }

    #[test]
    fn default_log_path_is_per_user_not_shared_temp() {
        let path = default_log_path().expect("every supported OS has a per-user directory");
        assert!(
            path.ends_with(Path::new("neurotop").join("neurotop.log")),
            "{path:?}"
        );
        assert!(!path.starts_with(std::env::temp_dir()), "{path:?}");
    }

    #[test]
    fn setup_failure_disables_logging_instead_of_failing() {
        assert!(try_init(Some(Path::new("/"))).is_none());
    }

    #[test]
    fn rejects_a_path_without_file_name() {
        assert!(file_subscriber(Path::new("/"), "info", None).is_err());
    }
}
