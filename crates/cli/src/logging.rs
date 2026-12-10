//! File-based logging. Nothing is ever written to stdout or stderr, which belong to the UI.

use std::path::Path;

use anyhow::{Context, Result};
use tracing_appender::non_blocking::WorkerGuard;
use tracing_appender::rolling::{RollingFileAppender, Rotation};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;

/// Filter used when `RUST_LOG` is not set.
const DEFAULT_FILTER: &str = "info";

/// Installs the global logger, writing to `path` with the level taken from `RUST_LOG`.
///
/// The returned guard flushes pending log lines when dropped; keep it alive until exit.
pub fn init(path: &Path) -> Result<WorkerGuard> {
    let filter = std::env::var(EnvFilter::DEFAULT_ENV).unwrap_or_else(|_| DEFAULT_FILTER.into());
    let (subscriber, guard) = file_subscriber(path, &filter)?;
    tracing::subscriber::set_global_default(subscriber)
        .context("a global logger is already installed")?;
    Ok(guard)
}

/// Builds a subscriber that appends plain-text events matching `filter` to `path`.
fn file_subscriber(
    path: &Path,
    filter: &str,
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

    let appender = RollingFileAppender::builder()
        .rotation(Rotation::NEVER)
        .filename_prefix(file_name.to_string_lossy())
        .build(dir)
        .with_context(|| format!("cannot open log file `{}`", path.display()))?;
    let (writer, guard) = tracing_appender::non_blocking(appender);

    let filter = EnvFilter::try_new(filter)
        .with_context(|| format!("invalid log filter `{filter}` (check RUST_LOG)"))?;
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

        let (subscriber, guard) = file_subscriber(&path, "info").unwrap();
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
    fn rejects_a_path_without_file_name() {
        assert!(file_subscriber(Path::new("/"), "info").is_err());
    }
}
