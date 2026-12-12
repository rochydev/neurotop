//! Errors reading or writing traces.

/// Everything that can go wrong reading or writing a trace.
#[derive(Debug, thiserror::Error)]
pub enum TraceError {
    /// The data does not start with the `.ntrace` magic bytes.
    #[error("not a neurotop trace (bad magic bytes)")]
    BadMagic,
    /// The file was written by a different, incompatible format version.
    #[error(
        "unsupported trace format version {found} (this neurotop reads version {supported}); \
         use a neurotop release that matches the file"
    )]
    UnsupportedVersion {
        /// Version found in the file header.
        found: u16,
        /// Version this build reads and writes.
        supported: u16,
    },
    /// The header is valid but the payload cannot be decoded.
    #[error("corrupt trace: {0}")]
    Corrupt(String),
    /// Reading or writing the file failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// JSON export failed.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}
