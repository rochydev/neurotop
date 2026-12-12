//! Error type of the TUI.

/// Why the interface could not run.
#[derive(Debug, thiserror::Error)]
pub enum TuiError {
    /// Standard output is a file or a pipe: drawing there would only write escape codes.
    #[error("neurotop needs an interactive terminal (stdout is redirected or piped)")]
    NotATerminal,
    /// The terminal could not be set up, read or drawn on.
    #[error("terminal error: {0}")]
    Io(#[from] std::io::Error),
}
