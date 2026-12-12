//! The `.ntrace` file format.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::{Trace, TraceError, v1};

/// Magic bytes at the start of every `.ntrace` file. The format version is stored separately,
/// in the `u16` that follows, so the magic never changes.
pub const MAGIC: [u8; 8] = *b"NTRACE\0\0";

/// The format version this build reads and writes.
pub const FORMAT_VERSION: u16 = 2;

const HEADER_LEN: usize = MAGIC.len() + 2;

impl Trace {
    /// Writes the trace in the `.ntrace` format.
    pub fn write_to(&self, mut writer: impl Write) -> Result<(), TraceError> {
        let payload =
            postcard::to_stdvec(self).map_err(|err| TraceError::Corrupt(err.to_string()))?;
        writer.write_all(&MAGIC)?;
        writer.write_all(&FORMAT_VERSION.to_le_bytes())?;
        writer.write_all(&payload)?;
        writer.flush()?;
        Ok(())
    }

    /// Reads a trace in the `.ntrace` format. Only the 10-byte header is read before the file
    /// is recognised, so opening a large non-trace file by mistake fails fast.
    pub fn read_from(mut reader: impl Read) -> Result<Self, TraceError> {
        let mut header = Vec::with_capacity(HEADER_LEN);
        (&mut reader)
            .take(HEADER_LEN as u64)
            .read_to_end(&mut header)?;
        if header.get(..MAGIC.len()) != Some(&MAGIC[..]) {
            return Err(TraceError::BadMagic);
        }
        let Some(&[lo, hi]) = header.get(MAGIC.len()..HEADER_LEN) else {
            return Err(TraceError::Corrupt("missing format version".to_owned()));
        };
        let found = u16::from_le_bytes([lo, hi]);
        if found != 1 && found != FORMAT_VERSION {
            return Err(TraceError::UnsupportedVersion {
                found,
                supported: FORMAT_VERSION,
            });
        }
        let mut payload = Vec::new();
        reader.read_to_end(&mut payload)?;
        if found == 1 {
            decode::<v1::TraceV1>(&payload).map(v1::migrate)
        } else {
            decode::<Self>(&payload)
        }
    }

    /// Saves the trace to `path`. The data goes to a temporary file next to it first, so an
    /// interrupted save never leaves a truncated trace behind.
    pub fn save(&self, path: &Path) -> Result<(), TraceError> {
        let tmp = path.with_extension("ntrace.tmp");
        let result = File::create(&tmp)
            .map_err(TraceError::from)
            .and_then(|file| {
                let mut writer = BufWriter::new(file);
                self.write_to(&mut writer)?;
                // Durable before the rename makes it visible.
                writer
                    .into_inner()
                    .map_err(std::io::IntoInnerError::into_error)?
                    .sync_all()?;
                Ok(())
            })
            .and_then(|()| std::fs::rename(&tmp, path).map_err(TraceError::from));
        if result.is_err() {
            // Best effort: the original error is what matters.
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    /// Loads a trace from `path`.
    pub fn load(path: &Path) -> Result<Self, TraceError> {
        Self::read_from(BufReader::new(File::open(path)?))
    }

    /// Writes the trace as pretty-printed JSON.
    pub fn to_json_writer(&self, mut writer: impl Write) -> Result<(), TraceError> {
        serde_json::to_writer_pretty(&mut writer, self)?;
        writer.flush()?;
        Ok(())
    }
}

/// Decodes a whole postcard payload: trailing bytes are corruption, not padding.
fn decode<T: serde::de::DeserializeOwned>(payload: &[u8]) -> Result<T, TraceError> {
    let (value, rest) = postcard::take_from_bytes::<T>(payload)
        .map_err(|err| TraceError::Corrupt(err.to_string()))?;
    if !rest.is_empty() {
        return Err(TraceError::Corrupt(format!(
            "{} unexpected trailing bytes",
            rest.len()
        )));
    }
    Ok(value)
}
