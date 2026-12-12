//! Serialization round-trips and compatibility of the `.ntrace` format.

#![allow(clippy::unwrap_used, reason = "tests")]

use std::path::Path;

use neurotop_trace::{FORMAT_VERSION, MAGIC, Trace, TraceError, sample_trace};

fn encode(trace: &Trace) -> Vec<u8> {
    let mut bytes = Vec::new();
    trace.write_to(&mut bytes).unwrap();
    bytes
}

fn fixture() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1.ntrace")
}

#[test]
fn postcard_roundtrip_preserves_trace() {
    let trace = sample_trace(5, 4);
    let bytes = encode(&trace);
    assert_eq!(&bytes[..8], &MAGIC);
    assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), FORMAT_VERSION);
    assert_eq!(Trace::read_from(bytes.as_slice()).unwrap(), trace);
}

#[test]
fn json_roundtrip_preserves_trace() {
    let trace = sample_trace(5, 4);
    let mut json = Vec::new();
    trace.to_json_writer(&mut json).unwrap();
    let back: Trace = serde_json::from_slice(&json).unwrap();
    assert_eq!(back, trace);
}

#[test]
fn save_and_load_roundtrip_without_leftovers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("session.ntrace");
    let trace = sample_trace(3, 2);
    trace.save(&path).unwrap();
    assert_eq!(Trace::load(&path).unwrap(), trace);
    let names: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names, ["session.ntrace"]);
}

#[test]
fn rejects_bad_magic() {
    let err = Trace::read_from(&b"NOTATRACE and then some bytes"[..]).unwrap_err();
    assert!(matches!(err, TraceError::BadMagic), "{err:?}");
}

#[test]
fn rejects_empty_file() {
    let err = Trace::read_from(&b""[..]).unwrap_err();
    assert!(matches!(err, TraceError::BadMagic), "{err:?}");
}

#[test]
fn rejects_newer_version() {
    let mut bytes = encode(&sample_trace(1, 1));
    bytes[8..10].copy_from_slice(&2u16.to_le_bytes());
    let err = Trace::read_from(bytes.as_slice()).unwrap_err();
    assert!(
        matches!(
            err,
            TraceError::UnsupportedVersion {
                found: 2,
                supported: 1
            }
        ),
        "{err:?}"
    );
    assert!(
        err.to_string()
            .contains("unsupported trace format version 2"),
        "{err}"
    );
}

#[test]
fn rejects_truncated_payload() {
    let bytes = encode(&sample_trace(2, 2));
    let err = Trace::read_from(&bytes[..bytes.len() - 10]).unwrap_err();
    assert!(matches!(err, TraceError::Corrupt(_)), "{err:?}");
}

#[test]
fn rejects_header_without_version() {
    let err = Trace::read_from(&MAGIC[..]).unwrap_err();
    assert!(matches!(err, TraceError::Corrupt(_)), "{err:?}");
}

#[test]
fn rejects_trailing_garbage() {
    let mut bytes = encode(&sample_trace(1, 1));
    bytes.extend_from_slice(b"junk");
    let err = Trace::read_from(bytes.as_slice()).unwrap_err();
    assert!(matches!(err, TraceError::Corrupt(_)), "{err:?}");
}

#[test]
fn version_1_fixture_still_loads() {
    assert_eq!(Trace::load(&fixture()).unwrap(), sample_trace(2, 2));
}

#[test]
fn sample_trace_is_deterministic_and_well_formed() {
    let trace = sample_trace(4, 3);
    assert_eq!(trace, sample_trace(4, 3));
    assert_eq!(trace.frames.len(), 4);
    for frame in &trace.frames {
        assert_eq!(frame.layers.len(), 3);
        let total: f32 = frame.candidates.iter().map(|c| c.prob).sum();
        assert!(total <= 1.0 + 1e-5, "{total}");
    }
}

/// Regenerates the committed v1 fixture. v1 must never change once committed, so this only
/// writes when explicitly asked to (`NEUROTOP_WRITE_FIXTURES=1`); a plain `--ignored` run
/// must not silently overwrite the file the compatibility test checks against.
#[test]
#[ignore = "writes tests/fixtures/v1.ntrace when NEUROTOP_WRITE_FIXTURES=1"]
fn write_v1_fixture() {
    if std::env::var_os("NEUROTOP_WRITE_FIXTURES").is_some_and(|v| v == "1") {
        sample_trace(2, 2).save(&fixture()).unwrap();
    }
}

/// A huge non-trace file: reading past the header would be a bug.
struct HugeNonTrace {
    served: usize,
}

impl std::io::Read for HugeNonTrace {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        assert!(self.served < 64, "read past the header of a non-trace file");
        let n = buf.len().min(16);
        buf[..n].fill(b'x');
        self.served += n;
        Ok(n)
    }
}

#[test]
fn bad_magic_is_detected_from_the_header_alone() {
    let err = Trace::read_from(HugeNonTrace { served: 0 }).unwrap_err();
    assert!(matches!(err, TraceError::BadMagic), "{err:?}");
}
