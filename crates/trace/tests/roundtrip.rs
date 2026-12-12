//! Serialization round-trips and compatibility of the `.ntrace` format.

#![allow(clippy::unwrap_used, reason = "tests")]

use std::path::Path;

use neurotop_trace::{FORMAT_VERSION, LensRank, MAGIC, Trace, TraceError, sample_trace};

fn encode(trace: &Trace) -> Vec<u8> {
    let mut bytes = Vec::new();
    trace.write_to(&mut bytes).unwrap();
    bytes
}

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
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
    bytes[8..10].copy_from_slice(&3u16.to_le_bytes());
    let err = Trace::read_from(bytes.as_slice()).unwrap_err();
    assert!(
        matches!(
            err,
            TraceError::UnsupportedVersion {
                found: 3,
                supported: 2
            }
        ),
        "{err:?}"
    );
    assert!(
        err.to_string()
            .contains("unsupported trace format version 3"),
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
fn version_1_fixture_migrates() {
    let trace = Trace::load(&fixture("v1.ntrace")).unwrap();
    assert_eq!(trace.meta, sample_trace(2, 2).meta);
    assert_eq!(trace.frames.len(), 2);
    let mut ranked = 0;
    for frame in &trace.frames {
        for layer in &frame.layers {
            for head in &layer.heads {
                assert!(head.top.iter().all(|t| t.position != 0), "{head:?}");
                assert!((0.0..=1.0).contains(&head.sink), "{head:?}");
            }
            let lens = layer.lens.as_ref().unwrap();
            assert_eq!(lens.top.len(), 3);
            if let Some(LensRank { rank, prob }) = lens.chosen {
                let top = &lens.top[rank as usize - 1];
                assert_eq!((top.id, top.prob), (frame.token.id, prob));
                ranked += 1;
            } else {
                assert!(lens.top.iter().all(|c| c.id != frame.token.id));
            }
        }
    }
    // The last layer of every sample frame predicts the chosen token.
    assert!(ranked >= 2, "{ranked}");
    // Position 0 was among some v1 targets, so some sinks are non-zero.
    assert!(
        trace
            .frames
            .iter()
            .flat_map(|f| &f.layers)
            .flat_map(|l| &l.heads)
            .any(|h| h.sink > 0.0)
    );
}

#[test]
fn version_1_migration_keeps_unchanged_fields() {
    let migrated = Trace::load(&fixture("v1.ntrace")).unwrap();
    let expected = sample_trace(2, 2);
    for (got, want) in migrated.frames.iter().zip(&expected.frames) {
        assert_eq!(got.position, want.position);
        assert_eq!(got.token, want.token);
        assert_eq!(got.prob, want.prob);
        assert_eq!(got.candidates, want.candidates);
        assert_eq!(got.entropy_bits, want.entropy_bits);
        assert_eq!(got.timing, want.timing);
        assert_eq!(got.layers.len(), want.layers.len());
        for (g, w) in got.layers.iter().zip(&want.layers) {
            assert_eq!(g.resid_norm, w.resid_norm);
            assert_eq!(g.resid_delta, w.resid_delta);
            assert_eq!(g.mlp_buckets, w.mlp_buckets);
            assert_eq!(g.top_neurons, w.top_neurons);
            assert_eq!(g.heads.len(), w.heads.len());
            for (gh, wh) in g.heads.iter().zip(&w.heads) {
                assert_eq!(gh.entropy_bits, wh.entropy_bits);
            }
        }
    }
}

#[test]
fn version_2_fixture_still_loads() {
    assert_eq!(
        Trace::load(&fixture("v2.ntrace")).unwrap(),
        sample_trace(2, 2)
    );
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

/// Writes the fixture of the current format version. A committed fixture must never change, so
/// this only writes when explicitly asked to (`NEUROTOP_WRITE_FIXTURES=1`); a plain
/// `--ignored` run must not silently overwrite the file a compatibility test checks against.
#[test]
#[ignore = "writes tests/fixtures/v{FORMAT_VERSION}.ntrace when NEUROTOP_WRITE_FIXTURES=1"]
fn write_fixture() {
    if std::env::var_os("NEUROTOP_WRITE_FIXTURES").is_some_and(|v| v == "1") {
        sample_trace(2, 2)
            .save(&fixture(&format!("v{FORMAT_VERSION}.ntrace")))
            .unwrap();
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
