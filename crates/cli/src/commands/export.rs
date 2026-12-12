//! `neurotop export`: convert a `.ntrace` file to JSON.

use std::fs::File;
use std::io::BufWriter;

use anyhow::{Context, Result};
use neurotop_trace::Trace;

use crate::args::ExportArgs;

/// Runs `neurotop export`: loads the trace, then writes it as pretty-printed JSON.
pub fn execute(args: &ExportArgs) -> Result<()> {
    let trace = Trace::load(&args.file)
        .with_context(|| format!("could not read trace `{}`", args.file.display()))?;
    let file = File::create(&args.json)
        .with_context(|| format!("could not create `{}`", args.json.display()))?;
    trace
        .to_json_writer(BufWriter::new(file))
        .with_context(|| format!("could not write `{}`", args.json.display()))?;
    eprintln!(
        "Exported {} frames from {} to {}",
        trace.frames.len(),
        args.file.display(),
        args.json.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use neurotop_trace::{Trace, sample_trace};

    fn args(file: &std::path::Path, json: &std::path::Path) -> ExportArgs {
        ExportArgs {
            file: file.to_path_buf(),
            json: json.to_path_buf(),
        }
    }

    #[test]
    fn export_writes_valid_json() {
        let dir = tempfile::tempdir().unwrap();
        let (trace_path, json_path) = (dir.path().join("t.ntrace"), dir.path().join("t.json"));
        let trace = sample_trace(3, 2);
        trace.save(&trace_path).unwrap();
        execute(&args(&trace_path, &json_path)).unwrap();
        let back: Trace = serde_json::from_slice(&std::fs::read(&json_path).unwrap()).unwrap();
        assert_eq!(back, trace);
        assert_eq!(back.frames.len(), 3);
    }

    #[test]
    fn export_reports_unsupported_version() {
        let dir = tempfile::tempdir().unwrap();
        let trace_path = dir.path().join("future.ntrace");
        let mut bytes = Vec::new();
        sample_trace(1, 1).write_to(&mut bytes).unwrap();
        let future = neurotop_trace::FORMAT_VERSION + 1;
        bytes[8..10].copy_from_slice(&future.to_le_bytes());
        std::fs::write(&trace_path, bytes).unwrap();
        let err = execute(&args(&trace_path, &dir.path().join("out.json"))).unwrap_err();
        let message = format!("{err:#}");
        assert!(
            message.contains(&format!("unsupported trace format version {future}")),
            "{message}"
        );
        assert!(message.contains("future.ntrace"), "{message}");
        assert!(!dir.path().join("out.json").exists());
    }
}
