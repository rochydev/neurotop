//! Locating a model's files, either in a local directory or on the Hugging Face Hub.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hf_hub::progress::{DownloadEvent, Progress, ProgressEvent, ProgressHandler};

use crate::EngineError;

/// What a model load is doing, reported while it runs so a UI can show progress.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadProgress {
    /// Locating the model files (local directory or Hub cache).
    Resolving,
    /// Downloading `file` from the Hub: `done` of `total` bytes.
    Downloading {
        /// File being downloaded.
        file: &'static str,
        /// Bytes received so far.
        done: u64,
        /// Size of the file in bytes.
        total: u64,
    },
    /// Mapping the weights and building the model.
    LoadingWeights,
}

/// Receives [`LoadProgress`] updates; called from the loading thread.
pub type ProgressSink = Arc<dyn Fn(LoadProgress) + Send + Sync>;

const CONFIG: &str = "config.json";
const TOKENIZER: &str = "tokenizer.json";
const WEIGHTS: &str = "model.safetensors";
const SHARD_INDEX: &str = "model.safetensors.index.json";

/// The files neurotop needs to run a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFiles {
    /// Human-readable model id: the Hub id or the local directory name.
    pub id: String,
    /// `config.json`.
    pub config: PathBuf,
    /// `tokenizer.json`.
    pub tokenizer: PathBuf,
    /// `model.safetensors`.
    pub weights: PathBuf,
}

/// Resolves `model` as a local directory if that path exists, otherwise as a Hub id
/// (`owner/name`), downloading the files into the Hugging Face cache if needed.
pub fn resolve(model: &str) -> Result<ModelFiles, EngineError> {
    resolve_with_progress(model, &(Arc::new(|_| {}) as ProgressSink))
}

/// [`resolve`], reporting each network download to `progress` (cache hits and local
/// directories report nothing).
pub fn resolve_with_progress(
    model: &str,
    progress: &ProgressSink,
) -> Result<ModelFiles, EngineError> {
    let path = Path::new(model);
    if !model.is_empty() && path.exists() {
        if !path.is_dir() {
            return Err(EngineError::NotADirectory(path.to_path_buf()));
        }
        return resolve_local(path);
    }
    let (owner, name) = parse_hub_id(model)?;
    resolve_hub(model, owner, name, progress)
}

/// Finds the model files in a local directory.
pub fn resolve_local(dir: &Path) -> Result<ModelFiles, EngineError> {
    let id = dir.file_name().map_or_else(
        || dir.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    );
    collect_files(id, |name| {
        let path = dir.join(name);
        if path.is_file() {
            Ok(path)
        } else {
            Err(EngineError::MissingFile {
                dir: dir.to_path_buf(),
                file: name,
            })
        }
    })
}

/// Fetches the model files through `fetch` in the cheapest order that fails early: the small
/// `config.json` first (an unsupported architecture is rejected before anything else is fetched),
/// then the tokenizer, and the weights last. Missing weights next to a shard index are reported
/// as an unsupported sharded checkpoint.
fn collect_files(
    id: String,
    mut fetch: impl FnMut(&'static str) -> Result<PathBuf, EngineError>,
) -> Result<ModelFiles, EngineError> {
    let config = fetch(CONFIG)?;
    check_architecture(&std::fs::read_to_string(&config)?)?;
    let tokenizer = fetch(TOKENIZER)?;
    let weights = match fetch(WEIGHTS) {
        Ok(weights) => weights,
        Err(err) => {
            return Err(fetch(SHARD_INDEX).map_or(err, EngineError::ShardedUnsupported));
        }
    };
    Ok(ModelFiles {
        id,
        config,
        tokenizer,
        weights,
    })
}

/// Checks that `config.json` describes a Llama-family model.
pub fn check_architecture(config_json: &str) -> Result<(), EngineError> {
    #[derive(serde::Deserialize)]
    struct Probe {
        model_type: Option<String>,
    }
    let probe: Probe = serde_json::from_str(config_json)?;
    match probe.model_type.as_deref() {
        Some("llama") => Ok(()),
        Some(other) => Err(EngineError::UnsupportedArchitecture(other.to_owned())),
        None => Err(EngineError::UnsupportedArchitecture(
            "unknown (no `model_type`)".to_owned(),
        )),
    }
}

/// Splits `owner/name` into its two non-empty parts.
fn parse_hub_id(id: &str) -> Result<(&str, &str), EngineError> {
    match id.split_once('/') {
        Some((owner, name)) if !owner.is_empty() && !name.is_empty() && !name.contains('/') => {
            Ok((owner, name))
        }
        _ => Err(EngineError::InvalidModelId(id.to_owned())),
    }
}

/// Reuses the model files from the Hugging Face cache, downloading only those missing.
/// Honours `HF_TOKEN` and `HF_HOME` like the Python client.
///
/// Cache first, network only on a miss. Besides working offline, this sidesteps an hf-hub 1.0
/// behaviour on Windows: without symlinks it cannot recognise a cached file, so every online
/// lookup re-copies the whole blob over the snapshot file — slow, and concurrent lookups fail
/// with a sharing violation (os error 32). Trade-off: a model updated on the Hub is not
/// re-downloaded until it is removed from the cache.
fn resolve_hub(
    id: &str,
    owner: &str,
    name: &str,
    progress: &ProgressSink,
) -> Result<ModelFiles, EngineError> {
    let hub_error = |file: &'static str| {
        move |err: hf_hub::HFError| EngineError::Hub {
            model: id.to_owned(),
            file,
            reason: err.to_string(),
        }
    };
    let repo = hf_hub::HFClientSync::new()
        .map_err(hub_error(CONFIG))?
        .model(owner, name);
    collect_files(id.to_owned(), |file| {
        let cached = repo
            .download_file()
            .filename(file)
            .local_files_only(true)
            .send();
        cached.or_else(|err| {
            tracing::debug!(file, %err, "not usable from the local cache; downloading");
            repo.download_file()
                .filename(file)
                .progress(Progress::new(HubProgress::new(file, Arc::clone(progress))))
                .send()
                .map_err(hub_error(file))
        })
    })
}

/// Turns hf-hub download events into [`LoadProgress::Downloading`] updates for one file.
struct HubProgress {
    file: &'static str,
    tracker: Mutex<DownloadTracker>,
    sink: ProgressSink,
}

impl HubProgress {
    fn new(file: &'static str, sink: ProgressSink) -> Self {
        Self {
            file,
            tracker: Mutex::new(DownloadTracker::default()),
            sink,
        }
    }
}

impl ProgressHandler for HubProgress {
    fn on_progress(&self, event: &ProgressEvent) {
        let ProgressEvent::Download(event) = event else {
            return;
        };
        // A poisoned lock only loses progress updates, never the download itself.
        let bytes = self.tracker.lock().ok().map(|mut t| t.on_event(event));
        if let Some((done, total)) = bytes {
            (self.sink)(LoadProgress::Downloading {
                file: self.file,
                done,
                total,
            });
        }
    }
}

/// Running byte count of one download operation. `Progress` events carry each file's bytes
/// completed so far (not deltas), so the latest count of every file is kept and summed.
#[derive(Debug, Default)]
struct DownloadTracker {
    files: HashMap<String, u64>,
    total: u64,
}

impl DownloadTracker {
    /// Bytes (done, total) after `event`.
    fn on_event(&mut self, event: &DownloadEvent) -> (u64, u64) {
        match event {
            DownloadEvent::Start { total_bytes, .. } => self.total = *total_bytes,
            DownloadEvent::Progress { files } => {
                for file in files {
                    self.files
                        .insert(file.filename.clone(), file.bytes_completed);
                }
            }
            DownloadEvent::AggregateProgress {
                bytes_completed,
                total_bytes,
                ..
            } => return (*bytes_completed, *total_bytes),
            DownloadEvent::Complete => return (self.total, self.total),
        }
        let done: u64 = self.files.values().sum();
        (done, self.total.max(done))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    use hf_hub::progress::{DownloadEvent, FileProgress, FileStatus};

    fn file(name: &str, done: u64, total: u64, status: FileStatus) -> FileProgress {
        FileProgress {
            filename: name.to_owned(),
            bytes_completed: done,
            total_bytes: total,
            status,
        }
    }

    #[test]
    fn download_tracker_sums_per_file_deltas() {
        let mut t = DownloadTracker::default();
        let start = DownloadEvent::Start {
            total_files: 2,
            total_bytes: 300,
        };
        assert_eq!(t.on_event(&start), (0, 300));
        let a = DownloadEvent::Progress {
            files: vec![file("a", 100, 200, FileStatus::InProgress)],
        };
        assert_eq!(t.on_event(&a), (100, 300));
        let b = DownloadEvent::Progress {
            files: vec![file("b", 50, 100, FileStatus::InProgress)],
        };
        assert_eq!(t.on_event(&b), (150, 300));
        let a_done = DownloadEvent::Progress {
            files: vec![file("a", 200, 200, FileStatus::Complete)],
        };
        assert_eq!(t.on_event(&a_done), (250, 300));
        assert_eq!(t.on_event(&DownloadEvent::Complete), (300, 300));
    }

    #[test]
    fn download_tracker_reports_aggregate_progress() {
        let mut t = DownloadTracker::default();
        let event = DownloadEvent::AggregateProgress {
            bytes_completed: 120,
            total_bytes: 300,
            bytes_per_sec: None,
        };
        assert_eq!(t.on_event(&event), (120, 300));
    }

    fn dir_with(files: &[&str]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for file in files {
            let content = if *file == "config.json" {
                LLAMA_CONFIG
            } else {
                "{}"
            };
            fs::write(dir.path().join(file), content).unwrap();
        }
        dir
    }

    const LLAMA_CONFIG: &str = r#"{"model_type":"llama"}"#;

    /// A fake file source: serves `files` from a temp dir and records every request.
    struct FakeSource {
        dir: tempfile::TempDir,
        requested: Vec<&'static str>,
    }

    impl FakeSource {
        fn new(files: &[(&str, &str)]) -> Self {
            let dir = tempfile::tempdir().unwrap();
            for (name, content) in files {
                fs::write(dir.path().join(name), content).unwrap();
            }
            Self {
                dir,
                requested: Vec::new(),
            }
        }

        fn fetch(&mut self, file: &'static str) -> Result<PathBuf, EngineError> {
            self.requested.push(file);
            let path = self.dir.path().join(file);
            if path.is_file() {
                Ok(path)
            } else {
                Err(EngineError::Hub {
                    model: "a/b".into(),
                    file,
                    reason: "404".into(),
                })
            }
        }
    }

    #[test]
    fn wrong_architecture_is_rejected_before_fetching_anything_else() {
        let mut source = FakeSource::new(&[
            ("config.json", r#"{"model_type":"gpt2"}"#),
            ("tokenizer.json", "{}"),
            ("model.safetensors", "{}"),
        ]);
        let err = collect_files("a/b".into(), |file| source.fetch(file)).unwrap_err();
        assert!(
            matches!(err, EngineError::UnsupportedArchitecture(_)),
            "{err:?}"
        );
        assert_eq!(source.requested, ["config.json"]);
    }

    #[test]
    fn missing_weights_with_a_shard_index_report_sharding() {
        let mut source = FakeSource::new(&[
            ("config.json", LLAMA_CONFIG),
            ("tokenizer.json", "{}"),
            ("model.safetensors.index.json", "{}"),
        ]);
        let err = collect_files("a/b".into(), |file| source.fetch(file)).unwrap_err();
        assert!(matches!(err, EngineError::ShardedUnsupported(_)), "{err:?}");
    }

    #[test]
    fn missing_weights_without_index_keep_the_original_error() {
        let mut source =
            FakeSource::new(&[("config.json", LLAMA_CONFIG), ("tokenizer.json", "{}")]);
        let err = collect_files("a/b".into(), |file| source.fetch(file)).unwrap_err();
        assert!(
            matches!(
                err,
                EngineError::Hub {
                    file: "model.safetensors",
                    ..
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn local_dir_with_a_non_llama_config_is_rejected() {
        let dir = dir_with(&["tokenizer.json", "model.safetensors"]);
        fs::write(dir.path().join("config.json"), r#"{"model_type":"qwen2"}"#).unwrap();
        let err = resolve_local(dir.path()).unwrap_err();
        assert!(
            matches!(err, EngineError::UnsupportedArchitecture(_)),
            "{err:?}"
        );
    }

    #[test]
    fn a_file_is_not_a_model_directory() {
        let dir = dir_with(&["config.json"]);
        let file = dir.path().join("config.json");
        let err = resolve(file.to_str().unwrap()).unwrap_err();
        assert!(matches!(err, EngineError::NotADirectory(_)), "{err:?}");
    }

    #[test]
    fn local_dir_with_all_files_resolves() {
        let dir = dir_with(&["config.json", "tokenizer.json", "model.safetensors"]);
        let files = resolve_local(dir.path()).unwrap();
        assert_eq!(files.config, dir.path().join("config.json"));
        assert_eq!(files.tokenizer, dir.path().join("tokenizer.json"));
        assert_eq!(files.weights, dir.path().join("model.safetensors"));
        assert_eq!(files.id, dir.path().file_name().unwrap().to_string_lossy());
    }

    #[test]
    fn resolve_prefers_an_existing_local_path() {
        let dir = dir_with(&["config.json", "tokenizer.json", "model.safetensors"]);
        let files = resolve(dir.path().to_str().unwrap()).unwrap();
        assert_eq!(files.weights, dir.path().join("model.safetensors"));
    }

    #[test]
    fn local_dir_missing_tokenizer_names_file() {
        let dir = dir_with(&["config.json", "model.safetensors"]);
        let err = resolve_local(dir.path()).unwrap_err();
        assert!(
            matches!(
                err,
                EngineError::MissingFile {
                    file: "tokenizer.json",
                    ..
                }
            ),
            "{err:?}"
        );
        assert!(err.to_string().contains("tokenizer.json"), "{err}");
    }

    #[test]
    fn sharded_checkpoint_is_rejected() {
        let dir = dir_with(&[
            "config.json",
            "tokenizer.json",
            "model.safetensors.index.json",
        ]);
        let err = resolve_local(dir.path()).unwrap_err();
        assert!(matches!(err, EngineError::ShardedUnsupported(_)), "{err:?}");
    }

    #[test]
    fn non_llama_architecture_is_rejected() {
        let err = check_architecture(r#"{"model_type":"mistral"}"#).unwrap_err();
        assert!(
            matches!(&err, EngineError::UnsupportedArchitecture(arch) if arch == "mistral"),
            "{err:?}"
        );
    }

    #[test]
    fn llama_architecture_is_accepted() {
        check_architecture(r#"{"model_type":"llama","hidden_size":576}"#).unwrap();
    }

    #[test]
    fn missing_model_type_is_rejected() {
        let err = check_architecture(r#"{"hidden_size":576}"#).unwrap_err();
        assert!(
            matches!(err, EngineError::UnsupportedArchitecture(_)),
            "{err:?}"
        );
    }

    #[test]
    fn hub_id_must_have_owner_and_name() {
        for id in ["smollm", "a/b/c", "/name", "owner/", ""] {
            let err = resolve(id).unwrap_err();
            assert!(
                matches!(err, EngineError::InvalidModelId(_)),
                "{id:?}: {err:?}"
            );
        }
    }

    #[test]
    #[ignore = "downloads SmolLM2-135M-Instruct (~270 MB) from the Hugging Face Hub"]
    fn resolves_smollm2_from_the_hub() {
        let files = resolve("HuggingFaceTB/SmolLM2-135M-Instruct").unwrap();
        assert_eq!(files.id, "HuggingFaceTB/SmolLM2-135M-Instruct");
        assert!(files.weights.metadata().unwrap().len() > 100_000_000);
        check_architecture(&fs::read_to_string(&files.config).unwrap()).unwrap();
    }

    #[test]
    #[ignore = "downloads SmolLM2-135M-Instruct (~270 MB) from the Hugging Face Hub"]
    fn resolving_again_while_weights_are_mapped_works() {
        let id = "HuggingFaceTB/SmolLM2-135M-Instruct";
        let files = resolve(id).unwrap();
        let (_model, _cfg) =
            crate::model::load_llama(&files, &candle_core::Device::Cpu, candle_core::DType::F32)
                .unwrap();
        // A second neurotop process (or a second load in this one) must not trip over the mmap.
        assert_eq!(resolve(id).unwrap(), files);
    }

    #[test]
    #[ignore = "downloads SmolLM2-135M-Instruct (~270 MB) from the Hugging Face Hub"]
    fn concurrent_resolves_of_a_cached_model_work() {
        let id = "HuggingFaceTB/SmolLM2-135M-Instruct";
        let expected = resolve(id).unwrap();
        let handles: Vec<_> = (0..4)
            .map(|_| std::thread::spawn(move || resolve(id)))
            .collect();
        for handle in handles {
            assert_eq!(handle.join().unwrap().unwrap(), expected);
        }
    }

    #[test]
    fn hub_errors_hint_at_the_model_id_and_token() {
        let err = EngineError::Hub {
            model: "a/b".into(),
            file: "config.json",
            reason: "401".into(),
        };
        let message = err.to_string();
        assert!(
            message.contains("check the model id") && message.contains("HF_TOKEN"),
            "{message}"
        );
    }

    #[test]
    fn hub_id_is_split_into_owner_and_name() {
        assert_eq!(
            parse_hub_id("HuggingFaceTB/SmolLM2-135M-Instruct").unwrap(),
            ("HuggingFaceTB", "SmolLM2-135M-Instruct")
        );
    }
}
