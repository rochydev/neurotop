//! Locating a model's files, either in a local directory or on the Hugging Face Hub.

use std::path::{Path, PathBuf};

use crate::EngineError;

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
    let path = Path::new(model);
    if !model.is_empty() && path.exists() {
        return resolve_local(path);
    }
    let (owner, name) = parse_hub_id(model)?;
    resolve_hub(model, owner, name)
}

/// Finds the model files in a local directory.
pub fn resolve_local(dir: &Path) -> Result<ModelFiles, EngineError> {
    let file = |name: &'static str| -> Result<PathBuf, EngineError> {
        let path = dir.join(name);
        if path.is_file() {
            Ok(path)
        } else {
            Err(EngineError::MissingFile {
                dir: dir.to_path_buf(),
                file: name,
            })
        }
    };
    let config = file(CONFIG)?;
    let tokenizer = file(TOKENIZER)?;
    let weights = file(WEIGHTS).map_err(|err| {
        let index = dir.join(SHARD_INDEX);
        if index.is_file() {
            EngineError::ShardedUnsupported(index)
        } else {
            err
        }
    })?;
    let id = dir.file_name().map_or_else(
        || dir.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    );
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
fn resolve_hub(id: &str, owner: &str, name: &str) -> Result<ModelFiles, EngineError> {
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
    let download = |file: &'static str| {
        let cached = repo
            .download_file()
            .filename(file)
            .local_files_only(true)
            .send();
        cached.or_else(|_| {
            repo.download_file()
                .filename(file)
                .send()
                .map_err(hub_error(file))
        })
    };
    Ok(ModelFiles {
        id: id.to_owned(),
        config: download(CONFIG)?,
        tokenizer: download(TOKENIZER)?,
        weights: download(WEIGHTS)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn dir_with(files: &[&str]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for file in files {
            fs::write(dir.path().join(file), b"{}").unwrap();
        }
        dir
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
