//! A model's files: their bytes, read only from an opened regular file, and their SHA-256.

use crate::identity;
use sha2::{Digest, Sha256};
use std::{
    borrow::Cow,
    fmt,
    fs::File,
    io::{self, Read},
    path::Path,
};

/// Bytes read, then hashed, at a time.
const PART: usize = 1 << 22;

/// One of a model's files with its SHA-256, computed once: as [`ModelFile::read`] reads the
/// file, or as [`ModelFile::from_bytes`] takes its contents.
pub struct ModelFile<'a> {
    bytes: Cow<'a, [u8]>,
    sha256: [u8; 32],
}

impl<'a> ModelFile<'a> {
    /// Reads the regular file at `path`, hashing each part while the next one is read.
    pub fn read(path: impl AsRef<Path>) -> io::Result<ModelFile<'static>> {
        let mut file = open_regular(path)?;
        let length = usize::try_from(file.metadata()?.len())
            .map_err(|_| io::Error::other("model artifact exceeds the address space"))?;
        let mut bytes = vec![0; length];
        let sha256 = read_hashing(&mut file, &mut bytes)?;
        if file.read(&mut [0])? != 0 {
            return Err(io::Error::other("model artifact grew while it was read"));
        }
        Ok(ModelFile {
            bytes: Cow::Owned(bytes),
            sha256,
        })
    }

    /// Hashes `bytes`, the contents of a file held in memory.
    pub fn from_bytes(bytes: &'a [u8]) -> Self {
        Self {
            bytes: Cow::Borrowed(bytes),
            sha256: Sha256::digest(bytes).into(),
        }
    }

    /// The file's contents.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The SHA-256 of the contents in lowercase hex, as the Hugging Face hub and `sha256sum`
    /// print it.
    pub fn sha256(&self) -> String {
        identity::hex(&self.sha256)
    }

    /// The contents and their SHA-256, borrowed from this file.
    pub(crate) fn parts(&self) -> (Cow<'_, [u8]>, [u8; 32]) {
        (Cow::Borrowed(&self.bytes), self.sha256)
    }

    /// The contents and their SHA-256.
    pub(crate) fn into_parts(self) -> (Cow<'a, [u8]>, [u8; 32]) {
        (self.bytes, self.sha256)
    }
}

/// The size and the hash stand for the contents, which may be over a gigabyte.
impl fmt::Debug for ModelFile<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ModelFile")
            .field("len", &self.bytes.len())
            .field("sha256", &self.sha256())
            .finish()
    }
}

/// Fills `bytes` from `file`; a second thread hashes each part as soon as it is filled.
#[cfg(not(target_family = "wasm"))]
fn read_hashing(file: &mut File, bytes: &mut [u8]) -> io::Result<[u8; 32]> {
    let mut sha256 = [0; 32];
    std::thread::scope(|scope| {
        let (filled, arriving) = std::sync::mpsc::channel::<&[u8]>();
        let digest = &mut sha256;
        scope.spawn(move || {
            let mut hash = Sha256::new();
            for part in arriving {
                hash.update(part);
            }
            *digest = hash.finalize().into();
        });
        for part in bytes.chunks_mut(PART) {
            file.read_exact(part)?;
            // A hashing thread that is gone has panicked, which the scope reports.
            let _ = filled.send(part);
        }
        Ok::<_, io::Error>(())
    })?;
    Ok(sha256)
}

/// A wasm program starts no threads: each part is hashed before the next one is read.
#[cfg(target_family = "wasm")]
fn read_hashing(file: &mut File, bytes: &mut [u8]) -> io::Result<[u8; 32]> {
    let mut hash = Sha256::new();
    for part in bytes.chunks_mut(PART) {
        file.read_exact(part)?;
        hash.update(&*part);
    }
    Ok(hash.finalize().into())
}

/// A regular file's bytes, where nothing needs their hash.
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) fn read(path: impl AsRef<Path>) -> io::Result<Vec<u8>> {
    let mut file = open_regular(path)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Checks the opened handle before reading so special files cannot block reads.
pub(crate) fn open_regular(path: impl AsRef<Path>) -> io::Result<File> {
    #[cfg(unix)]
    let opened = {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path.as_ref())
    };
    #[cfg(not(unix))]
    let opened = File::open(path.as_ref());
    let file = opened?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "model artifact must be a regular file",
        ));
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::TempDir;
    use std::fs;

    const ARTIFACTS: [&str; 3] = ["config.json", "tokenizer.json", "model.safetensors"];

    #[test]
    fn regular_artifact_bytes_and_empty_files_are_unchanged() {
        let fixture = TempDir::new("regular-artifacts");
        let payload: Vec<u8> = (0..=255).collect();
        for name in ARTIFACTS {
            let path = fixture.path().join(name);
            fs::write(&path, &payload).unwrap();
            assert_eq!(read(&path).unwrap(), payload);
            fs::write(&path, []).unwrap();
            assert!(read(&path).unwrap().is_empty());
        }
    }

    #[test]
    fn a_model_file_is_hashed_as_it_is_read() {
        let fixture = TempDir::new("model-file");
        let path = fixture.path().join("model.safetensors");
        // More than one part, and not a whole number of them.
        let payload: Vec<u8> = (0..2 * PART + PART / 3)
            .map(|index| (index % 251) as u8)
            .collect();
        fs::write(&path, &payload).unwrap();
        let file = ModelFile::read(&path).unwrap();
        assert!(file.bytes() == payload);
        assert_eq!(
            file.sha256(),
            identity::hex(&Sha256::digest(&payload).into())
        );
        assert_eq!(file.sha256(), ModelFile::from_bytes(&payload).sha256());
    }

    #[test]
    fn a_model_files_hash_is_lowercase_hex_as_the_hub_prints_it() {
        assert_eq!(
            ModelFile::from_bytes(b"abc").sha256(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let fixture = TempDir::new("model-file");
        let path = fixture.path().join("config.json");
        fs::write(&path, []).unwrap();
        assert_eq!(
            ModelFile::read(&path).unwrap().sha256(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn a_model_file_prints_its_size_and_hash_not_its_contents() {
        assert_eq!(
            format!("{:?}", ModelFile::from_bytes(b"abc")),
            "ModelFile { len: 3, sha256: \
             \"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\" }"
        );
    }

    #[test]
    fn a_model_file_is_read_only_from_a_regular_file() {
        let fixture = TempDir::new("model-file");
        let missing = ModelFile::read(fixture.path().join("config.json"));
        assert_eq!(missing.err().unwrap().kind(), io::ErrorKind::NotFound);
        assert!(ModelFile::read(fixture.path()).is_err());
    }

    #[test]
    fn missing_artifact_retains_not_found_error() {
        let fixture = TempDir::new("regular-artifacts");
        assert_eq!(
            read(fixture.path().join("config.json")).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
    }

    #[test]
    fn a_directory_cannot_be_a_model_artifact() {
        let fixture = TempDir::new("regular-artifacts");
        assert!(read(fixture.path()).is_err());
        #[cfg(unix)]
        {
            let error = read(fixture.path()).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(error.to_string(), "model artifact must be a regular file");
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_to_regular_artifacts_remain_supported() {
        let fixture = TempDir::new("regular-artifacts");
        let bytes = b"owned regular artifact bytes\0\xff";
        fs::write(fixture.path().join("regular-target"), bytes).unwrap();
        for name in ARTIFACTS {
            let path = fixture.path().join(name);
            std::os::unix::fs::symlink("regular-target", &path).unwrap();
            assert_eq!(read(&path).unwrap().as_slice(), bytes);
        }
    }

    #[cfg(unix)]
    fn model_inputs(fixture: &TempDir) {
        fs::write(
            fixture.path().join("config.json"),
            serde_json::to_vec(&crate::test_support::tiny_bert_config(4)).unwrap(),
        )
        .unwrap();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(
                [
                    ("a".into(), 0),
                    ("b".into(), 1),
                    ("ab".into(), 2),
                    ("[UNK]".into(), 3),
                ]
                .into_iter()
                .collect::<tokenizers::models::bpe::Vocab>(),
                vec![("a".into(), "b".into())],
            )
            .build()
            .unwrap();
        let tokenizer = tokenizers::Tokenizer::new(model);
        fs::write(
            fixture.path().join("tokenizer.json"),
            tokenizer.to_string(false).unwrap(),
        )
        .unwrap();
        // No valid weights or backend are needed: each child must reject its FIFO first.
        fs::write(
            fixture.path().join("model.safetensors"),
            b"unused checkpoint",
        )
        .unwrap();
    }

    #[cfg(unix)]
    fn make_fifo(path: &Path) {
        use std::{ffi::CString, os::unix::ffi::OsStrExt};
        let path = CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: the owned NUL-terminated path remains live through this call.
        assert_eq!(
            unsafe { libc::mkfifo(path.as_ptr(), 0o600) },
            0,
            "mkfifo failed: {}",
            io::Error::last_os_error()
        );
    }

    #[cfg(unix)]
    struct ChildCleanup(Option<std::process::Child>);

    #[cfg(unix)]
    impl Drop for ChildCleanup {
        fn drop(&mut self) {
            if let Some(mut child) = self.0.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    #[cfg(unix)]
    fn fifo_child_rejects(fixture: &TempDir, artifact: &str) {
        use std::{
            process::{Command, Stdio},
            time::{Duration, Instant},
        };
        let marker = fixture.path().join("complete");
        assert!(!marker.exists(), "stale marker");
        let child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "artifact_io::tests::fifo_open_child_probe",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env("KODAMAEMBED_ARTIFACT_FIFO_DIRECTORY", fixture.path())
            .env("KODAMAEMBED_ARTIFACT_FIFO_NAME", artifact)
            .env("KODAMAEMBED_ARTIFACT_FIFO_MARKER", &marker)
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let mut child = ChildCleanup(Some(child));
        let started = Instant::now();
        loop {
            if let Some(status) = child.0.as_mut().unwrap().try_wait().unwrap() {
                let _ = child.0.take(); // try_wait has reaped this child.
                assert!(
                    started.elapsed() <= Duration::from_secs(10),
                    "FIFO child completed after watchdog"
                );
                assert!(status.success(), "FIFO child failed: {status}");
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "FIFO child exceeded watchdog"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            fs::read(marker).expect("helper wrote marker"),
            format!("{artifact}: both model loaders rejected a nonregular artifact\n").as_bytes()
        );
    }

    #[cfg(unix)]
    #[test]
    fn all_three_model_artifacts_reject_fifo_and_fifo_symlink_before_reading() {
        for artifact in ARTIFACTS {
            for symlink in [false, true] {
                let fixture = TempDir::new("regular-artifacts");
                model_inputs(&fixture);
                let path = fixture.path().join(artifact);
                fs::remove_file(&path).unwrap();
                if symlink {
                    make_fifo(&fixture.path().join("target.fifo"));
                    std::os::unix::fs::symlink("target.fifo", &path).unwrap();
                } else {
                    make_fifo(&path);
                }
                fifo_child_rejects(&fixture, artifact);
            }
        }
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "subprocess-only bounded FIFO probe"]
    fn fifo_open_child_probe() {
        use std::io::Write;
        let directory = std::path::PathBuf::from(
            std::env::var_os("KODAMAEMBED_ARTIFACT_FIFO_DIRECTORY")
                .expect("Child-only directory required"),
        );
        let artifact =
            std::env::var("KODAMAEMBED_ARTIFACT_FIFO_NAME").expect("Child-only artifact required");
        assert!(ARTIFACTS.contains(&artifact.as_str()));
        let marker = std::path::PathBuf::from(
            std::env::var_os("KODAMAEMBED_ARTIFACT_FIFO_MARKER")
                .expect("Child-only marker required"),
        );
        let spec = crate::ModelSpec {
            passage_prefix: "",
            query_prefix: "",
            max_length: 8,
            pooling: crate::Pooling::Mean,
        };
        let results = [
            crate::Embedder::builder()
                .device(crate::Device::Cpu)
                .batch_tokens(16)
                .build_from_dir(&directory, spec)
                .map(|_| ()),
            crate::Reranker::builder()
                .device(crate::Device::Cpu)
                .batch_tokens(16)
                .build_from_dir(&directory, 8)
                .map(|_| ()),
        ];
        for result in results {
            let reason = match result {
                Err(crate::Error::Tokenizer(reason)) if artifact == "tokenizer.json" => reason,
                Err(crate::Error::Model(reason)) if artifact != "tokenizer.json" => reason,
                other => panic!("Expected the model-artifact guard for {artifact}, got {other:?}"),
            };
            assert!(
                reason.contains(&artifact)
                    && reason.contains("model artifact must be a regular file"),
                "Wrong rejection: {reason}"
            );
        }
        let mut completion = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(marker)
            .unwrap();
        completion
            .write_all(
                format!("{artifact}: both model loaders rejected a nonregular artifact\n")
                    .as_bytes(),
            )
            .unwrap();
        completion.flush().unwrap();
    }
}
