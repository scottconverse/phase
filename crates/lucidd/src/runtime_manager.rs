// SPDX-License-Identifier: AGPL-3.0-or-later

//! Read-only host capability probe, existing-inference discovery, and
//! SHA-256-pinned `llama-server` runtime manager.
//!
//! Security & privacy invariants:
//! - Probing is **strictly read-only**: it never writes files, never copies
//!   weights, never enables serving, and never shares anything over the
//!   network until the user explicitly grants permission.
//! - Subprocess probes (`nvidia-smi`, `llama-server --version`) run with an
//!   empty environment (`env_clear()`), absolute binary paths (no runtime
//!   `PATH` lookup), and tight timeouts.
//! - Pinned `llama-server` downloads enforce HTTPS-only, strict byte cap,
//!   fail-closed SHA-256 verification BEFORE extraction, archive-entry path
//!   validation (rejecting `..`, leading `/`, and symlink escapes), and unpack
//!   strictly inside a `0700` private runtime directory.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sysinfo::System;

use crate::node_config::{ensure_private_dir, NodeConfig};

/// Upstream `ggml-org/llama.cpp` release tag pinned for automatic runtime
/// setup. Every downloadable archive below has its exact upstream SHA-256.
pub const PINNED_LLAMA_CPP_TAG: &str = "b12994";

/// Maximum download size for a pinned `llama.cpp` archive (512 MiB — covers
/// the ~426 MiB CUDA 13.5 Windows runtime (cudart) zip while rejecting
/// unbounded streams).
const MAX_RUNTIME_ARCHIVE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_DISCOVERED_MODELS: usize = 64;
const MAX_SCAN_DEPTH: usize = 4;
const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedLlamaAsset {
    pub tag: &'static str,
    pub platform_id: &'static str,
    pub backend: &'static str,
    pub filename: &'static str,
    pub sha256: &'static str,
    pub size_bytes: u64,
    /// Companion archive (CUDA runtime DLLs) that must be downloaded,
    /// verified, and unpacked beside the main archive for this flavor.
    pub cudart: Option<PinnedAuxArchive>,
}

/// A verified companion archive extracted alongside a [`PinnedLlamaAsset`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedAuxArchive {
    pub tag: &'static str,
    pub filename: &'static str,
    pub sha256: &'static str,
    pub size_bytes: u64,
}

impl PinnedAuxArchive {
    pub fn download_url(&self) -> String {
        format!(
            "https://github.com/ggml-org/llama.cpp/releases/download/{}/{}",
            self.tag, self.filename
        )
    }
}

impl PinnedLlamaAsset {
    pub fn download_url(&self) -> String {
        format!(
            "https://github.com/ggml-org/llama.cpp/releases/download/{}/{}",
            self.tag, self.filename
        )
    }
}

/// Verified upstream `ggml-org/llama.cpp` `b12994` release assets.
pub const PINNED_LLAMA_ASSETS: &[PinnedLlamaAsset] = &[
    PinnedLlamaAsset {
        tag: PINNED_LLAMA_CPP_TAG,
        platform_id: "macos-arm64-metal",
        backend: "metal",
        filename: "llama-b12994-bin-macos-arm64.tar.gz",
        sha256: "a77377f3fca27822741380d15297ae9373f5ae3c931f8a7509c1b2439f36e046",
        size_bytes: 17_067_497,
        cudart: None,
    },
    PinnedLlamaAsset {
        tag: PINNED_LLAMA_CPP_TAG,
        platform_id: "linux-x86_64-cuda",
        backend: "cuda",
        filename: "llama-b12994-bin-ubuntu-cuda-12.8-x64.tar.gz",
        sha256: "259aa6ab7e8afce61b9b3b12f1dd68e5805b317b573e7d50b82e538e15e7b6ba",
        size_bytes: 229_773_419,
        cudart: None,
    },
    PinnedLlamaAsset {
        tag: PINNED_LLAMA_CPP_TAG,
        platform_id: "linux-x86_64-vulkan",
        backend: "vulkan",
        filename: "llama-b12994-bin-ubuntu-vulkan-x64.tar.gz",
        sha256: "147b0ea4283bd75a1bce2a09fba0d8668527765812426befdf0aca80efcc42c2",
        size_bytes: 36_508_723,
        cudart: None,
    },
    PinnedLlamaAsset {
        tag: PINNED_LLAMA_CPP_TAG,
        platform_id: "linux-x86_64-cpu",
        backend: "cpu",
        filename: "llama-b12994-bin-ubuntu-x64.tar.gz",
        sha256: "ea00e343f1c68645d38dd42198cecb8139bc48c4c37f4156205cb87ab468b9fb",
        size_bytes: 23_777_622,
        cudart: None,
    },
    PinnedLlamaAsset {
        tag: PINNED_LLAMA_CPP_TAG,
        platform_id: "linux-aarch64-cpu",
        backend: "cpu",
        filename: "llama-b12994-bin-ubuntu-arm64.tar.gz",
        sha256: "2bfec8c0e3c976110f189ff813252b9b38c1abe0a01b6855d54e54998fa2b168",
        size_bytes: 19_310_673,
        cudart: None,
    },
    // Windows Vulkan covers AMD Radeon (discrete and APU, e.g. Strix Halo),
    // Intel Arc and NVIDIA GPUs through the GPU vendor's own Vulkan driver.
    // Its `ggml-rpc-server.exe` hashes to the Windows digest already listed
    // in `PINNED_GGML_RPC_SERVER_SHA256S`.
    PinnedLlamaAsset {
        tag: PINNED_LLAMA_CPP_TAG,
        platform_id: "windows-x86_64-vulkan",
        backend: "vulkan",
        filename: "llama-b12994-bin-win-vulkan-x64.zip",
        sha256: "6daa04a134478f33c2ea53fff10136ebcc20d372bbaab453f6ec7dc68e8b6361",
        size_bytes: 38_597_387,
        cudart: None,
    },
    // Windows CUDA (NVIDIA GPUs) ships without the CUDA runtime DLLs; the
    // `cudart-*` companion archive supplies `cudart64_13.dll`,
    // `cublas64_13.dll`, and `cublasLt64_13.dll` beside the binaries.
    PinnedLlamaAsset {
        tag: PINNED_LLAMA_CPP_TAG,
        platform_id: "windows-x86_64-cuda",
        backend: "cuda",
        filename: "llama-b12994-bin-win-cuda-13.5-x64.zip",
        sha256: "9c40cc70c46b83ffb57d64d73497cfa37fc70fee81601b99a80a1012787dd6dc",
        size_bytes: 234_787_569,
        cudart: Some(PinnedAuxArchive {
            tag: PINNED_LLAMA_CPP_TAG,
            filename: "cudart-llama-bin-win-cuda-13.5-x64.zip",
            sha256: "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
            size_bytes: 426_314_199,
        }),
    },
];

/// File name of `llama-server` on this platform (`llama-server.exe` on Windows).
pub fn llama_server_exe_name() -> String {
    format!("llama-server{}", std::env::consts::EXE_SUFFIX)
}

/// True when a pinned archive is a `.zip` (Windows) rather than a `.tar.gz`.
fn is_zip_archive(filename: &str) -> bool {
    Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
}

/// Verified SHA-256 digests of the `ggml-rpc-server` executable inside
/// [`PINNED_LLAMA_CPP_TAG`] (`b12994`) upstream archives across macOS, Linux,
/// and Windows backends. Heterogeneous cross-OS Slice Quorum pools share the
/// same `llama.cpp` RPC wire protocol while each OS/arch executes its own
/// native binary.
pub const PINNED_GGML_RPC_SERVER_SHA256S: &[&str] = &[
    // macos-arm64-metal (llama-b12994-bin-macos-arm64.tar.gz)
    "49328546e556f1e8700ef3b3434524ac5d3ae05dbbfde288bd4616c1ddc79a3e",
    // linux-x86_64-cuda (llama-b12994-bin-ubuntu-cuda-12.8-x64.tar.gz)
    "7f8f4a788f8c2fee8d2ead139d1a0d97e2336051dff0115f2847229da1dbb156",
    // linux-x86_64-vulkan & linux-x86_64-cpu
    "a8a238a73da848562e08256364fe983b143e343beab89585981af2d56c8c9dde",
    // linux-aarch64-cpu (llama-b12994-bin-ubuntu-arm64.tar.gz)
    "c7b2129989bce69a5f55589a86715bbedcc65b134cbf100535708e90ce159fc9",
    // windows-x86_64-vulkan & windows-x86_64-cuda (llama-b12994-bin-win-*-x64.zip)
    "71f9199b8e5689dcc93d3ded4fa8fd0c8caf31f4d240fa4111c503a037c642f5",
];

/// Tag-scoped runtime fingerprint advertised in helper capacity offers so
/// future `llama.cpp` protocol bumps (`libggml-rpc.so` changes where the tiny
/// `ggml-rpc-server` wrapper binary stays byte-identical on Linux) always
/// produce a distinct digest.
pub fn rpc_runtime_tag_digest(binary_sha256: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(PINNED_LLAMA_CPP_TAG.as_bytes());
    hasher.update(b":");
    hasher.update(binary_sha256.as_bytes());
    hex::encode(hasher.finalize())
}

/// Returns true when `digest` matches any pinned [`PINNED_LLAMA_CPP_TAG`]
/// platform binary (either its raw SHA-256 or its tag-scoped digest).
fn is_pinned_rpc_runtime_digest(digest: &str) -> bool {
    PINNED_GGML_RPC_SERVER_SHA256S
        .iter()
        .any(|pinned| *pinned == digest || rpc_runtime_tag_digest(pinned) == digest)
}

/// Returns true when two `ggml-rpc-server` digests represent the same
/// wire-compatible `llama.cpp` runtime build: either an exact match (homogeneous
/// OS/dev binaries) or two pinned [`PINNED_LLAMA_CPP_TAG`] platform binaries.
pub fn rpc_runtimes_compatible(local_sha256: &str, helper_sha256: &str) -> bool {
    local_sha256 == helper_sha256
        || (is_pinned_rpc_runtime_digest(local_sha256)
            && is_pinned_rpc_runtime_digest(helper_sha256))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareCapability {
    pub os: String,
    pub arch: String,
    pub cpu_cores: usize,
    pub total_memory_bytes: u64,
    pub available_memory_bytes: u64,
    pub gpu_backend: String,
    pub gpu_name: Option<String>,
    pub gpu_vram_bytes: Option<u64>,
    /// GPU devices llama.cpp would see: `1` on Apple Silicon, the NVIDIA
    /// device count on Linux, `0` without a GPU. Slice planning needs
    /// exactly one per participant.
    #[serde(default)]
    pub gpu_count: u32,
    pub recommended_max_model_bytes: u64,
    pub summary: String,
    /// Human-friendly default name for this machine (OS computer name / hostname).
    #[serde(default)]
    pub device_name: String,
    /// Available free space on the volume storing LUCID's local model artifacts.
    #[serde(default)]
    pub free_disk_bytes: u64,
    /// Whether this machine has enough GPU / unified memory to meaningfully
    /// host or shard AI models without degrading the user's experience.
    #[serde(default)]
    pub can_contribute: bool,
    /// Plain-language explanation shown when `can_contribute` is `false`.
    #[serde(default)]
    pub contribute_reason: Option<String>,
    /// Recommended memory budget (bytes) for the onboarding slider.
    #[serde(default)]
    pub recommended_memory_budget_bytes: u64,
    /// Maximum safe memory budget (bytes) leaving OS headroom.
    #[serde(default)]
    pub max_memory_budget_bytes: u64,
    /// Recommended disk budget (bytes) for storing local AI models.
    #[serde(default)]
    pub recommended_disk_budget_bytes: u64,
    /// Maximum safe disk budget (bytes) leaving OS free-space headroom.
    #[serde(default)]
    pub max_disk_budget_bytes: u64,
}

impl HardwareCapability {
    /// Total physical GPU / unified memory pool (unified RAM on Apple Silicon,
    /// discrete VRAM on CUDA/Vulkan/ROCm). Explicit operator overrides on
    /// dedicated machines may slide up to this physical ceiling.
    pub fn physical_pool_bytes(&self) -> u64 {
        if self.gpu_backend != "metal" && self.gpu_backend != "cpu" {
            self.gpu_vram_bytes.unwrap_or(self.total_memory_bytes)
        } else {
            self.total_memory_bytes
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExistingInferenceStatus {
    pub ollama_running: bool,
    pub ollama_version: Option<String>,
    pub ollama_store_found: bool,
    pub lmstudio_store_found: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeBinaryStatus {
    /// `"ready"` (pinned & hash-verified), `"detected_unpinned"` (found on
    /// machine, waiting for user permission to pin), `"not_installed"`, or
    /// `"tampered"` (pinned hash mismatch — fails closed).
    pub status: String,
    pub pinned_path: Option<String>,
    pub pinned_sha256: Option<String>,
    pub detected_path: Option<String>,
    pub downloadable_tag: Option<String>,
    pub downloadable_backend: Option<String>,
    pub downloadable_size_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredLocalModel {
    pub name: String,
    pub path: String,
    pub size_bytes: u64,
    /// `"ollama"`, `"lmstudio"`, or `"local"`
    pub source: String,
    pub quantization: Option<String>,
    pub fits_hardware: bool,
    #[serde(default)]
    pub supports_vision: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<String>,
}

/// True when a GGUF file stem represents a multimodal vision projector
/// (`mmproj-*.gguf`, `*-mmproj.gguf`, etc.) rather than a standalone LLM.
pub fn is_mmproj_filename(stem: &str) -> bool {
    let lower = stem.to_ascii_lowercase();
    lower == "mmproj"
        || lower.starts_with("mmproj-")
        || lower.starts_with("mmproj_")
        || lower.starts_with("mmproj.")
        || lower.contains("-mmproj")
        || lower.contains("_mmproj")
}

/// True when a GGUF file stem represents a speculative Multi-Token Prediction
/// companion draft file (`mtp-Qwen4-*.gguf`, `*-mtp.gguf`, etc.) rather than a
/// standalone chat model.
pub fn is_mtp_draft_filename(stem: &str) -> bool {
    let lower = stem.to_ascii_lowercase();
    lower == "mtp"
        || lower.starts_with("mtp-")
        || lower.starts_with("mtp_")
        || lower.starts_with("mtp.")
        || lower.ends_with("-mtp")
        || lower.ends_with("_mtp")
}

/// Find a verified, non-symlink companion `mmproj*.gguf` projector in the same
/// directory as `model_gguf` (LM Studio / HuggingFace GGUF folder convention).
pub fn find_sibling_mmproj(model_gguf: &Path) -> Option<PathBuf> {
    let dir = model_gguf.parent()?;
    let model_stem = model_gguf
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let entries = fs::read_dir(dir).ok()?;
    let mut candidates: Vec<(usize, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path == model_gguf {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            continue;
        }
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_none_or(|e| !e.eq_ignore_ascii_case("gguf"))
        {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if !is_mmproj_filename(stem) {
            continue;
        }
        if !has_gguf_magic(&path) {
            continue;
        }
        let stem_lower = stem.to_ascii_lowercase();
        let score = if !model_stem.is_empty() && stem_lower.contains(&model_stem) {
            2
        } else {
            1
        };
        candidates.push((score, path));
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    candidates.into_iter().next().map(|(_, path)| path)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemProbe {
    pub hardware: HardwareCapability,
    pub existing_inference: ExistingInferenceStatus,
    pub runtime: RuntimeBinaryStatus,
    pub discovered_models: Vec<DiscoveredLocalModel>,
    pub onboarding_completed: bool,
    pub providing_enabled: bool,
}

/// Select the best pinned upstream `llama.cpp` release asset for this host.
pub fn select_pinned_asset(os: &str, arch: &str, gpu_backend: &str) -> Option<PinnedLlamaAsset> {
    let target_id = match (os, arch, gpu_backend) {
        ("macos", "aarch64", _) => "macos-arm64-metal",
        ("linux", "x86_64", "cuda") => "linux-x86_64-cuda",
        ("linux", "x86_64", "vulkan") => "linux-x86_64-vulkan",
        ("linux", "x86_64", _) => "linux-x86_64-cpu",
        ("linux", "aarch64", _) => "linux-aarch64-cpu",
        ("windows", "x86_64", "vulkan") => "windows-x86_64-vulkan",
        ("windows", "x86_64", "cuda") => "windows-x86_64-cuda",
        _ => return None,
    };
    PINNED_LLAMA_ASSETS
        .iter()
        .copied()
        .find(|a| a.platform_id == target_id)
}

/// Default private directory for LUCID-managed runtime binaries
/// (`~/.local/share/lucidd/runtime` on Linux, `~/Library/Application Support/lucidd/runtime` on macOS).
pub fn default_runtime_dir() -> Result<PathBuf> {
    let base = dirs::data_local_dir()
        .context("could not resolve local data directory for LUCID runtime")?;
    Ok(base.join("lucidd").join("runtime"))
}

/// Compute lowercase hex SHA-256 of a regular file on disk using
/// hardware-accelerated SHA-256 (`ring`) with a bounded 1 MiB read buffer.
pub fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut file = File::open(path)
        .with_context(|| format!("failed to open {} for hashing", path.display()))?;
    let mut hasher = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finish().as_ref()))
}

/// Run a strictly read-only probe of host hardware, existing inference tools
/// (Ollama / LM Studio), local `.gguf` files, and `llama-server` status.
pub async fn probe_system(node_cfg: &NodeConfig) -> SystemProbe {
    let extra_dirs = node_cfg.model_dirs.clone();
    let cfg_clone = node_cfg.clone();

    let ollama_version = probe_local_ollama_version().await;
    let ollama_running = ollama_version.is_some();

    let (hardware, existing_inference, runtime, discovered_models) =
        tokio::task::spawn_blocking(move || {
            let llama_server_for_probe = resolve_llama_server_for_probe(&cfg_clone);
            let hardware = probe_hardware_blocking(llama_server_for_probe.as_deref());
            let (ollama_models, ollama_store_found) =
                scan_ollama_models_readonly(hardware.recommended_max_model_bytes);
            let (lmstudio_models, lmstudio_store_found) =
                scan_lmstudio_models_readonly(hardware.recommended_max_model_bytes);
            let local_models =
                scan_user_model_dirs_readonly(&extra_dirs, hardware.recommended_max_model_bytes);

            let mut discovered = Vec::new();
            let mut seen_paths = HashSet::new();
            for model in ollama_models
                .into_iter()
                .chain(lmstudio_models)
                .chain(local_models)
            {
                if discovered.len() >= MAX_DISCOVERED_MODELS {
                    break;
                }
                if seen_paths.insert(model.path.clone()) {
                    discovered.push(model);
                }
            }
            discovered.sort_by(|a, b| a.name.cmp(&b.name));

            let runtime = inspect_runtime_status(&cfg_clone, &hardware);
            let existing = ExistingInferenceStatus {
                ollama_running,
                ollama_version,
                ollama_store_found,
                lmstudio_store_found,
            };
            (hardware, existing, runtime, discovered)
        })
        .await
        .unwrap_or_else(|_| {
            let hardware = fallback_hardware();
            let runtime = inspect_runtime_status(node_cfg, &hardware);
            (
                hardware,
                ExistingInferenceStatus {
                    ollama_running: false,
                    ollama_version: None,
                    ollama_store_found: false,
                    lmstudio_store_found: false,
                },
                runtime,
                Vec::new(),
            )
        });

    SystemProbe {
        hardware,
        existing_inference,
        runtime,
        discovered_models,
        onboarding_completed: node_cfg.onboarding_completed,
        providing_enabled: node_cfg.providing_enabled,
    }
}

/// Pin an already-installed `llama-server` executable after verifying it is an
/// absolute regular executable file and passes a clean `--version` check.
pub async fn pin_existing_runtime(candidate: &Path) -> Result<(PathBuf, String)> {
    let candidate = candidate.to_path_buf();
    tokio::task::spawn_blocking(move || {
        if !candidate.is_absolute() {
            bail!("runtime binary path must be absolute");
        }
        let canonical = candidate
            .canonicalize()
            .with_context(|| format!("cannot find {}", candidate.display()))?;
        verify_executable_file(&canonical)?;
        verify_llama_server_version(&canonical)?;
        let sha256 = sha256_file_hex(&canonical)?;
        Ok((canonical, sha256))
    })
    .await
    .context("runtime pin task failed")?
}

/// Download the pinned upstream `llama.cpp` archive for this host, verify its
/// exact SHA-256 BEFORE extraction, validate archive paths against traversal
/// and symlink escapes, unpack into `runtime_root/<tag>/`, and return the
/// canonical `llama-server` path and its executable SHA-256.
pub async fn download_and_install_pinned_runtime(
    hardware: &HardwareCapability,
    runtime_root: Option<PathBuf>,
) -> Result<(PathBuf, String, PinnedLlamaAsset)> {
    let asset = select_pinned_asset(&hardware.os, &hardware.arch, &hardware.gpu_backend)
        .ok_or_else(|| {
            anyhow!(
                "no pinned llama-server release available for {}/{} ({})",
                hardware.os,
                hardware.arch,
                hardware.gpu_backend
            )
        })?;

    let root = match runtime_root {
        Some(dir) => dir,
        None => default_runtime_dir()?,
    };
    if let Some(parent) = root.parent() {
        if parent.file_name().and_then(|n| n.to_str()) == Some("lucidd") {
            ensure_private_dir(parent)?;
        }
    }
    ensure_private_dir(&root)?;

    let client = reqwest::Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::limited(5))
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(300))
        .user_agent(format!("lucidd/{}", env!("CARGO_PKG_VERSION")))
        .build()
        .context("failed to build HTTPS client for runtime download")?;

    let main_archive = download_verified_archive(
        &client,
        &asset.download_url(),
        asset.filename,
        asset.sha256,
        &root,
    )
    .await?;
    let aux_archive = match asset.cudart {
        Some(aux) => Some(
            download_verified_archive(
                &client,
                &aux.download_url(),
                aux.filename,
                aux.sha256,
                &root,
            )
            .await?,
        ),
        None => None,
    };

    let dest_dir = root.join(format!("{}-{}", asset.tag, asset.platform_id));
    let main_for_extract = main_archive.clone();
    let dest_for_extract = dest_dir.clone();
    let extract_res = tokio::task::spawn_blocking(move || -> Result<(PathBuf, String)> {
        let res = extract_verified_runtime_archive(&main_for_extract, &dest_for_extract);
        let _ = fs::remove_file(&main_for_extract);
        let binary = res?;
        verify_executable_file(&binary)?;
        let bin_sha = sha256_file_hex(&binary)?;
        Ok((binary, bin_sha))
    })
    .await
    .context("runtime extraction task failed")??;

    if let Some(aux_archive) = aux_archive {
        let dest_for_aux = dest_dir.clone();
        tokio::task::spawn_blocking(move || -> Result<()> {
            let res = extract_verified_aux_archive(&aux_archive, &dest_for_aux);
            let _ = fs::remove_file(&aux_archive);
            res
        })
        .await
        .context("auxiliary runtime extraction task failed")??;
    }

    Ok((extract_res.0, extract_res.1, asset))
}

/// Stream `url` into a private temp file under `root`, enforce the size cap,
/// and verify `expected_sha256` before returning the temp path.
async fn download_verified_archive(
    client: &reqwest::Client,
    url: &str,
    filename: &str,
    expected_sha256: &str,
    root: &Path,
) -> Result<PathBuf> {
    let resp = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("failed to download {filename}"))?;
    if !resp.status().is_success() {
        bail!("download failed for {filename} with HTTP {}", resp.status());
    }
    if let Some(len) = resp.content_length() {
        if len > MAX_RUNTIME_ARCHIVE_BYTES {
            bail!(
                "remote archive {filename} exceeds safety cap ({len} > {MAX_RUNTIME_ARCHIVE_BYTES})"
            );
        }
    }

    let archive_ext = if is_zip_archive(filename) {
        "zip"
    } else {
        "tar.gz"
    };
    let tmp_archive = root.join(format!(
        ".download-{}.{archive_ext}",
        uuid::Uuid::new_v4().simple()
    ));
    let mut file = {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        opts.open(&tmp_archive)?
    };

    let mut hasher = Sha256::new();
    let mut total: u64 = 0;
    let mut stream = resp.bytes_stream();
    let download_res: Result<()> = async {
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("interrupted runtime download")?;
            total = total.saturating_add(chunk.len() as u64);
            if total > MAX_RUNTIME_ARCHIVE_BYTES {
                bail!("runtime archive exceeded maximum allowed size");
            }
            hasher.update(&chunk);
            file.write_all(&chunk)?;
        }
        file.sync_all()?;
        Ok(())
    }
    .await;

    if let Err(err) = download_res {
        let _ = fs::remove_file(&tmp_archive);
        return Err(err);
    }
    drop(file);

    let actual_sha256 = hex::encode(hasher.finalize());
    if actual_sha256 != expected_sha256 {
        let _ = fs::remove_file(&tmp_archive);
        bail!(
            "SHA-256 verification failed for {filename}: expected {expected_sha256}, got {actual_sha256}"
        );
    }
    Ok(tmp_archive)
}

// The same release manifest is embedded by Desktop and the engine. Runtime
// requests never supply an asset, URL, checksum, or destination.
const MANAGED_RUNTIMES: &str =
    include_str!("../../../apps/lucid-desktop/src-tauri/managed-runtimes.json");
const SD_ARCHIVE_CAP: u64 = 128 * 1024 * 1024;
const SD_EXTRACT_CAP: u64 = 256 * 1024 * 1024;
const SD_FILE_CAP: usize = 128;
const SD_RELEASE_ORIGIN: &str = "https://github.com/leejet/stable-diffusion.cpp/releases/download/";

#[derive(Deserialize)]
struct SdManifest {
    schema_version: u32,
    sd_cli: SdRelease,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SdRelease {
    release: String,
    base_url: String,
    artifacts: BTreeMap<String, SdAsset>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SdAsset {
    filename: String,
    sha256: String,
    size_bytes: u64,
    binary: String,
    binary_sha256: String,
    files: BTreeMap<String, SdFile>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SdFile {
    sha256: String,
    size_bytes: u64,
}

fn sd_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}
fn sd_digest(hash: &str) -> bool {
    hash.len() == 64
        && hash
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn validate_sd_asset(asset: &SdAsset) -> Result<()> {
    anyhow::ensure!(
        sd_name(&asset.filename)
            && asset.filename.ends_with(".zip")
            && matches!(asset.binary.as_str(), "sd-cli" | "sd-cli.exe")
            && sd_digest(&asset.sha256)
            && sd_digest(&asset.binary_sha256)
            && (1..=SD_ARCHIVE_CAP).contains(&asset.size_bytes)
            && (1..=SD_FILE_CAP).contains(&asset.files.len())
            && asset
                .files
                .get(&asset.binary)
                .is_some_and(|p| p.sha256 == asset.binary_sha256),
        "Invalid managed image runtime pin"
    );
    let mut total = 0u64;
    for (name, file) in &asset.files {
        anyhow::ensure!(
            sd_name(name)
                && sd_digest(&file.sha256)
                && (1..=SD_EXTRACT_CAP).contains(&file.size_bytes),
            "Invalid managed image runtime member pin"
        );
        total = total
            .checked_add(file.size_bytes)
            .context("Invalid runtime size")?;
    }
    anyhow::ensure!(
        total <= SD_EXTRACT_CAP,
        "Image runtime exceeds extraction cap"
    );
    Ok(())
}

/// Windows pins are retained for archive qualification only until the
/// managed state and extracted members have owner-only ACL verification.
fn sd_runtime_target(os: &str, arch: &str) -> Result<&'static str> {
    match (os, arch) {
        ("macos", "aarch64") => Ok("darwin-arm64"),
        ("linux", "x86_64") => Ok("linux-x64"),
        ("windows", _) => bail!(
            "Managed image runtime is disabled pending Windows owner-private ACL qualification"
        ),
        _ => bail!("No verified managed image runtime for this platform"),
    }
}

fn sd_asset() -> Result<(String, SdAsset)> {
    let target = sd_runtime_target(std::env::consts::OS, std::env::consts::ARCH)?;
    let SdManifest {
        schema_version,
        mut sd_cli,
    } = serde_json::from_str(MANAGED_RUNTIMES)?;
    anyhow::ensure!(
        schema_version == 1
            && sd_name(&sd_cli.release)
            && sd_cli.base_url == format!("{SD_RELEASE_ORIGIN}{}", sd_cli.release),
        "Invalid image runtime release origin"
    );
    let asset = sd_cli
        .artifacts
        .remove(target)
        .context("No managed image runtime pin")?;
    validate_sd_asset(&asset)?;
    anyhow::ensure!(
        asset.binary
            == if cfg!(windows) {
                "sd-cli.exe"
            } else {
                "sd-cli"
            },
        "Invalid image runtime target pin"
    );
    Ok((format!("{}/{}", sd_cli.base_url, asset.filename), asset))
}

pub(crate) fn managed_sd_cli_available() -> Result<()> {
    sd_asset().map(|_| ())
}

fn sd_download_origin(url: &reqwest::Url) -> bool {
    url.scheme() == "https"
        && url.port_or_known_default() == Some(443)
        && url.username().is_empty()
        && url.password().is_none()
        && matches!(
            url.host_str(),
            Some("github.com" | "release-assets.githubusercontent.com")
        )
}

fn sd_private_dir(path: &Path) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        anyhow::ensure!(meta.is_dir(), "Invalid managed runtime directory");
    }
    ensure_private_dir(path)?;
    let meta = fs::symlink_metadata(path)?;
    anyhow::ensure!(meta.is_dir(), "Invalid managed runtime directory");
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        anyhow::ensure!(
            meta.mode() & 0o077 == 0,
            "Managed runtime directory is not private"
        );
    }
    Ok(())
}

fn verify_sd_private_dir(path: &Path) -> Result<fs::Metadata> {
    let meta = fs::symlink_metadata(path)?;
    anyhow::ensure!(meta.is_dir(), "Invalid managed image runtime directory");
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        anyhow::ensure!(
            meta.mode() & 0o077 == 0,
            "Managed image runtime directory is not private"
        );
    }
    Ok(meta)
}

fn open_verified_sd_member(path: &Path, pin: &SdFile) -> Result<File> {
    let meta = fs::symlink_metadata(path)?;
    anyhow::ensure!(
        meta.is_file() && meta.len() == pin.size_bytes,
        "Invalid image runtime file"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        anyhow::ensure!(
            meta.nlink() == 1
                && meta.mode() & 0o077 == 0
                && meta.uid()
                    == fs::symlink_metadata(path.parent().context("Missing runtime parent")?)?
                        .uid(),
            "Invalid image runtime file permissions"
        );
    }
    let mut file = File::open(path)?;
    let opened = file.metadata()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        anyhow::ensure!(
            opened.dev() == meta.dev() && opened.ino() == meta.ino(),
            "Image runtime file changed"
        );
    }
    anyhow::ensure!(
        opened.is_file() && opened.len() == pin.size_bytes,
        "Image runtime file changed"
    );
    let mut reader = Read::by_ref(&mut file).take(pin.size_bytes + 1);
    let mut hasher = Sha256::new();
    let size = std::io::copy(&mut reader, &mut hasher)?;
    anyhow::ensure!(
        size == pin.size_bytes && hex::encode(hasher.finalize()) == pin.sha256,
        "Image runtime file digest mismatch"
    );
    file.rewind()?;
    Ok(file)
}

fn verify_sd_distribution(dir: &Path, asset: &SdAsset) -> Result<()> {
    verify_sd_private_dir(dir)?;
    // Reject unexpected sibling libraries as well as changed expected files.
    let mut count = 0;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let pin = name
            .to_str()
            .and_then(|name| asset.files.get(name))
            .context("Unexpected managed image runtime member")?;
        open_verified_sd_member(&entry.path(), pin)?;
        count += 1;
    }
    anyhow::ensure!(
        count == asset.files.len(),
        "Incomplete managed image runtime"
    );
    verify_executable_file(&dir.join(&asset.binary))?;
    Ok(())
}

pub(crate) fn verify_managed_sd_cli(state: &Path, binary: &Path, sha256: &str) -> Result<()> {
    let (_, asset) = sd_asset()?;
    let root = state.join("lumen-runtime");
    verify_sd_private_dir(state)?;
    verify_sd_private_dir(&root)?;
    let dir = binary
        .parent()
        .context("Invalid managed image runtime path")?;
    anyhow::ensure!(
        dir.parent() == Some(root.canonicalize()?.as_path())
            && dir
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("runtime-"))
            && binary.file_name().and_then(|n| n.to_str()) == Some(asset.binary.as_str())
            && sha256 == asset.binary_sha256,
        "Managed image runtime does not match compiled pin"
    );
    verify_sd_distribution(dir, &asset)
}

fn extract_sd_archive(archive: &Path, stage: &Path, asset: &SdAsset) -> Result<()> {
    validate_sd_asset(asset)?;
    verify_sd_private_dir(stage)?;
    let verified_archive = open_verified_sd_member(
        archive,
        &SdFile {
            sha256: asset.sha256.clone(),
            size_bytes: asset.size_bytes,
        },
    )?;
    let mut zip = zip::ZipArchive::new(verified_archive)?;
    zip.validate_header_consistency()?;
    anyhow::ensure!(
        zip.len() <= SD_FILE_CAP,
        "Too many image runtime archive members"
    );
    let mut seen = HashSet::new();
    for index in 0..zip.len() {
        let mut entry = zip.by_index(index)?;
        let name = entry.name()?.into_owned();
        anyhow::ensure!(
            sd_name(&name)
                && entry.is_file()
                && !entry.is_symlink()
                && !entry.encrypted()
                && seen.insert(name.clone()),
            "Invalid image runtime archive member"
        );
        // No server executable or scripts are installed. All extracted bytes
        // (including DLLs, dylibs and licenses) have their own compiled pins.
        let Some(pin) = asset.files.get(&name) else {
            continue;
        };
        anyhow::ensure!(
            entry.size() == pin.size_bytes,
            "Invalid image runtime member size"
        );
        let path = stage.join(&name);
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(if name == asset.binary { 0o700 } else { 0o600 });
        }
        let mut output = options.open(&path)?;
        let size = std::io::copy(&mut entry.by_ref().take(pin.size_bytes + 1), &mut output)?;
        anyhow::ensure!(
            size == pin.size_bytes,
            "Image runtime member exceeded expected size"
        );
        output.sync_all()?;
        drop(output);
        open_verified_sd_member(&path, pin)?;
    }
    verify_sd_distribution(stage, asset)
}

/// Flush directory entries for the verified generation, runtime root and
/// state directory. Directory fsync is used on Unix; Windows managed
/// installation remains disabled pending its own filesystem qualification.
pub(crate) fn sync_managed_sd_cli_directories(_stage: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        let root = _stage.parent().context("Missing managed runtime root")?;
        let state = root.parent().context("Missing managed runtime state")?;
        for directory in [_stage, root, state] {
            File::open(directory)?.sync_all()?;
        }
    }
    Ok(())
}

/// The caller owns the staged directory until its private config pointer
/// is atomically committed. Dropping it on any error rolls back installation.
pub(crate) async fn stage_managed_sd_cli(
    state: &Path,
    tor_active: bool,
) -> Result<(tempfile::TempDir, PathBuf, String)> {
    anyhow::ensure!(
        !tor_active,
        "Image runtime downloads are disabled in Tor mode"
    );
    let (url, asset) = sd_asset()?;
    anyhow::ensure!(
        sd_download_origin(&reqwest::Url::parse(&url)?),
        "Invalid image runtime download origin"
    );
    sd_private_dir(state)?;
    let root = state.join("lumen-runtime");
    sd_private_dir(&root)?;
    let root = root.canonicalize()?;
    let download = tempfile::NamedTempFile::new_in(&root)?;
    let client = reqwest::Client::builder()
        .https_only(true)
        .no_proxy()
        .redirect(reqwest::redirect::Policy::custom(|attempt| {
            if attempt.previous().len() >= 4 || !sd_download_origin(attempt.url()) {
                attempt.error("Blocked image runtime redirect")
            } else {
                attempt.follow()
            }
        }))
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(180))
        .user_agent("LUCID-managed-runtime")
        .build()?;
    let response = client.get(url).send().await?.error_for_status()?;
    anyhow::ensure!(
        response
            .content_length()
            .is_none_or(|len| len == asset.size_bytes),
        "Unexpected image runtime archive size"
    );
    let mut output = tokio::fs::File::from_std(download.reopen()?);
    let mut stream = response.bytes_stream();
    let mut total = 0u64;
    let mut hasher = Sha256::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        total = total
            .checked_add(chunk.len() as u64)
            .context("Invalid archive size")?;
        anyhow::ensure!(
            total <= asset.size_bytes && total <= SD_ARCHIVE_CAP,
            "Image runtime archive exceeded cap"
        );
        hasher.update(&chunk);
        tokio::io::AsyncWriteExt::write_all(&mut output, &chunk).await?;
    }
    anyhow::ensure!(
        total == asset.size_bytes && hex::encode(hasher.finalize()) == asset.sha256,
        "Image runtime archive digest mismatch"
    );
    output.sync_all().await?;
    drop(output);
    tokio::task::spawn_blocking(move || {
        let stage = lumend::worker::private_tempdir_in(&root, "runtime-")?;
        extract_sd_archive(download.path(), stage.path(), &asset)?;
        sync_managed_sd_cli_directories(stage.path())?;
        let binary = stage.path().join(&asset.binary);
        Ok((stage, binary, asset.binary_sha256))
    })
    .await?
}

#[cfg(windows)]
fn hide_windows_console(cmd: &mut std::process::Command) -> &mut std::process::Command {
    use std::os::windows::process::CommandExt;
    cmd.creation_flags(0x0800_0000) // CREATE_NO_WINDOW
}

#[cfg(not(windows))]
fn hide_windows_console(cmd: &mut std::process::Command) -> &mut std::process::Command {
    cmd
}

/// Clear the environment of a helper process (`tar`, `llama-server --version`)
/// and give it only a fixed system `PATH`. On Windows the child also keeps
/// `SystemRoot`/`WINDIR`, which Winsock and the C runtime need to start.
fn apply_minimal_tool_env(cmd: &mut std::process::Command) -> &mut std::process::Command {
    cmd.env_clear();
    #[cfg(windows)]
    {
        let root = windows_system_root();
        let root_text = root.to_string_lossy().trim_end_matches('\\').to_string();
        cmd.env("SystemRoot", &root_text)
            .env("WINDIR", &root_text)
            .env("PATH", format!("{root_text}\\System32;{root_text}"));
    }
    #[cfg(not(windows))]
    {
        cmd.env("PATH", "/usr/bin:/bin");
    }
    cmd
}

/// Validate every entry in a `.tar.gz` (or, on Windows, `.zip`) before
/// unpacking (rejecting `..`, leading `/`, or non-regular/non-dir/non-internal
/// entries), unpack into a private staging directory, atomically move into
/// `dest_dir`, and locate `llama-server`.
fn extract_verified_runtime_archive(archive: &Path, dest_dir: &Path) -> Result<PathBuf> {
    let tar_bin = find_system_tar()?;
    let is_zip = archive
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(is_zip_archive);
    // Windows `tar.exe` (bsdtar) reads `.zip`; it must not be told `-z`.
    let (list_flag, extract_flag) = if is_zip {
        ("-tf", "-xf")
    } else {
        ("-tzf", "-xzf")
    };

    // 1. Inspect archive table of contents BEFORE extracting a single byte.
    let mut list_cmd = std::process::Command::new(&tar_bin);
    hide_windows_console(&mut list_cmd);
    apply_minimal_tool_env(&mut list_cmd);
    let list_out = list_cmd
        .arg(list_flag)
        .arg(archive)
        .stdin(Stdio::null())
        .output()
        .context("failed to list runtime archive entries")?;
    if !list_out.status.success() {
        bail!("failed to inspect runtime archive");
    }
    let listing = String::from_utf8_lossy(&list_out.stdout);
    let mut entry_count = 0usize;
    for raw_line in listing.lines() {
        let entry = raw_line.trim();
        if entry.is_empty() {
            continue;
        }
        entry_count += 1;
        if entry_count > 1024 {
            bail!("runtime archive contains too many entries");
        }
        validate_archive_entry_path(entry)?;
    }

    // 2. Unpack into a private sibling staging directory.
    let parent = dest_dir
        .parent()
        .context("runtime destination has no parent")?;
    let stage = parent.join(format!(".stage-{}", uuid::Uuid::new_v4().simple()));
    ensure_private_dir(&stage)?;

    let mut extract_cmd = std::process::Command::new(&tar_bin);
    hide_windows_console(&mut extract_cmd);
    apply_minimal_tool_env(&mut extract_cmd);
    let extract_status = extract_cmd
        .arg(extract_flag)
        .arg(archive)
        .arg("-C")
        .arg(&stage)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .status()
        .context("failed to extract runtime archive")?;

    if !extract_status.success() {
        let _ = fs::remove_dir_all(&stage);
        bail!("tar extraction failed with status {extract_status}");
    }

    // 3. Reject any extracted symlink pointing outside the staging root.
    if let Err(err) = ensure_no_escaping_symlinks(&stage, &stage) {
        let _ = fs::remove_dir_all(&stage);
        return Err(err);
    }

    // 4. Atomically swap into place.
    if dest_dir.exists() {
        fs::remove_dir_all(dest_dir)
            .with_context(|| format!("failed to replace {}", dest_dir.display()))?;
    }
    fs::rename(&stage, dest_dir)
        .with_context(|| format!("failed to finalize runtime dir {}", dest_dir.display()))?;

    // 5. Locate `llama-server` executable inside `dest_dir`.
    let binary = find_file_named(dest_dir, &llama_server_exe_name(), 4)
        .ok_or_else(|| anyhow!("extracted archive did not contain llama-server"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755))?;
    }
    binary
        .canonicalize()
        .context("failed to canonicalize extracted llama-server")
}

/// Validate a companion (CUDA runtime) archive, unpack it into a private
/// staging directory, verify no symlink escapes, then merge its files into an
/// already-extracted runtime directory without removing the primary files.
fn extract_verified_aux_archive(archive: &Path, dest_dir: &Path) -> Result<()> {
    let tar_bin = find_system_tar()?;
    let is_zip = archive
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(is_zip_archive);
    let (list_flag, extract_flag) = if is_zip {
        ("-tf", "-xf")
    } else {
        ("-tzf", "-xzf")
    };

    let mut list_cmd = std::process::Command::new(&tar_bin);
    hide_windows_console(&mut list_cmd);
    apply_minimal_tool_env(&mut list_cmd);
    let list_out = list_cmd
        .arg(list_flag)
        .arg(archive)
        .stdin(Stdio::null())
        .output()
        .context("failed to list auxiliary runtime archive entries")?;
    if !list_out.status.success() {
        bail!("failed to inspect auxiliary runtime archive");
    }
    let listing = String::from_utf8_lossy(&list_out.stdout);
    let mut entry_count = 0usize;
    for raw_line in listing.lines() {
        let entry = raw_line.trim();
        if entry.is_empty() {
            continue;
        }
        entry_count += 1;
        if entry_count > 1024 {
            bail!("auxiliary runtime archive contains too many entries");
        }
        validate_archive_entry_path(entry)?;
    }

    let parent = dest_dir
        .parent()
        .context("runtime destination has no parent")?;
    let stage = parent.join(format!(".aux-stage-{}", uuid::Uuid::new_v4().simple()));
    ensure_private_dir(&stage)?;

    let mut extract_cmd = std::process::Command::new(&tar_bin);
    hide_windows_console(&mut extract_cmd);
    apply_minimal_tool_env(&mut extract_cmd);
    let extract_status = extract_cmd
        .arg(extract_flag)
        .arg(archive)
        .arg("-C")
        .arg(&stage)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .status()
        .context("failed to extract auxiliary runtime archive")?;
    if !extract_status.success() {
        let _ = fs::remove_dir_all(&stage);
        bail!("tar extraction failed with status {extract_status}");
    }

    if let Err(err) = ensure_no_escaping_symlinks(&stage, &stage) {
        let _ = fs::remove_dir_all(&stage);
        return Err(err);
    }
    let merge_res = merge_dir_contents(&stage, dest_dir);
    let _ = fs::remove_dir_all(&stage);
    merge_res
}

/// Recursively move every file from `src` into `dst`, creating directories
/// as needed and replacing same-named files.
fn merge_dir_contents(src: &Path, dst: &Path) -> Result<()> {
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        let meta = fs::symlink_metadata(&from)?;
        if meta.is_dir() {
            fs::create_dir_all(&to)?;
            merge_dir_contents(&from, &to)?;
        } else {
            if to.exists() {
                fs::remove_file(&to)?;
            }
            fs::rename(&from, &to)
                .with_context(|| format!("failed to move {} into place", to.display()))?;
        }
    }
    Ok(())
}

fn validate_archive_entry_path(entry: &str) -> Result<()> {
    if entry.starts_with('/') || entry.starts_with('\\') {
        bail!("archive entry has absolute path: {entry}");
    }
    let path = Path::new(entry);
    for comp in path.components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            bail!("archive entry attempts path traversal: {entry}");
        }
    }
    Ok(())
}

fn ensure_no_escaping_symlinks(root: &Path, current: &Path) -> Result<()> {
    let canonical_root = root.canonicalize()?;
    for entry in fs::read_dir(current)? {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            let resolved = path
                .canonicalize()
                .with_context(|| format!("dangling symlink in archive: {}", path.display()))?;
            if !resolved.starts_with(&canonical_root) {
                bail!("archive symlink escapes staging root: {}", path.display());
            }
        } else if meta.is_dir() {
            ensure_no_escaping_symlinks(root, &path)?;
        }
    }
    Ok(())
}

fn find_system_tar() -> Result<PathBuf> {
    #[cfg(windows)]
    {
        // Windows 10 1803+ and Windows 11 ship bsdtar, which also reads `.zip`.
        let sys_tar = windows_system_root().join("System32").join("tar.exe");
        if sys_tar.is_file() {
            return Ok(sys_tar);
        }
        bail!("system tar.exe not found at {}", sys_tar.display())
    }
    #[cfg(not(windows))]
    {
        for candidate in ["/usr/bin/tar", "/bin/tar"] {
            let p = Path::new(candidate);
            if p.is_file() {
                return Ok(p.to_path_buf());
            }
        }
        bail!("system tar binary not found at /usr/bin/tar or /bin/tar")
    }
}

fn find_file_named(dir: &Path, name: &str, max_depth: usize) -> Option<PathBuf> {
    if max_depth == 0 {
        return None;
    }
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_file() && path.file_name().and_then(|s| s.to_str()) == Some(name) {
            return Some(path);
        }
        if meta.is_dir() {
            if let Some(found) = find_file_named(&path, name, max_depth - 1) {
                return Some(found);
            }
        }
    }
    None
}

/// True when `pinned` lives inside LUCID's managed `runtime/` directory under
/// an older release tag than [`PINNED_LLAMA_CPP_TAG`]. User-supplied custom
/// binaries outside `default_runtime_dir()` always return `false`.
fn is_outdated_managed_runtime(pinned: &Path, rt_dir: &Path) -> bool {
    let Ok(rel) = pinned.strip_prefix(rt_dir) else {
        return false;
    };
    let Some(first) = rel.components().next().and_then(|c| c.as_os_str().to_str()) else {
        return false;
    };
    let expected_prefix = format!("{PINNED_LLAMA_CPP_TAG}-");
    first.starts_with('b') && !first.starts_with(&expected_prefix)
}

fn inspect_runtime_status(
    node_cfg: &NodeConfig,
    hardware: &HardwareCapability,
) -> RuntimeBinaryStatus {
    let downloadable = select_pinned_asset(&hardware.os, &hardware.arch, &hardware.gpu_backend);

    if let Some(pinned) = &node_cfg.llama_server_binary {
        let verified = match (
            verify_executable_file(pinned),
            &node_cfg.llama_server_sha256,
        ) {
            (Ok(()), Some(expected)) => match sha256_file_hex(pinned) {
                Ok(actual) if actual.eq_ignore_ascii_case(expected) => {
                    if downloadable.is_some()
                        && default_runtime_dir()
                            .ok()
                            .is_some_and(|rt_dir| is_outdated_managed_runtime(pinned, &rt_dir))
                    {
                        "update_available"
                    } else {
                        "ready"
                    }
                }
                Ok(_) => "tampered",
                Err(_) => "not_installed",
            },
            (Ok(()), None) => "ready",
            (Err(_), _) => "not_installed",
        };
        return RuntimeBinaryStatus {
            status: verified.to_string(),
            pinned_path: Some(pinned.display().to_string()),
            pinned_sha256: node_cfg.llama_server_sha256.clone(),
            detected_path: None,
            downloadable_tag: downloadable.map(|a| a.tag.to_string()),
            downloadable_backend: downloadable.map(|a| a.backend.to_string()),
            downloadable_size_bytes: downloadable.map(|a| a.size_bytes),
        };
    }

    let detected = detect_existing_llama_server();
    RuntimeBinaryStatus {
        status: if detected.is_some() {
            "detected_unpinned".to_string()
        } else {
            "not_installed".to_string()
        },
        pinned_path: None,
        pinned_sha256: None,
        detected_path: detected.map(|p| p.display().to_string()),
        downloadable_tag: downloadable.map(|a| a.tag.to_string()),
        downloadable_backend: downloadable.map(|a| a.backend.to_string()),
        downloadable_size_bytes: downloadable.map(|a| a.size_bytes),
    }
}

/// Locate an already-installed pinned `b12994` `llama-server` executable inside
/// LUCID's own private runtime directory so zero-CLI helper/cluster mode works
/// automatically even before `llama_server_binary` is manually written to `node.toml`.
pub fn find_installed_pinned_llama_server() -> Option<PathBuf> {
    let rt_dir = default_runtime_dir().ok()?;
    find_installed_pinned_llama_server_in(&rt_dir)
}

/// Locate an already-installed pinned `b12994` `llama-server` executable inside
/// an explicit runtime directory.
pub fn find_installed_pinned_llama_server_in(rt_dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(rt_dir).ok()?;
    let tag_prefix = format!("{PINNED_LLAMA_CPP_TAG}-");
    let exe_name = llama_server_exe_name();
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|name| name.starts_with(&tag_prefix))
        })
        .collect();
    dirs.sort();
    for dir in dirs {
        if let Some(found) = find_file_named(&dir, &exe_name, 3) {
            if let Ok(canon) = found.canonicalize() {
                if verify_executable_file(&canon).is_ok() {
                    return Some(canon);
                }
            }
        }
    }
    None
}

fn detect_existing_llama_server() -> Option<PathBuf> {
    if let Some(pinned) = find_installed_pinned_llama_server() {
        return Some(pinned);
    }
    let mut candidates = Vec::new();
    if let Ok(rt_dir) = default_runtime_dir() {
        if let Some(found) = find_file_named(&rt_dir, &llama_server_exe_name(), 3) {
            candidates.push(found);
        }
    }
    for fixed in [
        "/opt/homebrew/bin/llama-server",
        "/usr/local/bin/llama-server",
        "/usr/bin/llama-server",
    ] {
        candidates.push(PathBuf::from(fixed));
    }
    for path in candidates {
        if let Ok(canon) = path.canonicalize() {
            if verify_executable_file(&canon).is_ok() {
                return Some(canon);
            }
        }
    }
    None
}

fn verify_executable_file(path: &Path) -> Result<()> {
    let meta = fs::metadata(path)
        .with_context(|| format!("cannot inspect executable {}", path.display()))?;
    if !meta.is_file() {
        bail!("{} is not a regular file", path.display());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            bail!("{} is not executable", path.display());
        }
    }
    Ok(())
}

fn verify_llama_server_version(path: &Path) -> Result<()> {
    let mut cmd = std::process::Command::new(path);
    hide_windows_console(&mut cmd);
    apply_minimal_tool_env(&mut cmd);
    let output = cmd
        .arg("--version")
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("failed to run {} --version", path.display()))?;
    if !output.status.success() {
        bail!(
            "{} --version exited with status {}",
            path.display(),
            output.status
        );
    }
    Ok(())
}

async fn probe_local_ollama_version() -> Option<String> {
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_millis(400))
        .build()
        .ok()?;
    let resp = client
        .get("http://127.0.0.1:11434/api/version")
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let body: serde_json::Value = resp.json().await.ok()?;
    body.get("version")
        .and_then(|v| v.as_str())
        .map(str::to_owned)
}

const GIB: u64 = 1024 * 1024 * 1024;
const MIN_UNIFIED_CONTRIBUTE_BYTES: u64 = 12 * GIB;
const MIN_VRAM_CONTRIBUTE_BYTES: u64 = 6 * GIB;
const MIN_OS_DISK_RESERVE_BYTES: u64 = 20 * GIB;
const DEFAULT_RECOMMENDED_DISK_BYTES: u64 = 100 * GIB;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContributionProfile {
    pub can_contribute: bool,
    pub contribute_reason: Option<String>,
    pub recommended_memory_budget_bytes: u64,
    pub max_memory_budget_bytes: u64,
    pub recommended_disk_budget_bytes: u64,
    pub max_disk_budget_bytes: u64,
}

fn round_down_gib(bytes: u64) -> u64 {
    (bytes / GIB) * GIB
}

/// Pure threshold evaluator deciding whether this machine can usefully host or
/// shard AI models (vs. defaulting cleanly to Client Mode) and computing safe
/// onboarding slider defaults & ceilings.
pub fn evaluate_contribution_profile(
    gpu_backend: &str,
    total_memory_bytes: u64,
    gpu_vram_bytes: Option<u64>,
    free_disk_bytes: u64,
) -> ContributionProfile {
    let disk_reserve = MIN_OS_DISK_RESERVE_BYTES.max(free_disk_bytes / 10);
    let max_disk_budget_bytes = round_down_gib(free_disk_bytes.saturating_sub(disk_reserve));

    let (can_contribute, recommended_mem, max_mem) = match gpu_backend {
        "metal" if total_memory_bytes >= MIN_UNIFIED_CONTRIBUTE_BYTES => {
            let max_m = round_down_gib((total_memory_bytes as f64 * 0.75) as u64).max(GIB);
            let rec_m = round_down_gib((total_memory_bytes as f64 * 0.50) as u64).clamp(GIB, max_m);
            (true, rec_m, max_m)
        }
        "cuda" | "vulkan" | "rocm" => match gpu_vram_bytes {
            Some(vram) if vram >= MIN_VRAM_CONTRIBUTE_BYTES => {
                let max_m = round_down_gib((vram as f64 * 0.90) as u64).max(GIB);
                let rec_m = round_down_gib((vram as f64 * 0.75) as u64).clamp(GIB, max_m);
                (true, rec_m, max_m)
            }
            _ => (false, 0, 0),
        },
        _ => (false, 0, 0),
    };

    let contribute_reason = if can_contribute {
        None
    } else {
        Some(
            "This computer doesn't have enough graphics memory to host AI models smoothly — so LUCID won't slow it down by asking it to share."
                .to_string(),
        )
    };

    let recommended_disk_budget_bytes = if can_contribute {
        max_disk_budget_bytes.min(DEFAULT_RECOMMENDED_DISK_BYTES)
    } else {
        0
    };

    ContributionProfile {
        can_contribute,
        contribute_reason,
        recommended_memory_budget_bytes: recommended_mem,
        max_memory_budget_bytes: max_mem,
        recommended_disk_budget_bytes,
        max_disk_budget_bytes,
    }
}

fn detect_device_name_blocking(os: &str) -> String {
    if os == "macos" {
        if let Ok(out) = std::process::Command::new("/usr/sbin/scutil")
            .env_clear()
            .args(["--get", "ComputerName"])
            .stdin(Stdio::null())
            .output()
        {
            if out.status.success() {
                if let Some(name) =
                    crate::node_config::sanitize_device_name(&String::from_utf8_lossy(&out.stdout))
                {
                    return name;
                }
            }
        }
    }
    if let Some(host) = System::host_name() {
        let trimmed = host.strip_suffix(".local").unwrap_or(&host);
        if let Some(clean) = crate::node_config::sanitize_device_name(trimmed) {
            return clean;
        }
    }
    "This Device".to_string()
}

static STORAGE_PROBE_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Configure the directory whose underlying filesystem volume is measured for
/// `HardwareCapability.free_disk_bytes` and disk slider ceilings.
pub fn set_storage_probe_dir(dir: PathBuf) {
    let _ = STORAGE_PROBE_DIR.set(dir);
}

fn detect_free_disk_bytes_for_path(target: &Path) -> u64 {
    let probe_path = target
        .canonicalize()
        .ok()
        .or_else(|| target.parent().and_then(|p| p.canonicalize().ok()))
        .unwrap_or_else(|| target.to_path_buf());
    let disks = sysinfo::Disks::new_with_refreshed_list();
    disks
        .list()
        .iter()
        .filter(|disk| probe_path.starts_with(disk.mount_point()))
        .max_by_key(|disk| disk.mount_point().as_os_str().len())
        .or_else(|| disks.list().first())
        .map(|disk| disk.available_space())
        .unwrap_or(0)
}

fn detect_free_disk_bytes_blocking() -> u64 {
    let target = STORAGE_PROBE_DIR
        .get()
        .cloned()
        .or_else(dirs::data_local_dir)
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("/"));
    detect_free_disk_bytes_for_path(&target)
}

fn probe_hardware_blocking(llama_server: Option<&Path>) -> HardwareCapability {
    let mut sys = System::new();
    sys.refresh_memory();
    sys.refresh_cpu_list(sysinfo::CpuRefreshKind::new());

    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let cpu_cores = sys.cpus().len().max(1);
    let total_memory_bytes = sys.total_memory();
    let available_memory_bytes = sys.available_memory();

    let (gpu_backend, gpu_name, gpu_vram_bytes, gpu_count) =
        detect_gpu_blocking(&os, &arch, llama_server);
    let device_name = detect_device_name_blocking(&os);
    let free_disk_bytes = detect_free_disk_bytes_blocking();
    let profile = evaluate_contribution_profile(
        &gpu_backend,
        total_memory_bytes,
        gpu_vram_bytes,
        free_disk_bytes,
    );

    let recommended_max_model_bytes = match gpu_backend.as_str() {
        "metal" => (total_memory_bytes as f64 * 0.65) as u64,
        "cuda" | "vulkan" => gpu_vram_bytes
            .map(|v| (v as f64 * 0.80) as u64)
            .unwrap_or_else(|| (total_memory_bytes as f64 * 0.50) as u64),
        _ => (total_memory_bytes as f64 * 0.50) as u64,
    };

    let ram_gb = total_memory_bytes / (1024 * 1024 * 1024);
    let summary = match (&gpu_backend[..], &gpu_name, gpu_vram_bytes) {
        ("metal", Some(name), _) => format!("{name} · {ram_gb} GB unified memory (Metal)"),
        ("metal", None, _) => format!("Apple Silicon · {ram_gb} GB unified memory (Metal)"),
        ("cuda", Some(name), Some(vram)) => {
            let vram_gb = vram / (1024 * 1024 * 1024);
            format!("{name} ({vram_gb} GB VRAM) · {ram_gb} GB RAM (CUDA)")
        }
        ("cuda", Some(name), None) => format!("{name} · {ram_gb} GB RAM (CUDA)"),
        ("vulkan", Some(name), Some(vram)) => {
            let vram_gb = vram / (1024 * 1024 * 1024);
            format!("{name} ({vram_gb} GB VRAM) · {ram_gb} GB RAM (Vulkan)")
        }
        ("vulkan", Some(name), None) => format!("{name} · {ram_gb} GB RAM (Vulkan)"),
        _ => format!("{cpu_cores}-core CPU · {ram_gb} GB RAM"),
    };

    HardwareCapability {
        os,
        arch,
        cpu_cores,
        total_memory_bytes,
        available_memory_bytes,
        gpu_backend,
        gpu_name,
        gpu_vram_bytes,
        gpu_count,
        recommended_max_model_bytes,
        summary,
        device_name,
        free_disk_bytes,
        can_contribute: profile.can_contribute,
        contribute_reason: profile.contribute_reason,
        recommended_memory_budget_bytes: profile.recommended_memory_budget_bytes,
        max_memory_budget_bytes: profile.max_memory_budget_bytes,
        recommended_disk_budget_bytes: profile.recommended_disk_budget_bytes,
        max_disk_budget_bytes: profile.max_disk_budget_bytes,
    }
}

fn fallback_hardware() -> HardwareCapability {
    let profile = evaluate_contribution_profile("cpu", 0, None, 0);
    HardwareCapability {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_cores: 1,
        total_memory_bytes: 0,
        available_memory_bytes: 0,
        gpu_backend: "cpu".to_string(),
        gpu_name: None,
        gpu_vram_bytes: None,
        gpu_count: 0,
        recommended_max_model_bytes: 0,
        summary: "Unknown hardware".to_string(),
        device_name: "This Device".to_string(),
        free_disk_bytes: 0,
        can_contribute: profile.can_contribute,
        contribute_reason: profile.contribute_reason,
        recommended_memory_budget_bytes: profile.recommended_memory_budget_bytes,
        max_memory_budget_bytes: profile.max_memory_budget_bytes,
        recommended_disk_budget_bytes: profile.recommended_disk_budget_bytes,
        max_disk_budget_bytes: profile.max_disk_budget_bytes,
    }
}

/// Locate the `llama-server` LUCID already manages, for probing the devices
/// llama.cpp will actually use. Prefers the operator-configured binary, then
/// LUCID's own pinned runtime directory.
fn resolve_llama_server_for_probe(cfg: &NodeConfig) -> Option<PathBuf> {
    if let Some(path) = cfg.llama_server_binary.as_deref() {
        if path.is_file() && path.is_absolute() {
            return Some(path.to_path_buf());
        }
    }
    find_installed_pinned_llama_server()
}

/// One device from `llama-server --list-devices`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaDevice {
    /// ggml backend name as printed, e.g. `Vulkan` or `CUDA`.
    pub backend: String,
    /// Device index within the backend (`Vulkan0` -> `0`).
    pub index: u32,
    pub name: String,
    /// Total device memory in MiB when the listing reports it.
    pub total_mib: Option<u64>,
}

/// Cache for `--list-devices`: probing spawns a process, so run it once per
/// start and again only when the managed binary changes on disk.
struct CachedLlamaDevices {
    path: PathBuf,
    len: u64,
    modified: Option<std::time::SystemTime>,
    devices: Vec<LlamaDevice>,
}

static LLAMA_DEVICE_CACHE: std::sync::Mutex<Option<CachedLlamaDevices>> =
    std::sync::Mutex::new(None);

/// True for backend labels that name a GPU llama.cpp can run on.
fn is_gpu_backend(backend: &str) -> bool {
    ["vulkan", "cuda", "metal", "sycl", "hip", "rocm"]
        .iter()
        .any(|name| backend.eq_ignore_ascii_case(name))
}

/// Split `Vulkan0` / `CUDA12` into `("Vulkan", 0)` / `("CUDA", 12)`.
fn parse_device_label(label: &str) -> Option<(String, u32)> {
    let digits_start = label
        .char_indices()
        .rev()
        .take_while(|(_, c)| c.is_ascii_digit())
        .last()
        .map(|(i, _)| i)?;
    let (backend, digits) = label.split_at(digits_start);
    if backend.is_empty() || digits.is_empty() {
        return None;
    }
    Some((backend.to_string(), digits.parse().ok()?))
}

/// Parse `llama-server --list-devices` output. Device lines look like
/// `  Vulkan0: NVIDIA GeForce RTX 5070 Ti (16303 MiB, 15800 MiB free)`;
/// header and blank lines are ignored.
fn parse_llama_list_devices(output: &str) -> Vec<LlamaDevice> {
    let mut devices = Vec::new();
    for line in output.lines() {
        let line = line.trim();
        let Some((label, rest)) = line.split_once(':') else {
            continue;
        };
        let Some((backend, index)) = parse_device_label(label.trim()) else {
            continue;
        };
        let rest = rest.trim();
        let (name, total_mib) = match rest.rsplit_once(" (") {
            Some((name, meta)) => {
                let total = meta
                    .split([' ', ','])
                    .find_map(|token| token.parse::<u64>().ok());
                (name.trim(), total)
            }
            None => (rest, None),
        };
        if name.is_empty() {
            continue;
        }
        devices.push(LlamaDevice {
            backend,
            index,
            name: name.to_string(),
            total_mib,
        });
    }
    devices
}

/// Run `<llama-server> --list-devices` with a fixed minimal environment.
fn query_llama_devices(binary: &Path) -> Option<Vec<LlamaDevice>> {
    let mut cmd = std::process::Command::new(binary);
    hide_windows_console(&mut cmd);
    apply_minimal_tool_env(&mut cmd);
    let out = cmd
        .arg("--list-devices")
        .stdin(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .ok()?;
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    // Some ggml builds print the device list to stderr.
    text.push('\n');
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    let devices = parse_llama_list_devices(&text);
    if devices.is_empty() {
        None
    } else {
        Some(devices)
    }
}

/// `--list-devices` for `binary`, cached until the binary changes on disk.
pub fn llama_list_devices_cached(binary: &Path) -> Option<Vec<LlamaDevice>> {
    let meta = fs::metadata(binary).ok()?;
    let len = meta.len();
    let modified = meta.modified().ok();
    if let Ok(cache) = LLAMA_DEVICE_CACHE.lock() {
        if let Some(cached) = cache.as_ref() {
            if cached.path == binary && cached.len == len && cached.modified == modified {
                return Some(cached.devices.clone());
            }
        }
    }
    let devices = query_llama_devices(binary)?;
    if let Ok(mut cache) = LLAMA_DEVICE_CACHE.lock() {
        *cache = Some(CachedLlamaDevices {
            path: binary.to_path_buf(),
            len,
            modified,
            devices: devices.clone(),
        });
    }
    Some(devices)
}

/// A discrete GPU beats an integrated one when VRAM is close; Intel UHD/Iris
/// and AMD APU graphics are integrated even when the listing shows a shared
/// memory heap.
fn is_discrete_gpu(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower.contains("intel") {
        return lower.contains("arc");
    }
    if lower.contains("nvidia") || lower.contains("geforce") {
        return true;
    }
    if lower.contains("amd") || lower.contains("radeon") {
        // Radeon RX / Pro W / FirePro are discrete; "Radeon(TM) Graphics",
        // Vega and similar APU names are integrated.
        return lower.contains("rx ") || lower.contains("pro w") || lower.contains("firepro");
    }
    true
}

/// The device llama.cpp should use when several are listed: largest VRAM,
/// discrete before integrated, lowest index on a tie.
pub fn select_llama_gpu_device(devices: &[LlamaDevice]) -> Option<&LlamaDevice> {
    devices
        .iter()
        .filter(|d| is_gpu_backend(&d.backend))
        .max_by(|a, b| {
            let key = |d: &LlamaDevice| (is_discrete_gpu(&d.name), d.total_mib.unwrap_or(0));
            key(a).cmp(&key(b)).then_with(|| b.index.cmp(&a.index))
        })
}

/// The Vulkan device index LUCID should pin on Windows, or `None` when there
/// is nothing to choose (one device, CUDA runtime, or no listing).
pub fn windows_vulkan_device_selection(llama_server: &Path) -> Option<u32> {
    let devices = llama_list_devices_cached(llama_server)?;
    if devices
        .iter()
        .any(|d| d.backend.eq_ignore_ascii_case("cuda"))
    {
        return None;
    }
    let vulkan: Vec<LlamaDevice> = devices
        .into_iter()
        .filter(|d| d.backend.eq_ignore_ascii_case("vulkan"))
        .collect();
    if vulkan.len() < 2 {
        return None;
    }
    select_llama_gpu_device(&vulkan).map(|d| d.index)
}

/// Summary `(backend, name, VRAM, device count)` from a `--list-devices`
/// listing: the devices llama.cpp uses, not the adapters Windows reports.
fn summarize_llama_devices(
    devices: &[LlamaDevice],
) -> Option<(String, Option<String>, Option<u64>, u32)> {
    let gpus: Vec<&LlamaDevice> = devices
        .iter()
        .filter(|d| is_gpu_backend(&d.backend))
        .collect();
    if gpus.is_empty() {
        return None;
    }
    // A build that lists more than one backend (e.g. CUDA and Vulkan) still
    // uses one family at runtime: llama.cpp picks CUDA when compiled in,
    // otherwise Vulkan.
    let backend = if gpus.iter().any(|d| d.backend.eq_ignore_ascii_case("cuda")) {
        "cuda"
    } else if gpus
        .iter()
        .any(|d| d.backend.eq_ignore_ascii_case("vulkan"))
    {
        "vulkan"
    } else {
        gpus[0].backend.as_str()
    };
    let active: Vec<LlamaDevice> = gpus
        .into_iter()
        .filter(|d| d.backend.eq_ignore_ascii_case(backend))
        .cloned()
        .collect();
    let selected = select_llama_gpu_device(&active)?;
    // Several Vulkan devices: LUCID pins llama-server and ggml-rpc-server to
    // the single best one (see `windows_vulkan_device_selection`), so the
    // split rule sees one device.
    let count = if backend.eq_ignore_ascii_case("vulkan") && active.len() > 1 {
        1
    } else {
        u32::try_from(active.len()).unwrap_or(u32::MAX)
    };
    Some((
        backend.to_string(),
        Some(selected.name.clone()),
        selected
            .total_mib
            .map(|mib| mib.saturating_mul(1024 * 1024)),
        count,
    ))
}

/// `(backend, first GPU name, its VRAM, GPU device count)`.
fn detect_gpu_blocking(
    os: &str,
    arch: &str,
    llama_server: Option<&Path>,
) -> (String, Option<String>, Option<u64>, u32) {
    if os == "macos" && arch == "aarch64" {
        let chip = std::process::Command::new("/usr/sbin/sysctl")
            .env_clear()
            .args(["-n", "machdep.cpu.brand_string"])
            .stdin(Stdio::null())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty());
        return ("metal".to_string(), chip, None, 1);
    }

    if os == "linux" {
        for smi in ["/usr/bin/nvidia-smi", "/usr/local/bin/nvidia-smi"] {
            if !Path::new(smi).is_file() {
                continue;
            }
            let mut smi_cmd = std::process::Command::new(smi);
            hide_windows_console(&mut smi_cmd);
            if let Ok(out) = smi_cmd
                .env_clear()
                .args([
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ])
                .stdin(Stdio::null())
                .output()
            {
                if out.status.success() {
                    let line = String::from_utf8_lossy(&out.stdout);
                    if let Some((name, vram, devices)) = parse_nvidia_smi_gpu_list(&line) {
                        // Prefer CUDA only when the host actually has the
                        // CUDA 12 runtime libraries (`libcudart.so.12` +
                        // `libcublas.so.12`); otherwise use Vulkan GPU
                        // acceleration (zero CUDA toolkit required) so
                        // `llama-server` never silently falls back to CPU.
                        let (backend, devices) = if has_linux_cuda12_runtime() {
                            ("cuda", devices)
                        } else if has_linux_vulkan_runtime() {
                            ("vulkan", devices)
                        } else {
                            ("cpu", 0)
                        };
                        return (backend.to_string(), Some(name), vram, devices);
                    }
                }
            }
        }
    }

    if os == "windows" {
        // The managed `llama-server` reports the devices llama.cpp really
        // sees; Windows' display-adapter list includes adapters it ignores.
        if let Some(binary) = llama_server {
            if let Some(devices) = llama_list_devices_cached(binary) {
                if let Some(summary) = summarize_llama_devices(&devices) {
                    return summary;
                }
            }
        }

        for smi in [
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ] {
            if !Path::new(smi).is_file() {
                continue;
            }
            let mut smi_cmd = std::process::Command::new(smi);
            hide_windows_console(&mut smi_cmd);
            apply_nvidia_smi_env(&mut smi_cmd);
            if let Ok(out) = smi_cmd
                .args([
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ])
                .stdin(Stdio::null())
                .output()
            {
                if out.status.success() {
                    let line = String::from_utf8_lossy(&out.stdout);
                    if let Some((name, vram, devices)) = parse_nvidia_smi_gpu_list(&line) {
                        return ("cuda".to_string(), Some(name), vram, devices);
                    }
                }
            }
        }

        // No NVIDIA driver tooling: AMD Radeon (including Strix Halo and other
        // APUs), Intel Arc, or NVIDIA without nvidia-smi. Use Vulkan when the
        // GPU driver installed the Vulkan loader, so `llama-server` gets the
        // GPU instead of silently falling back to CPU.
        if has_windows_vulkan_runtime() {
            if let Some(adapters) = query_windows_display_adapters() {
                if let Some((name, vram, devices)) = summarize_windows_display_adapters(&adapters) {
                    return ("vulkan".to_string(), Some(name), vram, devices);
                }
            }
        }
    }

    ("cpu".to_string(), None, None, 0)
}

/// Parse `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits`
/// into `(first GPU name, its VRAM in bytes, GPU count)`. Empty output means
/// nvidia-smi found no GPU.
fn parse_nvidia_smi_gpu_list(stdout: &str) -> Option<(String, Option<u64>, u32)> {
    let mut lines = stdout
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty());
    let first = lines.next()?;
    let mut parts = first.split(',').map(str::trim);
    let name = parts.next().filter(|s| !s.is_empty())?.to_owned();
    let vram = parts
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .map(|mib| mib.saturating_mul(1024 * 1024));
    let devices = 1 + lines.count();
    Some((name, vram, u32::try_from(devices).unwrap_or(u32::MAX)))
}

/// Environment `nvidia-smi.exe` needs on Windows. An empty environment makes
/// it exit successfully without printing any GPU, so keep the minimal system
/// environment (`SystemRoot`/`WINDIR` plus a fixed `PATH`) and add the NVSMI
/// folder, which ships the NVML support DLLs.
fn apply_nvidia_smi_env(cmd: &mut std::process::Command) -> &mut std::process::Command {
    #[cfg(windows)]
    {
        apply_minimal_tool_env(cmd);
        let root = windows_system_root();
        let root_text = root.to_string_lossy().trim_end_matches('\\').to_string();
        let path = format!(
            "{root_text}\\System32;{root_text};C:\\Program Files\\NVIDIA Corporation\\NVSMI"
        );
        cmd.env("PATH", path)
    }
    #[cfg(not(windows))]
    {
        cmd.env_clear()
    }
}

/// Registry class key holding one subkey per installed display adapter.
const WINDOWS_DISPLAY_CLASS_KEY: &str =
    r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";

/// Windows directory, from `SystemRoot` when it is an absolute path.
fn windows_system_root() -> PathBuf {
    std::env::var_os("SystemRoot")
        .map(PathBuf::from)
        .filter(|root| root.is_absolute())
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"))
}

/// True when a GPU driver installed the Vulkan loader (`vulkan-1.dll`).
fn has_windows_vulkan_runtime() -> bool {
    windows_system_root()
        .join("System32")
        .join("vulkan-1.dll")
        .is_file()
}

/// One display adapter read from the registry.
#[derive(Debug, Clone, PartialEq, Eq)]
struct WindowsDisplayAdapter {
    name: String,
    dedicated_memory_bytes: Option<u64>,
    /// `ConfigFlags` has CONFIGFLAG_DISABLED set: the device is not present.
    disabled: bool,
}

/// Read every display adapter's `DriverDesc` and 64-bit
/// `HardwareInformation.qwMemorySize` with the system `reg.exe`.
fn query_windows_display_adapters() -> Option<Vec<WindowsDisplayAdapter>> {
    let reg = windows_system_root().join("System32").join("reg.exe");
    if !reg.is_file() {
        return None;
    }
    let run = |value: &str| -> Option<String> {
        let mut cmd = std::process::Command::new(&reg);
        hide_windows_console(&mut cmd);
        apply_minimal_tool_env(&mut cmd);
        let out = cmd
            .args(["query", WINDOWS_DISPLAY_CLASS_KEY, "/s", "/v", value])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        // `reg query` exits non-zero when no subkey has the value; that is
        // "unknown", not an error, for the memory query.
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    };
    let names = run("DriverDesc")?;
    let memory = run("HardwareInformation.qwMemorySize").unwrap_or_default();
    let flags = run("ConfigFlags").unwrap_or_default();
    Some(parse_windows_display_adapters(&names, &memory, &flags))
}

/// Parse `reg query ... /s /v <value>` output into `(subkey, type, data)`.
fn parse_reg_query_values(output: &str) -> Vec<(String, String, String)> {
    let mut rows = Vec::new();
    let mut current_key: Option<String> = None;
    for line in output.lines() {
        if line.starts_with("HKEY_") {
            current_key = Some(line.trim().to_string());
            continue;
        }
        let Some(key) = &current_key else { continue };
        let fields: Vec<&str> = line
            .trim()
            .split("    ")
            .map(str::trim)
            .filter(|f| !f.is_empty())
            .collect();
        if fields.len() >= 3 && fields[1].starts_with("REG_") {
            rows.push((key.clone(), fields[1].to_string(), fields[2..].join(" ")));
        }
    }
    rows
}

/// Decode a 64-bit memory size stored as `REG_QWORD` (`0x...`) or as an
/// 8-byte little-endian `REG_BINARY` hex string.
fn parse_reg_u64(value_type: &str, data: &str) -> Option<u64> {
    match value_type {
        "REG_QWORD" => u64::from_str_radix(data.trim().trim_start_matches("0x"), 16).ok(),
        "REG_BINARY" => {
            let hex = data.trim();
            if hex.len() != 16 {
                return None;
            }
            let mut bytes = [0u8; 8];
            for (i, byte) in bytes.iter_mut().enumerate() {
                *byte = u8::from_str_radix(hex.get(i * 2..i * 2 + 2)?, 16).ok()?;
            }
            Some(u64::from_le_bytes(bytes))
        }
        _ => None,
    }
}

/// Decode a `REG_DWORD` (`0x...`) config flag value.
fn parse_reg_dword(value_type: &str, data: &str) -> Option<u32> {
    if value_type != "REG_DWORD" {
        return None;
    }
    u32::from_str_radix(data.trim().trim_start_matches("0x"), 16).ok()
}

/// Join the `DriverDesc`, memory-size and `ConfigFlags` query outputs by
/// registry subkey. `CONFIGFLAG_DISABLED` (bit 0) marks a device that is not
/// present, such as a stale entry left by a driver update.
fn parse_windows_display_adapters(
    names: &str,
    memory: &str,
    config_flags: &str,
) -> Vec<WindowsDisplayAdapter> {
    let memory_by_key: BTreeMap<String, u64> = parse_reg_query_values(memory)
        .into_iter()
        .filter_map(|(key, ty, data)| parse_reg_u64(&ty, &data).map(|bytes| (key, bytes)))
        .collect();
    let disabled: std::collections::HashSet<String> = parse_reg_query_values(config_flags)
        .into_iter()
        .filter(|(_, ty, data)| parse_reg_dword(ty, data).is_some_and(|flags| flags & 0x1 != 0))
        .map(|(key, _, _)| key)
        .collect();
    parse_reg_query_values(names)
        .into_iter()
        .filter(|(_, ty, _)| ty == "REG_SZ")
        .map(|(key, _, name)| WindowsDisplayAdapter {
            dedicated_memory_bytes: memory_by_key.get(&key).copied().filter(|b| *b > 0),
            disabled: disabled.contains(&key),
            name,
        })
        .collect()
}

/// Display adapters Windows lists but that never run `llama-server`: the
/// software fallback, virtual desktop and remote-session displays, and
/// indirect display drivers.
fn is_virtual_display_adapter(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    const MARKERS: &[&str] = &[
        "microsoft basic",
        "basic display",
        "basic render",
        "remote display",
        "virtual",
        "indirect display",
        "mirror driver",
        "spacedesk",
        "parsec",
    ];
    MARKERS.iter().any(|marker| lower.contains(marker))
        || lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|word| word == "idd")
}

/// Keep real, present GPUs from AMD, Intel and NVIDIA (dropping disabled,
/// Microsoft basic, remote and other virtual display adapters) and report the
/// adapter with the most dedicated memory, that memory, and the GPU count.
/// Stale registry entries left by driver updates repeat a device's exact
/// `DriverDesc`, so identical names count once.
fn summarize_windows_display_adapters(
    adapters: &[WindowsDisplayAdapter],
) -> Option<(String, Option<u64>, u32)> {
    let mut seen = std::collections::HashSet::new();
    let gpus: Vec<&WindowsDisplayAdapter> = adapters
        .iter()
        .filter(|a| {
            if a.disabled || is_virtual_display_adapter(&a.name) {
                return false;
            }
            let lower = a.name.to_ascii_lowercase();
            ["amd", "radeon", "nvidia", "geforce", "intel"]
                .iter()
                .any(|vendor| lower.contains(vendor))
                && seen.insert(lower)
        })
        .collect();
    let primary = gpus
        .iter()
        .max_by_key(|a| a.dedicated_memory_bytes.unwrap_or(0))?;
    let devices = u32::try_from(gpus.len()).unwrap_or(u32::MAX);
    Some((
        primary.name.clone(),
        primary.dedicated_memory_bytes,
        devices,
    ))
}

/// Locate a directory on Linux containing the CUDA 12 shared runtime libraries
/// (`libcudart.so.12`, `libcublas.so.12`, and `libcublasLt.so.12`), checking
/// both standard system paths and existing Ollama CUDA-12 runtime bundles so
/// NVIDIA hosts with Ollama installed can run pinned CUDA without requiring a
/// system-wide CUDA toolkit install.
pub fn find_linux_cuda12_lib_dir() -> Option<PathBuf> {
    let mut lib_dirs: Vec<PathBuf> = vec![
        PathBuf::from("/usr/lib/x86_64-linux-gnu"),
        PathBuf::from("/lib/x86_64-linux-gnu"),
        PathBuf::from("/usr/local/cuda/lib64"),
        PathBuf::from("/usr/local/cuda-12/lib64"),
        PathBuf::from("/usr/local/cuda-12.8/lib64"),
        PathBuf::from("/usr/local/cuda-12.6/lib64"),
        PathBuf::from("/usr/local/lib/ollama/cuda_v12"),
        PathBuf::from("/usr/lib/ollama/cuda_v12"),
        PathBuf::from("/opt/ollama/lib/ollama/cuda_v12"),
    ];
    if let Some(home) = dirs::home_dir() {
        lib_dirs.push(home.join(".local/ollama/lib/ollama/cuda_v12"));
        lib_dirs.push(home.join(".local/lib/ollama/cuda_v12"));
    }
    lib_dirs.into_iter().find(|dir| {
        dir.join("libcudart.so.12").exists()
            && dir.join("libcublas.so.12").exists()
            && dir.join("libcublasLt.so.12").exists()
    })
}

fn has_linux_cuda12_runtime() -> bool {
    find_linux_cuda12_lib_dir().is_some()
}

fn has_linux_vulkan_runtime() -> bool {
    [
        "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
        "/lib/x86_64-linux-gnu/libvulkan.so.1",
        "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
    ]
    .iter()
    .any(|p| Path::new(p).exists())
}

/// Read-only scan of Ollama's local manifests/blobs directory. Never modifies
/// Ollama's files; verifies each referenced blob starts with `GGUF` magic.
pub(crate) fn scan_ollama_store_at(
    ollama_models_root: &Path,
    max_recommended_bytes: u64,
) -> (Vec<DiscoveredLocalModel>, bool) {
    let manifests_root = ollama_models_root.join("manifests");
    let blobs_root = ollama_models_root.join("blobs");
    if !manifests_root.is_dir() || !blobs_root.is_dir() {
        return (Vec::new(), false);
    }
    let mut found = Vec::new();
    scan_ollama_manifests_recursive(
        &manifests_root,
        &manifests_root,
        &blobs_root,
        max_recommended_bytes,
        MAX_SCAN_DEPTH + 1,
        &mut found,
    );
    (found, true)
}

fn scan_ollama_models_readonly(max_recommended_bytes: u64) -> (Vec<DiscoveredLocalModel>, bool) {
    let Some(home) = dirs::home_dir() else {
        return (Vec::new(), false);
    };
    scan_ollama_store_at(&home.join(".ollama").join("models"), max_recommended_bytes)
}

fn scan_ollama_manifests_recursive(
    root: &Path,
    dir: &Path,
    blobs_root: &Path,
    max_recommended_bytes: u64,
    depth: usize,
    out: &mut Vec<DiscoveredLocalModel>,
) {
    if depth == 0 || out.len() >= MAX_DISCOVERED_MODELS {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if out.len() >= MAX_DISCOVERED_MODELS {
            break;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            scan_ollama_manifests_recursive(
                root,
                &path,
                blobs_root,
                max_recommended_bytes,
                depth - 1,
                out,
            );
            continue;
        }
        if !meta.is_file() || meta.len() > 256 * 1024 {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(manifest) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        let Some(layers) = manifest.get("layers").and_then(|v| v.as_array()) else {
            continue;
        };
        let Some(model_layer) = layers.iter().find(|layer| {
            layer.get("mediaType").and_then(|v| v.as_str())
                == Some("application/vnd.ollama.image.model")
        }) else {
            continue;
        };
        let Some(digest) = model_layer.get("digest").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(hex_digest) = digest.strip_prefix("sha256:") else {
            continue;
        };
        if hex_digest.len() != 64 || !hex_digest.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let blob_path = blobs_root.join(format!("sha256-{hex_digest}"));
        let Ok(blob_meta) = fs::symlink_metadata(&blob_path) else {
            continue;
        };
        if blob_meta.file_type().is_symlink() || !blob_meta.is_file() {
            continue;
        }
        if !has_gguf_magic(&blob_path) {
            continue;
        }
        if let Some(reason) = crate::shard_plan::gguf_llama_cpp_incompatibility(&blob_path) {
            tracing::debug!(
                path = %blob_path.display(),
                %reason,
                "skipping llama.cpp-incompatible Ollama GGUF blob"
            );
            continue;
        }
        let projector_path = layers
            .iter()
            .find(|layer| {
                layer.get("mediaType").and_then(|v| v.as_str())
                    == Some("application/vnd.ollama.image.projector")
            })
            .and_then(|layer| layer.get("digest").and_then(|v| v.as_str()))
            .and_then(|d| d.strip_prefix("sha256:"))
            .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(|h| blobs_root.join(format!("sha256-{h}")))
            .filter(|p| {
                fs::symlink_metadata(p)
                    .map(|m| !m.file_type().is_symlink() && m.is_file())
                    .unwrap_or(false)
                    && has_gguf_magic(p)
            });
        let rel = path.strip_prefix(root).ok();
        let name = rel
            .map(ollama_manifest_rel_to_name)
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| format!("ollama-{}", &hex_digest[..12]));
        let size_bytes = blob_meta.len();
        out.push(DiscoveredLocalModel {
            quantization: infer_quantization_from_name(&name),
            name,
            path: blob_path.display().to_string(),
            size_bytes,
            source: "ollama".to_string(),
            fits_hardware: max_recommended_bytes == 0 || size_bytes <= max_recommended_bytes,
            supports_vision: projector_path.is_some(),
            mmproj_path: projector_path.map(|p| p.display().to_string()),
        });
    }
}

fn ollama_manifest_rel_to_name(rel: &Path) -> String {
    let parts: Vec<String> = rel
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => s.to_str().map(str::to_owned),
            _ => None,
        })
        .collect();
    match parts.as_slice() {
        // registry.ollama.ai/library/<model>/<tag>
        [_, ns, model, tag] if ns == "library" => format!("{model}:{tag}"),
        [_, ns, model, tag] => format!("{ns}/{model}:{tag}"),
        [model, tag] => format!("{model}:{tag}"),
        _ => parts.join("/"),
    }
}

fn scan_lmstudio_models_readonly(max_recommended_bytes: u64) -> (Vec<DiscoveredLocalModel>, bool) {
    let Some(home) = dirs::home_dir() else {
        return (Vec::new(), false);
    };
    let candidates = [
        home.join(".lmstudio").join("models"),
        home.join(".cache").join("lm-studio").join("models"),
    ];
    let mut found = Vec::new();
    let mut any_dir = false;
    for dir in candidates {
        if dir.is_dir() {
            any_dir = true;
            scan_gguf_dir_recursive(
                &dir,
                "lmstudio",
                max_recommended_bytes,
                MAX_SCAN_DEPTH,
                &mut found,
            );
        }
    }
    (found, any_dir)
}

fn scan_user_model_dirs_readonly(
    extra_dirs: &[PathBuf],
    max_recommended_bytes: u64,
) -> Vec<DiscoveredLocalModel> {
    let mut dirs_to_scan = Vec::new();
    if let Some(home) = dirs::home_dir() {
        dirs_to_scan.push(home.join("Models"));
    }
    if let Some(data) = dirs::data_local_dir() {
        dirs_to_scan.push(data.join("lucidd").join("models"));
        dirs_to_scan.push(data.join("lucid").join("models"));
    }
    dirs_to_scan.extend(extra_dirs.iter().cloned());

    let mut found = Vec::new();
    for dir in dirs_to_scan {
        if dir.is_dir() {
            scan_gguf_dir_recursive(
                &dir,
                "local",
                max_recommended_bytes,
                MAX_SCAN_DEPTH,
                &mut found,
            );
        }
    }
    found
}

fn scan_gguf_dir_recursive(
    dir: &Path,
    source: &str,
    max_recommended_bytes: u64,
    depth: usize,
    out: &mut Vec<DiscoveredLocalModel>,
) {
    if depth == 0 || out.len() >= MAX_DISCOVERED_MODELS {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if out.len() >= MAX_DISCOVERED_MODELS {
            break;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            // Skip internal content-addressed staging dirs to avoid duplicates.
            if path
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.starts_with('.'))
            {
                continue;
            }
            scan_gguf_dir_recursive(&path, source, max_recommended_bytes, depth - 1, out);
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        if path.extension().and_then(|s| s.to_str()) != Some("gguf") {
            continue;
        }
        if !has_gguf_magic(&path) {
            continue;
        }
        let Some(name) = path.file_stem().and_then(|s| s.to_str()).map(str::to_owned) else {
            continue;
        };
        if is_mmproj_filename(&name) || is_mtp_draft_filename(&name) {
            continue;
        }
        let mmproj = find_sibling_mmproj(&path);
        let size_bytes = meta.len();
        out.push(DiscoveredLocalModel {
            quantization: infer_quantization_from_name(&name),
            name,
            path: path.display().to_string(),
            size_bytes,
            source: source.to_string(),
            fits_hardware: max_recommended_bytes == 0 || size_bytes <= max_recommended_bytes,
            supports_vision: mmproj.is_some(),
            mmproj_path: mmproj.map(|p| p.display().to_string()),
        });
    }
}

/// Verify the first 4 bytes are `GGUF` so arbitrary files renamed `.gguf` are
/// ignored during discovery.
pub fn has_gguf_magic(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).is_ok() && &magic == GGUF_MAGIC
}

fn infer_quantization_from_name(name: &str) -> Option<String> {
    let upper = name.to_ascii_uppercase();
    for tag in [
        "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "Q4_0", "Q3_K_M", "Q2_K", "IQ4_XS",
        "F16", "BF16",
    ] {
        if upper.contains(tag) {
            return Some(tag.to_string());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn sd_cli_manifest_contains_verified_distributions_and_strict_origins() {
        let SdManifest { sd_cli, .. } = serde_json::from_str(MANAGED_RUNTIMES).unwrap();
        assert_eq!(sd_cli.artifacts.len(), 3);
        for asset in sd_cli.artifacts.values() {
            validate_sd_asset(asset).unwrap();
        }
        assert_eq!(
            sd_cli.artifacts["darwin-arm64"].sha256,
            "58cecd47f311c3f9f631481103088360df01aa0d11dc3aaea9b57f8861efc79a"
        );
        for url in [
            "https://github.com/leejet/stable-diffusion.cpp/releases/download/tag/runtime.zip",
            "https://release-assets.githubusercontent.com/path",
        ] {
            assert!(sd_download_origin(&reqwest::Url::parse(url).unwrap()));
        }
        for url in [
            "http://github.com/path",
            "https://github.com:8443/path",
            "https://example.invalid/path",
            "https://github.com.example.invalid/path",
            "https://user@github.com/path",
        ] {
            assert!(!sd_download_origin(&reqwest::Url::parse(url).unwrap()));
        }
    }

    #[test]
    fn sd_cli_windows_targets_are_disabled_until_acl_qualification() {
        for arch in ["x86_64", "aarch64", "x86"] {
            assert!(sd_runtime_target("windows", arch)
                .unwrap_err()
                .to_string()
                .contains("Windows owner-private ACL qualification"));
        }
        assert_eq!(
            sd_runtime_target("macos", "aarch64").unwrap(),
            "darwin-arm64"
        );
        assert_eq!(sd_runtime_target("linux", "x86_64").unwrap(), "linux-x64");
        assert!(sd_runtime_target("linux", "aarch64").is_err());
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn sd_cli_windows_install_refuses_before_filesystem_and_network() {
        let temp = TempDir::new().unwrap();
        let state = temp.path().join("must-not-be-created");
        let error = stage_managed_sd_cli(&state, false).await.unwrap_err();
        assert!(error
            .to_string()
            .contains("Windows owner-private ACL qualification"));
        assert!(!state.exists());
    }

    #[cfg(unix)]
    #[test]
    fn sd_cli_publication_syncs_generation_and_ancestors() {
        let state = TempDir::new().unwrap();
        let root = state.path().join("lumen-runtime");
        sd_private_dir(&root).unwrap();
        let stage = lumend::worker::private_tempdir_in(&root, "runtime-").unwrap();
        sync_managed_sd_cli_directories(stage.path()).unwrap();
        sync_managed_sd_cli_directories(&stage.path().join("missing")).unwrap_err();
    }

    #[tokio::test]
    async fn sd_cli_tor_gate_precedes_filesystem_and_network() {
        let temp = TempDir::new().unwrap();
        let state = temp.path().join("must-not-be-created");
        // TailsOS uses the same validated Tor SOCKS5 mode flag.
        let error = stage_managed_sd_cli(&state, true).await.unwrap_err();
        assert!(error.to_string().contains("Tor mode"));
        assert!(!state.exists());
    }

    #[test]
    fn sd_cli_archive_and_member_digest_verification_and_rollback() {
        let dir = TempDir::new().unwrap();
        let archive = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
        let mut zip = zip::ZipWriter::new(archive.reopen().unwrap());
        let binary = if cfg!(windows) {
            "sd-cli.exe"
        } else {
            "sd-cli"
        };
        let members: [(&str, &[u8]); 2] = [
            (binary, b"test-only runtime"),
            ("library", b"test-only library"),
        ];
        let mut files = BTreeMap::new();
        for (name, bytes) in members {
            zip.start_file(name, zip::write::SimpleFileOptions::default())
                .unwrap();
            zip.write_all(bytes).unwrap();
            files.insert(
                name.to_owned(),
                SdFile {
                    sha256: hex::encode(Sha256::digest(bytes)),
                    size_bytes: bytes.len() as u64,
                },
            );
        }
        zip.finish().unwrap();
        let mut asset = SdAsset {
            filename: "fixture.zip".into(),
            sha256: sha256_file_hex(archive.path()).unwrap(),
            size_bytes: archive.as_file().metadata().unwrap().len(),
            binary: binary.into(),
            binary_sha256: files[binary].sha256.clone(),
            files,
        };
        let previous = tempfile::tempdir_in(dir.path()).unwrap();
        fs::write(previous.path().join("old"), b"previous distribution").unwrap();
        let stage = lumend::worker::private_tempdir_in(dir.path(), "runtime-").unwrap();
        let good_archive = std::mem::replace(&mut asset.sha256, "0".repeat(64));
        assert!(extract_sd_archive(archive.path(), stage.path(), &asset).is_err());
        assert_eq!(fs::read_dir(stage.path()).unwrap().count(), 0);
        asset.sha256 = good_archive;
        let original = asset.binary_sha256.clone();
        asset.binary_sha256 = "0".repeat(64);
        asset.files.get_mut(binary).unwrap().sha256 = asset.binary_sha256.clone();
        assert!(extract_sd_archive(archive.path(), stage.path(), &asset).is_err());
        let stage_path = stage.path().to_owned();
        drop(stage);
        assert!(!stage_path.exists());
        assert_eq!(
            fs::read(previous.path().join("old")).unwrap(),
            b"previous distribution"
        );
        asset.binary_sha256 = original.clone();
        asset.files.get_mut(binary).unwrap().sha256 = original;
        let stage = lumend::worker::private_tempdir_in(dir.path(), "runtime-").unwrap();
        extract_sd_archive(archive.path(), stage.path(), &asset).unwrap();
        assert!(verify_sd_distribution(stage.path(), &asset).is_ok());
        fs::write(stage.path().join("library"), b"bad").unwrap();
        assert!(verify_sd_distribution(stage.path(), &asset).is_err());
        fs::write(stage.path().join("library"), b"test-only library").unwrap();
        fs::write(stage.path().join("unexpected"), b"extra").unwrap();
        assert!(verify_sd_distribution(stage.path(), &asset).is_err());
    }

    /// Optional release-asset qualification: explicitly supply a directory
    /// containing all three upstream ZIPs named exactly as in the manifest.
    #[test]
    #[ignore = "requires downloaded, independently verified upstream release archives"]
    fn sd_cli_extracts_all_real_release_archives() {
        let input = PathBuf::from(
            std::env::var_os("LUMEN_QUALIFICATION_ARCHIVES").expect("archive directory"),
        );
        let SdManifest { sd_cli, .. } = serde_json::from_str(MANAGED_RUNTIMES).unwrap();
        for asset in sd_cli.artifacts.values() {
            let temp =
                lumend::worker::private_tempdir_in(&std::env::temp_dir(), "runtime-").unwrap();
            let mut download = tempfile::NamedTempFile::new().unwrap();
            std::io::copy(
                &mut File::open(input.join(&asset.filename)).unwrap(),
                &mut download,
            )
            .unwrap();
            extract_sd_archive(download.path(), temp.path(), asset).unwrap();
            assert!(verify_sd_distribution(temp.path(), asset).is_ok());
        }
    }

    #[test]
    fn select_pinned_asset_covers_supported_platforms_with_valid_digests() {
        for asset in PINNED_LLAMA_ASSETS {
            assert_eq!(asset.sha256.len(), 64);
            assert!(asset.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
            assert!(asset
                .download_url()
                .starts_with("https://github.com/ggml-org/llama.cpp/"));
        }
        assert_eq!(
            select_pinned_asset("macos", "aarch64", "metal")
                .unwrap()
                .platform_id,
            "macos-arm64-metal"
        );
        assert_eq!(
            select_pinned_asset("linux", "x86_64", "cuda")
                .unwrap()
                .platform_id,
            "linux-x86_64-cuda"
        );
        assert_eq!(
            select_pinned_asset("linux", "x86_64", "cpu")
                .unwrap()
                .platform_id,
            "linux-x86_64-cpu"
        );
        assert_eq!(
            select_pinned_asset("linux", "aarch64", "cpu")
                .unwrap()
                .platform_id,
            "linux-aarch64-cpu"
        );
        let windows = select_pinned_asset("windows", "x86_64", "vulkan").unwrap();
        assert_eq!(windows.platform_id, "windows-x86_64-vulkan");
        assert_eq!(windows.backend, "vulkan");
        assert!(is_zip_archive(windows.filename));
        assert!(windows.cudart.is_none());
    }

    #[test]
    fn windows_cuda_asset_ships_the_cudart_companion_archive() {
        let cuda = select_pinned_asset("windows", "x86_64", "cuda").unwrap();
        assert_eq!(cuda.platform_id, "windows-x86_64-cuda");
        assert_eq!(cuda.backend, "cuda");
        assert!(is_zip_archive(cuda.filename));
        let aux = cuda.cudart.expect("windows cuda needs the cudart zip");
        assert_eq!(aux.filename, "cudart-llama-bin-win-cuda-13.5-x64.zip");
        assert_eq!(aux.sha256.len(), 64);
        assert!(aux.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(aux.download_url().ends_with(&format!("/{}", aux.filename)));
    }

    #[test]
    fn windows_nvidia_uses_pinned_cuda_while_cpu_and_arm64_stay_unpinned() {
        let cuda = select_pinned_asset("windows", "x86_64", "cuda")
            .expect("windows NVIDIA hosts use the pinned CUDA flavor");
        assert_eq!(cuda.platform_id, "windows-x86_64-cuda");
        assert_eq!(cuda.backend, "cuda");
        assert_eq!(cuda.filename, "llama-b12994-bin-win-cuda-13.5-x64.zip");
        assert!(select_pinned_asset("windows", "x86_64", "cpu").is_none());
        assert!(select_pinned_asset("windows", "aarch64", "vulkan").is_none());
    }

    #[test]
    fn windows_cpu_and_arm64_still_have_no_pinned_download() {
        assert!(select_pinned_asset("windows", "x86_64", "cpu").is_none());
        assert!(select_pinned_asset("windows", "aarch64", "vulkan").is_none());
        assert!(select_pinned_asset("windows", "aarch64", "cuda").is_none());
    }

    #[test]
    fn zip_detection_only_matches_zip_archives() {
        assert!(is_zip_archive("llama-b12994-bin-win-vulkan-x64.zip"));
        assert!(is_zip_archive(".download-abc.ZIP"));
        assert!(!is_zip_archive("llama-b12994-bin-ubuntu-x64.tar.gz"));
        assert!(!is_zip_archive("zip"));
    }

    #[test]
    fn llama_server_exe_name_matches_platform() {
        if cfg!(windows) {
            assert_eq!(llama_server_exe_name(), "llama-server.exe");
        } else {
            assert_eq!(llama_server_exe_name(), "llama-server");
        }
    }

    const REG_KEY: &str = "HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}";

    #[test]
    fn windows_strix_halo_apu_is_detected_as_one_vulkan_gpu() {
        let names = format!(
            "\r\n{REG_KEY}\\0000\r\n    DriverDesc    REG_SZ    AMD Radeon(TM) 8060S Graphics\r\n\r\n\
             {REG_KEY}\\0001\r\n    DriverDesc    REG_SZ    Microsoft Basic Display Adapter\r\n\r\n\
             End of search: 2 match(es) found.\r\n"
        );
        let memory = format!(
            "\r\n{REG_KEY}\\0000\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x1800000000\r\n\r\n\
             End of search: 1 match(es) found.\r\n"
        );
        let adapters = parse_windows_display_adapters(&names, &memory, "");
        assert_eq!(adapters.len(), 2);
        let (name, vram, devices) = summarize_windows_display_adapters(&adapters).unwrap();
        assert_eq!(name, "AMD Radeon(TM) 8060S Graphics");
        assert_eq!(vram, Some(96 * 1024 * 1024 * 1024));
        assert_eq!(devices, 1);
    }

    #[test]
    fn windows_memory_size_reads_little_endian_reg_binary() {
        assert_eq!(
            parse_reg_u64("REG_BINARY", "0000000002000000"),
            Some(8 * 1024 * 1024 * 1024)
        );
        assert_eq!(parse_reg_u64("REG_BINARY", "00000000"), None);
        assert_eq!(parse_reg_u64("REG_QWORD", "0x200000000"), Some(8 << 30));
        assert_eq!(parse_reg_u64("REG_DWORD", "0x10000000"), None);
    }

    #[test]
    fn windows_igpu_plus_dgpu_counts_two_and_prefers_the_larger_memory() {
        let names = format!(
            "{REG_KEY}\\0000\r\n    DriverDesc    REG_SZ    Intel(R) UHD Graphics 770\r\n\r\n\
             {REG_KEY}\\0001\r\n    DriverDesc    REG_SZ    AMD Radeon RX 7900 XTX\r\n"
        );
        let memory = format!(
            "{REG_KEY}\\0000\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x8000000\r\n\r\n\
             {REG_KEY}\\0001\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x600000000\r\n"
        );
        let adapters = parse_windows_display_adapters(&names, &memory, "");
        let (name, vram, devices) = summarize_windows_display_adapters(&adapters).unwrap();
        assert_eq!(name, "AMD Radeon RX 7900 XTX");
        assert_eq!(vram, Some(24 * 1024 * 1024 * 1024));
        assert_eq!(devices, 2);
    }

    #[test]
    fn windows_virtual_only_or_empty_output_reports_no_gpu() {
        let names = format!(
            "{REG_KEY}\\0000\r\n    DriverDesc    REG_SZ    Microsoft Basic Display Adapter\r\n\r\n\
             {REG_KEY}\\0001\r\n    DriverDesc    REG_SZ    Microsoft Remote Display Adapter\r\n"
        );
        let adapters = parse_windows_display_adapters(&names, "", "");
        assert_eq!(adapters.len(), 2);
        assert!(summarize_windows_display_adapters(&adapters).is_none());
        assert!(
            summarize_windows_display_adapters(&parse_windows_display_adapters("", "", ""))
                .is_none()
        );
    }

    #[test]
    fn windows_gpu_without_memory_value_is_still_detected() {
        let names =
            format!("{REG_KEY}\\0000\r\n    DriverDesc    REG_SZ    AMD Radeon 780M Graphics\r\n");
        let adapters = parse_windows_display_adapters(&names, "", "");
        let (name, vram, devices) = summarize_windows_display_adapters(&adapters).unwrap();
        assert_eq!(name, "AMD Radeon 780M Graphics");
        assert_eq!(vram, None);
        assert_eq!(devices, 1);
    }

    #[test]
    fn llama_list_devices_parses_vulkan_and_cuda_lines() {
        let output = "Available devices:\n  Vulkan0: NVIDIA GeForce RTX 5070 Ti (16303 MiB, 15800 MiB free)\n  Vulkan1: Intel(R) UHD Graphics 630 (128000 MiB, 120000 MiB free)\n";
        let devices = parse_llama_list_devices(output);
        assert_eq!(devices.len(), 2);
        assert_eq!(devices[0].backend, "Vulkan");
        assert_eq!(devices[0].index, 0);
        assert_eq!(devices[0].name, "NVIDIA GeForce RTX 5070 Ti");
        assert_eq!(devices[0].total_mib, Some(16303));
        assert_eq!(devices[1].name, "Intel(R) UHD Graphics 630");

        let cuda = parse_llama_list_devices("  CUDA12: NVIDIA A100 (40960 MiB, 40000 MiB free)\n");
        assert_eq!(cuda.len(), 1);
        assert_eq!(cuda[0].backend, "CUDA");
        assert_eq!(cuda[0].index, 12);
    }

    #[test]
    fn llama_list_devices_ignores_cpu_header_and_garbage() {
        let output = "ggml_vulkan: Found 2 Vulkan devices\nAvailable devices:\n  CPU: Intel Core i7 (16 threads)\n  not a device\n";
        assert!(parse_llama_list_devices(output).is_empty());
        assert!(parse_llama_list_devices("").is_empty());
    }

    fn listed(backend: &str, index: u32, name: &str, mib: u64) -> LlamaDevice {
        LlamaDevice {
            backend: backend.to_string(),
            index,
            name: name.to_string(),
            total_mib: Some(mib),
        }
    }

    #[test]
    fn single_nvidia_listing_counts_one() {
        let devices = parse_llama_list_devices(
            "  Vulkan0: NVIDIA GeForce RTX 5070 Ti (16303 MiB, 15800 MiB free)\n",
        );
        let (backend, name, vram, count) = summarize_llama_devices(&devices).unwrap();
        assert_eq!(backend, "vulkan");
        assert_eq!(name.as_deref(), Some("NVIDIA GeForce RTX 5070 Ti"));
        assert_eq!(vram, Some(16303 * 1024 * 1024));
        assert_eq!(count, 1);
    }

    #[test]
    fn nvidia_plus_intel_listing_selects_nvidia_and_counts_one() {
        let devices = vec![
            listed("Vulkan", 0, "Intel(R) UHD Graphics 630", 128000),
            listed("Vulkan", 1, "NVIDIA GeForce GTX 1660 Ti", 6144),
        ];
        let selected = select_llama_gpu_device(&devices).unwrap();
        assert_eq!(selected.index, 1);
        assert_eq!(selected.name, "NVIDIA GeForce GTX 1660 Ti");
        let (_, name, _, count) = summarize_llama_devices(&devices).unwrap();
        assert_eq!(name.as_deref(), Some("NVIDIA GeForce GTX 1660 Ti"));
        assert_eq!(count, 1);
    }

    #[test]
    fn intel_only_listing_counts_one_and_is_integrated() {
        let devices = vec![listed("Vulkan", 0, "Intel(R) UHD Graphics 630", 128000)];
        assert!(!is_discrete_gpu(&devices[0].name));
        let (backend, _, _, count) = summarize_llama_devices(&devices).unwrap();
        assert_eq!(backend, "vulkan");
        assert_eq!(count, 1);
    }

    #[test]
    fn amd_igpu_listing_counts_one() {
        let devices = vec![listed("Vulkan", 0, "AMD Radeon(TM) 8060S Graphics", 98304)];
        assert!(!is_discrete_gpu(&devices[0].name));
        let (_, _, _, count) = summarize_llama_devices(&devices).unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn two_discrete_vulkan_devices_pick_the_larger() {
        let devices = vec![
            listed("Vulkan", 0, "AMD Radeon RX 6700 XT", 12288),
            listed("Vulkan", 1, "NVIDIA GeForce RTX 4090", 24564),
        ];
        assert_eq!(select_llama_gpu_device(&devices).unwrap().index, 1);
    }

    #[test]
    fn cuda_family_wins_when_a_build_lists_both_backends() {
        let devices = vec![
            listed("CUDA", 0, "NVIDIA GeForce RTX 4090", 24564),
            listed("Vulkan", 0, "NVIDIA GeForce RTX 4090", 24564),
        ];
        let (backend, _, _, count) = summarize_llama_devices(&devices).unwrap();
        assert_eq!(backend, "cuda");
        assert_eq!(count, 1);
    }

    #[test]
    fn empty_listing_reports_no_gpu() {
        assert!(summarize_llama_devices(&[]).is_none());
        assert!(summarize_llama_devices(&[listed("CPU", 0, "Intel Core i7", 0)]).is_none());
    }

    #[test]
    fn device_label_parsing_requires_a_digit_suffix() {
        assert_eq!(
            parse_device_label("Vulkan0"),
            Some(("Vulkan".to_string(), 0))
        );
        assert_eq!(parse_device_label("CUDA12"), Some(("CUDA".to_string(), 12)));
        assert_eq!(parse_device_label("CPU"), None);
        assert_eq!(parse_device_label("0"), None);
    }

    #[test]
    fn nvidia_smi_output_parsing_reports_name_vram_and_count() {
        let (name, vram, devices) =
            parse_nvidia_smi_gpu_list("NVIDIA GeForce RTX 5070 Ti, 16303\n").unwrap();
        assert_eq!(name, "NVIDIA GeForce RTX 5070 Ti");
        assert_eq!(vram, Some(16303 * 1024 * 1024));
        assert_eq!(devices, 1);

        let two = parse_nvidia_smi_gpu_list("NVIDIA A, 1024\nNVIDIA B, 2048\n").unwrap();
        assert_eq!(two.0, "NVIDIA A");
        assert_eq!(two.1, Some(1024 * 1024 * 1024));
        assert_eq!(two.2, 2);

        // `[N/A]` memory still identifies the GPU.
        let unknown = parse_nvidia_smi_gpu_list("NVIDIA GeForce GTX 1660 Ti, [N/A]\n").unwrap();
        assert_eq!(unknown.0, "NVIDIA GeForce GTX 1660 Ti");
        assert_eq!(unknown.1, None);
        assert_eq!(unknown.2, 1);

        // Empty output (the env_clear regression on Windows) reports no GPU.
        assert!(parse_nvidia_smi_gpu_list("").is_none());
        assert!(parse_nvidia_smi_gpu_list("\r\n  \r\n").is_none());
    }

    #[test]
    fn windows_registry_fixture_counts_only_the_real_gpu() {
        let names = format!(
            "{REG_KEY}\\0000\r\n    DriverDesc    REG_SZ    NVIDIA GeForce RTX 5070 Ti\r\n\r\n\
             {REG_KEY}\\0001\r\n    DriverDesc    REG_SZ    Microsoft Basic Display Adapter\r\n\r\n\
             {REG_KEY}\\0002\r\n    DriverDesc    REG_SZ    NVIDIA Virtual Display Adapter\r\n\r\n\
             {REG_KEY}\\0003\r\n    DriverDesc    REG_SZ    Microsoft Remote Display Adapter\r\n"
        );
        let memory = format!(
            "{REG_KEY}\\0000\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x3f7000000\r\n"
        );
        let adapters = parse_windows_display_adapters(&names, &memory, "");
        assert_eq!(adapters.len(), 4);
        let (name, vram, devices) = summarize_windows_display_adapters(&adapters).unwrap();
        assert_eq!(name, "NVIDIA GeForce RTX 5070 Ti");
        assert_eq!(vram, Some(0x0003_f700_0000));
        assert_eq!(devices, 1);
    }

    #[test]
    fn windows_registry_skips_disabled_and_duplicate_adapters() {
        // A driver update leaves the same card under two class subkeys and
        // disables a third stale instance.
        let names = format!(
            "{REG_KEY}\\0000\r\n    DriverDesc    REG_SZ    NVIDIA GeForce RTX 5070 Ti\r\n\r\n\
             {REG_KEY}\\0001\r\n    DriverDesc    REG_SZ    NVIDIA GeForce RTX 5070 Ti\r\n\r\n\
             {REG_KEY}\\0002\r\n    DriverDesc    REG_SZ    AMD Radeon RX 7900 XTX\r\n"
        );
        let flags = format!(
            "{REG_KEY}\\0001\r\n    ConfigFlags    REG_DWORD    0x0\r\n\r\n\
             {REG_KEY}\\0002\r\n    ConfigFlags    REG_DWORD    0x1\r\n"
        );
        let adapters = parse_windows_display_adapters(&names, "", &flags);
        assert!(adapters[2].disabled);
        let (name, _, devices) = summarize_windows_display_adapters(&adapters).unwrap();
        assert_eq!(devices, 1);
        assert_eq!(name, "NVIDIA GeForce RTX 5070 Ti");
    }

    #[test]
    fn validate_archive_entry_path_blocks_traversal_and_absolute_paths() {
        assert!(validate_archive_entry_path("build/bin/llama-server").is_ok());
        assert!(validate_archive_entry_path("../evil").is_err());
        assert!(validate_archive_entry_path("a/../../evil").is_err());
        assert!(validate_archive_entry_path("/etc/passwd").is_err());
    }

    #[test]
    fn scan_ollama_store_reads_manifests_and_verifies_gguf_magic() {
        let dir = TempDir::new().unwrap();
        let manifests = dir
            .path()
            .join("manifests/registry.ollama.ai/library/qwen2.5");
        let blobs = dir.path().join("blobs");
        fs::create_dir_all(&manifests).unwrap();
        fs::create_dir_all(&blobs).unwrap();

        let digest = "a".repeat(64);
        let blob_path = blobs.join(format!("sha256-{digest}"));
        fs::write(&blob_path, b"GGUF\x03\x00\x00\x00test-model-bytes").unwrap();

        let manifest = serde_json::json!({
            "schemaVersion": 2,
            "layers": [{
                "mediaType": "application/vnd.ollama.image.model",
                "digest": format!("sha256:{digest}"),
                "size": 24
            }]
        });
        fs::write(manifests.join("7b-q4_k_m"), manifest.to_string()).unwrap();

        // Also create a non-GGUF file to verify magic filtering.
        let bad_digest = "b".repeat(64);
        fs::write(blobs.join(format!("sha256-{bad_digest}")), b"NOT_GGUF_DATA").unwrap();
        let bad_manifest = serde_json::json!({
            "layers": [{
                "mediaType": "application/vnd.ollama.image.model",
                "digest": format!("sha256:{bad_digest}")
            }]
        });
        fs::write(manifests.join("bad"), bad_manifest.to_string()).unwrap();

        let (models, store_found) = scan_ollama_store_at(dir.path(), 1024 * 1024);
        assert!(store_found);
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "qwen2.5:7b-q4_k_m");
        assert_eq!(models[0].source, "ollama");
        assert_eq!(models[0].quantization.as_deref(), Some("Q4_K_M"));
        assert!(models[0].fits_hardware);
    }

    #[test]
    fn scan_gguf_dir_ignores_fake_extension_and_finds_real_gguf() {
        let dir = TempDir::new().unwrap();
        fs::write(
            dir.path().join("real-Q8_0.gguf"),
            b"GGUF\x03\x00\x00\x00bytes",
        )
        .unwrap();
        fs::write(dir.path().join("fake.gguf"), b"hello world").unwrap();
        let mut found = Vec::new();
        scan_gguf_dir_recursive(dir.path(), "local", 1024, 2, &mut found);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "real-Q8_0");
        assert_eq!(found[0].quantization.as_deref(), Some("Q8_0"));
    }

    #[test]
    fn rpc_runtimes_compatible_accepts_cross_os_pinned_b12994_and_rejects_unknown() {
        let mac_metal = PINNED_GGML_RPC_SERVER_SHA256S[0];
        let linux_cuda = PINNED_GGML_RPC_SERVER_SHA256S[1];
        let win_x64 = PINNED_GGML_RPC_SERVER_SHA256S[4];
        let unknown = "0".repeat(64);
        assert!(rpc_runtimes_compatible(mac_metal, mac_metal));
        assert!(rpc_runtimes_compatible(mac_metal, linux_cuda));
        assert!(rpc_runtimes_compatible(mac_metal, win_x64));
        assert!(rpc_runtimes_compatible(&unknown, &unknown));
        assert!(!rpc_runtimes_compatible(mac_metal, &unknown));
        assert!(!rpc_runtimes_compatible(&unknown, linux_cuda));
    }

    #[test]
    fn outdated_managed_runtime_detects_older_tag_only_inside_runtime_dir() {
        let rt_dir = Path::new("/tmp/lucid/runtime");
        assert!(is_outdated_managed_runtime(
            Path::new("/tmp/lucid/runtime/b12651-macos-arm64-metal/llama-b12651/llama-server"),
            rt_dir
        ));
        let pinned = format!(
            "/tmp/lucid/runtime/{tag}-macos-arm64-metal/llama-{tag}/llama-server",
            tag = PINNED_LLAMA_CPP_TAG
        );
        assert!(!is_outdated_managed_runtime(Path::new(&pinned), rt_dir));
        assert!(!is_outdated_managed_runtime(
            Path::new("/opt/homebrew/bin/llama-server"),
            rt_dir
        ));
    }

    #[test]
    fn evaluate_contribution_profile_classifies_capable_vs_client_only_hosts() {
        // M1 Pro 32 GB unified + 1.2 TB free -> recommends 16 GB, max 24 GB, 100 GB disk
        let m1 = evaluate_contribution_profile("metal", 32 * GIB, None, 1200 * GIB);
        assert!(m1.can_contribute);
        assert!(m1.contribute_reason.is_none());
        assert_eq!(m1.recommended_memory_budget_bytes, 16 * GIB);
        assert_eq!(m1.max_memory_budget_bytes, 24 * GIB);
        assert_eq!(m1.recommended_disk_budget_bytes, 100 * GIB);
        assert!(m1.max_disk_budget_bytes >= 1000 * GIB);

        // RTX 5060 Ti 16 GB VRAM -> recommends 12 GB, max 14 GB
        let cuda = evaluate_contribution_profile("cuda", 64 * GIB, Some(16 * GIB), 500 * GIB);
        assert!(cuda.can_contribute);
        assert_eq!(cuda.recommended_memory_budget_bytes, 12 * GIB);
        assert_eq!(cuda.max_memory_budget_bytes, 14 * GIB);

        // 2023 laptop with 2 GB VRAM -> honest Client Mode
        let small_gpu = evaluate_contribution_profile("cuda", 16 * GIB, Some(2 * GIB), 500 * GIB);
        assert!(!small_gpu.can_contribute);
        assert!(small_gpu.contribute_reason.is_some());
        assert_eq!(small_gpu.recommended_memory_budget_bytes, 0);
        assert_eq!(small_gpu.recommended_disk_budget_bytes, 0);

        // 8 GB Apple Silicon laptop -> honest Client Mode
        let small_mac = evaluate_contribution_profile("metal", 8 * GIB, None, 256 * GIB);
        assert!(!small_mac.can_contribute);

        // CPU-only laptop -> honest Client Mode
        let cpu = evaluate_contribution_profile("cpu", 32 * GIB, None, 500 * GIB);
        assert!(!cpu.can_contribute);
    }

    #[test]
    fn scan_gguf_dir_marks_vision_models_and_skips_standalone_mmproj() {
        let dir = TempDir::new().unwrap();
        let vision_dir = dir.path().join("gemma-4-12B-it-GGUF");
        fs::create_dir_all(&vision_dir).unwrap();
        fs::write(
            vision_dir.join("gemma-4-12B-it-Q4_0.gguf"),
            b"GGUF\x03\x00\x00\x00weights",
        )
        .unwrap();
        let mmproj = vision_dir.join("mmproj-gemma-4-12B-BF16.gguf");
        fs::write(&mmproj, b"GGUF\x03\x00\x00\x00projector").unwrap();
        let mtp = vision_dir.join("mtp-gemma-4-12B-Q4_0.gguf");
        fs::write(&mtp, b"GGUF\x03\x00\x00\x00draft").unwrap();

        let text_dir = dir.path().join("llama-text-only");
        fs::create_dir_all(&text_dir).unwrap();
        fs::write(
            text_dir.join("llama-8b-Q4_K_M.gguf"),
            b"GGUF\x03\x00\x00\x00textweights",
        )
        .unwrap();

        let mut found = Vec::new();
        scan_gguf_dir_recursive(dir.path(), "lmstudio", 64 * GIB, 3, &mut found);
        assert_eq!(found.len(), 2, "mmproj must not appear as standalone model");
        let vision = found
            .iter()
            .find(|m| m.name == "gemma-4-12B-it-Q4_0")
            .unwrap();
        assert!(vision.supports_vision);
        assert_eq!(
            vision.mmproj_path.as_deref(),
            Some(mmproj.to_string_lossy().as_ref())
        );

        let text = found.iter().find(|m| m.name == "llama-8b-Q4_K_M").unwrap();
        assert!(!text.supports_vision);
        assert!(text.mmproj_path.is_none());
    }

    #[test]
    fn rpc_runtimes_compatible_accepts_tag_scoped_digests_and_rejects_other_tags() {
        let mac_raw = PINNED_GGML_RPC_SERVER_SHA256S[0];
        let linux_raw = PINNED_GGML_RPC_SERVER_SHA256S[1];
        let mac_tagged = rpc_runtime_tag_digest(mac_raw);
        let linux_tagged = rpc_runtime_tag_digest(linux_raw);

        assert!(rpc_runtimes_compatible(&mac_tagged, &linux_tagged));
        assert!(rpc_runtimes_compatible(&mac_tagged, linux_raw));
        assert!(rpc_runtimes_compatible(mac_raw, &linux_tagged));

        // Simulate an older tag hashing the identical Linux wrapper binary.
        let mut old_hasher = Sha256::new();
        old_hasher.update(b"b12651:");
        old_hasher.update(linux_raw.as_bytes());
        let stale_tag_digest = hex::encode(old_hasher.finalize());
        assert!(!rpc_runtimes_compatible(&mac_tagged, &stale_tag_digest));
    }
}
