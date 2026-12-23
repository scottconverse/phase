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

use std::collections::{BTreeMap, HashMap, HashSet};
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
pub const PINNED_LLAMA_CPP_TAG: &str = "b13526";
pub const LEGACY_PINNED_LLAMA_CPP_TAG: &str = "b12977";

/// Maximum download size for a pinned `llama.cpp` archive (320 MiB — covers
/// the ~243 MiB CUDA Linux tarball while rejecting unbounded streams).
const MAX_RUNTIME_ARCHIVE_BYTES: u64 = 320 * 1024 * 1024;
const MAX_DISCOVERED_MODELS: usize = 128;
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
}

impl PinnedLlamaAsset {
    pub fn download_url(&self) -> String {
        format!(
            "https://github.com/ggml-org/llama.cpp/releases/download/{}/{}",
            self.tag, self.filename
        )
    }
}

/// Verified upstream `ggml-org/llama.cpp` `b13526` release assets.
pub const PINNED_LLAMA_ASSETS: &[PinnedLlamaAsset] = &[
    PinnedLlamaAsset {
        tag: PINNED_LLAMA_CPP_TAG,
        platform_id: "macos-arm64-metal",
        backend: "metal",
        filename: "llama-b13526-bin-macos-arm64.tar.gz",
        sha256: "4e5908c1dcbea76e7465485be630e2799a56dab5015f1fbed447546a7f7c40d5",
        size_bytes: 17_859_127,
    },
    PinnedLlamaAsset {
        tag: PINNED_LLAMA_CPP_TAG,
        platform_id: "linux-x86_64-cuda",
        backend: "cuda",
        filename: "llama-b13526-bin-ubuntu-cuda-12.8-x64.tar.gz",
        sha256: "8ff69f5864540791a836dc41f3ed9104b7f04abd744da8d9aa19af9cd59e8a8f",
        size_bytes: 254_453_117,
    },
    PinnedLlamaAsset {
        tag: PINNED_LLAMA_CPP_TAG,
        platform_id: "linux-x86_64-vulkan",
        backend: "vulkan",
        filename: "llama-b13526-bin-ubuntu-vulkan-x64.tar.gz",
        sha256: "74df2d5a31d1a462fb4da7dc9cdfcccdd42b8ad3fe2ac6deddd9c77b6f32f3e8",
        size_bytes: 29_456_712,
    },
    PinnedLlamaAsset {
        tag: PINNED_LLAMA_CPP_TAG,
        platform_id: "linux-x86_64-cpu",
        backend: "cpu",
        filename: "llama-b13526-bin-ubuntu-x64.tar.gz",
        sha256: "517848f4ca9a4cee721bbfda48c410cc899716a2832d7dfb4edb7f57fdddde96",
        size_bytes: 24_795_142,
    },
    PinnedLlamaAsset {
        tag: PINNED_LLAMA_CPP_TAG,
        platform_id: "linux-aarch64-cpu",
        backend: "cpu",
        filename: "llama-b13526-bin-ubuntu-arm64.tar.gz",
        sha256: "1c2bbfd50c50816ebc8e88f0639c0c8e45bf71399c29a9ffbb97a41476ef0bbb",
        size_bytes: 20_202_897,
    },
    // Windows Vulkan covers AMD Radeon (discrete and APU, e.g. Strix Halo),
    // Intel Arc and NVIDIA GPUs through the GPU vendor's own Vulkan driver.
    // Its `ggml-rpc-server.exe` hashes to the Windows digest already listed
    // in `PINNED_GGML_RPC_SERVER_SHA256S`.
    PinnedLlamaAsset {
        tag: PINNED_LLAMA_CPP_TAG,
        platform_id: "windows-x86_64-vulkan",
        backend: "vulkan",
        filename: "llama-b13526-bin-win-vulkan-x64.zip",
        sha256: "c33bd0cfc352f926aed876feee6648c48e95ca96c06e4bf4a2d8024ff1ceeb61",
        size_bytes: 31_107_162,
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

/// Unique executable hashes, derived from the verified per-platform pins.
/// The Linux Vulkan and CPU archives share one executable.
const fn rpc_hashes(pins: &'static [(&'static str, &'static str)]) -> [&'static str; 5] {
    let [mac, cuda, vulkan, _cpu, arm, windows] = pins else {
        panic!("expected six pinned platforms");
    };
    [mac.1, vulkan.1, cuda.1, arm.1, windows.1]
}

pub const PINNED_GGML_RPC_SERVER_SHA256S: &[&str] =
    &rpc_hashes(crate::shard_worker::PINNED_GGML_RPC_SERVER_SHA256);
pub const LEGACY_GGML_RPC_SERVER_SHA256S: &[&str] =
    &rpc_hashes(crate::shard_worker::LEGACY_GGML_RPC_SERVER_SHA256);

/// Tag-scoped runtime fingerprint advertised in helper capacity offers so
/// future `llama.cpp` protocol bumps (`libggml-rpc.so` changes where the tiny
/// `ggml-rpc-server` wrapper binary stays byte-identical on Linux) always
/// produce a distinct digest.
pub fn rpc_runtime_tag_digest(binary_sha256: &str) -> String {
    rpc_runtime_tag_digest_for_tag(PINNED_LLAMA_CPP_TAG, binary_sha256)
}

pub fn rpc_runtime_tag_digest_for_tag(tag: &str, binary_sha256: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(tag.as_bytes());
    hasher.update(b":");
    hasher.update(binary_sha256.as_bytes());
    hex::encode(hasher.finalize())
}

/// A raw CUDA wrapper hash is shared by both releases and cannot establish
/// protocol compatibility. Only a tag-scoped fingerprint disambiguates it.
pub fn rpc_runtimes_compatible(local: &str, helper: &str) -> bool {
    let ambiguous = |digest: &str| {
        PINNED_GGML_RPC_SERVER_SHA256S.contains(&digest)
            && LEGACY_GGML_RPC_SERVER_SHA256S.contains(&digest)
    };
    if ambiguous(local) || ambiguous(helper) {
        return false;
    }
    // Preserve exact matches for operator-provided builds.
    local == helper
        || [
            (PINNED_LLAMA_CPP_TAG, PINNED_GGML_RPC_SERVER_SHA256S),
            (LEGACY_PINNED_LLAMA_CPP_TAG, LEGACY_GGML_RPC_SERVER_SHA256S),
        ]
        .into_iter()
        .any(|(tag, pins)| {
            let matches = |digest: &str| {
                pins.iter()
                    .any(|pin| *pin == digest || rpc_runtime_tag_digest_for_tag(tag, pin) == digest)
            };
            matches(local) && matches(helper)
        })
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedInferenceEngine {
    pub id: String,
    pub name: String,
    pub running: bool,
    pub store_found: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_path: Option<String>,
    pub model_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExistingInferenceStatus {
    pub ollama_running: bool,
    pub ollama_version: Option<String>,
    pub ollama_store_found: bool,
    pub lmstudio_store_found: bool,
    #[serde(default)]
    pub lmstudio_running: bool,
    #[serde(default)]
    pub auto_discover_enabled: bool,
    #[serde(default)]
    pub detected_engines: Vec<DetectedInferenceEngine>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeBinaryStatus {
    /// `"ready"` (pinned & hash-verified), `"detected_unpinned"` (found on
    /// machine, waiting for user permission to pin), `"not_installed"`, or
    /// `"tampered"` (pinned hash mismatch — fails closed).
    pub status: String,
    #[serde(default)]
    pub installed_tag: Option<String>,
    #[serde(default)]
    pub latest_tag: String,
    #[serde(default)]
    pub update_available: bool,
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
        // Every modern Windows NVIDIA, AMD, and Intel driver ships `vulkan-1.dll`,
        // so NVIDIA (`cuda`-probed) PCs use the pinned zero-CUDA-toolkit Vulkan build.
        ("windows", "x86_64", "vulkan" | "cuda") => "windows-x86_64-vulkan",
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
    probe_system_in(node_cfg, default_runtime_dir().ok()).await
}

async fn probe_system_in(node_cfg: &NodeConfig, runtime_dir: Option<PathBuf>) -> SystemProbe {
    let root = runtime_dir.clone();
    let extra_dirs = node_cfg.model_dirs.clone();
    let auto_discover = node_cfg.auto_discover_local_models;
    let cfg_clone = node_cfg.clone();

    let ollama_version = probe_local_ollama_version().await;
    let ollama_running = ollama_version.is_some();
    let lmstudio_running = if auto_discover {
        probe_local_lmstudio_running().await
    } else {
        false
    };

    let (hardware, existing_inference, runtime, discovered_models) =
        tokio::task::spawn_blocking(move || {
            let llama_server_for_probe =
                resolve_llama_server_for_probe(&cfg_clone, root.as_deref());
            let hardware = probe_hardware_blocking(
                llama_server_for_probe
                    .as_deref()
                    .map(|path| (path, cfg_clone.llama_server_sha256.as_deref())),
            );
            let max_bytes = hardware.recommended_max_model_bytes;
            let (ollama_models, ollama_store_found) = scan_ollama_models_readonly(max_bytes);
            let (lmstudio_models, lmstudio_store_found) =
                scan_lmstudio_models_readonly(max_bytes, auto_discover);
            let (hf_models, hf_store_found) = if auto_discover {
                scan_huggingface_gguf_readonly(max_bytes)
            } else {
                (Vec::new(), false)
            };
            let (llamacpp_models, llamacpp_store_found) = if auto_discover {
                scan_llamacpp_cache_readonly(max_bytes)
            } else {
                (Vec::new(), false)
            };
            let (jan_models, jan_store_found) = if auto_discover {
                scan_jan_models_readonly(max_bytes)
            } else {
                (Vec::new(), false)
            };
            let (gpt4all_models, gpt4all_store_found) = if auto_discover {
                scan_gpt4all_models_readonly(max_bytes)
            } else {
                (Vec::new(), false)
            };
            let (downloads_models, downloads_store_found) = if auto_discover {
                scan_downloads_gguf_readonly(max_bytes)
            } else {
                (Vec::new(), false)
            };
            let local_models = scan_user_model_dirs_readonly(&extra_dirs, max_bytes);

            let ollama_count = ollama_models.len();
            let lmstudio_count = lmstudio_models.len();
            let hf_count = hf_models.len();
            let llamacpp_count = llamacpp_models.len();
            let jan_count = jan_models.len();
            let gpt4all_count = gpt4all_models.len();
            let downloads_count = downloads_models.len();

            let discovered = dedup_discovered_models(
                ollama_models
                    .into_iter()
                    .chain(lmstudio_models)
                    .chain(hf_models)
                    .chain(llamacpp_models)
                    .chain(jan_models)
                    .chain(gpt4all_models)
                    .chain(downloads_models)
                    .chain(local_models),
                MAX_DISCOVERED_MODELS,
            );

            let runtime = inspect_runtime_status(&cfg_clone, &hardware, root.as_deref());
            let detected_engines = build_detected_engines(
                &hardware,
                &runtime,
                auto_discover,
                ollama_running,
                ollama_store_found,
                ollama_count,
                lmstudio_running,
                lmstudio_store_found,
                lmstudio_count,
                hf_store_found,
                hf_count,
                llamacpp_store_found,
                llamacpp_count,
                jan_store_found,
                jan_count,
                gpt4all_store_found,
                gpt4all_count,
                downloads_store_found,
                downloads_count,
            );
            let existing = ExistingInferenceStatus {
                ollama_running,
                ollama_version,
                ollama_store_found,
                lmstudio_store_found,
                lmstudio_running,
                auto_discover_enabled: auto_discover,
                detected_engines,
            };
            (hardware, existing, runtime, discovered)
        })
        .await
        .unwrap_or_else(|_| {
            let hardware = fallback_hardware();
            let runtime = inspect_runtime_status(node_cfg, &hardware, runtime_dir.as_deref());
            (
                hardware,
                ExistingInferenceStatus {
                    ollama_running: false,
                    ollama_version: None,
                    ollama_store_found: false,
                    lmstudio_store_found: false,
                    lmstudio_running: false,
                    auto_discover_enabled: auto_discover,
                    detected_engines: Vec::new(),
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

/// Publish the verified path and its digest together, leaving the previous
/// runtime usable if the download, extraction or config write fails.
pub(crate) fn persist_runtime_pin(
    store: &crate::node_config::NodeConfigStore,
    binary: PathBuf,
    sha256: String,
) -> Result<NodeConfig> {
    store.update(|cfg| {
        cfg.llama_server_binary = Some(binary);
        cfg.llama_server_sha256 = Some(sha256);
        Ok(())
    })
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

    let url = asset.download_url();
    let resp = client
        .get(&url)
        .send()
        .await
        .with_context(|| format!("failed to download {}", asset.filename))?;
    if !resp.status().is_success() {
        bail!(
            "download failed for {} with HTTP {}",
            asset.filename,
            resp.status()
        );
    }
    if let Some(len) = resp.content_length() {
        if len > MAX_RUNTIME_ARCHIVE_BYTES {
            bail!(
                "remote archive {} exceeds safety cap ({len} > {MAX_RUNTIME_ARCHIVE_BYTES})",
                asset.filename
            );
        }
    }

    let archive_ext = if is_zip_archive(asset.filename) {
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
    if total != asset.size_bytes || actual_sha256 != asset.sha256 {
        let _ = fs::remove_file(&tmp_archive);
        bail!(
            "archive verification failed for {}: expected {} bytes and SHA-256 {}, got {total} bytes and SHA-256 {actual_sha256}",
            asset.filename,
            asset.size_bytes,
            asset.sha256
        );
    }

    let dest_dir = root.join(format!("{}-{}", asset.tag, asset.platform_id));
    let extract_res = tokio::task::spawn_blocking(move || -> Result<(PathBuf, String)> {
        let res = extract_verified_runtime_archive(&tmp_archive, &dest_dir);
        let _ = fs::remove_file(&tmp_archive);
        let binary = res?;
        verify_executable_file(&binary)?;
        let bin_sha = sha256_file_hex(&binary)?;
        Ok((binary, bin_sha))
    })
    .await
    .context("runtime extraction task failed")??;

    Ok((extract_res.0, extract_res.1, asset))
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

/// Managed directories are named `<release>-<platform>`. Custom paths
/// outside the runtime root do not imply a version or consent to replace it.
fn managed_runtime_tag<'a>(pinned: &'a Path, rt_dir: &Path) -> Option<(&'a str, u32)> {
    let rel = pinned.strip_prefix(rt_dir).ok()?;
    let dir = rel.components().next()?.as_os_str().to_str()?;
    let (tag, _) = dir.split_once('-')?;
    let build = tag.strip_prefix('b')?.parse().ok()?;
    Some((tag, build))
}

fn inspect_runtime_status(
    node_cfg: &NodeConfig,
    hardware: &HardwareCapability,
    runtime_dir: Option<&Path>,
) -> RuntimeBinaryStatus {
    let downloadable = select_pinned_asset(&hardware.os, &hardware.arch, &hardware.gpu_backend);

    if let Some(pinned) = &node_cfg.llama_server_binary {
        let installed = runtime_dir.and_then(|root| managed_runtime_tag(pinned, root));
        let verified = match (
            verify_executable_file(pinned),
            &node_cfg.llama_server_sha256,
        ) {
            (Ok(()), Some(expected)) => match sha256_file_hex(pinned) {
                Ok(actual) if actual.eq_ignore_ascii_case(expected) => "ready",
                Ok(_) => "tampered",
                Err(_) => "not_installed",
            },
            (Ok(()), None) => "ready",
            (Err(_), _) => "not_installed",
        };
        return RuntimeBinaryStatus {
            status: verified.to_string(),
            update_available: verified == "ready"
                && downloadable.is_some()
                && installed.is_some_and(|(_, build)| {
                    build
                        < PINNED_LLAMA_CPP_TAG[1..]
                            .parse::<u32>()
                            .expect("numeric pinned build")
                }),
            installed_tag: installed.map(|(tag, _)| tag.to_owned()),
            latest_tag: PINNED_LLAMA_CPP_TAG.to_owned(),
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
        installed_tag: None,
        latest_tag: PINNED_LLAMA_CPP_TAG.to_owned(),
        update_available: false,
        pinned_path: None,
        pinned_sha256: None,
        detected_path: detected.map(|p| p.display().to_string()),
        downloadable_tag: downloadable.map(|a| a.tag.to_string()),
        downloadable_backend: downloadable.map(|a| a.backend.to_string()),
        downloadable_size_bytes: downloadable.map(|a| a.size_bytes),
    }
}

/// Locate an already-installed pinned `llama-server` executable inside
/// LUCID's own private runtime directory so zero-CLI helper/cluster mode works
/// automatically even before `llama_server_binary` is manually written to `node.toml`.
pub fn find_installed_pinned_llama_server() -> Option<PathBuf> {
    let rt_dir = default_runtime_dir().ok()?;
    find_installed_pinned_llama_server_in(&rt_dir)
}

/// Locate an already-installed pinned `llama-server` executable inside
/// an explicit runtime directory.
pub fn find_installed_pinned_llama_server_in(rt_dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(rt_dir).ok()?;
    let tags = [PINNED_LLAMA_CPP_TAG, LEGACY_PINNED_LLAMA_CPP_TAG];
    let exe_name = llama_server_exe_name();
    let mut dirs: Vec<_> = entries
        .flatten()
        .map(|e| e.path())
        .filter_map(|path| {
            let (tag, _) = managed_runtime_tag(&path, rt_dir)?;
            let priority = tags.iter().position(|&known| known == tag)?;
            path.is_dir().then_some((priority, path))
        })
        .collect();
    dirs.sort();
    for (_, dir) in dirs {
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
    if let Some(home) = dirs::home_dir() {
        candidates.push(
            home.join(".local")
                .join("bin")
                .join(llama_server_exe_name()),
        );
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
            candidates.push(
                PathBuf::from(local_app_data)
                    .join("llama.cpp")
                    .join("llama-server.exe"),
            );
        }
        if let Some(program_files) = std::env::var_os("ProgramFiles") {
            candidates.push(
                PathBuf::from(program_files)
                    .join("llama.cpp")
                    .join("llama-server.exe"),
            );
        }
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

fn detect_installed_binary(candidates: &[PathBuf]) -> Option<String> {
    for path in candidates {
        if let Ok(canon) = path.canonicalize() {
            if verify_executable_file(&canon).is_ok() {
                return Some(canon.display().to_string());
            }
        }
    }
    None
}

fn detect_installed_ollama_binary() -> Option<String> {
    let mut candidates = vec![
        PathBuf::from("/opt/homebrew/bin/ollama"),
        PathBuf::from("/usr/local/bin/ollama"),
        PathBuf::from("/usr/bin/ollama"),
        PathBuf::from("/Applications/Ollama.app/Contents/Resources/ollama"),
    ];
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join(".local").join("bin").join("ollama"));
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
            candidates.push(
                PathBuf::from(local_app_data)
                    .join("Programs")
                    .join("Ollama")
                    .join("ollama.exe"),
            );
        }
    }
    detect_installed_binary(&candidates)
}

fn detect_installed_lmstudio_binary() -> Option<String> {
    let mut candidates = vec![PathBuf::from(
        "/Applications/LM Studio.app/Contents/MacOS/LM Studio",
    )];
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join(".lmstudio").join("bin").join("lms"));
        candidates.push(
            home.join(".cache")
                .join("lm-studio")
                .join("bin")
                .join("lms"),
        );
        candidates.push(
            home.join("Applications")
                .join("LM Studio.app")
                .join("Contents")
                .join("MacOS")
                .join("LM Studio"),
        );
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
            candidates.push(
                PathBuf::from(local_app_data)
                    .join("LM-Studio")
                    .join("LM Studio.exe"),
            );
        }
    }
    detect_installed_binary(&candidates)
}

fn detect_installed_mlx_binary() -> Option<String> {
    if !(cfg!(target_os = "macos") && cfg!(target_arch = "aarch64")) {
        return None;
    }
    let mut candidates = vec![
        PathBuf::from("/opt/homebrew/bin/mlx_lm.server"),
        PathBuf::from("/usr/local/bin/mlx_lm.server"),
    ];
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join(".local").join("bin").join("mlx_lm.server"));
    }
    detect_installed_binary(&candidates)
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

async fn probe_local_lmstudio_running() -> bool {
    let Ok(client) = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_millis(300))
        .build()
    else {
        return false;
    };
    let Ok(resp) = client.get("http://127.0.0.1:1234/v1/models").send().await else {
        return false;
    };
    resp.status().is_success()
}

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;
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
    evaluate_contribution_profile_for(
        gpu_backend,
        false,
        total_memory_bytes,
        gpu_vram_bytes,
        free_disk_bytes,
    )
}

/// [`evaluate_contribution_profile`] with the option to treat the GPU as
/// integrated (unified/shared memory). An integrated adapter has no dedicated
/// VRAM pool, so its budgets follow physical RAM: the same 50% recommended /
/// 75% maximum of RAM as Apple Silicon unified memory. Dedicated GPUs keep the
/// 75% / 90% VRAM budget.
fn evaluate_contribution_profile_for(
    gpu_backend: &str,
    integrated: bool,
    total_memory_bytes: u64,
    gpu_vram_bytes: Option<u64>,
    free_disk_bytes: u64,
) -> ContributionProfile {
    let disk_reserve = MIN_OS_DISK_RESERVE_BYTES.max(free_disk_bytes / 10);
    let max_disk_budget_bytes = round_down_gib(free_disk_bytes.saturating_sub(disk_reserve));

    let unified = gpu_backend == "metal" || (integrated && gpu_backend != "cpu");
    let (can_contribute, recommended_mem, max_mem) = if unified {
        if total_memory_bytes >= MIN_UNIFIED_CONTRIBUTE_BYTES {
            let max_m = round_down_gib((total_memory_bytes as f64 * 0.75) as u64).max(GIB);
            let rec_m = round_down_gib((total_memory_bytes as f64 * 0.50) as u64).clamp(GIB, max_m);
            (true, rec_m, max_m)
        } else {
            (false, 0, 0)
        }
    } else {
        match gpu_backend {
            "cuda" | "vulkan" | "rocm" => match gpu_vram_bytes {
                Some(vram) if vram >= MIN_VRAM_CONTRIBUTE_BYTES => {
                    let max_m = round_down_gib((vram as f64 * 0.90) as u64).max(GIB);
                    let rec_m = round_down_gib((vram as f64 * 0.75) as u64).clamp(GIB, max_m);
                    (true, rec_m, max_m)
                }
                _ => (false, 0, 0),
            },
            _ => (false, 0, 0),
        }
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

fn probe_hardware_blocking(llama_server: Option<(&Path, Option<&str>)>) -> HardwareCapability {
    let mut sys = System::new();
    sys.refresh_memory();
    sys.refresh_cpu_list(sysinfo::CpuRefreshKind::new());

    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let cpu_cores = sys.cpus().len().max(1);
    let total_memory_bytes = sys.total_memory();
    let available_memory_bytes = sys.available_memory();

    let (gpu_backend, gpu_name, gpu_vram_bytes, gpu_count, gpu_integrated) =
        detect_gpu_blocking(&os, &arch, total_memory_bytes, llama_server);
    let device_name = detect_device_name_blocking(&os);
    let free_disk_bytes = detect_free_disk_bytes_blocking();
    let profile = evaluate_contribution_profile_for(
        &gpu_backend,
        gpu_integrated,
        total_memory_bytes,
        gpu_vram_bytes,
        free_disk_bytes,
    );

    let recommended_max_model_bytes = match gpu_backend.as_str() {
        "metal" => (total_memory_bytes as f64 * 0.65) as u64,
        "cuda" | "vulkan" if gpu_integrated => (total_memory_bytes as f64 * 0.65) as u64,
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
/// the pinned runtime under `runtime_dir` (LUCID's own runtime root when
/// `None`). The caller still verifies the binary before running it.
fn resolve_llama_server_for_probe(cfg: &NodeConfig, runtime_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = cfg.llama_server_binary.as_deref() {
        if path.is_absolute() {
            return Some(path.to_path_buf());
        }
    }
    match runtime_dir {
        Some(root) => find_installed_pinned_llama_server_in(root),
        None => find_installed_pinned_llama_server(),
    }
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
    /// Vulkan physical device type as ggml-vulkan reports it in its verbose
    /// log line (`uma: 1` = `eIntegratedGpu`, `uma: 0` = discrete). `None`
    /// when the listing did not carry the flag (non-Vulkan backend).
    pub integrated: Option<bool>,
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

/// Parse the `uma: 0/1` Vulkan physical device types from verbose
/// `ggml_vulkan: <index> = <name> (<driver>) | uma: <0|1> | ...` log lines.
/// The index is the same logical `VulkanN` index `--list-devices` prints.
fn parse_vulkan_uma_flags(output: &str) -> HashMap<u32, bool> {
    let mut flags = HashMap::new();
    for line in output.lines() {
        let Some((_, rest)) = line.split_once("ggml_vulkan: ") else {
            continue;
        };
        let Some((index, tail)) = rest.split_once(" = ") else {
            continue;
        };
        let Ok(index) = index.trim().parse::<u32>() else {
            continue;
        };
        let Some((_, after)) = tail.split_once("| uma: ") else {
            continue;
        };
        match after.trim_start().chars().next() {
            Some('1') => {
                flags.insert(index, true);
            }
            Some('0') => {
                flags.insert(index, false);
            }
            _ => {}
        }
    }
    flags
}

/// Parse `llama-server --list-devices` output. Device lines look like
/// `  Vulkan0: NVIDIA GeForce RTX 5070 Ti (16303 MiB, 15800 MiB free)`;
/// header and blank lines are ignored. Verbose `ggml_vulkan` lines supply
/// each Vulkan device's `uma` flag.
fn parse_llama_list_devices(output: &str) -> Vec<LlamaDevice> {
    let uma_flags = parse_vulkan_uma_flags(output);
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
        let integrated = if backend.eq_ignore_ascii_case("vulkan") {
            uma_flags.get(&index).copied()
        } else if backend.eq_ignore_ascii_case("cuda") {
            // CUDA devices are discrete GPUs; there is no integrated CUDA
            // device on Windows x86_64.
            Some(false)
        } else {
            None
        };
        devices.push(LlamaDevice {
            backend,
            index,
            name: name.to_string(),
            total_mib,
            integrated,
        });
    }
    devices
}

/// Wall-clock budget for the read-only `--list-devices` probe.
const LLAMA_LIST_DEVICES_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Why a probe subprocess returned no usable output.
#[derive(Debug, Clone, PartialEq, Eq)]
enum CommandFailure {
    Spawn(std::io::ErrorKind),
    Timeout(std::time::Duration),
    Exit(Option<i32>),
}

impl CommandFailure {
    /// Plain reason text for logs; never includes a path.
    fn reason(&self) -> String {
        match self {
            CommandFailure::Spawn(kind) => format!("could not start the probe ({kind})"),
            CommandFailure::Timeout(timeout) => {
                format!("timed out after {} s", timeout.as_secs())
            }
            CommandFailure::Exit(Some(code)) => format!("exited with status {code}"),
            CommandFailure::Exit(None) => "was terminated by a signal".to_string(),
        }
    }
}

/// Run a prepared child process with stdout/stderr captured and a hard
/// wall-clock timeout. The child must exit with status 0 before the deadline;
/// on timeout it is killed and reaped (and the pipe readers joined).
fn run_command_with_timeout(
    cmd: &mut std::process::Command,
    timeout: std::time::Duration,
) -> Result<std::process::Output, CommandFailure> {
    fn drain<R: Read + Send + 'static>(pipe: Option<R>) -> std::thread::JoinHandle<Vec<u8>> {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut pipe) = pipe {
                let _ = pipe.read_to_end(&mut buf);
            }
            buf
        })
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let spawned = match cmd.spawn() {
        // ETXTBSY (26 on Unix): a test fixture script written in parallel was
        // still open for writing in a forking sibling process. Retry once.
        Err(error) if cfg!(unix) && error.raw_os_error() == Some(26) => {
            std::thread::sleep(std::time::Duration::from_millis(20));
            cmd.spawn()
        }
        other => other,
    };
    let mut child = spawned.map_err(|error| CommandFailure::Spawn(error.kind()))?;
    let stdout_reader = drain(child.stdout.take());
    let stderr_reader = drain(child.stderr.take());
    let deadline = std::time::Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_reader.join();
                let _ = stderr_reader.join();
                return Err(CommandFailure::Timeout(timeout));
            }
        }
    };
    let stdout = stdout_reader
        .join()
        .map_err(|_| CommandFailure::Exit(None))?;
    let stderr = stderr_reader
        .join()
        .map_err(|_| CommandFailure::Exit(None))?;
    if !status.success() {
        return Err(CommandFailure::Exit(status.code()));
    }
    Ok(std::process::Output {
        status,
        stdout,
        stderr,
    })
}

/// Log a rejected or failed device probe. The reason never carries a path so
/// nothing outside the runtime directory can leak into logs.
fn warn_probe_failure(reason: &str) {
    tracing::warn!(
        reason,
        "llama-server device probe failed; continuing without a pinned GPU device"
    );
}

/// Run `<llama-server> [--rpc <rpc>] -v --list-devices` from the binary's own
/// directory (ggml searches the current working directory for `ggml-*.dll`
/// plugins on Windows) with a fixed minimal environment and a 5 s timeout.
/// `-v` must precede `--list-devices`: the verbose `ggml_vulkan` lines carry
/// each device's `uma` flag (Vulkan physical device type), and
/// `--list-devices` exits during argument parsing.
fn run_llama_list_devices(binary: &Path, rpc: Option<&str>) -> Result<Vec<LlamaDevice>, String> {
    let directory = binary
        .parent()
        .ok_or_else(|| "llama-server --list-devices could not resolve its directory".to_string())?;
    let mut cmd = std::process::Command::new(binary);
    hide_windows_console(&mut cmd);
    apply_minimal_tool_env(&mut cmd);
    cmd.current_dir(directory);
    if let Some(rpc) = rpc {
        cmd.arg("--rpc").arg(rpc);
    }
    cmd.arg("-v").arg("--list-devices").stdin(Stdio::null());
    let label = if rpc.is_some() {
        "llama-server --rpc --list-devices"
    } else {
        "llama-server --list-devices"
    };
    let out = run_command_with_timeout(&mut cmd, LLAMA_LIST_DEVICES_TIMEOUT)
        .map_err(|failure| format!("{label} {}", failure.reason()))?;
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    // Some ggml builds print the device list to stderr.
    text.push('\n');
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    let devices = parse_llama_list_devices(&text);
    if devices.is_empty() {
        Err(format!("{label} listed no GPU devices"))
    } else {
        Ok(devices)
    }
}

/// `--list-devices` for a verified binary, with a failure logged through
/// [`warn_probe_failure`].
fn query_llama_devices(binary: &Path) -> Option<Vec<LlamaDevice>> {
    match run_llama_list_devices(binary, None) {
        Ok(devices) => Some(devices),
        Err(reason) => {
            warn_probe_failure(&reason);
            None
        }
    }
}

/// Verify the binary the way the startup probe does: regular file, parent
/// directory not a symlink, canonical path, optional pinned digest. Returns
/// the canonical path or a path-free reason.
fn verify_llama_binary(binary: &Path, expected_sha256: Option<&str>) -> Result<PathBuf, String> {
    let metadata = fs::symlink_metadata(binary)
        .map_err(|error| format!("cannot inspect the llama-server binary ({})", error.kind()))?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err("llama-server binary is a symlink or not a regular file".to_string());
    }
    let parent = binary
        .parent()
        .ok_or_else(|| "llama-server directory is missing".to_string())?;
    let parent_metadata = fs::symlink_metadata(parent).map_err(|error| {
        format!(
            "cannot inspect the llama-server directory ({})",
            error.kind()
        )
    })?;
    if parent_metadata.file_type().is_symlink() || !parent_metadata.is_dir() {
        return Err("llama-server directory is a symlink or not a directory".to_string());
    }
    let canonical = binary
        .canonicalize()
        .map_err(|error| format!("cannot resolve the llama-server path ({})", error.kind()))?;
    if let Some(expected) = expected_sha256 {
        let actual = sha256_file_hex(&canonical)
            .map_err(|_| "cannot hash the llama-server binary".to_string())?;
        if !actual.eq_ignore_ascii_case(expected.trim()) {
            return Err("llama-server SHA-256 does not match the pinned digest".to_string());
        }
    }
    Ok(canonical)
}

/// The one verified path to `llama-server --list-devices`: canonicalize the
/// binary, reject a symlink binary or parent directory, verify
/// `expected_sha256` when the node pins the runtime, then run the cached
/// probe. A tampered or unverifiable binary is never executed. Every
/// rejection is logged with its reason (no paths, no secrets).
fn verified_llama_devices(
    binary: &Path,
    expected_sha256: Option<&str>,
) -> Option<Vec<LlamaDevice>> {
    let canonical = match verify_llama_binary(binary, expected_sha256) {
        Ok(canonical) => canonical,
        Err(reason) => {
            warn_probe_failure(&reason);
            return None;
        }
    };
    llama_list_devices_cached(&canonical)
}

/// `--device` value for one `llama-server` spawn that has `--rpc` endpoints.
/// The RPC device names are never guessed from the endpoint count (a helper
/// can expose several GPUs, endpoints can repeat, and an unreachable helper
/// registers nothing): the verified binary is asked with
/// `--rpc <endpoints> -v --list-devices` (same verification, working
/// directory, timeout and kill+wait helper as the startup probe), and every
/// `RPC*` device it lists goes ahead of the pinned local device in listed
/// order. `None` means the pin is skipped for this spawn (no `--device`,
/// upstream's default selection) and one warning is logged: a guessed list
/// would change which helper gets which tensor-split weight or make
/// llama-server exit with "invalid device". Blocking: callers on async
/// threads must call it from `tokio::task::spawn_blocking`.
pub fn rpc_spawn_device_argument(
    binary: &Path,
    expected_sha256: Option<&str>,
    rpc_servers: &[String],
    local_device: &str,
) -> Option<String> {
    if rpc_servers.is_empty() {
        return Some(local_device.to_string());
    }
    let skip = |reason: &str| -> Option<String> {
        tracing::warn!(
            reason,
            "local GPU pin skipped for this spawn; llama-server runs with its default device selection"
        );
        None
    };
    let normalized: Vec<&str> = rpc_servers.iter().map(|server| server.trim()).collect();
    let mut seen = std::collections::HashSet::with_capacity(normalized.len());
    for endpoint in &normalized {
        if endpoint.is_empty() || !seen.insert(*endpoint) {
            return skip("the --rpc endpoint list has an empty or duplicate entry");
        }
    }
    if crate::worker_llama::validate_loopback_rpc_servers(rpc_servers).is_err() {
        return skip("the --rpc endpoint list is not a valid loopback list");
    }
    let canonical = match verify_llama_binary(binary, expected_sha256) {
        Ok(canonical) => canonical,
        Err(reason) => return skip(&reason),
    };
    let joined = normalized.join(",");
    let listed = match run_llama_list_devices(&canonical, Some(&joined)) {
        Ok(devices) => devices,
        Err(reason) => return skip(&reason),
    };
    match rpc_pinned_device_list(rpc_servers, &listed, local_device) {
        Some(device_list) => Some(device_list),
        None => skip("the listed RPC devices do not match the --rpc endpoints one-to-one"),
    }
}

/// `--list-devices` for a canonical `binary`, cached until the binary changes
/// on disk.
fn llama_list_devices_cached(binary: &Path) -> Option<Vec<LlamaDevice>> {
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

/// Hardware facts used to tell a dedicated GPU from one that shares system
/// RAM. The name string is only consulted when none of these facts decides.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct GpuMemoryFacts {
    /// Vulkan physical device type from ggml-vulkan (`uma: 1` = integrated).
    vulkan_uma: Option<bool>,
    /// Windows registry `HardwareInformation.qwMemorySize` for this adapter.
    registry_dedicated_bytes: Option<u64>,
    /// Physical RAM installed on this machine (0 when unknown).
    total_ram_bytes: u64,
}

/// True when the GPU has no dedicated VRAM pool of its own. Checked in order:
///
/// 1. the Vulkan device type (`uma`) reported by ggml-vulkan, when present;
/// 2. the reported claim against the Windows-registry dedicated memory: a
///    dedicated card reports only its device-local heap, while an integrated
///    device's listing sums every heap (ggml-vulkan), so a claim far above
///    the registry figure includes shared memory;
/// 3. a claim that is more than 3/5 of physical RAM is shared memory. This
///    only applies to names that are not recognized discrete cards: on the
///    registry path the claim IS the card's own registry dedicated memory, and
///    a discrete card (RX 6800 16 GB on 24 GB RAM, RTX 5090 32 GB on 32 GB
///    RAM) legitimately has more VRAM than 3/5 of RAM. For a recognized
///    discrete card the claim is never treated as shared, so no rule can give
///    it a budget above its own dedicated memory. It stays on for unknown and
///    integrated-looking names (an APU with a large carve-out);
/// 4. the adapter name, only as a last tie-break.
fn gpu_is_integrated(
    name: &str,
    claimed_dedicated_bytes: Option<u64>,
    facts: GpuMemoryFacts,
) -> bool {
    if let Some(uma) = facts.vulkan_uma {
        return uma;
    }
    if let (Some(claim), Some(registry)) = (claimed_dedicated_bytes, facts.registry_dedicated_bytes)
    {
        let tolerance = std::cmp::max(registry / 10, 256 * MIB);
        if claim > registry.saturating_add(tolerance) {
            return true;
        }
    }
    if let Some(claim) = claimed_dedicated_bytes {
        if facts.total_ram_bytes > 0
            && claim > facts.total_ram_bytes.saturating_mul(3) / 5
            && !is_discrete_gpu_name(name)
        {
            return true;
        }
    }
    !is_discrete_gpu_name(name)
}

/// Last-resort name check used only when no hardware fact decides. Returns
/// `false` (integrated) for names it does not recognize, the safe side.
fn is_discrete_gpu_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower.contains("nvidia") || lower.contains("geforce") {
        return true;
    }
    if lower.contains("intel") {
        return intel_name_is_discrete(&lower);
    }
    if lower.contains("amd") || lower.contains("radeon") {
        return amd_name_is_discrete(&lower);
    }
    false
}

/// Intel UHD/Iris and Core Ultra "Arc(TM) Graphics" / "Arc(TM) 140V GPU" /
/// "Arc(TM) Pro 140T" adapters are integrated; discrete Arc cards carry an
/// A/B model number (`A770`, `B580`, `Pro A60`), so "pro" alone is not enough.
fn intel_name_is_discrete(lower: &str) -> bool {
    if lower.contains("uhd") || lower.contains("hd graphics") || lower.contains("iris") {
        return false;
    }
    let Some((_, rest)) = lower.split_once("arc") else {
        return false;
    };
    rest.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|token| {
            matches!(token.len(), 3 | 4)
                && token.starts_with(|c: char| c.is_ascii_alphabetic())
                && token[1..].chars().all(|c| c.is_ascii_digit())
        })
}

/// AMD integrated graphics (Radeon(TM) Graphics, 780M, 8060S, Vega 8/11
/// Graphics, Radeon Pro Graphics APU) return `false`; Radeon RX without
/// "Graphics" (RX 7900 XTX, RX Vega 64), Radeon Pro / AI PRO with a model
/// number, FirePro, Radeon VII and old R9/R7/HD cards return `true`.
fn amd_name_is_discrete(lower: &str) -> bool {
    if lower.contains("vega") && lower.contains("graphics") {
        return false;
    }
    let has_model_number = lower.chars().any(|c| c.is_ascii_digit());
    if lower.contains("firepro") || lower.contains("radeon vii") {
        return true;
    }
    if lower.contains("pro") && has_model_number {
        return true;
    }
    if lower.contains("rx") && !lower.contains("graphics") {
        return true;
    }
    if lower.contains("graphics") {
        return false;
    }
    [" r9 ", " r7 ", "hd 7", "hd 6", "hd 5"]
        .iter()
        .any(|marker| lower.contains(marker))
}

/// Ranking key shared by the `--list-devices` and registry paths: a discrete
/// GPU always beats an integrated one, then the larger memory wins.
fn gpu_selection_key(integrated: bool, memory_bytes: u64) -> (bool, u64) {
    (!integrated, memory_bytes)
}

/// Facts for one listed `llama-server` device.
fn llama_device_facts(
    device: &LlamaDevice,
    adapters: &[WindowsDisplayAdapter],
    total_ram_bytes: u64,
) -> GpuMemoryFacts {
    let registry = adapters
        .iter()
        .find(|a| a.present && !a.disabled && a.name.eq_ignore_ascii_case(&device.name))
        .or_else(|| {
            adapters
                .iter()
                .find(|a| a.name.eq_ignore_ascii_case(&device.name))
        });
    GpuMemoryFacts {
        vulkan_uma: device.integrated,
        registry_dedicated_bytes: registry.and_then(|a| a.dedicated_memory_bytes),
        total_ram_bytes,
    }
}

/// The device llama.cpp should use when several are listed: discrete before
/// integrated, then largest memory, lowest index on a tie.
fn select_llama_gpu_device<'a>(
    devices: &'a [LlamaDevice],
    adapters: &[WindowsDisplayAdapter],
    total_ram_bytes: u64,
) -> Option<&'a LlamaDevice> {
    devices
        .iter()
        .filter(|d| is_gpu_backend(&d.backend))
        .max_by(|a, b| {
            let key = |d: &LlamaDevice| {
                let listed_bytes = d.total_mib.map(|mib| mib.saturating_mul(MIB));
                let facts = llama_device_facts(d, adapters, total_ram_bytes);
                let integrated = gpu_is_integrated(&d.name, listed_bytes, facts);
                gpu_selection_key(integrated, d.total_mib.unwrap_or(0))
            };
            key(a).cmp(&key(b)).then_with(|| b.index.cmp(&a.index))
        })
}

/// Registry adapter list and physical RAM for the device-command path,
/// queried once per process (only multi-adapter Windows hosts need it).
fn windows_machine_facts() -> (Vec<WindowsDisplayAdapter>, u64) {
    static FACTS: std::sync::OnceLock<(Vec<WindowsDisplayAdapter>, u64)> =
        std::sync::OnceLock::new();
    FACTS
        .get_or_init(|| {
            let adapters = query_windows_display_adapters().unwrap_or_default();
            let mut sys = System::new();
            sys.refresh_memory();
            (adapters, sys.total_memory())
        })
        .clone()
}

/// The `--device` value (`VulkanN`) LUCID should pass on Windows, or `None`
/// when there is nothing to choose (one Vulkan device, CUDA runtime, or no
/// listing). `VulkanN` is the device name llama.cpp prints in
/// `--list-devices`; `GGML_VK_VISIBLE_DEVICES` instead indexes the raw Vulkan
/// adapter list before ggml filters and dedups, so it can pin the wrong GPU.
pub fn windows_vulkan_device_selection(
    llama_server: &Path,
    expected_sha256: Option<&str>,
) -> Option<String> {
    let devices = verified_llama_devices(llama_server, expected_sha256)?;
    if devices
        .iter()
        .any(|d| d.backend.eq_ignore_ascii_case("cuda"))
        || devices
            .iter()
            .filter(|d| d.backend.eq_ignore_ascii_case("vulkan"))
            .count()
            < 2
    {
        return None;
    }
    let (adapters, total_ram_bytes) = windows_machine_facts();
    vulkan_device_argument(&devices, &adapters, total_ram_bytes)
}

/// Pure selection for [`windows_vulkan_device_selection`]: the listed device
/// name of the best Vulkan adapter when a Windows Vulkan build lists several
/// and no CUDA family.
fn vulkan_device_argument(
    devices: &[LlamaDevice],
    adapters: &[WindowsDisplayAdapter],
    total_ram_bytes: u64,
) -> Option<String> {
    if devices
        .iter()
        .any(|d| d.backend.eq_ignore_ascii_case("cuda"))
    {
        return None;
    }
    let vulkan: Vec<LlamaDevice> = devices
        .iter()
        .filter(|d| d.backend.eq_ignore_ascii_case("vulkan"))
        .cloned()
        .collect();
    if vulkan.len() < 2 {
        return None;
    }
    select_llama_gpu_device(&vulkan, adapters, total_ram_bytes)
        .map(|d| format!("Vulkan{}", d.index))
}

/// Build the `--device` value for a sharded spawn from the devices
/// `llama-server --rpc <endpoints> -v --list-devices` actually lists: every
/// `RPC*` device in listed order (helpers first, matching the
/// `--tensor-split` weights), then the pinned local device.
///
/// `None` means the names cannot be derived safely (a helper exposing
/// several GPUs, a duplicate endpoint, an unreachable helper): the caller
/// must then omit `--device` and let llama.cpp pick its default device set.
pub fn rpc_pinned_device_list(
    endpoints: &[String],
    listed: &[LlamaDevice],
    local_device: &str,
) -> Option<String> {
    let mut unique: Vec<&str> = Vec::with_capacity(endpoints.len());
    for endpoint in endpoints {
        let trimmed = endpoint.trim();
        if trimmed.is_empty() || unique.contains(&trimmed) {
            return None;
        }
        unique.push(trimmed);
    }
    if unique.is_empty() {
        return Some(local_device.to_string());
    }
    let mut names: Vec<String> = listed
        .iter()
        .filter(|device| device.backend.eq_ignore_ascii_case("rpc"))
        .map(|device| format!("RPC{}", device.index))
        .collect();
    if names.len() != unique.len() {
        return None;
    }
    names.push(local_device.to_string());
    Some(names.join(","))
}

/// Summary `(backend, name, dedicated VRAM, device count, integrated)` from a
/// `--list-devices` listing.
type LlamaGpuSummary = (String, Option<String>, Option<u64>, u32, bool);

/// Build a [`LlamaGpuSummary`] from a `--list-devices` listing: the devices
/// llama.cpp uses, not the adapters Windows reports. An integrated GPU's
/// Vulkan "total" sums shared system memory heaps, so it reports no dedicated
/// VRAM here. A discrete GPU's dedicated VRAM never exceeds its
/// Windows-registry dedicated figure.
fn summarize_llama_devices(
    devices: &[LlamaDevice],
    adapters: &[WindowsDisplayAdapter],
    total_ram_bytes: u64,
) -> Option<LlamaGpuSummary> {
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
    let selected = select_llama_gpu_device(&active, adapters, total_ram_bytes)?;
    // Several Vulkan devices: LUCID pins llama-server and ggml-rpc-server to
    // the single best one with `--device VulkanN` (see
    // `windows_vulkan_device_selection`), so the split rule sees one device.
    let count = if backend.eq_ignore_ascii_case("vulkan") && active.len() > 1 {
        1
    } else {
        u32::try_from(active.len()).unwrap_or(u32::MAX)
    };
    let listed_bytes = selected.total_mib.map(|mib| mib.saturating_mul(MIB));
    let facts = llama_device_facts(selected, adapters, total_ram_bytes);
    let integrated = gpu_is_integrated(&selected.name, listed_bytes, facts);
    let dedicated_vram = if integrated {
        None
    } else {
        listed_bytes.map(|listed| {
            facts
                .registry_dedicated_bytes
                .map_or(listed, |registry| listed.min(registry))
        })
    };
    Some((
        backend.to_string(),
        Some(selected.name.clone()),
        dedicated_vram,
        count,
        integrated,
    ))
}

/// `(backend, GPU name, dedicated VRAM, GPU device count, integrated)`.
/// `integrated` is true for adapters that share system RAM (Intel UHD/Iris,
/// AMD APU graphics): they have no dedicated VRAM pool.
fn detect_gpu_blocking(
    os: &str,
    arch: &str,
    total_memory_bytes: u64,
    llama_server: Option<(&Path, Option<&str>)>,
) -> (String, Option<String>, Option<u64>, u32, bool) {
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
        return ("metal".to_string(), chip, None, 1, false);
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
                        return (backend.to_string(), Some(name), vram, devices, false);
                    }
                }
            }
        }
    }

    if os == "windows" {
        // Registry facts classify each adapter (dedicated vs shared memory,
        // dedicated-memory ceiling) for both the llama listing and fallback.
        let adapters = query_windows_display_adapters();
        // The managed `llama-server` reports the devices llama.cpp really
        // sees; Windows' display-adapter list includes adapters it ignores.
        if let Some((binary, expected_sha256)) = llama_server {
            if let Some(devices) = verified_llama_devices(binary, expected_sha256) {
                if let Some((backend, name, vram, count, integrated)) = summarize_llama_devices(
                    &devices,
                    adapters.as_deref().unwrap_or(&[]),
                    total_memory_bytes,
                ) {
                    return (backend, name, vram, count, integrated);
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
                        return ("cuda".to_string(), Some(name), vram, devices, false);
                    }
                }
            }
        }

        // No NVIDIA driver tooling: AMD Radeon (including Strix Halo and other
        // APUs), Intel Arc, or NVIDIA without nvidia-smi. Use Vulkan when the
        // GPU driver installed the Vulkan loader, so `llama-server` gets the
        // GPU instead of silently falling back to CPU.
        if has_windows_vulkan_runtime() {
            if let Some(adapters) = adapters.as_deref() {
                if let Some((name, vram, devices, integrated)) =
                    summarize_windows_display_adapters(adapters, total_memory_bytes)
                {
                    return ("vulkan".to_string(), Some(name), vram, devices, integrated);
                }
            }
        }
    }

    ("cpu".to_string(), None, None, 0, false)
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

/// Device instance keys. `ConfigFlags` lives on each instance key here, not
/// on the class subkey; the instance's `Driver` value names the class subkey
/// (`{4d36e968-e325-11ce-bfc1-08002be10318}\000N`) it backs.
const WINDOWS_DISPLAY_ENUM_KEY: &str = r"HKLM\SYSTEM\CurrentControlSet\Enum\PCI";

/// Driver service keys. A service's `Enum` subkey lists only the device
/// instances currently present for that driver; a class subkey left behind
/// by a card moved to another slot has no entry there.
const WINDOWS_SERVICES_KEY: &str = r"HKLM\SYSTEM\CurrentControlSet\Services";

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
    /// A present `Enum` device instance whose driver-service `Enum` key lists
    /// it backs this class subkey (stale subkeys left by a moved card do not).
    present: bool,
}

/// Read every display adapter's `DriverDesc` and 64-bit
/// `HardwareInformation.qwMemorySize` from the class key, plus `ConfigFlags`,
/// `Driver` and `Service` from the device instance keys under `Enum` and the
/// present-instance lists under `Services\<driver>\Enum`, with the system
/// `reg.exe`.
fn query_windows_display_adapters() -> Option<Vec<WindowsDisplayAdapter>> {
    let reg = windows_system_root().join("System32").join("reg.exe");
    if !reg.is_file() {
        return None;
    }
    let run = |key: &str, value: &str| -> Option<String> {
        let mut cmd = std::process::Command::new(&reg);
        hide_windows_console(&mut cmd);
        apply_minimal_tool_env(&mut cmd);
        let out = cmd
            .args(["query", key, "/s", "/v", value])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        // `reg query` exits non-zero when no subkey has the value; that is
        // "unknown", not an error, for the optional queries.
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    };
    let run_key = |key: &str| -> Option<String> {
        let mut cmd = std::process::Command::new(&reg);
        hide_windows_console(&mut cmd);
        apply_minimal_tool_env(&mut cmd);
        let out = cmd
            .args(["query", key])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    };
    let names = run(WINDOWS_DISPLAY_CLASS_KEY, "DriverDesc")?;
    let memory = run(
        WINDOWS_DISPLAY_CLASS_KEY,
        "HardwareInformation.qwMemorySize",
    )
    .unwrap_or_default();
    let enum_flags = run(WINDOWS_DISPLAY_ENUM_KEY, "ConfigFlags").unwrap_or_default();
    let enum_driver = run(WINDOWS_DISPLAY_ENUM_KEY, "Driver").unwrap_or_default();
    let enum_service = run(WINDOWS_DISPLAY_ENUM_KEY, "Service").unwrap_or_default();
    let mut service_instances = String::new();
    for service in display_driver_services(&names, &enum_driver, &enum_service) {
        if let Some(out) = run_key(&format!("{WINDOWS_SERVICES_KEY}\\{service}\\Enum")) {
            service_instances.push_str(&out);
            service_instances.push('\n');
        }
    }
    Some(parse_windows_display_adapters(
        &names,
        &memory,
        &enum_flags,
        &enum_driver,
        &service_instances,
    ))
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

/// Lowercased class key for an `Enum` instance's `Driver` value
/// (`{4d36e968-e325-11ce-bfc1-08002be10318}\000N`).
fn class_key_from_driver(enum_driver_value: &str) -> String {
    format!(
        r"hkey_local_machine\system\currentcontrolset\control\class\{}",
        enum_driver_value.trim().to_ascii_lowercase()
    )
}

/// `pci\ven_...\<instance>` part of a lowercased `Enum\PCI` key, the form a
/// driver service's `Enum` key lists for present devices.
fn enum_instance_id(enum_key_lower: &str) -> Option<&str> {
    let (_, after) = enum_key_lower.split_once(r"\enum\")?;
    Some(after)
}

/// Lowercased class subkeys (`hkey_local_machine\system\currentcontrolset\
/// control\class\{4d36e968-...}\000N`) whose device instance has
/// `CONFIGFLAG_DISABLED` (bit 0) set in its `ConfigFlags`. `ConfigFlags` lives
/// on the `Enum` instance key, whose `Driver` value names the class subkey.
fn disabled_display_class_keys(enum_config_flags: &str, enum_driver: &str) -> HashSet<String> {
    let drivers: HashMap<String, String> = parse_reg_query_values(enum_driver)
        .into_iter()
        .filter(|(_, ty, _)| ty == "REG_SZ")
        .map(|(key, _, data)| (key.to_ascii_lowercase(), class_key_from_driver(&data)))
        .collect();
    parse_reg_query_values(enum_config_flags)
        .into_iter()
        .filter(|(_, ty, data)| parse_reg_dword(ty, data).is_some_and(|flags| flags & 0x1 != 0))
        .filter_map(|(key, _, _)| drivers.get(&key.to_ascii_lowercase()).cloned())
        .collect()
}

/// Lowercased class subkeys backed by a live device instance, or `None` when
/// there is no `Enum` evidence at all (older fixtures). The instance must
/// have a `Driver` value pointing at the class subkey, and when the combined
/// `Services\<driver>\Enum` output is available its instance id must be
/// listed there (that key lists only devices currently present). A stale
/// subkey left by a card moved to another slot is therefore not live.
fn live_display_class_keys(enum_driver: &str, service_instances: &str) -> Option<HashSet<String>> {
    let drivers: Vec<(String, String)> = parse_reg_query_values(enum_driver)
        .into_iter()
        .filter(|(_, ty, _)| ty == "REG_SZ")
        .map(|(key, _, data)| (key.to_ascii_lowercase(), class_key_from_driver(&data)))
        .collect();
    if drivers.is_empty() {
        return None;
    }
    let present_instances: HashSet<String> = parse_reg_query_values(service_instances)
        .into_iter()
        .filter(|(_, ty, data)| ty == "REG_SZ" && data.trim().contains('\\'))
        .map(|(_, _, data)| data.trim().to_ascii_lowercase())
        .collect();
    let mut live = HashSet::new();
    for (enum_key, class_key) in drivers {
        if present_instances.is_empty() {
            // No service instance list was available; fall back to the link.
            live.insert(class_key);
        } else if enum_instance_id(&enum_key).is_some_and(|id| present_instances.contains(id)) {
            live.insert(class_key);
        }
    }
    Some(live)
}

/// Driver service names (`Service` value on `Enum\PCI` instances) attached
/// to display-class subkeys, for querying `Services\<name>\Enum`.
fn display_driver_services(names: &str, enum_driver: &str, enum_service: &str) -> Vec<String> {
    let display_keys: HashSet<String> = parse_reg_query_values(names)
        .into_iter()
        .filter(|(_, ty, _)| ty == "REG_SZ")
        .map(|(key, _, _)| key.to_ascii_lowercase())
        .collect();
    let class_by_instance: HashMap<String, String> = parse_reg_query_values(enum_driver)
        .into_iter()
        .filter(|(_, ty, _)| ty == "REG_SZ")
        .map(|(key, _, data)| (key.to_ascii_lowercase(), class_key_from_driver(&data)))
        .collect();
    let mut services: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for (key, ty, data) in parse_reg_query_values(enum_service) {
        if ty != "REG_SZ" {
            continue;
        }
        let key_lower = key.to_ascii_lowercase();
        if !class_by_instance
            .get(&key_lower)
            .is_some_and(|class_key| display_keys.contains(class_key))
        {
            continue;
        }
        let service = data.trim().to_ascii_lowercase();
        if !service.is_empty()
            && service
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        {
            services.insert(service);
        }
    }
    services.into_iter().collect()
}

/// Join the `DriverDesc` and memory-size class subkeys with the `Enum`
/// instance `ConfigFlags`, `Driver` and driver-service present-instance
/// lists. `CONFIGFLAG_DISABLED` (bit 0) marks a disabled device; a class
/// subkey with no live `Enum` instance is a stale entry.
fn parse_windows_display_adapters(
    names: &str,
    memory: &str,
    enum_config_flags: &str,
    enum_driver: &str,
    service_instances: &str,
) -> Vec<WindowsDisplayAdapter> {
    let memory_by_key: BTreeMap<String, u64> = parse_reg_query_values(memory)
        .into_iter()
        .filter_map(|(key, ty, data)| parse_reg_u64(&ty, &data).map(|bytes| (key, bytes)))
        .collect();
    let disabled = disabled_display_class_keys(enum_config_flags, enum_driver);
    let live = live_display_class_keys(enum_driver, service_instances);
    parse_reg_query_values(names)
        .into_iter()
        .filter(|(_, ty, _)| ty == "REG_SZ")
        .map(|(key, _, name)| {
            let lower = key.to_ascii_lowercase();
            WindowsDisplayAdapter {
                dedicated_memory_bytes: memory_by_key.get(&key).copied().filter(|b| *b > 0),
                disabled: disabled.contains(&lower),
                present: live.as_ref().is_none_or(|keys| keys.contains(&lower)),
                name,
            }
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
/// stale, Microsoft basic, remote and other virtual display adapters) and
/// report the adapter that wins the shared selection rule (discrete before
/// integrated, then the most memory), its dedicated memory, the GPU count,
/// and whether it is an integrated adapter. Two identical real cards stay
/// two adapters; stale entries are excluded by their `Enum` instance link
/// and driver-service present list, not by name.
fn summarize_windows_display_adapters(
    adapters: &[WindowsDisplayAdapter],
    total_ram_bytes: u64,
) -> Option<(String, Option<u64>, u32, bool)> {
    let gpus: Vec<(&WindowsDisplayAdapter, bool)> = adapters
        .iter()
        .filter(|a| {
            if a.disabled || !a.present || is_virtual_display_adapter(&a.name) {
                return false;
            }
            let lower = a.name.to_ascii_lowercase();
            ["amd", "radeon", "nvidia", "geforce", "intel"]
                .iter()
                .any(|vendor| lower.contains(vendor))
        })
        .map(|a| {
            let integrated = gpu_is_integrated(
                &a.name,
                a.dedicated_memory_bytes,
                GpuMemoryFacts {
                    vulkan_uma: None,
                    registry_dedicated_bytes: a.dedicated_memory_bytes,
                    total_ram_bytes,
                },
            );
            (a, integrated)
        })
        .collect();
    let (primary, integrated) = gpus.iter().max_by_key(|(a, integrated)| {
        gpu_selection_key(*integrated, a.dedicated_memory_bytes.unwrap_or(0))
    })?;
    let devices = u32::try_from(gpus.len()).unwrap_or(u32::MAX);
    // Integrated adapters share system RAM; a registry memory figure is not a
    // dedicated VRAM pool.
    let dedicated_memory_bytes = if *integrated {
        None
    } else {
        primary.dedicated_memory_bytes
    };
    Some((
        primary.name.clone(),
        dedicated_memory_bytes,
        devices,
        *integrated,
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

fn resolve_ollama_models_root(env_override: Option<&Path>, home: Option<&Path>) -> Option<PathBuf> {
    if let Some(custom) = env_override {
        let trimmed = custom.to_string_lossy().trim().to_string();
        if !trimmed.is_empty() {
            let candidate = PathBuf::from(trimmed);
            if candidate.is_dir() {
                return Some(candidate);
            }
        }
    }
    home.map(|h| h.join(".ollama").join("models"))
}

fn scan_ollama_models_readonly(max_recommended_bytes: u64) -> (Vec<DiscoveredLocalModel>, bool) {
    let env_dir = std::env::var_os("OLLAMA_MODELS").map(PathBuf::from);
    let home = dirs::home_dir();
    let Some(root) = resolve_ollama_models_root(env_dir.as_deref(), home.as_deref()) else {
        return (Vec::new(), false);
    };
    scan_ollama_store_at(&root, max_recommended_bytes)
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

/// Parse LM Studio `settings.json` read-only for a custom `modelsDirectory` or
/// `downloadsFolder`, refusing symlinks, oversized files, and sensitive system paths.
fn read_lmstudio_settings_models_dir(settings_path: &Path) -> Option<PathBuf> {
    let meta = fs::symlink_metadata(settings_path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > 256 * 1024 {
        return None;
    }
    let raw = fs::read_to_string(settings_path).ok()?;
    let json: serde_json::Value = serde_json::from_str(&raw).ok()?;
    for key in ["modelsDirectory", "downloadsFolder"] {
        if let Some(dir_str) = json.get(key).and_then(|v| v.as_str()) {
            let trimmed = dir_str.trim();
            if trimmed.is_empty() {
                continue;
            }
            let candidate = PathBuf::from(trimmed);
            if let Ok(validated) = crate::node_config::validate_model_dir(&candidate) {
                return Some(validated);
            }
        }
    }
    None
}

fn scan_lmstudio_models_readonly(
    max_recommended_bytes: u64,
    include_custom_settings: bool,
) -> (Vec<DiscoveredLocalModel>, bool) {
    let Some(home) = dirs::home_dir() else {
        return (Vec::new(), false);
    };
    let mut candidates = vec![
        home.join(".lmstudio").join("models"),
        home.join(".cache").join("lm-studio").join("models"),
    ];
    if include_custom_settings {
        for settings_path in [
            home.join(".lmstudio").join("settings.json"),
            home.join(".cache").join("lm-studio").join("settings.json"),
        ] {
            if let Some(custom) = read_lmstudio_settings_models_dir(&settings_path) {
                candidates.push(custom);
            }
        }
    }
    let mut found = Vec::new();
    let mut seen_dirs = HashSet::new();
    let mut any_dir = false;
    for dir in candidates {
        if !dir.is_dir() {
            continue;
        }
        let canon = dir.canonicalize().unwrap_or(dir);
        if !seen_dirs.insert(canon.clone()) {
            continue;
        }
        any_dir = true;
        scan_gguf_dir_recursive(
            &canon,
            "lmstudio",
            max_recommended_bytes,
            MAX_SCAN_DEPTH,
            &mut found,
        );
    }
    (found, any_dir)
}

/// Find a companion `mmproj` GGUF inside the same snapshot directory as
/// `model_entry_path`, allowing intra-repo symlinks ONLY when their canonical
/// target remains inside `canonical_repo_root` (HuggingFace Hub layout).
fn find_sibling_mmproj_within_root(
    model_entry_path: &Path,
    canonical_repo_root: &Path,
) -> Option<PathBuf> {
    let dir = model_entry_path.parent()?;
    let model_stem = model_entry_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let entries = fs::read_dir(dir).ok()?;
    let mut candidates: Vec<(usize, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path == model_entry_path {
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
        let Ok(canon) = path.canonicalize() else {
            continue;
        };
        if !canon.starts_with(canonical_repo_root) {
            continue;
        }
        let Ok(meta) = fs::metadata(&canon) else {
            continue;
        };
        if !meta.is_file() || !has_gguf_magic(&canon) {
            continue;
        }
        let stem_lower = stem.to_ascii_lowercase();
        let score = if !model_stem.is_empty() && stem_lower.contains(&model_stem) {
            2
        } else {
            1
        };
        candidates.push((score, canon));
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    candidates.into_iter().next().map(|(_, path)| path)
}

/// Read-only scan of a HuggingFace Hub cache (`models--*/snapshots/<rev>/*.gguf`).
/// Follows symlinks ONLY when the canonical target stays strictly inside the
/// owning `models--*` repository directory (`blobs/<sha>`), deduplicating across
/// multiple snapshots by canonical target path.
pub(crate) fn scan_huggingface_hub_at(
    hub_root: &Path,
    max_recommended_bytes: u64,
) -> (Vec<DiscoveredLocalModel>, bool) {
    if !hub_root.is_dir() {
        return (Vec::new(), false);
    }
    let Ok(repo_entries) = fs::read_dir(hub_root) else {
        return (Vec::new(), false);
    };
    let mut found = Vec::new();
    let mut seen_blobs: HashMap<PathBuf, usize> = HashMap::new();
    let mut any_repo = false;
    let mut repo_paths: Vec<PathBuf> = repo_entries.flatten().map(|e| e.path()).collect();
    repo_paths.sort();
    for repo_path in repo_paths {
        if found.len() >= MAX_DISCOVERED_MODELS {
            break;
        }
        let Some(repo_name) = repo_path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !repo_name.starts_with("models--") {
            continue;
        }
        let Ok(repo_meta) = fs::symlink_metadata(&repo_path) else {
            continue;
        };
        if repo_meta.file_type().is_symlink() || !repo_meta.is_dir() {
            continue;
        }
        let Ok(canon_repo_root) = repo_path.canonicalize() else {
            continue;
        };
        any_repo = true;
        let snapshots_dir = canon_repo_root.join("snapshots");
        let Ok(snap_entries) = fs::read_dir(&snapshots_dir) else {
            continue;
        };
        let mut snap_paths: Vec<PathBuf> = snap_entries.flatten().map(|e| e.path()).collect();
        snap_paths.sort();
        for snap_path in snap_paths {
            if found.len() >= MAX_DISCOVERED_MODELS {
                break;
            }
            let Ok(snap_meta) = fs::symlink_metadata(&snap_path) else {
                continue;
            };
            if snap_meta.file_type().is_symlink() || !snap_meta.is_dir() {
                continue;
            }
            scan_huggingface_snapshot_dir(
                &snap_path,
                &canon_repo_root,
                max_recommended_bytes,
                2,
                &mut seen_blobs,
                &mut found,
            );
        }
    }
    (found, any_repo)
}

fn scan_huggingface_snapshot_dir(
    dir: &Path,
    canonical_repo_root: &Path,
    max_recommended_bytes: u64,
    depth: usize,
    seen_blobs: &mut HashMap<PathBuf, usize>,
    out: &mut Vec<DiscoveredLocalModel>,
) {
    if depth == 0 || out.len() >= MAX_DISCOVERED_MODELS {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut entry_paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    entry_paths.sort();
    for path in entry_paths {
        if out.len() >= MAX_DISCOVERED_MODELS {
            break;
        }
        let Ok(link_meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if link_meta.is_dir() && !link_meta.file_type().is_symlink() {
            if path
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.starts_with('.'))
            {
                continue;
            }
            scan_huggingface_snapshot_dir(
                &path,
                canonical_repo_root,
                max_recommended_bytes,
                depth - 1,
                seen_blobs,
                out,
            );
            continue;
        }
        if path
            .extension()
            .and_then(|s| s.to_str())
            .is_none_or(|e| !e.eq_ignore_ascii_case("gguf"))
        {
            continue;
        }
        let Some(name) = path.file_stem().and_then(|s| s.to_str()).map(str::to_owned) else {
            continue;
        };
        if is_mmproj_filename(&name) || is_mtp_draft_filename(&name) {
            continue;
        }
        // Only follow symlinks that resolve strictly within this HF repo cache.
        let Ok(canon_target) = path.canonicalize() else {
            continue;
        };
        if !canon_target.starts_with(canonical_repo_root) {
            continue;
        }
        let Ok(target_meta) = fs::metadata(&canon_target) else {
            continue;
        };
        if !target_meta.is_file() || !has_gguf_magic(&canon_target) {
            continue;
        }
        if let Some(reason) = crate::shard_plan::gguf_llama_cpp_incompatibility(&canon_target) {
            tracing::debug!(
                path = %canon_target.display(),
                %reason,
                "skipping llama.cpp-incompatible HuggingFace GGUF blob"
            );
            continue;
        }
        let mmproj = find_sibling_mmproj_within_root(&path, canonical_repo_root);
        if let Some(&existing_idx) = seen_blobs.get(&canon_target) {
            // Another snapshot of the same model blob may carry a companion
            // multimodal projector; merge it regardless of snapshot scan order.
            if !out[existing_idx].supports_vision {
                if let Some(projector) = mmproj {
                    out[existing_idx].supports_vision = true;
                    out[existing_idx].mmproj_path = Some(projector.display().to_string());
                }
            }
            continue;
        }
        let idx = out.len();
        seen_blobs.insert(canon_target.clone(), idx);
        let size_bytes = target_meta.len();
        out.push(DiscoveredLocalModel {
            quantization: infer_quantization_from_name(&name),
            name,
            path: canon_target.display().to_string(),
            size_bytes,
            source: "huggingface".to_string(),
            fits_hardware: max_recommended_bytes == 0 || size_bytes <= max_recommended_bytes,
            supports_vision: mmproj.is_some(),
            mmproj_path: mmproj.map(|p| p.display().to_string()),
        });
    }
}

fn scan_huggingface_gguf_readonly(max_recommended_bytes: u64) -> (Vec<DiscoveredLocalModel>, bool) {
    let mut candidates = Vec::new();
    if let Some(hub_cache) = std::env::var_os("HUGGINGFACE_HUB_CACHE") {
        let p = PathBuf::from(hub_cache);
        if p.is_dir() {
            candidates.push(p);
        }
    }
    if let Some(hf_home) = std::env::var_os("HF_HOME") {
        let base = PathBuf::from(hf_home);
        let hub = base.join("hub");
        if hub.is_dir() {
            candidates.push(hub);
        } else if base.is_dir() {
            candidates.push(base);
        }
    }
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join(".cache").join("huggingface").join("hub"));
    }
    let mut found = Vec::new();
    let mut seen_roots = HashSet::new();
    let mut any_store = false;
    for root in candidates {
        if !root.is_dir() {
            continue;
        }
        let canon = root.canonicalize().unwrap_or(root);
        if !seen_roots.insert(canon.clone()) {
            continue;
        }
        let (models, store_found) = scan_huggingface_hub_at(&canon, max_recommended_bytes);
        any_store |= store_found;
        found.extend(models);
    }
    (found, any_store)
}

fn scan_dirs_with_source(
    dirs_to_scan: Vec<PathBuf>,
    source: &str,
    max_recommended_bytes: u64,
    depth: usize,
) -> (Vec<DiscoveredLocalModel>, bool) {
    let mut found = Vec::new();
    let mut seen_dirs = HashSet::new();
    let mut any_dir = false;
    for dir in dirs_to_scan {
        if !dir.is_dir() {
            continue;
        }
        let canon = dir.canonicalize().unwrap_or(dir);
        if !seen_dirs.insert(canon.clone()) {
            continue;
        }
        any_dir = true;
        scan_gguf_dir_recursive(&canon, source, max_recommended_bytes, depth, &mut found);
    }
    (found, any_dir)
}

fn scan_llamacpp_cache_readonly(max_recommended_bytes: u64) -> (Vec<DiscoveredLocalModel>, bool) {
    let mut candidates = Vec::new();
    if let Some(env_cache) = std::env::var_os("LLAMA_CACHE") {
        let p = PathBuf::from(env_cache);
        if let Ok(valid) = crate::node_config::validate_model_dir(&p) {
            candidates.push(valid);
        }
    }
    if let Some(cache) = dirs::cache_dir() {
        candidates.push(cache.join("llama.cpp"));
    }
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join(".cache").join("llama.cpp"));
    }
    #[cfg(target_os = "windows")]
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        candidates.push(PathBuf::from(local_app_data).join("llama.cpp"));
    }
    scan_dirs_with_source(
        candidates,
        "llama.cpp",
        max_recommended_bytes,
        MAX_SCAN_DEPTH,
    )
}

fn scan_jan_models_readonly(max_recommended_bytes: u64) -> (Vec<DiscoveredLocalModel>, bool) {
    let mut candidates = Vec::new();
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join("jan").join("models"));
    }
    if let Some(data) = dirs::data_dir() {
        candidates.push(data.join("Jan").join("data").join("models"));
    }
    scan_dirs_with_source(candidates, "jan", max_recommended_bytes, MAX_SCAN_DEPTH)
}

fn scan_gpt4all_models_readonly(max_recommended_bytes: u64) -> (Vec<DiscoveredLocalModel>, bool) {
    let mut candidates = Vec::new();
    if let Some(local_data) = dirs::data_local_dir() {
        candidates.push(local_data.join("nomic.ai").join("GPT4All"));
    }
    scan_dirs_with_source(candidates, "gpt4all", max_recommended_bytes, MAX_SCAN_DEPTH)
}

/// Scan only the top-level of `downloads_dir` (`depth = 1`) for `.gguf` files;
/// never recurse into subdirectories of Downloads.
pub(crate) fn scan_downloads_gguf_at(
    downloads_dir: &Path,
    max_recommended_bytes: u64,
) -> (Vec<DiscoveredLocalModel>, bool) {
    if !downloads_dir.is_dir() {
        return (Vec::new(), false);
    }
    let mut found = Vec::new();
    scan_gguf_dir_recursive(
        downloads_dir,
        "downloads",
        max_recommended_bytes,
        1,
        &mut found,
    );
    let has_models = !found.is_empty();
    (found, has_models)
}

fn scan_downloads_gguf_readonly(max_recommended_bytes: u64) -> (Vec<DiscoveredLocalModel>, bool) {
    let downloads = dirs::download_dir().or_else(|| dirs::home_dir().map(|h| h.join("Downloads")));
    let Some(dir) = downloads else {
        return (Vec::new(), false);
    };
    scan_downloads_gguf_at(&dir, max_recommended_bytes)
}

fn dedup_discovered_models(
    models: impl IntoIterator<Item = DiscoveredLocalModel>,
    limit: usize,
) -> Vec<DiscoveredLocalModel> {
    let mut discovered = Vec::new();
    let mut seen_paths = HashSet::new();
    for model in models {
        if discovered.len() >= limit {
            break;
        }
        let key = fs::canonicalize(&model.path)
            .unwrap_or_else(|_| PathBuf::from(&model.path))
            .display()
            .to_string();
        if seen_paths.insert(key) {
            discovered.push(model);
        }
    }
    discovered.sort_by(|a, b| a.name.cmp(&b.name));
    discovered
}

#[allow(clippy::too_many_arguments)]
fn build_detected_engines(
    hardware: &HardwareCapability,
    runtime: &RuntimeBinaryStatus,
    auto_discover: bool,
    ollama_running: bool,
    ollama_store_found: bool,
    ollama_count: usize,
    lmstudio_running: bool,
    lmstudio_store_found: bool,
    lmstudio_count: usize,
    hf_store_found: bool,
    hf_count: usize,
    llamacpp_store_found: bool,
    llamacpp_count: usize,
    jan_store_found: bool,
    jan_count: usize,
    gpt4all_store_found: bool,
    gpt4all_count: usize,
    downloads_store_found: bool,
    downloads_count: usize,
) -> Vec<DetectedInferenceEngine> {
    let mut engines = Vec::new();

    let ollama_bin = detect_installed_ollama_binary();
    if ollama_running || ollama_store_found || ollama_bin.is_some() || ollama_count > 0 {
        engines.push(DetectedInferenceEngine {
            id: "ollama".to_string(),
            name: "Ollama".to_string(),
            running: ollama_running,
            store_found: ollama_store_found,
            binary_path: ollama_bin,
            model_count: ollama_count,
        });
    }

    let lmstudio_bin = detect_installed_lmstudio_binary();
    if lmstudio_running || lmstudio_store_found || lmstudio_bin.is_some() || lmstudio_count > 0 {
        engines.push(DetectedInferenceEngine {
            id: "lmstudio".to_string(),
            name: "LM Studio".to_string(),
            running: lmstudio_running,
            store_found: lmstudio_store_found,
            binary_path: lmstudio_bin,
            model_count: lmstudio_count,
        });
    }

    let llama_bin = runtime
        .pinned_path
        .clone()
        .or_else(|| runtime.detected_path.clone());
    if llama_bin.is_some() || llamacpp_store_found || llamacpp_count > 0 {
        engines.push(DetectedInferenceEngine {
            id: "llama.cpp".to_string(),
            name: "llama.cpp".to_string(),
            running: false,
            store_found: llamacpp_store_found,
            binary_path: llama_bin,
            model_count: llamacpp_count,
        });
    }

    if auto_discover {
        if hf_store_found || hf_count > 0 {
            engines.push(DetectedInferenceEngine {
                id: "huggingface".to_string(),
                name: "HuggingFace Hub".to_string(),
                running: false,
                store_found: hf_store_found,
                binary_path: None,
                model_count: hf_count,
            });
        }
        if jan_store_found || jan_count > 0 {
            engines.push(DetectedInferenceEngine {
                id: "jan".to_string(),
                name: "Jan".to_string(),
                running: false,
                store_found: jan_store_found,
                binary_path: None,
                model_count: jan_count,
            });
        }
        if gpt4all_store_found || gpt4all_count > 0 {
            engines.push(DetectedInferenceEngine {
                id: "gpt4all".to_string(),
                name: "GPT4All".to_string(),
                running: false,
                store_found: gpt4all_store_found,
                binary_path: None,
                model_count: gpt4all_count,
            });
        }
        if downloads_store_found || downloads_count > 0 {
            engines.push(DetectedInferenceEngine {
                id: "downloads".to_string(),
                name: "Downloads".to_string(),
                running: false,
                store_found: downloads_store_found,
                binary_path: None,
                model_count: downloads_count,
            });
        }
        if hardware.os == "macos" && hardware.arch == "aarch64" {
            if let Some(mlx_bin) = detect_installed_mlx_binary() {
                engines.push(DetectedInferenceEngine {
                    id: "mlx".to_string(),
                    name: "MLX".to_string(),
                    running: false,
                    store_found: false,
                    binary_path: Some(mlx_bin),
                    model_count: 0,
                });
            }
        }
    }

    engines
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
    // Order longer / more-specific tags before shorter substrings (e.g.
    // `BF16` before `F16`, `Q4_K_XL` before `Q4_K_M`, `IQ3_XXS` before `IQ3_XS`).
    for tag in [
        "MXFP4_MOE",
        "MXFP4",
        "Q8_K_XL",
        "Q6_K_XL",
        "Q4_K_XL",
        "Q4_K_M",
        "Q4_K_S",
        "Q5_K_M",
        "Q5_K_S",
        "Q6_K",
        "Q8_0",
        "Q4_1",
        "Q4_0",
        "Q3_K_XL",
        "Q3_K_M",
        "Q3_K_S",
        "Q2_K_XL",
        "Q2_K",
        "IQ4_NL",
        "IQ4_XS",
        "IQ3_XXS",
        "IQ3_XS",
        "IQ3_M",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ2_M",
        "IQ1_S",
        "IQ1_M",
        "BF16",
        "F16",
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
    }

    #[test]
    fn windows_nvidia_uses_pinned_vulkan_while_cpu_and_arm64_stay_unpinned() {
        let nvidia = select_pinned_asset("windows", "x86_64", "cuda").unwrap();
        assert_eq!(nvidia.platform_id, "windows-x86_64-vulkan");
        assert_eq!(nvidia.backend, "vulkan");
        assert!(select_pinned_asset("windows", "x86_64", "cpu").is_none());
        assert!(select_pinned_asset("windows", "aarch64", "vulkan").is_none());
    }

    #[test]
    fn zip_detection_only_matches_zip_archives() {
        assert!(is_zip_archive("llama-b12651-bin-win-vulkan-x64.zip"));
        assert!(is_zip_archive(".download-abc.ZIP"));
        assert!(!is_zip_archive("llama-b12651-bin-ubuntu-x64.tar.gz"));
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
        let adapters = parse_windows_display_adapters(&names, &memory, "", "", "");
        assert_eq!(adapters.len(), 2);
        let (name, vram, devices, integrated) =
            summarize_windows_display_adapters(&adapters, 128 * GIB).unwrap();
        assert_eq!(name, "AMD Radeon(TM) 8060S Graphics");
        // The registry figure is the budget, exactly as upstream does.
        assert_eq!(vram, Some(96 * 1024 * 1024 * 1024));
        assert_eq!(devices, 1);
        assert!(integrated);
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
        let adapters = parse_windows_display_adapters(&names, &memory, "", "", "");
        let (name, vram, devices, integrated) =
            summarize_windows_display_adapters(&adapters, 64 * GIB).unwrap();
        assert_eq!(name, "AMD Radeon RX 7900 XTX");
        assert_eq!(vram, Some(24 * 1024 * 1024 * 1024));
        assert_eq!(devices, 2);
        assert!(!integrated);
    }

    #[test]
    fn windows_virtual_only_or_empty_output_reports_no_gpu() {
        let names = format!(
            "{REG_KEY}\\0000\r\n    DriverDesc    REG_SZ    Microsoft Basic Display Adapter\r\n\r\n\
             {REG_KEY}\\0001\r\n    DriverDesc    REG_SZ    Microsoft Remote Display Adapter\r\n"
        );
        let adapters = parse_windows_display_adapters(&names, "", "", "", "");
        assert_eq!(adapters.len(), 2);
        assert!(summarize_windows_display_adapters(&adapters, 16 * GIB).is_none());
        assert!(summarize_windows_display_adapters(
            &parse_windows_display_adapters("", "", "", "", ""),
            16 * GIB
        )
        .is_none());
    }

    #[test]
    fn windows_gpu_without_memory_value_is_still_detected() {
        let names =
            format!("{REG_KEY}\\0000\r\n    DriverDesc    REG_SZ    AMD Radeon 780M Graphics\r\n");
        let adapters = parse_windows_display_adapters(&names, "", "", "", "");
        let (name, vram, devices, integrated) =
            summarize_windows_display_adapters(&adapters, 32 * GIB).unwrap();
        assert_eq!(name, "AMD Radeon 780M Graphics");
        assert_eq!(vram, None);
        assert_eq!(devices, 1);
        assert!(
            !integrated,
            "no registry figure: upstream client-mode budget, not a RAM budget"
        );
    }

    #[test]
    fn windows_registry_keeps_valid_memory_behind_stale_duplicate_name() {
        let names = format!(
            "{REG_KEY}\\0000\r\n    DriverDesc    REG_SZ    NVIDIA GeForce RTX 4090\r\n\r\n\
             {REG_KEY}\\0001\r\n    DriverDesc    REG_SZ    NVIDIA GeForce RTX 4090\r\n"
        );
        let memory = format!(
            "{REG_KEY}\\0001\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x600000000\r\n"
        );
        let adapters = parse_windows_display_adapters(&names, &memory, "", "", "");
        let (name, vram, devices, integrated) =
            summarize_windows_display_adapters(&adapters, 64 * GIB).unwrap();
        assert_eq!(name, "NVIDIA GeForce RTX 4090");
        assert_eq!(
            vram,
            Some(24 * 1024 * 1024 * 1024),
            "a valid qwMemorySize must survive an earlier memory-less duplicate name"
        );
        assert_eq!(devices, 2, "two identical real cards stay two adapters");
        assert!(!integrated);
    }

    #[test]
    fn integrated_gpu_shared_heap_is_not_dedicated_vram_or_budget() {
        // UHD 630 fixture: ggml-vulkan sums all heaps, so the listing shows
        // 128000 MiB (~125 GiB) on a 16 GB laptop. That must not become a
        // 112 GiB contribution budget.
        let devices = vec![listed("Vulkan", 0, "Intel(R) UHD Graphics 630", 128000)];
        let (_backend, _name, vram, _count, integrated) =
            summarize_llama_devices(&devices, &[], 16 * GIB).unwrap();
        assert!(integrated, "an integrated GPU's shared heap is not VRAM");
        assert_eq!(
            vram, None,
            "integrated GPU shared heap must not populate dedicated gpu_vram_bytes"
        );
        // Integrated adapters use the unified-memory path: budgets follow
        // physical RAM (50% recommended, 75% max), never the shared heap sum.
        let profile = evaluate_contribution_profile_for("vulkan", true, 16 * GIB, vram, 500 * GIB);
        assert!(profile.can_contribute);
        assert_eq!(profile.recommended_memory_budget_bytes, 8 * GIB);
        assert_eq!(profile.max_memory_budget_bytes, 12 * GIB);
        assert!(profile.max_memory_budget_bytes <= 16 * GIB);
        // The dedicated-VRAM public evaluator is unchanged: no VRAM means
        // client mode, never a shared-heap budget.
        let dedicated = evaluate_contribution_profile("vulkan", 16 * GIB, vram, 500 * GIB);
        assert!(!dedicated.can_contribute);
        assert_eq!(dedicated.max_memory_budget_bytes, 0);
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
        assert_eq!(cuda[0].integrated, Some(false));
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
            integrated: None,
        }
    }

    fn listed_with_uma(
        backend: &str,
        index: u32,
        name: &str,
        mib: u64,
        integrated: bool,
    ) -> LlamaDevice {
        LlamaDevice {
            integrated: Some(integrated),
            ..listed(backend, index, name, mib)
        }
    }

    /// A present display adapter fixture (registry path).
    fn adapter(name: &str, memory_bytes: Option<u64>) -> WindowsDisplayAdapter {
        WindowsDisplayAdapter {
            name: name.to_string(),
            dedicated_memory_bytes: memory_bytes,
            disabled: false,
            present: true,
        }
    }

    /// A verbose `llama-server -v --list-devices` fixture: one `ggml_vulkan`
    /// debug line per device plus the `Available devices` table.
    fn verbose_listing(entries: &[(&str, &str, u64, bool)]) -> String {
        let mut text = String::new();
        for (index, (name, _backend, _mib, integrated)) in entries.iter().enumerate() {
            text.push_str(&format!(
                "0.00.076.100 D ggml_vulkan: {index} = {name} (Driver) | uma: {} | rebar: 0 | fp16: 1\n",
                if *integrated { 1 } else { 0 }
            ));
        }
        text.push_str("Available devices:\n");
        for (index, (name, backend, mib, _integrated)) in entries.iter().enumerate() {
            text.push_str(&format!(
                "  {backend}{index}: {name} ({mib} MiB, {} MiB free)\n",
                mib.saturating_sub(256)
            ));
        }
        text
    }

    /// A script that prints `output` verbatim and exits 0, so the probe runs
    /// a real child process on every platform.
    fn fake_llama_script(output: &str) -> String {
        #[cfg(windows)]
        {
            let mut script = String::from("@echo off\r\n");
            for line in output.lines() {
                // `|` and `(`/`)` are cmd.exe syntax characters.
                let escaped = line
                    .replace('|', "^|")
                    .replace('(', "^(")
                    .replace(')', "^)");
                script.push_str(&format!("echo {escaped}\r\n"));
            }
            script.push_str("exit /b 0\r\n");
            script
        }
        #[cfg(not(windows))]
        {
            let mut script = String::from("#!/bin/sh\n");
            for line in output.lines() {
                let quoted = line.replace('\'', "'\\''");
                script.push_str(&format!("printf '%s\\n' '{quoted}'\n"));
            }
            script
        }
    }

    /// Write an executable script fixture. The write handle is synced and
    /// dropped before the mode is set and before any test executes it, so a
    /// parallel `fork` cannot leave it open for writing (ETXTBSY on Linux).
    fn write_executable_script(path: &Path, script: &str) {
        let mut file = fs::File::create(path).unwrap();
        file.write_all(script.as_bytes()).unwrap();
        file.sync_all().unwrap();
        drop(file);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
        }
    }

    /// Write a runnable fake `llama-server` fixture that answers the probe
    /// with `output`.
    fn write_fake_llama_server(dir: &Path, output: &str) -> PathBuf {
        #[cfg(windows)]
        let path = dir.join("llama-server.cmd");
        #[cfg(not(windows))]
        let path = dir.join("llama-server");
        write_executable_script(&path, &fake_llama_script(output));
        path
    }

    /// Write a runnable fake `llama-server` fixture that exits with `code`.
    fn write_failing_llama_server(dir: &Path, code: i32) -> PathBuf {
        #[cfg(windows)]
        let (path, script) = (
            dir.join("llama-server.cmd"),
            format!("@echo off\r\nexit /b {code}\r\n"),
        );
        #[cfg(not(windows))]
        let (path, script) = (
            dir.join("llama-server"),
            format!("#!/bin/sh\nexit {code}\n"),
        );
        write_executable_script(&path, &script);
        path
    }

    #[test]
    fn single_nvidia_listing_counts_one() {
        let devices = parse_llama_list_devices(
            "  Vulkan0: NVIDIA GeForce RTX 5070 Ti (16303 MiB, 15800 MiB free)\n",
        );
        let (backend, name, vram, count, integrated) =
            summarize_llama_devices(&devices, &[], 32 * GIB).unwrap();
        assert_eq!(backend, "vulkan");
        assert_eq!(name.as_deref(), Some("NVIDIA GeForce RTX 5070 Ti"));
        assert_eq!(vram, Some(16303 * 1024 * 1024));
        assert_eq!(count, 1);
        assert!(!integrated);
    }

    #[test]
    fn nvidia_plus_intel_listing_selects_nvidia_and_counts_one() {
        let devices = vec![
            listed_with_uma("Vulkan", 0, "Intel(R) UHD Graphics 630", 128000, true),
            listed_with_uma("Vulkan", 1, "NVIDIA GeForce GTX 1660 Ti", 6144, false),
        ];
        let selected = select_llama_gpu_device(&devices, &[], 32 * GIB).unwrap();
        assert_eq!(selected.index, 1);
        assert_eq!(selected.name, "NVIDIA GeForce GTX 1660 Ti");
        let (_, name, vram, count, integrated) =
            summarize_llama_devices(&devices, &[], 32 * GIB).unwrap();
        assert_eq!(name.as_deref(), Some("NVIDIA GeForce GTX 1660 Ti"));
        assert_eq!(vram, Some(6144 * 1024 * 1024));
        assert_eq!(count, 1);
        assert!(!integrated);
    }

    #[test]
    fn intel_only_listing_counts_one_and_is_integrated() {
        let devices = vec![listed("Vulkan", 0, "Intel(R) UHD Graphics 630", 128000)];
        assert!(gpu_is_integrated(
            &devices[0].name,
            Some(128000 * MIB),
            GpuMemoryFacts {
                total_ram_bytes: 16 * GIB,
                ..Default::default()
            }
        ));
        let (backend, _, vram, count, integrated) =
            summarize_llama_devices(&devices, &[], 16 * GIB).unwrap();
        assert_eq!(backend, "vulkan");
        assert_eq!(vram, None);
        assert_eq!(count, 1);
        assert!(integrated);
    }

    #[test]
    fn amd_igpu_listing_counts_one() {
        let devices = vec![listed("Vulkan", 0, "AMD Radeon(TM) 8060S Graphics", 98304)];
        assert!(gpu_is_integrated(
            &devices[0].name,
            Some(98304 * MIB),
            GpuMemoryFacts {
                total_ram_bytes: 128 * GIB,
                ..Default::default()
            }
        ));
        let (_, _, vram, count, integrated) =
            summarize_llama_devices(&devices, &[], 128 * GIB).unwrap();
        assert_eq!(vram, None);
        assert_eq!(count, 1);
        assert!(integrated);
    }

    #[test]
    fn two_discrete_vulkan_devices_pick_the_larger() {
        let devices = vec![
            listed("Vulkan", 0, "AMD Radeon RX 6700 XT", 12288),
            listed("Vulkan", 1, "NVIDIA GeForce RTX 4090", 24564),
        ];
        assert_eq!(
            select_llama_gpu_device(&devices, &[], 64 * GIB)
                .unwrap()
                .index,
            1
        );
    }

    #[test]
    fn cuda_family_wins_when_a_build_lists_both_backends() {
        let devices = vec![
            listed("CUDA", 0, "NVIDIA GeForce RTX 4090", 24564),
            listed("Vulkan", 0, "NVIDIA GeForce RTX 4090", 24564),
        ];
        let (backend, _, _, count, _) = summarize_llama_devices(&devices, &[], 64 * GIB).unwrap();
        assert_eq!(backend, "cuda");
        assert_eq!(count, 1);
    }

    #[test]
    fn empty_listing_reports_no_gpu() {
        assert!(summarize_llama_devices(&[], &[], 0).is_none());
        assert!(summarize_llama_devices(&[listed("CPU", 0, "Intel Core i7", 0)], &[], 0).is_none());
    }

    #[test]
    fn llama_listing_reads_vulkan_uma_flag_from_verbose_output() {
        let output = verbose_listing(&[
            ("NVIDIA GeForce RTX 5070 Ti", "Vulkan", 15995, false),
            ("Intel(R) UHD Graphics 630", "Vulkan", 128000, true),
        ]);
        let devices = parse_llama_list_devices(&output);
        assert_eq!(devices.len(), 2);
        assert_eq!(devices[0].name, "NVIDIA GeForce RTX 5070 Ti");
        assert_eq!(devices[0].integrated, Some(false));
        assert_eq!(devices[1].name, "Intel(R) UHD Graphics 630");
        assert_eq!(devices[1].integrated, Some(true));

        // Without the verbose line the flag stays unknown; the hardware
        // facts still decide.
        let plain = parse_llama_list_devices(
            "Available devices:\n  Vulkan0: NVIDIA GeForce RTX 5070 Ti (15995 MiB, 15227 MiB free)\n",
        );
        assert_eq!(plain[0].integrated, None);
    }

    #[test]
    fn gpu_classification_uses_hardware_facts_not_names() {
        struct Case {
            label: &'static str,
            name: &'static str,
            mib: u64,
            uma: Option<bool>,
            registry: Option<u64>,
            ram: u64,
            integrated: bool,
        }
        let cases = [
            Case {
                label: "Intel UHD 630 integrated",
                name: "Intel(R) UHD Graphics 630",
                mib: 128000,
                uma: Some(true),
                registry: Some(128 * MIB),
                ram: 16 * GIB,
                integrated: true,
            },
            Case {
                label: "Intel Iris Xe integrated",
                name: "Intel(R) Iris(R) Xe Graphics",
                mib: 16000,
                uma: Some(true),
                registry: Some(128 * MIB),
                ram: 32 * GIB,
                integrated: true,
            },
            Case {
                label: "Intel Arc Graphics (Core Ultra) integrated",
                name: "Intel(R) Arc(TM) Graphics",
                mib: 16384,
                uma: Some(true),
                registry: Some(16 * GIB),
                ram: 32 * GIB,
                integrated: true,
            },
            Case {
                label: "Intel Arc 140V GPU integrated",
                name: "Intel(R) Arc(TM) 140V GPU",
                mib: 16384,
                uma: Some(true),
                registry: Some(16 * GIB),
                ram: 32 * GIB,
                integrated: true,
            },
            Case {
                label: "Intel Arc 140V registry-only",
                name: "Intel(R) Arc(TM) 140V GPU",
                mib: 16384,
                uma: None,
                registry: Some(16 * GIB),
                ram: 32 * GIB,
                integrated: true,
            },
            Case {
                label: "AMD Radeon 780M APU",
                name: "AMD Radeon 780M Graphics",
                mib: 32768,
                uma: Some(true),
                registry: Some(512 * MIB),
                ram: 32 * GIB,
                integrated: true,
            },
            Case {
                label: "AMD Strix Halo 8060S big UMA carve-out",
                name: "AMD Radeon(TM) 8060S Graphics",
                mib: 98304,
                uma: Some(true),
                registry: Some(96 * GIB),
                ram: 128 * GIB,
                integrated: true,
            },
            Case {
                label: "AMD Strix Halo without uma flag, 96 GiB of 128 GiB RAM",
                name: "AMD Radeon(TM) 8060S Graphics",
                mib: 98304,
                uma: None,
                registry: Some(96 * GIB),
                ram: 128 * GIB,
                integrated: true,
            },
            Case {
                label: "AMD RX Vega 11 APU",
                name: "AMD Radeon(TM) RX Vega 11 Graphics",
                mib: 2048,
                uma: None,
                registry: None,
                ram: 16 * GIB,
                integrated: true,
            },
            Case {
                label: "NVIDIA RTX 5070 Ti 16 GB on 32 GB RAM",
                name: "NVIDIA GeForce RTX 5070 Ti",
                mib: 15995,
                uma: Some(false),
                registry: Some(0x3faf00000),
                ram: 33_947_557_888,
                integrated: false,
            },
            Case {
                label: "AMD RX 6700 XT 12 GB",
                name: "AMD Radeon RX 6700 XT",
                mib: 12288,
                uma: Some(false),
                registry: Some(12 * GIB),
                ram: 32 * GIB,
                integrated: false,
            },
            Case {
                label: "Radeon VII 16 GB",
                name: "AMD Radeon VII",
                mib: 16384,
                uma: None,
                registry: Some(16 * GIB),
                ram: 32 * GIB,
                integrated: false,
            },
            Case {
                label: "Radeon R9 390 8 GB",
                name: "AMD Radeon R9 390",
                mib: 8192,
                uma: None,
                registry: Some(8 * GIB),
                ram: 16 * GIB,
                integrated: false,
            },
            Case {
                label: "Radeon Pro 5500 8 GB",
                name: "AMD Radeon Pro 5500",
                mib: 8192,
                uma: None,
                registry: Some(8 * GIB),
                ram: 16 * GIB,
                integrated: false,
            },
            Case {
                label: "Radeon AI PRO R9700 32 GB",
                name: "AMD Radeon AI PRO R9700",
                mib: 32768,
                uma: None,
                registry: Some(32 * GIB),
                ram: 64 * GIB,
                integrated: false,
            },
            Case {
                label: "Radeon AI PRO R9700 name-only",
                name: "Radeon AI PRO R9700",
                mib: 32768,
                uma: None,
                registry: None,
                ram: 64 * GIB,
                integrated: false,
            },
            Case {
                label: "Intel Arc Pro 140T-style integrated, registry only",
                name: "Intel(R) Arc(TM) Pro 140T GPU",
                mib: 16384,
                uma: None,
                registry: Some(16 * GIB),
                ram: 32 * GIB,
                integrated: true,
            },
            Case {
                label: "AMD Radeon Pro Graphics APU, registry only",
                name: "AMD Radeon Pro Graphics",
                mib: 512,
                uma: None,
                registry: Some(512 * MIB),
                ram: 32 * GIB,
                integrated: true,
            },
            Case {
                label: "AMD RX 6800 16 GB on 24 GB RAM, registry only",
                name: "AMD Radeon RX 6800",
                mib: 16384,
                uma: None,
                registry: Some(16 * GIB),
                ram: 24 * GIB,
                integrated: false,
            },
            Case {
                label: "AMD RX 7800 XT 16 GB on 24 GB RAM, registry only",
                name: "AMD Radeon RX 7800 XT",
                mib: 16384,
                uma: None,
                registry: Some(16 * GIB),
                ram: 24 * GIB,
                integrated: false,
            },
            Case {
                label: "AMD RX 6700 XT 12 GB on 16 GB RAM, registry only",
                name: "AMD Radeon RX 6700 XT",
                mib: 12288,
                uma: None,
                registry: Some(12 * GIB),
                ram: 16 * GIB,
                integrated: false,
            },
            Case {
                label: "NVIDIA RTX 5090 32 GB on 32 GB RAM, registry only",
                name: "NVIDIA GeForce RTX 5090",
                mib: 32768,
                uma: None,
                registry: Some(32 * GIB),
                ram: 32 * GIB,
                integrated: false,
            },
        ];
        for case in cases {
            let device = if let Some(uma) = case.uma {
                listed_with_uma("Vulkan", 0, case.name, case.mib, uma)
            } else {
                listed("Vulkan", 0, case.name, case.mib)
            };
            let adapters: Vec<WindowsDisplayAdapter> = case
                .registry
                .map(|bytes| vec![adapter(case.name, Some(bytes))])
                .unwrap_or_default();
            let (_, _, vram, _, integrated) =
                summarize_llama_devices(&[device], &adapters, case.ram).unwrap();
            assert_eq!(integrated, case.integrated, "{}", case.label);
            let listed_bytes = case.mib * MIB;
            let expected_vram = if case.integrated {
                None
            } else {
                Some(
                    case.registry
                        .map_or(listed_bytes, |registry| listed_bytes.min(registry)),
                )
            };
            assert_eq!(vram, expected_vram, "{}", case.label);

            // The resulting budget may never exceed the card's own dedicated
            // memory when discrete, nor physical RAM when integrated.
            let profile =
                evaluate_contribution_profile_for("vulkan", integrated, case.ram, vram, 1024 * GIB);
            if case.integrated {
                assert!(
                    profile.max_memory_budget_bytes <= case.ram,
                    "{}: max budget {} above physical RAM {}",
                    case.label,
                    profile.max_memory_budget_bytes,
                    case.ram
                );
                assert!(
                    profile.recommended_memory_budget_bytes <= case.ram,
                    "{}: recommended budget {} above physical RAM {}",
                    case.label,
                    profile.recommended_memory_budget_bytes,
                    case.ram
                );
            } else {
                let dedicated = expected_vram.unwrap();
                assert!(
                    dedicated <= case.registry.unwrap_or(listed_bytes),
                    "{}: dedicated VRAM {} above the card's own memory",
                    case.label,
                    dedicated
                );
                assert!(
                    profile.max_memory_budget_bytes <= dedicated,
                    "{}: max budget {} above the card's dedicated memory {}",
                    case.label,
                    profile.max_memory_budget_bytes,
                    dedicated
                );
                assert!(
                    profile.recommended_memory_budget_bytes <= dedicated,
                    "{}: recommended budget {} above the card's dedicated memory {}",
                    case.label,
                    profile.recommended_memory_budget_bytes,
                    dedicated
                );
            }

            // The registry fallback path (no llama-server probe) uses the
            // adapter's own registry dedicated figure as the budget, exactly
            // as upstream does; the integrated flag never raises it.
            if let Some(registry) = case.registry {
                let (name, registry_vram, devices, registry_integrated) =
                    summarize_windows_display_adapters(&adapters, case.ram).unwrap();
                assert_eq!(name, case.name, "{}", case.label);
                assert_eq!(devices, 1, "{}", case.label);
                assert_eq!(
                    registry_integrated, case.integrated,
                    "{} (registry path)",
                    case.label
                );
                assert_eq!(
                    registry_vram,
                    Some(registry),
                    "{} (registry path)",
                    case.label
                );
                let registry_profile = evaluate_contribution_profile_for(
                    "vulkan",
                    registry_integrated,
                    case.ram,
                    registry_vram,
                    1024 * GIB,
                );
                assert!(
                    registry_profile.max_memory_budget_bytes <= registry,
                    "{} (registry path): max budget {} above registry dedicated {}",
                    case.label,
                    registry_profile.max_memory_budget_bytes,
                    registry
                );
                assert!(
                    registry_profile.recommended_memory_budget_bytes <= registry,
                    "{} (registry path): recommended budget {} above registry dedicated {}",
                    case.label,
                    registry_profile.recommended_memory_budget_bytes,
                    registry
                );
            }
        }
    }

    #[test]
    fn rpc_device_list_matches_listed_rpc_devices_one_to_one() {
        let endpoints: Vec<String> = vec!["127.0.0.1:50052".into(), "[::1]:50053".into()];
        let two = vec![
            listed("Vulkan", 0, "NVIDIA GeForce RTX 5070 Ti", 15995),
            listed("RPC", 0, "127.0.0.1:50052", 15995),
            listed("RPC", 1, "[::1]:50053", 15995),
        ];
        assert_eq!(
            rpc_pinned_device_list(&endpoints, &two, "Vulkan0").as_deref(),
            Some("RPC0,RPC1,Vulkan0"),
            "two endpoints with two listed RPC devices keep helpers first, local last"
        );

        // Three RPC devices for two endpoints: a helper exposes two GPUs.
        // Guessing RPC0..RPC1 would silently drop the third device.
        let three = vec![
            listed("Vulkan", 0, "NVIDIA GeForce RTX 5070 Ti", 15995),
            listed("RPC", 0, "127.0.0.1:50052", 15995),
            listed("RPC", 1, "[::1]:50053", 15995),
            listed("RPC", 2, "[::1]:50053", 15995),
        ];
        assert_eq!(
            rpc_pinned_device_list(&endpoints, &three, "Vulkan0"),
            None,
            "more RPC devices than endpoints must not be guessed"
        );

        // One helper down at spawn: only one RPC device is registered.
        let one = vec![
            listed("Vulkan", 0, "NVIDIA GeForce RTX 5070 Ti", 15995),
            listed("RPC", 0, "127.0.0.1:50052", 15995),
        ];
        assert_eq!(
            rpc_pinned_device_list(&endpoints, &one, "Vulkan0"),
            None,
            "an unreachable helper must not produce a --device list with a missing name"
        );

        // Duplicate endpoint strings: llama.cpp registers one device for
        // them, so the tensor-split weights no longer line up one-to-one.
        let duplicate: Vec<String> = vec!["127.0.0.1:50052".into(), " 127.0.0.1:50052 ".into()];
        assert_eq!(
            rpc_pinned_device_list(&duplicate, &two, "Vulkan0"),
            None,
            "duplicate endpoints must not be pinned"
        );

        // No endpoints: the local device pin is passed unchanged.
        assert_eq!(
            rpc_pinned_device_list(&[], &[], "Vulkan1").as_deref(),
            Some("Vulkan1")
        );
        assert_eq!(
            rpc_pinned_device_list(&[], &two, "Vulkan1").as_deref(),
            Some("Vulkan1")
        );
    }

    #[test]
    fn rpc_spawn_device_argument_uses_listed_devices_and_skips_when_mismatched() {
        let dir = TempDir::new().unwrap();
        let listing = "Available devices:\n  \
             Vulkan0: NVIDIA GeForce RTX 5070 Ti (15995 MiB, 15227 MiB free)\n  \
             RPC0: 127.0.0.1:51053 (15995 MiB, 15223 MiB free)\n  \
             RPC1: 127.0.0.1:51054 (15995 MiB, 15223 MiB free)\n";
        let binary = write_fake_llama_server(dir.path(), listing);
        let sha = sha256_file_hex(&binary).unwrap();
        let endpoints: Vec<String> = vec!["127.0.0.1:51053".into(), "127.0.0.1:51054".into()];
        // Two endpoints, two listed RPC devices: helpers first, local last.
        assert_eq!(
            rpc_spawn_device_argument(&binary, Some(&sha), &endpoints, "Vulkan0").as_deref(),
            Some("RPC0,RPC1,Vulkan0")
        );

        // More endpoints than listed RPC devices (a helper down at spawn):
        // the pin is skipped, never guessed.
        let one_more: Vec<String> = vec![
            "127.0.0.1:51053".into(),
            "127.0.0.1:51054".into(),
            "127.0.0.1:51055".into(),
        ];
        assert_eq!(
            rpc_spawn_device_argument(&binary, Some(&sha), &one_more, "Vulkan0"),
            None
        );

        // Duplicate endpoint strings: skipped.
        let duplicate: Vec<String> = vec!["127.0.0.1:51053".into(), " 127.0.0.1:51053 ".into()];
        assert_eq!(
            rpc_spawn_device_argument(&binary, Some(&sha), &duplicate, "Vulkan0"),
            None
        );

        // No endpoints: the local pin is returned without a probe.
        assert_eq!(
            rpc_spawn_device_argument(Path::new("/nonexistent/llama-server"), None, &[], "Vulkan1")
                .as_deref(),
            Some("Vulkan1")
        );

        // A mismatching digest is rejected before the binary runs.
        assert_eq!(
            rpc_spawn_device_argument(&binary, Some(&"0".repeat(64)), &endpoints, "Vulkan0"),
            None
        );
    }

    #[test]
    fn skipped_rpc_pin_logs_one_warning_without_paths() {
        let _lock = PROBE_WARN_CALLSITE_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        #[derive(Clone, Default)]
        struct SharedBuffer(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for SharedBuffer {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for SharedBuffer {
            type Writer = SharedBuffer;
            fn make_writer(&'a self) -> Self::Writer {
                self.clone()
            }
        }
        let dir = TempDir::new().unwrap();
        let binary = write_failing_llama_server(dir.path(), 3);
        let endpoints: Vec<String> = vec!["127.0.0.1:51053".into()];
        // Warm the callsite once before installing the capture subscriber.
        assert_eq!(
            rpc_spawn_device_argument(&binary, None, &endpoints, "Vulkan0"),
            None
        );
        let buffer = SharedBuffer::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(buffer.clone())
            .with_max_level(tracing::Level::WARN)
            .with_ansi(false)
            .finish();
        let guard = tracing::subscriber::set_default(subscriber);
        tracing::callsite::rebuild_interest_cache();
        assert_eq!(
            rpc_spawn_device_argument(&binary, None, &endpoints, "Vulkan0"),
            None
        );
        drop(guard);
        let logs = String::from_utf8_lossy(&buffer.0.lock().unwrap()).into_owned();
        assert_eq!(
            logs.matches("local GPU pin skipped").count(),
            1,
            "exactly one warning for the skipped pin: {logs}"
        );
        assert!(logs.contains("WARN"), "{logs}");
        assert!(logs.contains("exited with status 3"), "{logs}");
        let dir_text = dir.path().to_string_lossy().to_string();
        assert!(
            !logs.contains(&dir_text),
            "skip log must not leak a path: {logs}"
        );
    }

    #[test]
    fn llama_selection_never_lets_a_shared_heap_beat_a_discrete_card() {
        // 18 GB integrated heap vs 8 GB RTX on the same 32 GB host.
        let devices = vec![
            listed_with_uma("Vulkan", 0, "Intel(R) Arc(TM) Graphics", 18432, true),
            listed_with_uma("Vulkan", 1, "NVIDIA GeForce RTX 4060", 8192, false),
        ];
        let (_, name, vram, count, integrated) =
            summarize_llama_devices(&devices, &[], 32 * GIB).unwrap();
        assert_eq!(name.as_deref(), Some("NVIDIA GeForce RTX 4060"));
        assert_eq!(vram, Some(8192 * MIB));
        assert_eq!(count, 1);
        assert!(!integrated);
        assert_eq!(
            select_llama_gpu_device(&devices, &[], 32 * GIB)
                .unwrap()
                .index,
            1
        );

        // Same host without the uma flag: the registry figure shows the
        // 18 GB heap exceeds the 16 GiB dedicated figure, so it is shared.
        let adapters = vec![
            adapter("Intel(R) Arc(TM) Graphics", Some(16 * GIB)),
            adapter("NVIDIA GeForce RTX 4060", Some(8 * GIB)),
        ];
        let plain = vec![
            listed("Vulkan", 0, "Intel(R) Arc(TM) Graphics", 18432),
            listed("Vulkan", 1, "NVIDIA GeForce RTX 4060", 8192),
        ];
        let (_, name, vram, count, integrated) =
            summarize_llama_devices(&plain, &adapters, 32 * GIB).unwrap();
        assert_eq!(name.as_deref(), Some("NVIDIA GeForce RTX 4060"));
        assert_eq!(vram, Some(8 * GIB));
        assert_eq!(count, 1);
        assert!(!integrated);
    }

    #[test]
    fn windows_registry_path_budget_is_the_registry_figure() {
        struct Case {
            label: &'static str,
            name: &'static str,
            registry: Option<u64>,
            ram: u64,
            max_budget: u64,
        }
        let cases = [
            Case {
                label: "Radeon Pro VII 16 GB / 64 GB RAM",
                name: "AMD Radeon Pro VII",
                registry: Some(16 * GIB),
                ram: 64 * GIB,
                max_budget: 14 * GIB,
            },
            Case {
                label: "Arc A350M 4 GB / 16 GB RAM",
                name: "Intel(R) Arc(TM) A350M/A370M/A550M/A770M",
                registry: Some(4 * GIB),
                ram: 16 * GIB,
                max_budget: 0,
            },
            Case {
                label: "RX 6800 16 GB / 24 GB RAM",
                name: "AMD Radeon RX 6800",
                registry: Some(16 * GIB),
                ram: 24 * GIB,
                max_budget: 14 * GIB,
            },
            Case {
                label: "RTX 5090 32 GB / 32 GB RAM",
                name: "NVIDIA GeForce RTX 5090",
                registry: Some(32 * GIB),
                ram: 32 * GIB,
                max_budget: 28 * GIB,
            },
            Case {
                label: "UHD 630 128 MB / 16 GB RAM",
                name: "Intel(R) UHD Graphics 630",
                registry: Some(128 * MIB),
                ram: 16 * GIB,
                max_budget: 0,
            },
            Case {
                label: "APU 4 GB carve-out / 32 GB RAM",
                name: "AMD Radeon(TM) Graphics",
                registry: Some(4 * GIB),
                ram: 32 * GIB,
                max_budget: 0,
            },
            Case {
                label: "adapter with no figure",
                name: "AMD Radeon(TM) 8060S Graphics",
                registry: None,
                ram: 128 * GIB,
                max_budget: 0,
            },
        ];
        for case in cases {
            let adapters = vec![adapter(case.name, case.registry)];
            let (name, vram, devices, integrated) =
                summarize_windows_display_adapters(&adapters, case.ram).unwrap();
            assert_eq!(name, case.name, "{}", case.label);
            assert_eq!(
                vram, case.registry,
                "{}: the registry figure is the dedicated VRAM",
                case.label
            );
            assert_eq!(devices, 1, "{}", case.label);
            let profile = evaluate_contribution_profile_for(
                "vulkan",
                integrated,
                case.ram,
                vram,
                1024 * GIB,
            );
            assert_eq!(
                profile.max_memory_budget_bytes, case.max_budget,
                "{}: budget comes from the registry figure, not RAM",
                case.label
            );
            if let Some(figure) = case.registry {
                assert!(
                    profile.max_memory_budget_bytes <= figure,
                    "{}: budget {} above the registry figure {}",
                    case.label,
                    profile.max_memory_budget_bytes,
                    figure
                );
            }
        }

        // Choosing between adapters: the largest registry figure wins, as
        // upstream does.
        let two = vec![
            adapter("NVIDIA GeForce RTX 4060", Some(8 * GIB)),
            adapter("AMD Radeon(TM) 8060S Graphics", Some(96 * GIB)),
        ];
        let (name, vram, devices, _) =
            summarize_windows_display_adapters(&two, 128 * GIB).unwrap();
        assert_eq!(name, "AMD Radeon(TM) 8060S Graphics");
        assert_eq!(vram, Some(96 * GIB));
        assert_eq!(devices, 2);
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
        let adapters = parse_windows_display_adapters(&names, &memory, "", "", "");
        assert_eq!(adapters.len(), 4);
        let (name, vram, devices, integrated) =
            summarize_windows_display_adapters(&adapters, 32 * GIB).unwrap();
        assert_eq!(name, "NVIDIA GeForce RTX 5070 Ti");
        assert_eq!(vram, Some(0x0003_f700_0000));
        assert_eq!(devices, 1);
        assert!(!integrated);
    }

    #[test]
    fn windows_registry_skips_disabled_enum_instance() {
        // `ConfigFlags` lives on the `Enum` device instance, whose `Driver`
        // value names the class subkey. Instance A disables class \0001;
        // instances B and C keep \0000 and \0002; an identical second card
        // under \0000 and \0001 is not collapsed by name.
        let names = format!(
            "{REG_KEY}\\0000\r\n    DriverDesc    REG_SZ    NVIDIA GeForce RTX 5070 Ti\r\n\r\n\
             {REG_KEY}\\0001\r\n    DriverDesc    REG_SZ    NVIDIA GeForce RTX 5070 Ti\r\n\r\n\
             {REG_KEY}\\0002\r\n    DriverDesc    REG_SZ    AMD Radeon RX 7900 XTX\r\n"
        );
        let memory = format!(
            "{REG_KEY}\\0000\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x400000000\r\n\r\n\
             {REG_KEY}\\0001\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x400000000\r\n\r\n\
             {REG_KEY}\\0002\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x600000000\r\n"
        );
        const ENUM: &str = "HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Enum\\PCI";
        let enum_flags = format!(
            "{ENUM}\\VEN_10DE&DEV_2C05&SUBSYS_A&REV_A1\\INST_A\r\n    ConfigFlags    REG_DWORD    0x1\r\n\r\n\
             {ENUM}\\VEN_10DE&DEV_2C05&SUBSYS_B&REV_A1\\INST_B\r\n    ConfigFlags    REG_DWORD    0x0\r\n\r\n\
             {ENUM}\\VEN_1002&DEV_744C&SUBSYS_C&REV_C8\\INST_C\r\n    ConfigFlags    REG_DWORD    0x0\r\n"
        );
        let enum_driver = format!(
            "{ENUM}\\VEN_10DE&DEV_2C05&SUBSYS_A&REV_A1\\INST_A\r\n    Driver    REG_SZ    {{4d36e968-e325-11ce-bfc1-08002be10318}}\\0001\r\n\r\n\
             {ENUM}\\VEN_10DE&DEV_2C05&SUBSYS_B&REV_A1\\INST_B\r\n    Driver    REG_SZ    {{4d36e968-e325-11ce-bfc1-08002be10318}}\\0000\r\n\r\n\
             {ENUM}\\VEN_1002&DEV_744C&SUBSYS_C&REV_C8\\INST_C\r\n    Driver    REG_SZ    {{4d36e968-e325-11ce-bfc1-08002be10318}}\\0002\r\n"
        );
        let adapters =
            parse_windows_display_adapters(&names, &memory, &enum_flags, &enum_driver, "");
        assert!(!adapters[0].disabled);
        assert!(adapters[1].disabled);
        assert!(!adapters[2].disabled);
        let (name, vram, devices, _integrated) =
            summarize_windows_display_adapters(&adapters, 64 * GIB).unwrap();
        assert_eq!(
            devices, 2,
            "the disabled duplicate is dropped, both real cards count"
        );
        assert_eq!(name, "AMD Radeon RX 7900 XTX");
        assert_eq!(vram, Some(24 * 1024 * 1024 * 1024));
    }

    #[test]
    fn windows_registry_drops_class_subkey_without_live_enum_instance() {
        // A card moved to another slot leaves an old class subkey with no
        // `Enum` instance. Do not restore name dedup: the two cards keep
        // their own subkeys, only the live one counts.
        let names = format!(
            "{REG_KEY}\\0000\r\n    DriverDesc    REG_SZ    NVIDIA GeForce RTX 4090\r\n\r\n\
             {REG_KEY}\\0001\r\n    DriverDesc    REG_SZ    NVIDIA GeForce RTX 4090\r\n"
        );
        let memory = format!(
            "{REG_KEY}\\0000\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x600000000\r\n\r\n\
             {REG_KEY}\\0001\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x600000000\r\n"
        );
        const ENUM: &str = "HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Enum\\PCI";
        let enum_driver = format!(
            "{ENUM}\\VEN_10DE&DEV_2684&SUBSYS_A&REV_A1\\INST_0\r\n    Driver    REG_SZ    {{4d36e968-e325-11ce-bfc1-08002be10318}}\\0001\r\n"
        );
        let service_instances =
            "HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\Enum\r\n\
                 0    REG_SZ    PCI\\VEN_10DE&DEV_2684&SUBSYS_A&REV_A1\\INST_0\r\n\
                 Count    REG_DWORD    0x1\r\n";
        let adapters =
            parse_windows_display_adapters(&names, &memory, "", &enum_driver, service_instances);
        assert!(!adapters[0].present, "no Enum instance backs \\0000");
        assert!(adapters[1].present, "\\0001 is the live card");
        let (name, vram, devices, integrated) =
            summarize_windows_display_adapters(&adapters, 64 * GIB).unwrap();
        assert_eq!(name, "NVIDIA GeForce RTX 4090");
        assert_eq!(vram, Some(24 * GIB));
        assert_eq!(devices, 1, "the stale subkey is not a second GPU");
        assert!(!integrated);
    }

    #[test]
    fn windows_registry_two_present_identical_cards_count_two() {
        let names = format!(
            "{REG_KEY}\\0000\r\n    DriverDesc    REG_SZ    NVIDIA GeForce RTX 4090\r\n\r\n\
             {REG_KEY}\\0001\r\n    DriverDesc    REG_SZ    NVIDIA GeForce RTX 4090\r\n"
        );
        let memory = format!(
            "{REG_KEY}\\0000\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x600000000\r\n\r\n\
             {REG_KEY}\\0001\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x600000000\r\n"
        );
        const ENUM: &str = "HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Enum\\PCI";
        let enum_driver = format!(
            "{ENUM}\\VEN_10DE&DEV_2684&SUBSYS_A&REV_A1\\INST_0\r\n    Driver    REG_SZ    {{4d36e968-e325-11ce-bfc1-08002be10318}}\\0000\r\n\r\n\
             {ENUM}\\VEN_10DE&DEV_2684&SUBSYS_A&REV_A1\\INST_1\r\n    Driver    REG_SZ    {{4d36e968-e325-11ce-bfc1-08002be10318}}\\0001\r\n"
        );
        let service_instances =
            "HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\Enum\r\n\
                 0    REG_SZ    PCI\\VEN_10DE&DEV_2684&SUBSYS_A&REV_A1\\INST_0\r\n\
                 1    REG_SZ    PCI\\VEN_10DE&DEV_2684&SUBSYS_A&REV_A1\\INST_1\r\n\
                 Count    REG_DWORD    0x2\r\n";
        let adapters =
            parse_windows_display_adapters(&names, &memory, "", &enum_driver, service_instances);
        let (_, vram, devices, integrated) =
            summarize_windows_display_adapters(&adapters, 64 * GIB).unwrap();
        assert_eq!(devices, 2, "two identical present cards stay two");
        assert_eq!(vram, Some(24 * GIB));
        assert!(!integrated);
    }

    #[test]
    fn windows_registry_hub_fixture_counts_only_present_gpu() {
        // Read-only `reg query` output from the hub (RTX 5070 Ti + disabled
        // Ryzen iGPU + a stale RTX 5070 Ti class subkey from an earlier card).
        let names = format!(
            "{REG_KEY}\\0000\r\n    DriverDesc    REG_SZ    NVIDIA GeForce RTX 5070 Ti\r\n\r\n\
             {REG_KEY}\\0001\r\n    DriverDesc    REG_SZ    NVIDIA GeForce RTX 5070 Ti\r\n\r\n\
             {REG_KEY}\\0002\r\n    DriverDesc    REG_SZ    AMD Radeon(TM) Graphics\r\n\r\n\
             {REG_KEY}\\0003\r\n    DriverDesc    REG_SZ    Microsoft Remote Display Adapter\r\n\r\n\
             {REG_KEY}\\0004\r\n    DriverDesc    REG_SZ    Microsoft Remote Display Adapter\r\n"
        );
        let memory = format!(
            "{REG_KEY}\\0000\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x3faf00000\r\n\r\n\
             {REG_KEY}\\0001\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x3faf00000\r\n\r\n\
             {REG_KEY}\\0002\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x20000000\r\n"
        );
        const ENUM: &str = "HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Enum\\PCI";
        let enum_flags = format!(
            "{ENUM}\\VEN_1002&DEV_164E&SUBSYS_D0001458&REV_CB\\4&16012499&0&0041\r\n    ConfigFlags    REG_DWORD    0x0\r\n\r\n\
             {ENUM}\\VEN_10DE&DEV_2C05&SUBSYS_144D196E&REV_A1\\76F081CD0E2DB04800\r\n    ConfigFlags    REG_DWORD    0x20\r\n\r\n\
             {ENUM}\\VEN_10DE&DEV_2C05&SUBSYS_53101462&REV_A1\\E475067F962DB04800\r\n    ConfigFlags    REG_DWORD    0x0\r\n"
        );
        let enum_driver = format!(
            "{ENUM}\\VEN_1002&DEV_164E&SUBSYS_D0001458&REV_CB\\4&16012499&0&0041\r\n    Driver    REG_SZ    {{4d36e968-e325-11ce-bfc1-08002be10318}}\\0002\r\n\r\n\
             {ENUM}\\VEN_10DE&DEV_2C05&SUBSYS_144D196E&REV_A1\\76F081CD0E2DB04800\r\n    Driver    REG_SZ    {{4d36e968-e325-11ce-bfc1-08002be10318}}\\0000\r\n\r\n\
             {ENUM}\\VEN_10DE&DEV_2C05&SUBSYS_53101462&REV_A1\\E475067F962DB04800\r\n    Driver    REG_SZ    {{4d36e968-e325-11ce-bfc1-08002be10318}}\\0001\r\n"
        );
        // `Services\nvlddmkm\Enum` lists only the present card; the AMD
        // service has no Enum key because that iGPU is not present.
        let service_instances =
            "HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\Enum\r\n\
                 0    REG_SZ    PCI\\VEN_10DE&DEV_2C05&SUBSYS_53101462&REV_A1\\E475067F962DB04800\r\n\
                 Count    REG_DWORD    0x1\r\n";
        let adapters = parse_windows_display_adapters(
            &names,
            &memory,
            &enum_flags,
            &enum_driver,
            service_instances,
        );
        assert!(!adapters[0].present);
        assert!(adapters[1].present);
        assert!(!adapters[2].present);
        let (name, vram, devices, integrated) =
            summarize_windows_display_adapters(&adapters, 33_947_557_888).unwrap();
        assert_eq!(name, "NVIDIA GeForce RTX 5070 Ti");
        assert_eq!(vram, Some(0x3faf00000));
        assert_eq!(devices, 1);
        assert!(!integrated);
    }

    /// Serializes the tests that reach the `warn_probe_failure` callsite so
    /// its once-only tracing registration cannot race across test threads.
    static PROBE_WARN_CALLSITE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn failed_probe_logs_a_warning_without_paths() {
        let _lock = PROBE_WARN_CALLSITE_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        #[derive(Clone, Default)]
        struct SharedBuffer(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for SharedBuffer {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for SharedBuffer {
            type Writer = SharedBuffer;
            fn make_writer(&'a self) -> Self::Writer {
                self.clone()
            }
        }
        let dir = TempDir::new().unwrap();
        let binary = write_failing_llama_server(dir.path(), 3);
        // Register the callsite once before installing the capture subscriber;
        // `set_default` then rebuilds interest with this thread's subscriber.
        warn_probe_failure("warmup");
        let buffer = SharedBuffer::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(buffer.clone())
            .with_max_level(tracing::Level::WARN)
            .with_ansi(false)
            .finish();
        let guard = tracing::subscriber::set_default(subscriber);
        tracing::callsite::rebuild_interest_cache();
        assert!(verified_llama_devices(&binary, None).is_none());
        drop(guard);
        let logs = String::from_utf8_lossy(&buffer.0.lock().unwrap()).into_owned();
        assert!(
            logs.contains("WARN") && logs.contains("llama-server device probe failed"),
            "{logs}"
        );
        assert!(logs.contains("exited with status 3"), "{logs}");
        let dir_text = dir.path().to_string_lossy().to_string();
        assert!(
            !logs.contains(&dir_text),
            "probe log must not leak a path: {logs}"
        );
    }

    #[test]
    fn windows_vulkan_selection_returns_listed_device_name() {
        // The `--device` argument is the device name llama.cpp prints
        // (`VulkanN`), never a raw `GGML_VK_VISIBLE_DEVICES` index.
        let devices = vec![
            listed_with_uma("Vulkan", 0, "Intel(R) UHD Graphics 630", 128000, true),
            listed_with_uma("Vulkan", 1, "NVIDIA GeForce GTX 1660 Ti", 6144, false),
        ];
        assert_eq!(
            vulkan_device_argument(&devices, &[], 32 * GIB).as_deref(),
            Some("Vulkan1")
        );

        let single = vec![listed("Vulkan", 0, "NVIDIA GeForce RTX 5070 Ti", 16303)];
        assert_eq!(
            vulkan_device_argument(&single, &[], 32 * GIB),
            None,
            "one device needs no pin"
        );

        let cuda = vec![
            listed("CUDA", 0, "NVIDIA GeForce RTX 4090", 24564),
            listed("Vulkan", 0, "NVIDIA GeForce RTX 4090", 24564),
        ];
        assert_eq!(
            vulkan_device_argument(&cuda, &[], 64 * GIB),
            None,
            "CUDA family wins"
        );
    }

    #[test]
    fn resolve_llama_server_for_probe_honors_explicit_runtime_dir() {
        let dir = TempDir::new().unwrap();
        let runtime_root = dir.path().join("runtime");
        let managed = runtime_root.join(format!("{PINNED_LLAMA_CPP_TAG}-windows-x86_64-vulkan"));
        fs::create_dir_all(&managed).unwrap();
        let binary = managed.join(llama_server_exe_name());
        fs::write(&binary, b"placeholder").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let cfg = NodeConfig::default();
        assert_eq!(
            resolve_llama_server_for_probe(&cfg, Some(&runtime_root)),
            Some(binary.canonicalize().unwrap()),
            "probe lookup must use probe_system_in's explicit runtime_dir, not the global dir"
        );
        // A relative configured path is never used for the probe.
        let mut relative = NodeConfig::default();
        relative.llama_server_binary = Some(PathBuf::from("llama-server"));
        assert_eq!(
            resolve_llama_server_for_probe(&relative, Some(&runtime_root)),
            Some(binary.canonicalize().unwrap())
        );
    }

    #[test]
    fn run_command_with_timeout_captures_success_and_rejects_failure() {
        #[cfg(windows)]
        let (mut ok, mut fail) = (
            {
                let mut c = std::process::Command::new("cmd.exe");
                c.args(["/C", "echo   Vulkan0: Test GPU (1024 MiB, 512 MiB free)"]);
                c
            },
            {
                let mut c = std::process::Command::new("cmd.exe");
                c.args(["/C", "exit 3"]);
                c
            },
        );
        #[cfg(unix)]
        let (mut ok, mut fail) = (
            {
                let mut c = std::process::Command::new("/bin/sh");
                c.args([
                    "-c",
                    "printf '  Vulkan0: Test GPU (1024 MiB, 512 MiB free)\\n'",
                ]);
                c
            },
            {
                let mut c = std::process::Command::new("/bin/sh");
                c.args(["-c", "exit 3"]);
                c
            },
        );
        let out = run_command_with_timeout(&mut ok, std::time::Duration::from_secs(5))
            .expect("exit 0 returns output");
        let devices = parse_llama_list_devices(&String::from_utf8_lossy(&out.stdout));
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].name, "Test GPU");
        assert_eq!(
            run_command_with_timeout(&mut fail, std::time::Duration::from_secs(5)).unwrap_err(),
            CommandFailure::Exit(Some(3)),
            "non-zero exit is rejected with its status"
        );
    }

    #[test]
    fn run_command_with_timeout_kills_a_hanging_child() {
        #[cfg(windows)]
        let mut cmd = {
            let mut c = std::process::Command::new("ping.exe");
            c.args(["-n", "30", "127.0.0.1"]);
            c
        };
        #[cfg(unix)]
        let mut cmd = {
            let mut c = std::process::Command::new("sleep");
            c.arg("30");
            c
        };
        let started = std::time::Instant::now();
        assert_eq!(
            run_command_with_timeout(&mut cmd, std::time::Duration::from_millis(300)).unwrap_err(),
            CommandFailure::Timeout(std::time::Duration::from_millis(300))
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "timeout must kill and reap the child promptly"
        );
    }

    #[test]
    fn run_command_with_timeout_runs_in_requested_working_directory() {
        let dir = TempDir::new().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let expected = canonical
            .to_string_lossy()
            .trim_start_matches(r"\\?\")
            .to_string();
        #[cfg(windows)]
        let mut cmd = {
            let mut c = std::process::Command::new("cmd.exe");
            c.args(["/C", "cd"]);
            c.current_dir(&canonical);
            c
        };
        #[cfg(unix)]
        let mut cmd = {
            let mut c = std::process::Command::new("/bin/sh");
            c.args(["-c", "pwd -P"]);
            c.current_dir(&canonical);
            c
        };
        let out = run_command_with_timeout(&mut cmd, std::time::Duration::from_secs(5)).unwrap();
        let printed = String::from_utf8_lossy(&out.stdout)
            .trim()
            .trim_start_matches(r"\\?\")
            .to_string();
        assert!(
            printed.eq_ignore_ascii_case(&expected),
            "child cwd was {printed:?}, expected {expected:?}"
        );
    }

    #[test]
    fn verified_llama_devices_verifies_sha_before_running() {
        let _lock = PROBE_WARN_CALLSITE_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let dir = TempDir::new().unwrap();
        let binary = write_fake_llama_server(
            dir.path(),
            &verbose_listing(&[
                ("NVIDIA GeForce GTX 1660 Ti", "Vulkan", 6144, false),
                ("Intel(R) UHD Graphics 630", "Vulkan", 128000, true),
            ]),
        );
        let actual = sha256_file_hex(&binary).unwrap();
        let devices = verified_llama_devices(&binary, Some(&actual))
            .expect("a runnable binary with the pinned digest is probed");
        assert_eq!(devices.len(), 2);
        assert_eq!(devices[0].integrated, Some(false));
        assert_eq!(devices[1].integrated, Some(true));

        // The same runnable fixture with a mismatching pin must not run.
        let mismatch = "0".repeat(64);
        assert!(
            verified_llama_devices(&binary, Some(&mismatch)).is_none(),
            "a file whose SHA-256 differs from llama_server_sha256 is never run"
        );
        // A non-runnable file fails cleanly even with its matching digest.
        let broken = dir.path().join("broken").join(llama_server_exe_name());
        fs::create_dir_all(broken.parent().unwrap()).unwrap();
        fs::write(&broken, b"not an executable").unwrap();
        let broken_sha = sha256_file_hex(&broken).unwrap();
        assert!(verified_llama_devices(&broken, Some(&broken_sha)).is_none());
    }

    #[test]
    fn verified_llama_devices_rejects_symlinked_binary() {
        let _lock = PROBE_WARN_CALLSITE_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let dir = TempDir::new().unwrap();
        let real_dir = dir.path().join("real");
        fs::create_dir_all(&real_dir).unwrap();
        let real = write_fake_llama_server(
            &real_dir,
            &verbose_listing(&[("NVIDIA GeForce GTX 1660 Ti", "Vulkan", 6144, false)]),
        );
        let link = dir.path().join("linked-llama-server");
        #[cfg(unix)]
        let made = std::os::unix::fs::symlink(&real, &link).is_ok();
        #[cfg(windows)]
        let made = std::os::windows::fs::symlink_file(&real, &link).is_ok();
        if !made {
            // Without symlink privilege (non-elevated Windows) skip.
            return;
        }
        assert!(
            verified_llama_devices(&link, None).is_none(),
            "a symlinked llama-server is rejected before it is executed"
        );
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
    fn rpc_runtimes_compatible_accepts_cross_os_pins_and_rejects_unknown() {
        let mac_metal = PINNED_GGML_RPC_SERVER_SHA256S[0];
        let linux_cpu = PINNED_GGML_RPC_SERVER_SHA256S[1];
        let win_x64 = PINNED_GGML_RPC_SERVER_SHA256S[4];
        let unknown = "0".repeat(64);
        assert!(rpc_runtimes_compatible(mac_metal, mac_metal));
        assert!(rpc_runtimes_compatible(mac_metal, linux_cpu));
        assert!(rpc_runtimes_compatible(mac_metal, win_x64));
        assert!(rpc_runtimes_compatible(&unknown, &unknown));
        assert!(!rpc_runtimes_compatible(mac_metal, &unknown));
        assert!(!rpc_runtimes_compatible(&unknown, linux_cpu));
    }

    #[test]
    fn rpc_runtimes_compatible_never_mixes_generations() {
        for current in PINNED_GGML_RPC_SERVER_SHA256S {
            let new = rpc_runtime_tag_digest(current);
            assert!(rpc_runtimes_compatible(
                &new,
                PINNED_GGML_RPC_SERVER_SHA256S[0]
            ));
            for legacy in LEGACY_GGML_RPC_SERVER_SHA256S {
                let old = rpc_runtime_tag_digest_for_tag("b12977", legacy);
                assert!(rpc_runtimes_compatible(
                    &old,
                    LEGACY_GGML_RPC_SERVER_SHA256S[0]
                ));
                assert!(!rpc_runtimes_compatible(&new, &old));
                assert!(!rpc_runtimes_compatible(&old, &new));
                assert!(!rpc_runtimes_compatible(current, legacy));
                assert!(!rpc_runtimes_compatible(&new, legacy));
                assert!(!rpc_runtimes_compatible(&old, current));
            }
        }
    }

    #[tokio::test]
    async fn probe_system_offers_upgrade_without_disabling_legacy_runtime() {
        let temp = TempDir::new().unwrap();
        let root = temp.path().join("lucidd/runtime");
        let config_path = temp.path().join("node.toml");
        let store = crate::node_config::NodeConfigStore::load_or_default(Some(config_path.clone()))
            .unwrap();
        for tag in ["b12977", "b13526"] {
            let dir = root.join(format!("{tag}-macos-arm64-metal"));
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join(llama_server_exe_name());
            fs::write(&path, tag).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
            }
            assert_eq!(
                find_installed_pinned_llama_server_in(&root),
                Some(path.canonicalize().unwrap())
            );
            let sha = sha256_file_hex(&path).unwrap();
            persist_runtime_pin(&store, path.clone(), sha.clone()).unwrap();
            let cfg =
                crate::node_config::NodeConfigStore::load_or_default(Some(config_path.clone()))
                    .unwrap()
                    .snapshot();
            assert_eq!(cfg.llama_server_binary.as_ref(), Some(&path));
            assert_eq!(cfg.llama_server_sha256.as_ref(), Some(&sha));
            let runtime = probe_system_in(&cfg, Some(root.clone())).await.runtime;
            assert_eq!(runtime.status, "ready");
            assert_eq!(runtime.installed_tag.as_deref(), Some(tag));
            assert_eq!(runtime.latest_tag, "b13526");
            assert_eq!(
                runtime.update_available,
                tag == "b12977" && runtime.downloadable_tag.is_some()
            );
            let mut hardware = fallback_hardware();
            hardware.os = "macos".into();
            hardware.arch = "aarch64".into();
            let managed = inspect_runtime_status(&cfg, &hardware, Some(&root));
            assert_eq!(managed.update_available, tag == "b12977");
            let custom = inspect_runtime_status(&cfg, &hardware, Some(&root.join("other")));
            assert!(!custom.update_available);
            assert!(custom.installed_tag.is_none());
        }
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

    #[test]
    fn infer_quantization_recognizes_modern_formats_and_specificity() {
        assert_eq!(
            infer_quantization_from_name("NemoChonk-Nano-95B-A7B-Preview-MXFP4"),
            Some("MXFP4".to_string())
        );
        assert_eq!(
            infer_quantization_from_name("Qwen3-Coder-MXFP4_MOE"),
            Some("MXFP4_MOE".to_string())
        );
        assert_eq!(
            infer_quantization_from_name("Qwen3-32B-UD-Q4_K_XL"),
            Some("Q4_K_XL".to_string())
        );
        assert_eq!(
            infer_quantization_from_name("Llama-3-8B-IQ4_NL"),
            Some("IQ4_NL".to_string())
        );
        assert_eq!(
            infer_quantization_from_name("Qwen3.8-IQ3_XXS"),
            Some("IQ3_XXS".to_string())
        );
        assert_eq!(
            infer_quantization_from_name("Qwen3-4B-IQ2_XXS"),
            Some("IQ2_XXS".to_string())
        );
        assert_eq!(
            infer_quantization_from_name("Gemma-4-Q4_1"),
            Some("Q4_1".to_string())
        );
        assert_eq!(
            infer_quantization_from_name("Model-BF16"),
            Some("BF16".to_string())
        );
        assert_eq!(
            infer_quantization_from_name("Model-F16"),
            Some("F16".to_string())
        );
    }

    #[test]
    fn resolve_ollama_models_root_prefers_valid_env_override() {
        let dir = TempDir::new().unwrap();
        let custom = dir.path().join("custom-ollama");
        fs::create_dir_all(&custom).unwrap();
        let home = dir.path().join("home");

        assert_eq!(
            resolve_ollama_models_root(Some(&custom), Some(&home)),
            Some(custom)
        );
        assert_eq!(
            resolve_ollama_models_root(Some(&dir.path().join("missing")), Some(&home)),
            Some(home.join(".ollama").join("models"))
        );
        assert_eq!(
            resolve_ollama_models_root(None, Some(&home)),
            Some(home.join(".ollama").join("models"))
        );
    }

    #[test]
    fn read_lmstudio_settings_models_dir_reads_valid_dir_and_rejects_sensitive_or_symlink() {
        let dir = TempDir::new().unwrap();
        let custom_models = dir.path().join("lms-models");
        fs::create_dir_all(&custom_models).unwrap();

        let settings = dir.path().join("settings.json");
        fs::write(
            &settings,
            serde_json::json!({ "modelsDirectory": custom_models }).to_string(),
        )
        .unwrap();
        assert_eq!(
            read_lmstudio_settings_models_dir(&settings),
            Some(custom_models.canonicalize().unwrap())
        );

        let bad_settings = dir.path().join("bad-settings.json");
        fs::write(
            &bad_settings,
            serde_json::json!({ "modelsDirectory": "/etc" }).to_string(),
        )
        .unwrap();
        assert_eq!(read_lmstudio_settings_models_dir(&bad_settings), None);

        #[cfg(unix)]
        {
            let link_settings = dir.path().join("link-settings.json");
            std::os::unix::fs::symlink(&settings, &link_settings).unwrap();
            assert_eq!(read_lmstudio_settings_models_dir(&link_settings), None);
        }
    }

    #[cfg(unix)]
    #[test]
    fn scan_huggingface_hub_resolves_intra_repo_symlinks_dedups_and_blocks_escapes() {
        let dir = TempDir::new().unwrap();
        let hub = dir.path().join("hub");
        let repo = hub.join("models--org--mistral-nano-gguf");
        let blobs = repo.join("blobs");
        let snap1 = repo.join("snapshots").join("rev1");
        let snap2 = repo.join("snapshots").join("rev2");
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir_all(&snap1).unwrap();
        fs::create_dir_all(&snap2).unwrap();

        let model_blob = blobs.join("sha256-model-blob");
        fs::write(&model_blob, b"GGUF\x03\x00\x00\x00weights").unwrap();
        let mmproj_blob = blobs.join("sha256-mmproj-blob");
        fs::write(&mmproj_blob, b"GGUF\x03\x00\x00\x00projector").unwrap();
        let mtp_blob = blobs.join("sha256-mtp-blob");
        fs::write(&mtp_blob, b"GGUF\x03\x00\x00\x00draft").unwrap();

        // Outside file that an escaping symlink tries to reference.
        let outside = dir.path().join("outside-secret.gguf");
        fs::write(&outside, b"GGUF\x03\x00\x00\x00outside").unwrap();

        std::os::unix::fs::symlink(
            "../../blobs/sha256-model-blob",
            snap1.join("Mistral-Nano-MXFP4.gguf"),
        )
        .unwrap();
        std::os::unix::fs::symlink(
            "../../blobs/sha256-mmproj-blob",
            snap1.join("mmproj-Mistral-Nano-Q8_0.gguf"),
        )
        .unwrap();
        std::os::unix::fs::symlink(
            "../../blobs/sha256-mtp-blob",
            snap1.join("mtp-Mistral-Nano-Q4_0.gguf"),
        )
        .unwrap();
        std::os::unix::fs::symlink(&outside, snap1.join("Escaping-Model.gguf")).unwrap();

        // Second snapshot pointing to the exact same model blob must deduplicate.
        std::os::unix::fs::symlink(
            "../../blobs/sha256-model-blob",
            snap2.join("Mistral-Nano-MXFP4.gguf"),
        )
        .unwrap();

        let (found, store_found) = scan_huggingface_hub_at(&hub, 64 * GIB);
        assert!(store_found);
        assert_eq!(
            found.len(),
            1,
            "must deduplicate snapshots, skip mmproj/mtp, and block escaping symlinks"
        );
        let model = &found[0];
        assert_eq!(model.name, "Mistral-Nano-MXFP4");
        assert_eq!(model.source, "huggingface");
        assert_eq!(model.quantization.as_deref(), Some("MXFP4"));
        assert_eq!(
            model.path,
            model_blob.canonicalize().unwrap().display().to_string()
        );
        assert!(model.supports_vision);
        assert_eq!(
            model.mmproj_path.as_deref(),
            Some(
                mmproj_blob
                    .canonicalize()
                    .unwrap()
                    .display()
                    .to_string()
                    .as_str()
            )
        );
    }

    #[cfg(unix)]
    #[test]
    fn scan_huggingface_hub_merges_mmproj_when_projector_only_in_later_snapshot() {
        let dir = TempDir::new().unwrap();
        let hub = dir.path().join("hub");
        let repo = hub.join("models--org--vision-rev-order");
        let blobs = repo.join("blobs");
        // Alphabetically first snapshot has NO mmproj; later snapshot DOES.
        let snap_first = repo.join("snapshots").join("000-without-mmproj");
        let snap_later = repo.join("snapshots").join("zzz-with-mmproj");
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir_all(&snap_first).unwrap();
        fs::create_dir_all(&snap_later).unwrap();

        let model_blob = blobs.join("sha256-model-blob");
        fs::write(&model_blob, b"GGUF\x03\x00\x00\x00weights").unwrap();
        let mmproj_blob = blobs.join("sha256-mmproj-blob");
        fs::write(&mmproj_blob, b"GGUF\x03\x00\x00\x00projector").unwrap();

        std::os::unix::fs::symlink(
            "../../blobs/sha256-model-blob",
            snap_first.join("Mistral-Nano-MXFP4.gguf"),
        )
        .unwrap();
        std::os::unix::fs::symlink(
            "../../blobs/sha256-model-blob",
            snap_later.join("Mistral-Nano-MXFP4.gguf"),
        )
        .unwrap();
        std::os::unix::fs::symlink(
            "../../blobs/sha256-mmproj-blob",
            snap_later.join("mmproj-Mistral-Nano-Q8_0.gguf"),
        )
        .unwrap();

        let (found, store_found) = scan_huggingface_hub_at(&hub, 64 * GIB);
        assert!(store_found);
        assert_eq!(found.len(), 1);
        assert!(found[0].supports_vision);
        assert_eq!(
            found[0].mmproj_path.as_deref(),
            Some(
                mmproj_blob
                    .canonicalize()
                    .unwrap()
                    .display()
                    .to_string()
                    .as_str()
            )
        );
    }

    #[test]
    fn scan_downloads_only_checks_top_level_and_dedup_prefers_richer_source() {
        let dir = TempDir::new().unwrap();
        let top_gguf = dir.path().join("QuickTest-Q4_K_M.gguf");
        fs::write(&top_gguf, b"GGUF\x03\x00\x00\x00top").unwrap();
        let nested_dir = dir.path().join("subdir");
        fs::create_dir_all(&nested_dir).unwrap();
        fs::write(
            nested_dir.join("Nested-Should-Not-Appear.gguf"),
            b"GGUF\x03\x00\x00\x00nested",
        )
        .unwrap();

        let (dl_found, dl_store) = scan_downloads_gguf_at(dir.path(), 64 * GIB);
        assert!(dl_store);
        assert_eq!(dl_found.len(), 1);
        assert_eq!(dl_found[0].name, "QuickTest-Q4_K_M");
        assert_eq!(dl_found[0].source, "downloads");

        // Cross-store canonical deduplication keeps the higher-priority source.
        let duplicate_local = DiscoveredLocalModel {
            name: "QuickTest-Q4_K_M".to_string(),
            path: top_gguf.display().to_string(),
            size_bytes: dl_found[0].size_bytes,
            source: "local".to_string(),
            quantization: Some("Q4_K_M".to_string()),
            fits_hardware: true,
            supports_vision: false,
            mmproj_path: None,
        };
        let deduped = dedup_discovered_models(
            dl_found.into_iter().chain(std::iter::once(duplicate_local)),
            MAX_DISCOVERED_MODELS,
        );
        assert_eq!(deduped.len(), 1);
        assert_eq!(deduped[0].source, "downloads");
    }
}
