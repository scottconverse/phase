// SPDX-License-Identifier: AGPL-3.0-or-later

//! Persistent operator-owned node preferences (`~/.config/lucidd/node.toml`).
//!
//! Keeps node-level configuration (approved model folders, pinned runtime
//! binary + SHA-256, explicit providing permissions, onboarding state) cleanly
//! separate from [`crate::policy::PolicyConfig`] (runtime serving/thermal/authz
//! rules) and [`crate::consumer::EnrollmentStore`] (delegated invitation
//! ledger).
//!
//! Security invariants:
//! - Default-off: `providing_enabled` is `false` and `approved_provide_models`
//!   is empty until the user explicitly grants permission.
//! - Private storage: directories are created `0700` and `node.toml` is
//!   written atomically with mode `0600`.
//! - Sandboxed folder allowlist: refuses root, system, device, and sensitive
//!   credential directories (`~/.ssh`, `~/.gnupg`, `~/.aws`, `~/.config/phase`)
//!   before adding any model search folder.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, RwLock,
};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

pub const NODE_CONFIG_SCHEMA: u32 = 1;
const MAX_MODEL_DIRS: usize = 16;
const MAX_APPROVED_MODELS: usize = 256;
const MAX_BOOTSTRAP_PEERS: usize = 8;
/// Per-model slice-count overrides kept in `node.toml`.
pub const MAX_CLUSTER_SLICE_OVERRIDES: usize = 64;
/// Inclusive bounds on a per-model slice count (at most 16 RPC devices).
pub const MIN_CLUSTER_SLICES: u32 = 2;
pub const MAX_CLUSTER_SLICES: u32 = 16;
/// Upper bound on an operator's helper memory budget (1 TiB); offers above
/// it are refused by every coordinator anyway.
pub const MAX_CLUSTER_HELPER_BUDGET_BYTES: u64 = 1 << 40;
/// Smallest helper budget worth offering: one slice plus reserves.
pub const MIN_CLUSTER_HELPER_BUDGET_BYTES: u64 = 1 << 30;
/// Upper bound on an operator's local model disk budget (16 TiB).
pub const MAX_DISK_BUDGET_BYTES: u64 = 16 * (1 << 40);
/// Maximum length (in characters) of a friendly device name or peer label.
pub const MAX_DEVICE_NAME_LEN: usize = 64;
/// Maximum length (in characters) of a compact peer hardware summary (e.g. "Apple M1 · 16 GB").
pub const MAX_HARDWARE_SUMMARY_LEN: usize = 96;
/// Maximum number of saved peer device labels in `node.toml`.
pub const MAX_PEER_LABELS: usize = 64;

/// Sanitize a human-friendly device name: collapse whitespace, reject control
/// characters, and trim to `MAX_DEVICE_NAME_LEN`. Returns `None` if empty.
pub fn sanitize_device_name(raw: &str) -> Option<String> {
    sanitize_bounded_label(raw, MAX_DEVICE_NAME_LEN)
}

/// Sanitize a compact hardware summary string (same control-char and whitespace
/// rules as [`sanitize_device_name`], bounded to `MAX_HARDWARE_SUMMARY_LEN`).
pub fn sanitize_hardware_summary(raw: &str) -> Option<String> {
    sanitize_bounded_label(raw, MAX_HARDWARE_SUMMARY_LEN)
}

fn sanitize_bounded_label(raw: &str, max_len: usize) -> Option<String> {
    let cleaned: String = raw
        .chars()
        .filter(|c| !c.is_control())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if cleaned.is_empty() {
        return None;
    }
    Some(cleaned.chars().take(max_len).collect())
}

fn default_true() -> bool {
    true
}

/// How a coordinator splits layers across its trusted-circle helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClusterSplitMode {
    /// The operator's explicit `cluster_tensor_split`, used verbatim.
    Manual(String),
    /// Slice-quorum planning derives the split from helper offers.
    Auto,
    /// Neither: llama.cpp's own default placement.
    Default,
}

/// How slice-quorum planning distributes slices across Local + online helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClusterSpreadMode {
    /// Fill local GPU memory first and spill only overflow slices to helpers.
    #[default]
    LocalFirst,
    /// Distribute slices proportionally across local + online helpers by usable capacity.
    Spread,
}

/// Smallest and largest accepted `parallel_slots` in a launch profile.
pub const MIN_PARALLEL_SLOTS: u32 = 1;
pub const MAX_PARALLEL_SLOTS: u32 = 32;
/// Default GPU reserve (KV cache + compute working memory) for a profiled
/// model's fit check, in MiB.
pub const DEFAULT_GPU_RESERVE_MIB: u64 = 2_048;
/// Default RAM kept free for the OS and other services, in GiB.
pub const DEFAULT_RAM_RESERVE_GIB: u64 = 8;
/// Upper bounds on the remaining numeric profile fields (generous; anything
/// beyond these is a typo, not an intent).
const MAX_CTX_PER_SLOT: u32 = 1_048_576;
const MAX_N_CPU_MOE: u32 = 1_024;
const MAX_MOE_CACHE_MIB: u64 = 1_048_576;
const MAX_PROFILE_THREADS: u32 = 1_024;
const MAX_PROFILE_BATCH: u32 = 65_536;
const MAX_GPU_RESERVE_MIB: u64 = 1_048_576;
const MAX_RAM_RESERVE_GIB: u64 = 4_096;

fn default_gpu_reserve_mib() -> u64 {
    DEFAULT_GPU_RESERVE_MIB
}

fn default_ram_reserve_gib() -> u64 {
    DEFAULT_RAM_RESERVE_GIB
}

/// Thinking-channel setting passed to `llama-server --reasoning`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningSetting {
    On,
    Off,
    Auto,
}

impl ReasoningSetting {
    pub fn as_arg(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
            Self::Auto => "auto",
        }
    }
}

/// One operator-defined launch profile for a local model (`[[model_profiles]]`
/// in `node.toml`). A model with a profile runs as ONE `llama-server` with
/// `parallel_slots` slots; every field here maps to an exact llama.cpp flag.
///
/// `deny_unknown_fields` makes a typo a startup error instead of a silently
/// ignored setting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelLaunchProfile {
    /// Exact model name as LUCID lists it (e.g. the GGUF file stem / alias)
    /// or its content id.
    pub model: String,
    /// Number of `llama-server` slots (`--parallel N`), 1..=32.
    pub parallel_slots: u32,
    /// Context per slot; `--ctx-size` is `parallel_slots * ctx_per_slot`.
    pub ctx_per_slot: u32,
    /// `--n-cpu-moe N`: keep N layers' MoE expert weights in system RAM.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_cpu_moe: Option<u32>,
    /// `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`.
    #[serde(default)]
    pub lazy_table: bool,
    /// `--moe-cache-mib N`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_cache_mib: Option<u64>,
    /// `-t N`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<u32>,
    /// `-b N -ub N`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<u32>,
    /// `--reasoning on|off|auto`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningSetting>,
    /// Never idle-unloaded and never the LRU eviction victim.
    #[serde(default)]
    pub keep_loaded: bool,
    /// Store this model's KV cache as `q8_0`.
    #[serde(default)]
    pub kv_q8: bool,
    /// GPU memory (MiB) reserved for KV cache + compute in the fit check.
    #[serde(default = "default_gpu_reserve_mib")]
    pub gpu_reserve_mib: u64,
    /// RAM (GiB) kept free for the OS and other services in the fit check.
    #[serde(default = "default_ram_reserve_gib")]
    pub ram_reserve_gib: u64,
}

impl ModelLaunchProfile {
    /// Total `--ctx-size` this profile asks for.
    pub fn ctx_size(&self) -> u64 {
        u64::from(self.parallel_slots) * u64::from(self.ctx_per_slot)
    }

    fn validate(&self) -> Result<()> {
        if self.model.trim().is_empty()
            || self.model.len() > 256
            || self.model.chars().any(char::is_control)
        {
            bail!("model_profiles model must be a non-empty printable name");
        }
        if !(MIN_PARALLEL_SLOTS..=MAX_PARALLEL_SLOTS).contains(&self.parallel_slots) {
            bail!(
                "model_profiles.parallel_slots must be within {MIN_PARALLEL_SLOTS}..={MAX_PARALLEL_SLOTS}"
            );
        }
        if self.ctx_per_slot == 0 || self.ctx_per_slot > MAX_CTX_PER_SLOT {
            bail!("model_profiles.ctx_per_slot must be within 1..={MAX_CTX_PER_SLOT}");
        }
        if let Some(n) = self.n_cpu_moe {
            if n > MAX_N_CPU_MOE {
                bail!("model_profiles.n_cpu_moe must be at most {MAX_N_CPU_MOE}");
            }
        }
        if let Some(mib) = self.moe_cache_mib {
            if mib > MAX_MOE_CACHE_MIB {
                bail!("model_profiles.moe_cache_mib must be at most {MAX_MOE_CACHE_MIB}");
            }
        }
        if let Some(threads) = self.threads {
            if threads == 0 || threads > MAX_PROFILE_THREADS {
                bail!("model_profiles.threads must be within 1..={MAX_PROFILE_THREADS}");
            }
        }
        if let Some(batch) = self.batch {
            if batch == 0 || batch > MAX_PROFILE_BATCH {
                bail!("model_profiles.batch must be within 1..={MAX_PROFILE_BATCH}");
            }
        }
        if self.gpu_reserve_mib > MAX_GPU_RESERVE_MIB {
            bail!("model_profiles.gpu_reserve_mib must be at most {MAX_GPU_RESERVE_MIB}");
        }
        if self.ram_reserve_gib > MAX_RAM_RESERVE_GIB {
            bail!("model_profiles.ram_reserve_gib must be at most {MAX_RAM_RESERVE_GIB}");
        }
        Ok(())
    }
}

/// Normalise a model name for launch-profile matching: trim surrounding
/// whitespace, ASCII lower-case, and drop one trailing `:latest`. `/api/tags`
/// lists models as lower-case tagged names (`qwen4-...:latest`) while
/// `node.toml` profiles and GGUF file stems keep their original case and no
/// tag, so every profile lookup compares these normalised forms.
pub fn normalize_model_name(name: &str) -> String {
    let trimmed = name.trim().to_ascii_lowercase();
    match trimmed.strip_suffix(":latest") {
        Some(stem) => stem.to_string(),
        None => trimmed,
    }
}

/// Select the launch profile for `key`, which may be the name LUCID shows or
/// the content id. `alias_for_key` maps a key back to the registered display
/// name (or GGUF file stem) so a profile written with the display name still
/// matches a request that arrives keyed by content id or a lower-case tagged
/// alias (the worker only ever sees the cid).
///
/// Both sides are compared with [`normalize_model_name`], so
/// `"Qwen4-35B-A3B-UD-Q3_K_XL"`, `"qwen4-35b-a3b-ud-q3_k_xl"` and
/// `"qwen4-35b-a3b-ud-q3_k_xl:latest"` are the same model. Everything else
/// keeps the historical exact-name behaviour.
pub fn select_model_profile<'a>(
    profiles: &'a [ModelLaunchProfile],
    key: &str,
    alias_for_key: impl Fn(&str) -> Option<String>,
) -> Option<&'a ModelLaunchProfile> {
    let wanted = normalize_model_name(key);
    let alias = alias_for_key(key)
        .as_deref()
        .map(normalize_model_name)
        .filter(|alias| *alias != wanted);
    profiles.iter().find(|profile| {
        let name = normalize_model_name(&profile.model);
        name == wanted || alias.as_deref() == Some(name.as_str())
    })
}

/// A local model file explicitly approved by the user for serving.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovedModelSource {
    pub name: String,
    pub path: PathBuf,
    pub source: String,
    /// Optional companion multimodal projector GGUF (`mmproj`) for vision models
    /// (for example Ollama's `application/vnd.ollama.image.projector` blob).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<PathBuf>,
}

/// Persistent user-approved node configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NodeConfig {
    pub schema: u32,
    /// True once the user has reviewed the initial machine capability probe
    /// and explicitly made their first choice (use-only or provide models).
    pub onboarding_completed: bool,
    /// Explicit user consent to share local compute with authorized peers.
    /// Always `false` on a brand-new machine.
    pub providing_enabled: bool,
    /// Explicit consent to send whole-model text prompts to public providers.
    /// Independent of sharing within the Trusted Circle.
    #[serde(default)]
    pub public_consume_enabled: bool,
    /// Explicit consent to donate approved whole-model text capacity to the
    /// public pool. Never inferred from private sharing or clustering.
    #[serde(default)]
    pub public_donate_enabled: bool,
    /// Separate opt-in to donate coordinator-served Trusted Circle sharded models.
    #[serde(default)]
    pub public_donate_cluster_models: bool,
    /// Separate operator consent for public donation of local bridge capabilities.
    #[serde(default)]
    pub public_donate_bridged_capabilities: bool,
    /// Explicit allowlist of model names/CIDs the user granted permission to
    /// provide to peers. Never implicitly populated by probing disk.
    pub approved_provide_models: Vec<String>,
    /// Explicit file paths for user-approved local/Ollama/LM-Studio models so
    /// startup can verify and import them into the content-addressed store
    /// without scanning unapproved locations.
    pub approved_model_sources: Vec<ApprovedModelSource>,
    /// Explicit list of models the user pinned for local app availability.
    pub approved_local_models: Vec<String>,
    /// Canonicalized local directories the user explicitly permitted LUCID to
    /// scan read-only for `.gguf` files.
    pub model_dirs: Vec<PathBuf>,
    /// Canonical absolute path to an operator-approved `llama-server` binary.
    /// Runtime `PATH` lookup is never performed.
    pub llama_server_binary: Option<PathBuf>,
    /// Lowercase hex SHA-256 digest of `llama_server_binary`, verified before
    /// every launch so external tampering fails closed.
    pub llama_server_sha256: Option<String>,
    /// Explicit opt-in to serve verified weight chunks over P2P content plane.
    pub serve_model_content: bool,
    /// Explicit opt-in for Tier-1 Trusted-Circle pipeline sharding (`ShardWorker`).
    /// Always `false` on a brand-new machine until the operator consents.
    pub cluster_enabled: bool,
    /// Ordered list of enrolled PeerIds to use as Tier-1 Trusted-Circle GPU
    /// helpers over `/phase/shard-rpc/1.0.0` when `cluster_enabled` is `true`
    /// and no explicit CLI `--llama-rpc-peers` / `--llama-rpc-servers` are set.
    pub cluster_rpc_peers: Vec<String>,
    /// Optional comma-separated GPU layer split ratios (`--tensor-split`, e.g.
    /// `10,10,80`) paired with `cluster_rpc_peers` (RPC peers first, then local).
    /// When set it always wins over automatic slice planning (manual mode).
    pub cluster_tensor_split: Option<String>,
    /// Helper side: the most memory (bytes) this node offers trusted-circle
    /// coordinators for model slices. `None` offers the measured safe budget.
    /// Never more than the hardware probe's safe working set.
    #[serde(default)]
    pub cluster_helper_budget_bytes: Option<u64>,
    /// Coordinator side: per-model slice counts (`model CID hex → N`) that
    /// replace the computed default.
    #[serde(default)]
    pub cluster_slice_overrides: BTreeMap<String, u32>,
    /// Coordinator side: derive the layer split from helper capacity offers.
    /// Ignored while a manual `cluster_tensor_split` is set.
    #[serde(default = "default_true")]
    pub cluster_auto_split: bool,
    /// Coordinator side: slice placement policy across Local + online helpers
    /// (`local_first` packs local GPU first; `spread` distributes proportionally).
    #[serde(default)]
    pub cluster_spread_mode: ClusterSpreadMode,
    /// Coordinator side: automatically exclude helpers whose live transport
    /// path is `"relayed"` (e.g. cellular roaming) so sharding falls back to
    /// local-only without burning metered data.
    #[serde(default)]
    pub cluster_pause_on_relayed: bool,
    /// Coordinator side: exclude this coordinator's GPU from slice placement
    /// (`local_slices = 0`, keeping only the output head here) so all model
    /// transformer layers run strictly on online helpers.
    #[serde(default)]
    pub cluster_exclude_local: bool,
    /// Optional custom relay/bootstrap multiaddrs (empty = use default
    /// `bootstrap.phasebased.net` DNS TXT discovery).
    pub bootstrap_peers: Vec<String>,
    /// Friendly human-readable name for this device (e.g. `"M1 MacBook Pro"`).
    /// When `None`, the hardware probe derives a default from the OS computer name.
    #[serde(default)]
    pub device_name: Option<String>,
    /// Operator-chosen local disk budget (bytes) for storing AI models.
    /// `None` means unset; `Some(0)` means zero local model storage (client/helper-only).
    #[serde(default)]
    pub disk_budget_bytes: Option<u64>,
    /// Per-model launch profiles (`[[model_profiles]]`). A model with a
    /// profile runs one `llama-server` with several parallel slots and the
    /// other flags the profile names; a model without one launches exactly
    /// as before.
    #[serde(default)]
    pub model_profiles: Vec<ModelLaunchProfile>,
    /// Friendly human-readable names assigned to paired peers (`PeerId → label`)
    /// so the UI displays `"M1 MacBook Pro"` instead of `"Helper 1"`.
    #[serde(default)]
    pub peer_labels: BTreeMap<String, String>,
    /// When `true` (the default), a request for a model this node has loaded
    /// is handed to an authorized peer serving the same model if the local
    /// execution-slot queue cannot take it right now. `X-Lucid-Local-Only`
    /// still forces local execution.
    #[serde(default = "default_true")]
    pub overflow_to_peers: bool,
}

impl Default for NodeConfig {
    fn default() -> Self {
        Self {
            schema: NODE_CONFIG_SCHEMA,
            onboarding_completed: false,
            providing_enabled: false,
            public_consume_enabled: false,
            public_donate_enabled: false,
            public_donate_cluster_models: false,
            public_donate_bridged_capabilities: false,
            approved_provide_models: Vec::new(),
            approved_model_sources: Vec::new(),
            approved_local_models: Vec::new(),
            model_dirs: Vec::new(),
            llama_server_binary: None,
            llama_server_sha256: None,
            serve_model_content: false,
            cluster_enabled: false,
            cluster_rpc_peers: Vec::new(),
            cluster_tensor_split: None,
            cluster_helper_budget_bytes: None,
            cluster_slice_overrides: BTreeMap::new(),
            cluster_auto_split: true,
            cluster_spread_mode: ClusterSpreadMode::LocalFirst,
            cluster_pause_on_relayed: false,
            cluster_exclude_local: false,
            bootstrap_peers: Vec::new(),
            device_name: None,
            disk_budget_bytes: None,
            model_profiles: Vec::new(),
            peer_labels: BTreeMap::new(),
            overflow_to_peers: true,
        }
    }
}

impl NodeConfig {
    pub fn public_consume_enabled(&self) -> bool {
        self.public_consume_enabled
    }

    pub fn public_donate_enabled(&self) -> bool {
        self.public_donate_enabled
    }

    /// Effective virtual-provider consent requires both donation toggles and
    /// the existing trusted-circle cluster opt-in.
    pub fn public_cluster_donation_enabled(&self) -> bool {
        self.public_donate_enabled && self.public_donate_cluster_models && self.cluster_enabled
    }

    /// A bridge registration alone never grants public donation consent.
    pub fn public_bridged_donation_enabled(&self) -> bool {
        self.public_donate_enabled && self.public_donate_bridged_capabilities
    }

    pub fn set_public_consume_enabled(&mut self, enabled: bool) {
        self.public_consume_enabled = enabled;
    }

    pub fn set_public_donate_enabled(&mut self, enabled: bool) {
        self.public_donate_enabled = enabled;
    }

    /// Donation still requires an explicitly approved model. The public
    /// opt-in is not permission to expose every locally imported model.
    pub fn is_public_model_approved(&self, alias: &str) -> bool {
        let Ok(alias) = crate::registry::normalize_model_alias(alias) else {
            return false;
        };
        self.approved_provide_models.iter().any(|approved| {
            crate::registry::normalize_model_alias(approved).is_ok_and(|approved| {
                approved.strip_suffix(":latest").unwrap_or(&approved)
                    == alias.strip_suffix(":latest").unwrap_or(&alias)
            })
        })
    }

    /// The effective split mode. A manual split always wins, so an operator
    /// who typed one never has it silently replaced; clearing it (or turning
    /// automatic splitting on through [`Self::set_cluster_auto_split`])
    /// hands control back to slice planning.
    pub fn cluster_split_mode(&self) -> ClusterSplitMode {
        match &self.cluster_tensor_split {
            Some(split) => ClusterSplitMode::Manual(split.clone()),
            None if self.cluster_auto_split => ClusterSplitMode::Auto,
            None => ClusterSplitMode::Default,
        }
    }

    /// Set or clear the manual split. Setting one turns automatic splitting
    /// off, so the two never disagree.
    pub fn set_cluster_tensor_split(&mut self, split: Option<String>) {
        if split.is_some() {
            self.cluster_auto_split = false;
        }
        self.cluster_tensor_split = split;
    }

    /// Toggle automatic splitting. Turning it on drops a manual split.
    pub fn set_cluster_auto_split(&mut self, enabled: bool) {
        self.cluster_auto_split = enabled;
        if enabled {
            self.cluster_tensor_split = None;
        }
    }
}

/// Resolve the default platform-native `node.toml` path
/// (`~/.config/lucidd/node.toml` on Linux, `~/Library/Application Support/lucidd/node.toml` on macOS).
pub fn default_node_config_path() -> Result<PathBuf> {
    let base = dirs::config_dir()
        .context("could not resolve platform config directory for lucidd node.toml")?;
    Ok(base.join("lucidd").join("node.toml"))
}

/// Thread-safe, atomically-persisted store for [`NodeConfig`].
pub struct NodeConfigStore {
    path: Option<PathBuf>,
    config: RwLock<NodeConfig>,
    mutation_lock: tokio::sync::Mutex<()>,
    /// Process-lifetime mode restriction; direct update closures cannot
    /// accidentally restore donation on a consume-only / Tor daemon.
    public_donate_locked_off: AtomicBool,
}

impl NodeConfigStore {
    /// Serialize compound control mutations across `node.toml` and `policy.toml`
    /// so a rollback on one endpoint cannot race with a concurrent peer revocation.
    pub async fn lock_mutations(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.mutation_lock.lock().await
    }

    /// Background maintenance must not queue behind a long compound control
    /// mutation. Callers that cannot take the gate skip their mutation for
    /// this tick rather than acting on a partially committed config.
    pub fn try_lock_mutations(&self) -> Option<tokio::sync::MutexGuard<'_, ()>> {
        self.mutation_lock.try_lock().ok()
    }

    /// Load `node.toml` from `path` (or platform default if `None`), creating a
    /// safe default config in memory (without mutating disk until first update)
    /// if absent.
    pub fn load_or_default(path: Option<PathBuf>) -> Result<Arc<Self>> {
        let resolved = match path {
            Some(p) => p,
            None => default_node_config_path()?,
        };
        let config = if resolved.exists() {
            let raw = fs::read_to_string(&resolved)
                .with_context(|| format!("failed to read {}", resolved.display()))?;
            let parsed: NodeConfig = toml::from_str(&raw)
                .with_context(|| format!("failed to parse {}", resolved.display()))?;
            if parsed.schema != NODE_CONFIG_SCHEMA {
                bail!(
                    "unsupported node.toml schema {} (expected {})",
                    parsed.schema,
                    NODE_CONFIG_SCHEMA
                );
            }
            parsed
        } else {
            NodeConfig::default()
        };
        Ok(Arc::new(Self {
            path: Some(resolved),
            config: RwLock::new(config),
            mutation_lock: tokio::sync::Mutex::new(()),
            public_donate_locked_off: AtomicBool::new(false),
        }))
    }

    /// Ephemeral in-memory store for unit tests and isolated fixtures.
    pub fn in_memory(config: NodeConfig) -> Arc<Self> {
        Arc::new(Self {
            path: None,
            config: RwLock::new(config),
            mutation_lock: tokio::sync::Mutex::new(()),
            public_donate_locked_off: AtomicBool::new(false),
        })
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn snapshot(&self) -> NodeConfig {
        let mut cfg = self
            .config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if self.public_donate_locked_off.load(Ordering::Acquire) {
            cfg.public_donate_enabled = false;
            cfg.public_donate_cluster_models = false;
            cfg.public_donate_bridged_capabilities = false;
        }
        cfg
    }

    pub fn public_consume_enabled(&self) -> bool {
        self.config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .public_consume_enabled
    }

    pub fn public_donate_enabled(&self) -> bool {
        if self.public_donate_locked_off.load(Ordering::Acquire) {
            return false;
        }
        self.config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .public_donate_enabled
    }

    pub fn set_public_consume_enabled(&self, enabled: bool) -> Result<NodeConfig> {
        self.update(|cfg| {
            cfg.set_public_consume_enabled(enabled);
            Ok(())
        })
    }

    pub fn set_public_donate_enabled(&self, enabled: bool) -> Result<NodeConfig> {
        self.update(|cfg| {
            cfg.set_public_donate_enabled(enabled);
            Ok(())
        })
    }

    /// Effective donation stays disabled for this process. Do not silently
    /// rewrite the operator's saved preference just by starting in this mode.
    pub fn lock_public_donate_disabled(&self) {
        self.public_donate_locked_off.store(true, Ordering::Release);
    }

    /// Apply a validated mutation and atomically persist `node.toml` (`0600`)
    /// before swapping the in-memory copy.
    pub fn update<F>(&self, mutate: F) -> Result<NodeConfig>
    where
        F: FnOnce(&mut NodeConfig) -> Result<()>,
    {
        let mut guard = self.config.write().unwrap_or_else(|e| e.into_inner());
        let mut next = guard.clone();
        let saved_donate = next.public_donate_enabled;
        let saved_cluster_donate = next.public_donate_cluster_models;
        let saved_bridge_donate = next.public_donate_bridged_capabilities;
        mutate(&mut next)?;
        if self.public_donate_locked_off.load(Ordering::Acquire)
            && next.public_donate_enabled
            && !saved_donate
        {
            next.public_donate_enabled = false;
        }
        if self.public_donate_locked_off.load(Ordering::Acquire)
            && next.public_donate_cluster_models
            && !saved_cluster_donate
        {
            next.public_donate_cluster_models = false;
        }
        if self.public_donate_locked_off.load(Ordering::Acquire)
            && next.public_donate_bridged_capabilities
            && !saved_bridge_donate
        {
            next.public_donate_bridged_capabilities = false;
        }
        validate_node_config(&next)?;
        if let Some(path) = &self.path {
            write_private_toml(path, &next)?;
        }
        *guard = next.clone();
        if self.public_donate_locked_off.load(Ordering::Acquire) {
            next.public_donate_enabled = false;
            next.public_donate_cluster_models = false;
            next.public_donate_bridged_capabilities = false;
        }
        Ok(next)
    }
}

/// Validate a candidate user-selected model directory against filesystem
/// traversal and sensitive OS/credential locations.
pub fn validate_model_dir(candidate: &Path) -> Result<PathBuf> {
    if !candidate.is_absolute() {
        bail!("model folder must be an absolute path");
    }
    for component in candidate.components() {
        if matches!(component, Component::ParentDir) {
            bail!("model folder path must not contain '..'");
        }
    }
    let meta = fs::symlink_metadata(candidate)
        .with_context(|| format!("cannot inspect model folder {}", candidate.display()))?;
    if meta.file_type().is_symlink() {
        bail!("model folder must be a real directory, not a symlink");
    }
    if !meta.is_dir() {
        bail!("model folder must be an existing directory");
    }
    let canonical = candidate
        .canonicalize()
        .with_context(|| format!("cannot canonicalize {}", candidate.display()))?;

    if is_forbidden_model_dir(&canonical) {
        bail!(
            "refusing to add sensitive or system directory as a model folder: {}",
            canonical.display()
        );
    }
    Ok(canonical)
}

fn is_forbidden_model_dir(path: &Path) -> bool {
    if path.parent().is_none() {
        return true; // Root directory `/`
    }
    let forbidden_prefixes = [
        "/etc",
        "/private/etc",
        "/usr",
        "/bin",
        "/sbin",
        "/System",
        "/Library",
        "/proc",
        "/sys",
        "/dev",
        "/boot",
        "/root",
    ];
    for prefix in forbidden_prefixes {
        if path == Path::new(prefix) || path.starts_with(prefix) {
            return true;
        }
    }
    if let Some(home) = dirs::home_dir().and_then(|h| h.canonicalize().ok()) {
        if path == home {
            return true; // Never scan the entire home directory root.
        }
        let sensitive_home_dirs = [
            ".ssh",
            ".gnupg",
            ".aws",
            ".kube",
            ".docker",
            ".config/phase",
            ".config/lucidd",
            "Library/Keychains",
            "Library/Application Support/LUCID",
            "Library/Application Support/phase",
        ];
        for rel in sensitive_home_dirs {
            let sensitive = home.join(rel);
            if path == sensitive || path.starts_with(&sensitive) {
                return true;
            }
        }
    }
    false
}

fn validate_node_config(cfg: &NodeConfig) -> Result<()> {
    if cfg.schema != NODE_CONFIG_SCHEMA {
        bail!("invalid node.toml schema {}", cfg.schema);
    }
    if cfg.model_dirs.len() > MAX_MODEL_DIRS {
        bail!("at most {MAX_MODEL_DIRS} model folders may be configured");
    }
    if cfg.approved_provide_models.len() > MAX_APPROVED_MODELS
        || cfg.approved_local_models.len() > MAX_APPROVED_MODELS
        || cfg.approved_model_sources.len() > MAX_APPROVED_MODELS
    {
        bail!("model allowlist exceeds maximum of {MAX_APPROVED_MODELS} entries");
    }
    for src in &cfg.approved_model_sources {
        if !src.path.is_absolute() {
            bail!("approved_model_sources path must be absolute");
        }
        if let Some(mmproj) = &src.mmproj_path {
            if !mmproj.is_absolute() {
                bail!("approved_model_sources mmproj_path must be absolute");
            }
        }
    }
    if cfg.bootstrap_peers.len() > MAX_BOOTSTRAP_PEERS {
        bail!("at most {MAX_BOOTSTRAP_PEERS} bootstrap peers may be configured");
    }
    if let Some(sha) = &cfg.llama_server_sha256 {
        if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!("llama_server_sha256 must be a 64-character hex SHA-256 digest");
        }
    }
    if let Some(bin) = &cfg.llama_server_binary {
        if !bin.is_absolute() {
            bail!("llama_server_binary must be an absolute path");
        }
    }
    crate::worker_llama::rpc_peers::validate_rpc_offload_cli(
        &[],
        &cfg.cluster_rpc_peers,
        cfg.cluster_tensor_split.as_deref(),
    )
    .map_err(|err| anyhow::anyhow!("{err}"))?;
    if let Some(budget) = cfg.cluster_helper_budget_bytes {
        if !(MIN_CLUSTER_HELPER_BUDGET_BYTES..=MAX_CLUSTER_HELPER_BUDGET_BYTES).contains(&budget) {
            bail!(
                "cluster_helper_budget_bytes must be within {MIN_CLUSTER_HELPER_BUDGET_BYTES}..={MAX_CLUSTER_HELPER_BUDGET_BYTES}"
            );
        }
    }
    if cfg.cluster_slice_overrides.len() > MAX_CLUSTER_SLICE_OVERRIDES {
        bail!("at most {MAX_CLUSTER_SLICE_OVERRIDES} cluster_slice_overrides may be configured");
    }
    for (cid, slices) in &cfg.cluster_slice_overrides {
        if cid.len() != 64 || !cid.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!("cluster_slice_overrides keys must be 64-character hex model CIDs");
        }
        if !(MIN_CLUSTER_SLICES..=MAX_CLUSTER_SLICES).contains(slices) {
            bail!(
                "cluster_slice_overrides values must be within {MIN_CLUSTER_SLICES}..={MAX_CLUSTER_SLICES}"
            );
        }
    }
    if let Some(name) = &cfg.device_name {
        if name.trim().is_empty()
            || name.chars().count() > MAX_DEVICE_NAME_LEN
            || name.chars().any(char::is_control)
        {
            bail!("device_name must be 1..={MAX_DEVICE_NAME_LEN} printable characters");
        }
    }
    if let Some(disk_budget) = cfg.disk_budget_bytes {
        if disk_budget > MAX_DISK_BUDGET_BYTES {
            bail!("disk_budget_bytes must be at most {MAX_DISK_BUDGET_BYTES}");
        }
    }
    for (index, profile) in cfg.model_profiles.iter().enumerate() {
        profile
            .validate()
            .map_err(|error| anyhow::anyhow!("invalid model_profiles entry {index}: {error}"))?;
        if cfg.model_profiles[..index]
            .iter()
            .any(|other| other.model == profile.model)
        {
            bail!(
                "model_profiles lists model '{}' more than once",
                profile.model
            );
        }
    }
    if cfg.peer_labels.len() > MAX_PEER_LABELS {
        bail!("at most {MAX_PEER_LABELS} peer_labels may be configured");
    }
    for (peer_id, label) in &cfg.peer_labels {
        if peer_id.trim().is_empty() || peer_id.len() > 128 {
            bail!("peer_labels keys must be non-empty PeerIds");
        }
        if label.trim().is_empty()
            || label.chars().count() > MAX_DEVICE_NAME_LEN
            || label.chars().any(char::is_control)
        {
            bail!("peer_labels values must be 1..={MAX_DEVICE_NAME_LEN} printable characters");
        }
    }
    Ok(())
}

pub(crate) fn ensure_private_dir(dir: &Path) -> Result<()> {
    if !dir.exists() {
        fs::create_dir_all(dir)
            .with_context(|| format!("failed to create directory {}", dir.display()))?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("failed to set 0700 on {}", dir.display()))?;
    }
    Ok(())
}

fn write_private_toml(path: &Path, cfg: &NodeConfig) -> Result<()> {
    let parent = path
        .parent()
        .context("node config path has no parent directory")?;
    ensure_private_dir(parent)?;
    let serialized = toml::to_string_pretty(cfg).context("failed to serialize node.toml")?;
    let tmp_name = format!(".node-{}.tmp", uuid::Uuid::new_v4().simple());
    let tmp_path = parent.join(tmp_name);
    {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts
            .open(&tmp_path)
            .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
        file.write_all(serialized.as_bytes())?;
        file.sync_all()?;
    }
    fs::rename(&tmp_path, path).with_context(|| format!("failed to replace {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn default_config_is_strictly_opt_in() {
        let cfg = NodeConfig::default();
        assert!(!cfg.onboarding_completed);
        assert!(!cfg.providing_enabled);
        assert!(!cfg.public_consume_enabled());
        assert!(!cfg.public_donate_enabled());
        assert!(!cfg.public_donate_cluster_models);
        assert!(!cfg.public_cluster_donation_enabled());
        assert!(cfg.approved_provide_models.is_empty());
        assert!(!cfg.serve_model_content);
        assert!(cfg.llama_server_binary.is_none());
    }

    #[test]
    fn public_flags_round_trip_independently() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("node.toml");
        let store = NodeConfigStore::load_or_default(Some(path.clone())).unwrap();
        store.set_public_consume_enabled(true).unwrap();
        assert!(store.public_consume_enabled());
        assert!(!store.public_donate_enabled());
        store.set_public_donate_enabled(true).unwrap();
        store.set_public_consume_enabled(false).unwrap();
        let config = NodeConfigStore::load_or_default(Some(path))
            .unwrap()
            .snapshot();
        assert!(!config.public_consume_enabled());
        assert!(config.public_donate_enabled());
        assert!(!config.providing_enabled);
        assert!(!config.cluster_enabled);
    }

    #[test]
    fn cluster_donation_requires_all_three_live_opt_ins_and_persists() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("node.toml");
        let store = NodeConfigStore::load_or_default(Some(path.clone())).unwrap();
        assert!(
            !toml::from_str::<NodeConfig>("schema = 1")
                .unwrap()
                .public_donate_cluster_models
        );
        store
            .update(|cfg| {
                cfg.public_donate_cluster_models = true;
                Ok(())
            })
            .unwrap();
        assert!(!store.snapshot().public_cluster_donation_enabled());
        store.set_public_donate_enabled(true).unwrap();
        assert!(!store.snapshot().public_cluster_donation_enabled());
        store
            .update(|cfg| {
                cfg.cluster_enabled = true;
                Ok(())
            })
            .unwrap();
        let reopened = NodeConfigStore::load_or_default(Some(path)).unwrap();
        assert!(reopened.snapshot().public_cluster_donation_enabled());
        reopened.lock_public_donate_disabled();
        assert!(!reopened.snapshot().public_donate_cluster_models);
        assert!(!reopened.snapshot().public_cluster_donation_enabled());
    }

    #[test]
    fn bridged_public_donation_requires_both_opt_ins_and_persists() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("node.toml");
        let store = NodeConfigStore::load_or_default(Some(path.clone())).unwrap();
        assert!(
            !toml::from_str::<NodeConfig>("schema = 1")
                .unwrap()
                .public_donate_bridged_capabilities
        );
        assert!(!store.snapshot().public_bridged_donation_enabled());
        store
            .update(|cfg| {
                cfg.public_donate_bridged_capabilities = true;
                Ok(())
            })
            .unwrap();
        assert!(!store.snapshot().public_bridged_donation_enabled());
        store.set_public_donate_enabled(true).unwrap();
        let reopened = NodeConfigStore::load_or_default(Some(path)).unwrap();
        assert!(reopened.snapshot().public_bridged_donation_enabled());
        reopened.set_public_donate_enabled(false).unwrap();
        assert!(!reopened.snapshot().public_bridged_donation_enabled());
        reopened.lock_public_donate_disabled();
        assert!(!reopened.snapshot().public_donate_bridged_capabilities);
    }

    #[test]
    fn consume_only_mode_lock_cannot_be_reenabled_by_mutation() {
        let store = NodeConfigStore::in_memory(NodeConfig {
            public_donate_enabled: true,
            public_consume_enabled: true,
            ..NodeConfig::default()
        });
        store.lock_public_donate_disabled();
        assert!(
            !store
                .set_public_donate_enabled(true)
                .unwrap()
                .public_donate_enabled
        );
        assert!(
            !store
                .update(|cfg| {
                    cfg.public_donate_enabled = true;
                    cfg.providing_enabled = true;
                    cfg.cluster_enabled = true;
                    Ok(())
                })
                .unwrap()
                .public_donate_enabled
        );
        assert!(store.public_consume_enabled());
        assert!(store.snapshot().providing_enabled);
        assert!(store.snapshot().cluster_enabled);
    }

    #[test]
    fn public_model_permissions_require_explicit_alias_approval() {
        let cfg = NodeConfig {
            approved_provide_models: vec!["qwen3:latest".into()],
            ..NodeConfig::default()
        };
        assert!(cfg.is_public_model_approved("qwen3"));
        assert!(cfg.is_public_model_approved("qwen3:latest"));
        assert!(!cfg.is_public_model_approved("qwen3:other"));
        assert!(!cfg.is_public_model_approved("private"));
    }

    #[test]
    fn store_roundtrips_privately_and_enforces_validation() {
        let dir = TempDir::new().unwrap();
        let cfg_path = dir.path().join("lucidd").join("node.toml");
        let store = NodeConfigStore::load_or_default(Some(cfg_path.clone())).unwrap();
        assert!(!cfg_path.exists());

        let updated = store
            .update(|cfg| {
                cfg.onboarding_completed = true;
                cfg.providing_enabled = true;
                cfg.approved_provide_models.push("qwen2.5:7b".to_string());
                Ok(())
            })
            .unwrap();
        assert!(updated.onboarding_completed);
        assert!(cfg_path.exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&cfg_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let reloaded = NodeConfigStore::load_or_default(Some(cfg_path)).unwrap();
        assert_eq!(reloaded.snapshot(), updated);

        // Reject malformed SHA-256 digest without mutating persisted state.
        let err = reloaded.update(|cfg| {
            cfg.llama_server_sha256 = Some("not-a-sha".to_string());
            Ok(())
        });
        assert!(err.is_err());
        assert!(reloaded.snapshot().llama_server_sha256.is_none());
    }

    #[test]
    fn legacy_node_toml_loads_with_cluster_quorum_defaults() {
        let dir = TempDir::new().unwrap();
        let cfg_path = dir.path().join("node.toml");
        // A v0.2.0-era file: none of the slice-quorum keys exist.
        fs::write(
            &cfg_path,
            "schema = 1\ncluster_enabled = true\ncluster_rpc_peers = []\n",
        )
        .unwrap();
        let cfg = NodeConfigStore::load_or_default(Some(cfg_path))
            .unwrap()
            .snapshot();
        assert!(cfg.cluster_enabled);
        assert!(!cfg.public_consume_enabled());
        assert!(!cfg.public_donate_enabled());
        assert_eq!(cfg.cluster_helper_budget_bytes, None);
        assert!(cfg.cluster_slice_overrides.is_empty());
        assert!(cfg.cluster_auto_split, "automatic splitting defaults on");
        assert_eq!(cfg.cluster_split_mode(), ClusterSplitMode::Auto);
        assert_eq!(cfg.cluster_spread_mode, ClusterSpreadMode::LocalFirst);
        assert!(!cfg.cluster_pause_on_relayed);
    }

    #[test]
    fn quorum_settings_round_trip_and_are_validated() {
        let dir = TempDir::new().unwrap();
        let cfg_path = dir.path().join("node.toml");
        let store = NodeConfigStore::load_or_default(Some(cfg_path.clone())).unwrap();
        let cid = "ab".repeat(32);
        store
            .update(|cfg| {
                cfg.cluster_helper_budget_bytes = Some(12 << 30);
                cfg.cluster_slice_overrides.insert(cid.clone(), 10);
                Ok(())
            })
            .unwrap();
        let reloaded = NodeConfigStore::load_or_default(Some(cfg_path))
            .unwrap()
            .snapshot();
        assert_eq!(reloaded.cluster_helper_budget_bytes, Some(12 << 30));
        assert_eq!(reloaded.cluster_slice_overrides.get(&cid), Some(&10));

        for bad in [0, (1 << 30) - 1, (1 << 40) + 1] {
            assert!(store
                .update(|cfg| {
                    cfg.cluster_helper_budget_bytes = Some(bad);
                    Ok(())
                })
                .is_err());
        }
        for (key, value) in [
            ("not-a-cid".to_string(), 4),
            (cid.clone(), 1),
            (cid.clone(), 17),
        ] {
            assert!(store
                .update(|cfg| {
                    cfg.cluster_slice_overrides.insert(key, value);
                    Ok(())
                })
                .is_err());
        }
        assert_eq!(
            store.snapshot().cluster_slice_overrides.get(&cid),
            Some(&10)
        );
    }

    #[test]
    fn a_manual_split_wins_and_toggling_auto_split_is_clean() {
        let mut cfg = NodeConfig::default();
        assert_eq!(cfg.cluster_split_mode(), ClusterSplitMode::Auto);
        cfg.set_cluster_tensor_split(Some("30,70".to_string()));
        assert!(!cfg.cluster_auto_split);
        assert_eq!(
            cfg.cluster_split_mode(),
            ClusterSplitMode::Manual("30,70".to_string())
        );
        // A hand-edited file with both set still honours the manual split.
        cfg.cluster_auto_split = true;
        assert_eq!(
            cfg.cluster_split_mode(),
            ClusterSplitMode::Manual("30,70".to_string())
        );
        cfg.set_cluster_auto_split(true);
        assert_eq!(cfg.cluster_tensor_split, None);
        assert_eq!(cfg.cluster_split_mode(), ClusterSplitMode::Auto);
        cfg.set_cluster_auto_split(false);
        assert_eq!(cfg.cluster_split_mode(), ClusterSplitMode::Default);
        cfg.set_cluster_tensor_split(None);
        assert_eq!(cfg.cluster_split_mode(), ClusterSplitMode::Default);
    }

    #[test]
    fn validate_model_dir_blocks_system_and_relative_paths() {
        assert!(validate_model_dir(Path::new("relative/models")).is_err());
        assert!(validate_model_dir(Path::new("/")).is_err());
        assert!(validate_model_dir(Path::new("/etc")).is_err());

        let dir = TempDir::new().unwrap();
        let valid = validate_model_dir(dir.path()).unwrap();
        assert_eq!(valid, dir.path().canonicalize().unwrap());
    }

    #[test]
    fn model_launch_profiles_parse_roundtrip_and_reject_unknown_fields() {
        let raw = r#"
schema = 1

[[model_profiles]]
model = "Qwen4-35B-A3B-UD-Q3_K_XL"
parallel_slots = 8
ctx_per_slot = 8192
n_cpu_moe = 99
lazy_table = true
moe_cache_mib = 11000
threads = 8
batch = 2048
reasoning = "off"
keep_loaded = true
kv_q8 = true
gpu_reserve_mib = 2048
ram_reserve_gib = 8
"#;
        let cfg: NodeConfig = toml::from_str(raw).unwrap();
        assert_eq!(cfg.model_profiles.len(), 1);
        let profile = &cfg.model_profiles[0];
        assert_eq!(profile.parallel_slots, 8);
        assert_eq!(profile.ctx_size(), 8 * 8192);
        assert_eq!(profile.n_cpu_moe, Some(99));
        assert!(profile.lazy_table);
        assert_eq!(profile.moe_cache_mib, Some(11000));
        assert_eq!(profile.threads, Some(8));
        assert_eq!(profile.batch, Some(2048));
        assert_eq!(profile.reasoning, Some(ReasoningSetting::Off));
        assert!(profile.keep_loaded);
        assert!(profile.kv_q8);
        validate_node_config(&cfg).unwrap();

        // Defaults for the optional fields.
        let minimal: NodeConfig = toml::from_str(
            "schema = 1\n[[model_profiles]]\nmodel = \"m\"\nparallel_slots = 2\nctx_per_slot = 4096\n",
        )
        .unwrap();
        assert_eq!(
            minimal.model_profiles[0].gpu_reserve_mib,
            DEFAULT_GPU_RESERVE_MIB
        );
        assert_eq!(
            minimal.model_profiles[0].ram_reserve_gib,
            DEFAULT_RAM_RESERVE_GIB
        );
        assert!(!minimal.model_profiles[0].keep_loaded);

        let unknown = toml::from_str::<NodeConfig>(
            "schema = 1\n[[model_profiles]]\nmodel = \"m\"\nparallel_slots = 2\nctx_per_slot = 4096\nslotz = 4\n",
        );
        assert!(unknown.is_err(), "unknown profile field must be rejected");
    }

    #[test]
    fn model_launch_profiles_validate_ranges_and_duplicates() {
        let base = |slots: u32| ModelLaunchProfile {
            model: "m".to_string(),
            parallel_slots: slots,
            ctx_per_slot: 4096,
            n_cpu_moe: None,
            lazy_table: false,
            moe_cache_mib: None,
            threads: None,
            batch: None,
            reasoning: None,
            keep_loaded: false,
            kv_q8: false,
            gpu_reserve_mib: DEFAULT_GPU_RESERVE_MIB,
            ram_reserve_gib: DEFAULT_RAM_RESERVE_GIB,
        };
        for slots in [0, 33] {
            let cfg = NodeConfig {
                model_profiles: vec![base(slots)],
                ..NodeConfig::default()
            };
            let error = validate_node_config(&cfg).unwrap_err().to_string();
            assert!(error.contains("parallel_slots"), "{error}");
        }
        let mut first = base(4);
        first.model = "same".to_string();
        let mut second = base(2);
        second.model = "same".to_string();
        let cfg = NodeConfig {
            model_profiles: vec![first, second],
            ..NodeConfig::default()
        };
        let error = validate_node_config(&cfg).unwrap_err().to_string();
        assert!(error.contains("more than once"), "{error}");
    }

    #[test]
    fn select_model_profile_matches_normalised_names_alias_and_content_id() {
        let mut profile = ModelLaunchProfile {
            model: "Qwen4-35B-A3B-UD-Q3_K_XL".to_string(),
            parallel_slots: 8,
            ctx_per_slot: 8192,
            n_cpu_moe: Some(99),
            lazy_table: true,
            moe_cache_mib: None,
            threads: None,
            batch: None,
            reasoning: None,
            keep_loaded: false,
            kv_q8: true,
            gpu_reserve_mib: DEFAULT_GPU_RESERVE_MIB,
            ram_reserve_gib: DEFAULT_RAM_RESERVE_GIB,
        };
        let profiles = vec![profile.clone()];
        let cid = "ab".repeat(32);
        // The exact node.toml name still matches.
        assert_eq!(
            select_model_profile(&profiles, "Qwen4-35B-A3B-UD-Q3_K_XL", |_| None),
            Some(&profile)
        );
        // A lower-case / tagged alias from /api/tags matches directly.
        for key in [
            "qwen4-35b-a3b-ud-q3_k_xl",
            "qwen4-35b-a3b-ud-q3_k_xl:latest",
        ] {
            assert_eq!(
                select_model_profile(&profiles, key, |_| None),
                Some(&profile),
                "{key}"
            );
        }
        // A content-id key matches through its registry entry's model_id.
        assert_eq!(
            select_model_profile(&profiles, &cid, |key| {
                (key == cid).then(|| "qwen4-35b-a3b-ud-q3_k_xl:latest".to_string())
            }),
            Some(&profile)
        );
        // A different shard/size variant and an unrelated model do not match.
        for key in ["qwen4-35b-a3b-ud-q3_k_xl-00001-of-00002", "other"] {
            assert!(
                select_model_profile(&profiles, key, |_| None).is_none(),
                "{key}"
            );
        }
        profile.parallel_slots = 2;
        assert_ne!(
            select_model_profile(&profiles, "Qwen4-35B-A3B-UD-Q3_K_XL", |_| None),
            Some(&profile)
        );
    }

    #[test]
    fn device_name_disk_budget_and_peer_labels_roundtrip_and_validate() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("node.toml");
        let store = NodeConfigStore::load_or_default(Some(path.clone())).unwrap();

        store
            .update(|cfg| {
                cfg.device_name = sanitize_device_name("  M1   MacBook Pro \n");
                cfg.disk_budget_bytes = Some(100 * (1 << 30));
                cfg.peer_labels.insert(
                    "12D3KooWExamplePeer".to_string(),
                    "Ubuntu Desktop".to_string(),
                );
                Ok(())
            })
            .unwrap();

        let reloaded = NodeConfigStore::load_or_default(Some(path))
            .unwrap()
            .snapshot();
        assert_eq!(reloaded.device_name.as_deref(), Some("M1 MacBook Pro"));
        assert_eq!(reloaded.disk_budget_bytes, Some(100 * (1 << 30)));
        assert_eq!(
            reloaded
                .peer_labels
                .get("12D3KooWExamplePeer")
                .map(String::as_str),
            Some("Ubuntu Desktop")
        );

        assert!(store
            .update(|cfg| {
                cfg.device_name = Some("bad\x07name".to_string());
                Ok(())
            })
            .is_err());
        assert!(store
            .update(|cfg| {
                cfg.disk_budget_bytes = Some(MAX_DISK_BUDGET_BYTES + 1);
                Ok(())
            })
            .is_err());
    }
}
