use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// EIE-style pluggable scheduling strategy.
///
/// Each strategy defines how models are loaded/evicted, how KV cache is adapted,
/// and what happens when a group execution falls short of its required responses.
pub trait PolicyStrategy: Send + Sync {
    fn name(&self) -> &str;

    /// Whether a non-pinned model slot should be evicted under current VRAM pressure.
    fn should_evict(&self, last_used_secs: f64, vram_util_pct: f32, pinned: bool) -> bool;

    /// How many successful responses are required for a group to be complete.
    fn required_responses(&self, group: &str, configured: usize) -> usize;

    /// KV cache adaptation under health/latency pressure.
    fn adapt_kv(&self, current_kv_mode: KvMode, latency_ms: f32) -> KvMode;

    /// Fallback behavior when a group execution falls short.
    fn on_failure(&self, completed: usize, required: usize) -> FallbackAction;
}

/// KV cache compression modes (EIE TurboQuant compatible).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvMode {
    F16,
    Q8,
    Turbo4,
    Turbo3,
    Turbo2,
    Asymmetric,
}

impl KvMode {
    pub fn bits_per_value(self) -> f32 {
        match self {
            Self::F16 => 16.0,
            Self::Q8 => 8.0,
            Self::Turbo4 => 4.0,
            Self::Turbo3 => 3.5,
            Self::Turbo2 => 2.5,
            Self::Asymmetric => 5.5,
        }
    }

    pub fn compression_ratio(self) -> f32 {
        16.0 / self.bits_per_value()
    }
}

/// What to do when a group execution doesn't meet its required responses.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FallbackAction {
    #[default]
    Fail,
    Partial,
    RetryOnce,
    Replace,
}

/// Execution mode for a model group.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GroupExecutionMode {
    #[default]
    Sequential,
    Parallel,
    FanOut,
}

/// Configuration for a model group.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroupConfig {
    pub name: String,
    pub models: Vec<String>,
    #[serde(default = "default_required")]
    pub required_responses: usize,
    #[serde(default)]
    pub execution_mode: GroupExecutionMode,
    #[serde(default = "default_pinned")]
    pub pinned: bool,
    #[serde(default)]
    pub fallback: FallbackAction,
    #[serde(default)]
    pub replacement_model: Option<String>,
    #[serde(default = "default_max_latency")]
    pub max_latency_ms: f32,
    #[serde(default)]
    pub kv_override: Option<KvMode>,
}

fn default_required() -> usize { 1 }
fn default_pinned() -> bool { false }
fn default_max_latency() -> f32 { 5000.0 }

// ── Built-in Strategies ──────────────────────────────────────────────

/// Generic strategy: on-demand loading, LRU eviction, FIFO scheduling (Ollama replacement).
pub struct GenericStrategy;

impl PolicyStrategy for GenericStrategy {
    fn name(&self) -> &str {
        "generic"
    }

    fn should_evict(&self, _last_used_secs: f64, vram_util_pct: f32, pinned: bool) -> bool {
        if pinned { return false; }
        vram_util_pct > 85.0
    }

    fn required_responses(&self, _group: &str, configured: usize) -> usize {
        configured
    }

    fn adapt_kv(&self, current: KvMode, _latency_ms: f32) -> KvMode {
        current // No adaptive KV in generic mode
    }

    fn on_failure(&self, _completed: usize, _required: usize) -> FallbackAction {
        FallbackAction::Fail
    }
}

/// Pinned-group strategy: models pinned in groups, multi-response with health-check KV downgrade.
pub struct PinnedGroupStrategy;

impl PolicyStrategy for PinnedGroupStrategy {
    fn name(&self) -> &str {
        "pinned-group"
    }

    fn should_evict(&self, _last_used_secs: f64, vram_util_pct: f32, pinned: bool) -> bool {
        if pinned { return false; }
        vram_util_pct > 85.0
    }

    fn required_responses(&self, _group: &str, configured: usize) -> usize {
        configured
    }

    fn adapt_kv(&self, current: KvMode, latency_ms: f32) -> KvMode {
        match current {
            KvMode::Turbo4 if latency_ms > 3000.0 => KvMode::Turbo3,
            KvMode::Turbo3 if latency_ms > 5000.0 => KvMode::Turbo2,
            _ => current,
        }
    }

    fn on_failure(&self, completed: usize, required: usize) -> FallbackAction {
        if completed == 0 {
            FallbackAction::Fail
        } else if completed < required {
            FallbackAction::Partial
        } else {
            FallbackAction::Partial
        }
    }
}

/// Multi-group strategy: multiple independent pinned groups with own rules.
pub struct MultiGroupStrategy;

impl PolicyStrategy for MultiGroupStrategy {
    fn name(&self) -> &str {
        "multi-group"
    }

    fn should_evict(&self, _last_used_secs: f64, vram_util_pct: f32, pinned: bool) -> bool {
        if pinned { return false; }
        vram_util_pct > 85.0
    }

    fn required_responses(&self, _group: &str, configured: usize) -> usize {
        configured
    }

    fn adapt_kv(&self, current: KvMode, latency_ms: f32) -> KvMode {
        PinnedGroupStrategy.adapt_kv(current, latency_ms)
    }

    fn on_failure(&self, completed: usize, required: usize) -> FallbackAction {
        PinnedGroupStrategy.on_failure(completed, required)
    }
}

/// Fixed-appliance strategy: all models pre-loaded at boot, no eviction.
pub struct FixedApplianceStrategy;

impl PolicyStrategy for FixedApplianceStrategy {
    fn name(&self) -> &str {
        "fixed-appliance"
    }

    fn should_evict(&self, _last_used_secs: f64, _vram_util_pct: f32, _pinned: bool) -> bool {
        false // Never evict
    }

    fn required_responses(&self, _group: &str, configured: usize) -> usize {
        configured
    }

    fn adapt_kv(&self, current: KvMode, _latency_ms: f32) -> KvMode {
        current // No adaptive KV
    }

    fn on_failure(&self, _completed: usize, _required: usize) -> FallbackAction {
        FallbackAction::Partial // Return whatever we have
    }
}

/// Strategy factory.
pub fn create_strategy(name: &str) -> Box<dyn PolicyStrategy> {
    match name {
        "generic" => Box::new(GenericStrategy),
        "pinned-group" => Box::new(PinnedGroupStrategy),
        "multi-group" => Box::new(MultiGroupStrategy),
        "fixed-appliance" => Box::new(FixedApplianceStrategy),
        _ => {
            eprintln!("[SCHEDULER] Unknown strategy '{}', falling back to generic", name);
            Box::new(GenericStrategy)
        }
    }
}

// ── VRAM Watermark Config ────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VramQosConfig {
    #[serde(default = "default_reserve_mb")]
    pub reserve_mb: usize,
    #[serde(default = "default_low_wm")]
    pub low_watermark: f32,
    #[serde(default = "default_critical_wm")]
    pub critical_watermark: f32,
    #[serde(default)]
    pub group_isolation: bool,
    #[serde(default)]
    pub group_budgets_mb: HashMap<String, usize>,
}

fn default_reserve_mb() -> usize { 512 }
fn default_low_wm() -> f32 { 85.0 }
fn default_critical_wm() -> f32 { 95.0 }

impl Default for VramQosConfig {
    fn default() -> Self {
        Self {
            reserve_mb: 512,
            low_watermark: 85.0,
            critical_watermark: 95.0,
            group_isolation: false,
            group_budgets_mb: HashMap::new(),
        }
    }
}

/// VRAM pressure level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramPressure {
    Normal,
    Low,
    Critical,
}

impl VramQosConfig {
    pub fn pressure_level(&self, used_pct: f32) -> VramPressure {
        if used_pct >= self.critical_watermark {
            VramPressure::Critical
        } else if used_pct >= self.low_watermark {
            VramPressure::Low
        } else {
            VramPressure::Normal
        }
    }

    pub fn can_load(&self, request_bytes: usize, total_bytes: usize, used_bytes: usize) -> bool {
        let reserve = self.reserve_mb * 1024 * 1024;
        let available = total_bytes.saturating_sub(used_bytes);
        available >= request_bytes + reserve
    }
}

// ── Top-Level Scheduler Config ───────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerConfig {
    #[serde(default = "default_strategy")]
    pub strategy: String,
    #[serde(default)]
    pub groups: Vec<GroupConfig>,
    #[serde(default)]
    pub vram: VramQosConfig,
    #[serde(default = "default_auto_discover")]
    pub auto_discover: bool,
    #[serde(default)]
    pub model_dir: Option<String>,
}

fn default_strategy() -> String { "generic".to_string() }
fn default_auto_discover() -> bool { false }

/// Group execution result from a single model.
#[derive(Debug, Clone, Serialize)]
pub struct ModelResponse {
    pub model: String,
    pub content: String,
    pub latency_ms: f64,
    pub ok: bool,
}

/// Group execution result.
#[derive(Debug, Clone, Serialize)]
pub struct GroupResult {
    pub group: String,
    pub responses: Vec<ModelResponse>,
    pub completed: usize,
    pub required: usize,
    pub status: String,
    pub latency_ms: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generic_strategy_eviction() {
        let s = GenericStrategy;
        assert!(!s.should_evict(0.0, 50.0, false));
        assert!(s.should_evict(10.0, 90.0, false));
        assert!(!s.should_evict(10.0, 90.0, true));
    }

    #[test]
    fn test_pinned_group_kv_adapt() {
        let s = PinnedGroupStrategy;
        assert_eq!(s.adapt_kv(KvMode::Turbo4, 2000.0), KvMode::Turbo4);
        assert_eq!(s.adapt_kv(KvMode::Turbo4, 3500.0), KvMode::Turbo3);
        assert_eq!(s.adapt_kv(KvMode::Turbo3, 6000.0), KvMode::Turbo2);
        assert_eq!(s.adapt_kv(KvMode::F16, 9999.0), KvMode::F16);
    }

    #[test]
    fn test_fixed_appliance_never_evicts() {
        let s = FixedApplianceStrategy;
        assert!(!s.should_evict(999.0, 99.9, false));
        assert!(!s.should_evict(999.0, 99.9, true));
    }

    #[test]
    fn test_strategy_factory() {
        let s = create_strategy("pinned-group");
        assert_eq!(s.name(), "pinned-group");
        let s2 = create_strategy("nonexistent");
        assert_eq!(s2.name(), "generic");
    }

    #[test]
    fn test_vram_pressure() {
        let cfg = VramQosConfig::default();
        assert_eq!(cfg.pressure_level(50.0), VramPressure::Normal);
        assert_eq!(cfg.pressure_level(90.0), VramPressure::Low);
        assert_eq!(cfg.pressure_level(96.0), VramPressure::Critical);
    }

    #[test]
    fn test_kv_mode_properties() {
        assert!((KvMode::F16.compression_ratio() - 1.0).abs() < 0.01);
        assert!((KvMode::Turbo3.compression_ratio() - 4.57).abs() < 0.1);
        assert!((KvMode::Turbo2.compression_ratio() - 6.4).abs() < 0.1);
    }

    #[test]
    fn test_fallback_actions() {
        let gen = GenericStrategy;
        assert_eq!(gen.on_failure(0, 3), FallbackAction::Fail);

        let fixed = FixedApplianceStrategy;
        assert_eq!(fixed.on_failure(2, 3), FallbackAction::Partial);
    }
}
