//! Runtime configuration: `STRATA_*` env vars with defaults, plus licence tokens from
//! `~/.config/strata-rag/licenses.env` (override with `STRATA_LICENSES_FILE`).
//! Process env wins over the licences file; empty values count as unset.
//!
//! Embed / rerank providers are not configured here: the deployment layer is `providers.toml`
//! (`STRATA_PROVIDERS_FILE`, see `crate::providers::deployment`, loaded by [`Config::from_env`]),
//! and tenants register their own (`crate::providers`).

pub const DEFAULT_DATABASE_URL: &str = "postgres://strata_rag:strata_rag@127.0.0.1:5440/strata_rag";
pub const DEFAULT_BIND: &str = "127.0.0.1:8092";
pub const DEFAULT_LAYA_URL: &str = "https://api.nonagentic.ai/laya";
const LICENSES_RELATIVE: &str = ".config/strata-rag/licenses.env";
pub const DEFAULT_EVAL_QUESTIONS: &str = "eval/questions.jsonl";
/// Upper bound of `STRATA_EXACT_SCAN_MAX_CHUNKS`: an exact scan costs ~0.3 ms per 1k chunks at
/// dim 256 (~2 ms at dim 1024, scale harness), so a larger threshold would let one search scan for
/// seconds.
pub const MAX_EXACT_SCAN_MAX_CHUNKS: u64 = 1_000_000;
/// Default `STRATA_PLATFORM_LICENSES` (platform-knowledge spec D4): licences platform content may
/// carry. Non-commercial and no-derivatives licences are left out: tenants pay.
pub const DEFAULT_PLATFORM_LICENSES: &str =
    "CC0-1.0,PDDL-1.0,public-domain,CC-BY-4.0,CC-BY-SA-4.0,OGL-UK-3.0,ODC-BY-1.0";
/// Default `STRATA_LICENSE_APP_KEYS`: the licences-service app key whose licences grant access.
pub const DEFAULT_LICENSE_APP_KEYS: &str = "strata-rag";
/// Upper bound of `STRATA_LICENSE_CACHE_S`: a revoked licence keeps working at most this long.
pub const MAX_LICENSE_CACHE_S: u64 = 60;

mod env;
mod redact;
mod secret;
mod settings;

pub use env::parse_env_file;
pub use redact::redact_url;
pub use secret::{ApiToken, Secret, TokenScope, parse_api_tokens};
pub use settings::Config;

#[cfg(test)]
mod tests;
