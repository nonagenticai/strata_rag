use std::fmt;

use crate::error::Result;
use crate::tenant::Tenant;

use super::env::config_err;

/// A secret string (licence token, provider key). `Debug` never prints the value; there is no
/// `Display` and no `Serialize`.
#[derive(Clone, serde::Deserialize)]
#[serde(transparent)]
pub struct Secret(String);

impl Secret {
    pub fn new(s: impl Into<String>) -> Self {
        Self(s.into())
    }

    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Secret(***)")
    }
}

/// Which tenants an API token may act for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenScope {
    /// `<tenant-uuid>:<token>`: this tenant only; `X-Tenant-Id` may repeat it, never differ.
    Tenant(Tenant),
    /// `*:<token>`: a multi-tenant service caller; every request names its tenant in `X-Tenant-Id`.
    AnyTenant,
}

/// One `STRATA_API_TOKENS` entry. `Debug` shows the scope, never the token.
#[derive(Debug, Clone)]
pub struct ApiToken {
    pub scope: TokenScope,
    pub token: Secret,
}

impl ApiToken {
    pub fn new(scope: TokenScope, token: impl Into<String>) -> Self {
        Self {
            scope,
            token: Secret::new(token),
        }
    }
}

/// `STRATA_API_TOKENS`: comma-separated `<tenant-uuid>:<token>` or `*:<token>` entries (whitespace
/// around entries ignored, empty entries dropped). Errors name the variable and the entry's
/// position, never its content: a malformed entry may be a bare secret.
pub fn parse_api_tokens(raw: &str) -> Result<Vec<ApiToken>> {
    let bad = |n: usize, why: &str| {
        config_err(format!(
            "STRATA_API_TOKENS entry {n} {why}; each entry is <tenant-uuid>:<token> or *:<token>"
        ))
    };
    let mut out: Vec<ApiToken> = Vec::new();
    for (i, entry) in raw
        .split(',')
        .map(str::trim)
        .filter(|e| !e.is_empty())
        .enumerate()
    {
        let n = i + 1;
        let Some((scope, token)) = entry.split_once(':') else {
            return Err(bad(n, "has no tenant (no `:`)"));
        };
        let token = token.trim();
        if token.is_empty() {
            return Err(bad(n, "has an empty token"));
        }
        let scope = match scope.trim() {
            "*" => TokenScope::AnyTenant,
            t => TokenScope::Tenant(
                Tenant::parse(t)
                    .map_err(|_| bad(n, "does not start with a tenant uuid (non-nil) or `*`"))?,
            ),
        };
        if out.iter().any(|t| t.token.expose() == token) {
            return Err(bad(n, "repeats the token of an earlier entry"));
        }
        out.push(ApiToken::new(scope, token));
    }
    Ok(out)
}
