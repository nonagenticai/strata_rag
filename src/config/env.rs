use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use crate::error::{Result, StrataError};

use super::LICENSES_RELATIVE;

pub(super) fn config_err(msg: String) -> StrataError {
    StrataError::Config(msg)
}

/// Trimmed value, or `None` when absent / empty / whitespace-only.
pub(super) fn get<'a>(env: &'a HashMap<String, String>, key: &str) -> Option<&'a str> {
    env.get(key).map(|s| s.trim()).filter(|s| !s.is_empty())
}

pub(super) fn parse<T>(env: &HashMap<String, String>, key: &str, default: &str) -> Result<T>
where
    T: FromStr,
    T::Err: fmt::Display,
{
    let raw = get(env, key).unwrap_or(default);
    raw.parse::<T>()
        .map_err(|e| config_err(format!("{key}={raw:?} is invalid: {e}")))
}

pub(super) fn url(env: &HashMap<String, String>, key: &str, default: &str) -> Result<String> {
    let raw = get(env, key).unwrap_or(default).trim_end_matches('/');
    if raw.starts_with("http://") || raw.starts_with("https://") {
        Ok(raw.to_string())
    } else {
        Err(config_err(format!(
            "{key}={raw:?} must start with http:// or https://"
        )))
    }
}

/// Parses `KEY=VALUE` lines: blank lines and `#` comments are skipped, an optional
/// `export ` prefix is accepted, the value may be wrapped in matching `"` or `'`.
/// Only the first `=` separates key from value. Inline `#` comments are NOT stripped.
pub fn parse_env_file(contents: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for raw in contents.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line
            .strip_prefix("export ")
            .map(str::trim_start)
            .unwrap_or(line);
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        if key.is_empty() {
            continue;
        }
        out.insert(key.to_string(), unquote(value.trim()).to_string());
    }
    out
}

fn unquote(v: &str) -> &str {
    for q in ['"', '\''] {
        if v.len() >= 2 && v.starts_with(q) && v.ends_with(q) {
            return &v[1..v.len() - 1];
        }
    }
    v
}

/// `STRATA_LICENSES_FILE` if set, else `$HOME/.config/strata-rag/licenses.env`, else `None`.
pub(super) fn licenses_path(env: &HashMap<String, String>) -> Option<PathBuf> {
    if let Some(p) = get(env, "STRATA_LICENSES_FILE") {
        return Some(PathBuf::from(p));
    }
    get(env, "HOME").map(|home| Path::new(home).join(LICENSES_RELATIVE))
}

/// Licences file first, then non-empty process values on top. A missing file is fine;
/// any other read failure is a config error (never silently run without tokens).
pub(super) fn merge_env(
    process: HashMap<String, String>,
    file: Option<&Path>,
) -> Result<HashMap<String, String>> {
    let mut merged = HashMap::new();
    if let Some(path) = file {
        match std::fs::read_to_string(path) {
            Ok(contents) => {
                check_permissive(path)?;
                merged.extend(parse_env_file(&contents));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(config_err(format!(
                    "cannot read licences file {}: {e}",
                    path.display()
                )));
            }
        }
    }
    for (k, v) in process {
        if !v.trim().is_empty() {
            merged.insert(k, v);
        }
    }
    Ok(merged)
}

/// A licences file holds bearer tokens, so group/other readability is a token leak to every local
/// account — a config error, not a warning. The cluster mounts no such file (tokens arrive in
/// env); the default path is per-user developer config. A file that cannot be stat'ed here was
/// already read successfully, so there is nothing to enforce about it.
#[cfg(unix)]
fn check_permissive(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let Ok(meta) = std::fs::metadata(path) else {
        return Ok(());
    };
    let mode = meta.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        return Err(config_err(format!(
            "licences file {} is mode {mode:o}, readable by group/others; run `chmod 600 {}`",
            path.display(),
            path.display()
        )));
    }
    Ok(())
}

#[cfg(not(unix))]
fn check_permissive(_path: &Path) -> Result<()> {
    Ok(())
}
