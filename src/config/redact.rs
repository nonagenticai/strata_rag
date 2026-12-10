/// Redact secrets from a connection URL, for logs and error messages: the password in
/// `scheme://user:password@host…` and the values of `password=` / `sslpassword=` query parameters
/// become `***`. A password holding an unencoded `/`, `?` or `#` is still redacted (the userinfo runs to
/// the last `@`). URLs without secrets are returned unchanged.
pub fn redact_url(url: &str) -> String {
    let Some(scheme_end) = url.find("://") else {
        return url.to_string();
    };
    let (prefix, rest) = url.split_at(scheme_end + 3);
    match userinfo_bounds(rest) {
        Some((colon, at)) => format!(
            "{prefix}{}:***{}",
            &rest[..colon],
            mask_query_secrets(&rest[at..])
        ),
        None => format!("{prefix}{}", mask_query_secrets(rest)),
    }
}

/// Byte offsets in `rest` (the URL after `://`) of the `:` that ends the user name and the `@` that
/// ends the userinfo, when the URL carries a password.
fn userinfo_bounds(rest: &str) -> Option<(usize, usize)> {
    let delim = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..delim];
    if let Some(at) = authority.rfind('@') {
        return Some((authority[..at].find(':')?, at));
    }
    // No `@` before the first delimiter: either no userinfo at all, or a password that holds an
    // unencoded `/`, `?` or `#`. With a `:` before that delimiter and an `@` after it, the latter is
    // assumed, except for a plain `host:port` whose path/query merely contains an `@`.
    let colon = authority.find(':')?;
    let at = rest.rfind('@')?;
    let after_colon = &authority[colon + 1..];
    let numeric_port = !after_colon.is_empty() && after_colon.bytes().all(|b| b.is_ascii_digit());
    if numeric_port && !rest[at + 1..].contains('/') {
        return None;
    }
    Some((colon, at))
}

/// Mask the values of `password` / `sslpassword` query parameters (key match is case-insensitive).
fn mask_query_secrets(s: &str) -> String {
    let Some(q) = s.find('?') else {
        return s.to_string();
    };
    let (head, query) = s.split_at(q + 1);
    let (query, fragment) = match query.find('#') {
        Some(h) => query.split_at(h),
        None => (query, ""),
    };
    let masked: Vec<String> = query
        .split('&')
        .map(|param| match param.split_once('=') {
            Some((key, _))
                if key.eq_ignore_ascii_case("password")
                    || key.eq_ignore_ascii_case("sslpassword") =>
            {
                format!("{key}=***")
            }
            _ => param.to_string(),
        })
        .collect();
    format!("{head}{}{fragment}", masked.join("&"))
}
