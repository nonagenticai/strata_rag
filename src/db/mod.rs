//! Postgres access. Tasks 8, 9 and 12 add `pub mod stores; pub mod documents; pub mod search;` here.

use std::future::Future;
use std::time::Duration;

use sqlx::postgres::PgPoolOptions;
use sqlx::{Connection, PgConnection, PgPool, Postgres, Transaction};

use crate::error::{Result, StrataError};

pub mod documents;
pub mod eval;
pub mod graph;
pub mod passages;
pub mod platform;
pub mod providers;
pub mod search;
pub mod siblings;
pub mod stores;
pub mod summaries;
pub mod vectors;

/// Pool sizing and recycling (`STRATA_DB_*`, see `crate::config::Config::pool_settings`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolSettings {
    pub max_connections: u32,
    /// Idle connections are closed after this. Production reaches postgres through pgbouncer in
    /// session mode, where postgres `idle_session_timeout` (600 s) kills a connection that sat
    /// idle and pgbouncer `server_idle_timeout` is 240 s; sqlx's own default (600 s) races the
    /// former and the loser reads EOF. Keep this below both.
    pub idle_timeout: Duration,
    pub max_lifetime: Duration,
    /// `statement_timeout` for every pooled connection ([`Duration::ZERO`] = off). Bounds one
    /// statement, so a pathological query cannot pin a connection of the (bounded) pool.
    pub statement_timeout: Duration,
}

impl Default for PoolSettings {
    fn default() -> Self {
        Self {
            max_connections: 16,
            idle_timeout: Duration::from_secs(120),
            max_lifetime: Duration::from_secs(1800),
            statement_timeout: Duration::from_secs(30),
        }
    }
}

/// [`connect_with`] at the default [`PoolSettings`].
pub async fn connect(url: &str) -> Result<PgPool> {
    connect_with(url, PoolSettings::default()).await
}

/// Open a pool and apply the embedded migrations. sqlx serialises concurrent migrators with an
/// advisory lock. If the DB is unreachable this returns `StrataError::Db`; the binary exits non-zero.
pub async fn connect_with(url: &str, settings: PoolSettings) -> Result<PgPool> {
    let statement_timeout_ms =
        u64::try_from(settings.statement_timeout.as_millis()).unwrap_or(u64::MAX);
    let pool = PgPoolOptions::new()
        .max_connections(settings.max_connections)
        .idle_timeout(settings.idle_timeout)
        .max_lifetime(settings.max_lifetime)
        .acquire_timeout(Duration::from_secs(5))
        // Every pooled connection carries the statement timeout. `after_connect` and not a
        // connect option: deployment reaches Postgres through pgbouncer in session mode, whose
        // `ignore_startup_parameters` drops both `options` and `statement_timeout`.
        .after_connect(move |conn, _meta| {
            Box::pin(async move {
                // A bare integer is milliseconds. `set_config` is parameterisable, `SET` is not.
                sqlx::query("SELECT set_config('statement_timeout', $1, false)")
                    .bind(statement_timeout_ms.to_string())
                    .execute(conn)
                    .await?;
                Ok(())
            })
        })
        .connect(url)
        .await?;
    migrate(url).await?;
    Ok(pool)
}

/// Applies the embedded migrations on a connection of its own, with the statement timeout off: a
/// rewrite migration (for example adding a generated column) may legitimately run for minutes,
/// and that setting must never be left on a pooled connection.
async fn migrate(url: &str) -> Result<()> {
    let mut conn = PgConnection::connect(url).await?;
    sqlx::query("SET statement_timeout = 0")
        .execute(&mut conn)
        .await?;
    // A migration that alters a table in use sets a `lock_timeout`: waiting for its lock, it would
    // hold up every later reader of the table. It rolled back, so it is simply run again.
    let mut tries = 1;
    loop {
        match sqlx::migrate!("./migrations").run(&mut conn).await {
            Err(e) if tries < MIGRATE_TRIES && lock_timed_out(&e) => {
                tracing::warn!(error = %e, tries, "a migration did not get its lock; trying again");
                tries += 1;
                tokio::time::sleep(MIGRATE_PAUSE).await;
            }
            done => return Ok(done?),
        }
    }
}

/// How often, and how far apart, a migration that did not get its lock is tried: about a minute and
/// a half in all, after which the process exits and is started again.
const MIGRATE_TRIES: usize = 20;
const MIGRATE_PAUSE: Duration = Duration::from_secs(2);

fn lock_timed_out(e: &sqlx::migrate::MigrateError) -> bool {
    matches!(e, sqlx::migrate::MigrateError::ExecuteMigration(sqlx::Error::Database(db), _)
        if db.code().as_deref() == Some("55P03"))
}

/// A transaction for reads that the database itself stops after `within`. Giving up on a future does
/// not stop its statement, which would go on holding the connection.
pub async fn begin_within(
    pool: &PgPool,
    within: Duration,
) -> Result<Transaction<'static, Postgres>> {
    let mut tx = pool.begin().await?;
    stop_after(&mut tx, within).await?;
    Ok(tx)
}

/// Every further statement of the open transaction may take `within`.
pub async fn stop_after(conn: &mut PgConnection, within: Duration) -> Result<()> {
    sqlx::query("SELECT set_config('statement_timeout', $1, true)")
        .bind(statement_timeout(within))
        .execute(conn)
        .await?;
    Ok(())
}

/// Whether the database stopped the statement of [`stop_after`] at its limit. The caller's own clock
/// runs out at the same moment, and either may be first.
pub(crate) fn stopped(err: &StrataError) -> bool {
    matches!(err, StrataError::Db(sqlx::Error::Database(e)) if e.code().as_deref() == Some("57014"))
}

/// `within` as Postgres reads it. Never 0, which would switch the timeout off.
pub(crate) fn statement_timeout(within: Duration) -> String {
    within.as_millis().clamp(1, i32::MAX as u128).to_string()
}

/// Runs a whole transaction `run` and, if it lost a deadlock or serialization race
/// (`StrataError::is_retryable`), runs it once more. `run` must begin its own transaction, so the
/// aborted one is rolled back (dropped) before the retry. A second loss surfaces as 409 conflict.
pub async fn retry_once<T, F, Fut>(mut run: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    match run().await {
        Err(e) if e.is_retryable() => {
            tracing::warn!(error = %e, "transaction lost a concurrency race; retrying once");
            run().await
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn conflict(retryable: bool) -> StrataError {
        StrataError::Conflict {
            message: "race".into(),
            retryable,
        }
    }

    #[tokio::test]
    async fn retries_a_retryable_failure_exactly_once() {
        let calls = AtomicUsize::new(0);
        let r = retry_once(|| async {
            match calls.fetch_add(1, Ordering::SeqCst) {
                0 => Err(conflict(true)),
                _ => Ok(7),
            }
        })
        .await;
        assert_eq!(r.unwrap(), 7);
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        let calls = AtomicUsize::new(0);
        let r: Result<()> = retry_once(|| async {
            calls.fetch_add(1, Ordering::SeqCst);
            Err(conflict(true))
        })
        .await;
        assert!(r.unwrap_err().is_retryable());
        assert_eq!(calls.load(Ordering::SeqCst), 2, "only one retry");
    }

    #[tokio::test]
    async fn does_not_retry_other_errors() {
        let calls = AtomicUsize::new(0);
        let r: Result<()> = retry_once(|| async {
            calls.fetch_add(1, Ordering::SeqCst);
            Err(conflict(false))
        })
        .await;
        assert_eq!(r.unwrap_err().code(), "conflict");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}
