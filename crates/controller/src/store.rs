use crate::conversion::{self, Conversion};
use crate::domain::{Envelope, Event, Job, Model, NewModel, Prompt, State, now};
use crate::idempotency::{self, Replay, Submission};
use crate::scratch::{Revision, RevisionState};
use brewery_worker::hgn_recipe;
use brewery_worker::operational::Settings;
use rusqlite::{
    Connection, OpenFlags, OptionalExtension as _, Transaction, TransactionBehavior, params,
};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    fs::{File, OpenOptions},
    ops::{Deref, DerefMut},
    os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _, PermissionsExt as _},
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
};

pub(crate) mod agent;
mod answers;
mod crosscoder;
mod findings;
mod flow;
pub(crate) mod history;
mod interventions;
pub(crate) mod live;
mod lora;
mod registered_evaluation;
mod rotation;
mod rotation_search;
mod sae;
mod scratch;

/// Raise this when an older release cannot safely use a newer database.
const SCHEMA_VERSION: i64 = 1;

/// A list leaves out a row that does not decode. An active job like that must
/// also leave its compute slot, so end it. The body stays as stored.
fn fail_unreadable_jobs(conn: &Connection) -> Result<()> {
    let mut statement =
        conn.prepare("SELECT id, body FROM jobs WHERE state IN ('queued','running')")?;
    let rows = statement
        .query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    for (id, body) in rows {
        if let Err(error) = serde_json::from_str::<Job>(&body) {
            eprintln!("Job {id} is unreadable and was marked failed: {error}");
            conn.execute("UPDATE jobs SET state='failed' WHERE id=?", [&id])?;
        }
    }
    Ok(())
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// The lock on the data directory. The last store that holds it unlocks the
/// file. To close the file is not enough: a child process has a copy of it
/// between its fork and its exec, and that copy would keep the lock.
struct DataLock(File);

impl std::ops::Deref for DataLock {
    type Target = File;
    fn deref(&self) -> &File {
        &self.0
    }
}

impl Drop for DataLock {
    fn drop(&mut self) {
        let _ = fs2::FileExt::unlock(&self.0);
    }
}

const READ_POOL_SIZE: usize = 4;

#[derive(Default)]
struct StoreSignals {
    feed: tokio::sync::Notify,
    dispatch: tokio::sync::Notify,
    hosts_generation: AtomicU64,
}

pub struct Store {
    conn: Connection,
    _lock: Arc<DataLock>,
    scratch: PathBuf,
    signals: Arc<StoreSignals>,
}

/// The controller has three error classes. Store-fatal: the database or the
/// disk failed, and the process exits. Host-degraded: one worker's
/// configuration or saved policy is unusable, and only that worker is excluded
/// (see `Admin::hosts_with_policy`). Job-terminal: every other error that
/// concerns one job fails that job.
pub(crate) fn store_fatal(error: &(dyn std::error::Error + 'static)) -> bool {
    error.is::<std::io::Error>()
        || matches!(
            error.downcast_ref(),
            Some(rusqlite::Error::SqliteFailure(..))
        )
}

struct ReaderPool {
    idle: Mutex<Vec<Store>>,
    available: Condvar,
}

impl ReaderPool {
    fn new(readers: Vec<Store>) -> Self {
        Self {
            idle: Mutex::new(readers),
            available: Condvar::new(),
        }
    }

    fn acquire(&self) -> ReadGuard<'_> {
        let mut idle = self.idle.lock().unwrap_or_else(|poisoned| {
            self.idle.clear_poison();
            poisoned.into_inner()
        });
        loop {
            if let Some(store) = idle.pop() {
                return ReadGuard {
                    pool: self,
                    store: Some(store),
                };
            }
            idle = self.available.wait(idle).unwrap_or_else(|poisoned| {
                self.idle.clear_poison();
                poisoned.into_inner()
            });
        }
    }
}

pub struct ReadGuard<'a> {
    pool: &'a ReaderPool,
    store: Option<Store>,
}

impl Deref for ReadGuard<'_> {
    type Target = Store;
    fn deref(&self) -> &Self::Target {
        self.store.as_ref().expect("reader returned to pool")
    }
}

impl Drop for ReadGuard<'_> {
    fn drop(&mut self) {
        if let Some(store) = self.store.take() {
            let mut idle = self.pool.idle.lock().unwrap_or_else(|poisoned| {
                self.pool.idle.clear_poison();
                poisoned.into_inner()
            });
            idle.push(store);
            self.pool.available.notify_one();
        }
    }
}

/// A submission transaction that wakes SSE subscribers and the dispatcher once
/// committed. Dropping it without `commit()` rolls back and signals nothing.
pub struct SubmissionTx<'a> {
    tx: Transaction<'a>,
    signals: &'a StoreSignals,
}

impl<'a> SubmissionTx<'a> {
    pub fn commit(self) -> rusqlite::Result<()> {
        self.tx.commit()?;
        self.signals.feed.notify_waiters();
        self.signals.dispatch.notify_waiters();
        Ok(())
    }
}

impl<'a> Deref for SubmissionTx<'a> {
    type Target = Transaction<'a>;
    fn deref(&self) -> &Self::Target {
        &self.tx
    }
}

impl DerefMut for SubmissionTx<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.tx
    }
}

/// The controller's one store. A handler that panics while it holds the lock
/// must not stop dispatch: SQLite rolls the open transaction back while the
/// panic unwinds, so the next caller can use the connection.
pub struct StoreLock {
    write: Mutex<Store>,
    // A small pool of read-only connections. With WAL they read concurrently
    // while writes are in progress, so state and feed reads do not wait for
    // the writer lock or serialize behind a single reader mutex.
    readers: ReaderPool,
    signals: Arc<StoreSignals>,
    scratch_root: PathBuf,
}

impl StoreLock {
    pub fn new(store: Store) -> Result<Self> {
        let mut readers = Vec::with_capacity(READ_POOL_SIZE);
        for _ in 0..READ_POOL_SIZE {
            readers.push(store.reader()?);
        }
        let signals = Arc::clone(&store.signals);
        let scratch_root = store.scratch.clone();
        Ok(Self {
            write: Mutex::new(store),
            readers: ReaderPool::new(readers),
            signals,
            scratch_root,
        })
    }

    pub(crate) fn scratch_root(&self) -> &Path {
        &self.scratch_root
    }

    /// The one writer. A check and the write that depends on it must use one
    /// guard of this lock.
    pub fn lock(&self) -> std::result::Result<MutexGuard<'_, Store>, Infallible> {
        Ok(recover(&self.write))
    }

    /// For reads that do not decide a write.
    pub fn read(&self) -> ReadGuard<'_> {
        self.readers.acquire()
    }

    pub(crate) fn feed_notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.signals.feed.notified()
    }

    pub(crate) fn dispatch_notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.signals.dispatch.notified()
    }

    pub(crate) fn notify_dispatch(&self) {
        self.signals.dispatch.notify_waiters();
    }

    pub(crate) fn hosts_generation(&self) -> u64 {
        self.signals.hosts_generation.load(Ordering::Acquire)
    }

    pub(crate) fn bump_hosts_generation(&self) {
        self.signals
            .hosts_generation
            .fetch_add(1, Ordering::Release);
    }
}

fn recover(store: &Mutex<Store>) -> MutexGuard<'_, Store> {
    store.lock().unwrap_or_else(|poisoned| {
        store.clear_poison();
        poisoned.into_inner()
    })
}

pub enum PromptDeletion {
    Deleted,
    Missing,
    InUse(String),
}

impl Store {
    pub fn open(directory: &Path) -> Result<Self> {
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(directory)?;
        if directory.metadata()?.permissions().mode() & 0o077 != 0 {
            return Err("BREWERY_DATA must be private (chmod 700)".into());
        }
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(directory.join("controller.lock"))?;
        fs2::FileExt::try_lock_exclusive(&lock)
            .map_err(|e| format!("cannot lock the controller data directory: {e}"))?;
        let mut conn = Connection::open(directory.join("controller.db"))?;
        conn.execute_batch("PRAGMA busy_timeout=5000;")?;
        let version: i64 = conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
        if version > SCHEMA_VERSION {
            return Err(format!(
                "the controller database has schema version {version}, from a newer release; \
                 this release supports version {SCHEMA_VERSION}"
            )
            .into());
        }
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA foreign_keys=ON;
             CREATE TABLE IF NOT EXISTS models(id TEXT PRIMARY KEY, body TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS prompts(id TEXT PRIMARY KEY, body TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS jobs(
               seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, state TEXT NOT NULL,
               body TEXT NOT NULL, envelope TEXT NOT NULL, result TEXT
             );
             CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(state, seq);
             CREATE INDEX IF NOT EXISTS jobs_library_model
                ON jobs(iif(json_valid(result), json_extract(result, '$.library_model_id'), NULL))
                WHERE state = 'succeeded' AND result IS NOT NULL;
             DROP INDEX IF EXISTS one_active_job;
             DROP INDEX IF EXISTS one_job_per_active_host;
             DROP INDEX IF EXISTS one_job_per_active_host_slot;
              CREATE UNIQUE INDEX IF NOT EXISTS one_job_per_active_host_slot
                ON jobs(json_extract(body, '$.host'),
                        coalesce(json_extract(body, '$.host_slot'), 0))
                WHERE state = 'running' AND json_extract(body, '$.kind') <> 'search_ablation';
             CREATE TABLE IF NOT EXISTS events(
               seq INTEGER PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id), body TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS job_events ON events(job_id, seq);
             CREATE TABLE IF NOT EXISTS job_settings(job_id TEXT PRIMARY KEY, body TEXT NOT NULL);",
        )?;
        idempotency::install(&conn)?;
        interventions::install(&conn)?;
        sae::install(&conn)?;
        rotation::install(&conn)?;
        lora::install(&conn)?;
        crosscoder::install(&conn)?;
        crate::dedupe::install(&conn)?;
        agent::install(&conn)?;
        conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS agent_sessions_running
                 ON agent_sessions(id)
                 WHERE iif(json_valid(body), json_extract(body, '$.status'), NULL) = 'running';",
        )?;
        findings::install(&conn)?;
        registered_evaluation::install(&conn)?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS direction_annotations(
                 seq INTEGER PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id),
                 version INTEGER NOT NULL, body TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS direction_annotation_version
                 ON direction_annotations(job_id, version, seq);",
        )?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS profile_revisions(revision TEXT PRIMARY KEY, body TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS host_evaluation_profiles(
                 binding TEXT PRIMARY KEY, body TEXT NOT NULL
             );",
        )?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS conversions(
                id TEXT PRIMARY KEY, state TEXT NOT NULL,
                current_job TEXT NOT NULL REFERENCES jobs(id), body TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS conversions_active ON conversions(state);",
        )?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS scratch_revisions(
                id TEXT PRIMARY KEY, parent_id TEXT NOT NULL, state TEXT NOT NULL, body TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS scratch_parent ON scratch_revisions(parent_id, state);",
        )?;
        answers::install(&conn)?;
        rotation_search::install(&conn)?;
        history::install(&conn)?;
        flow::install(&conn)?;
        live::install(&conn)?;
        crate::feed::install(&conn)?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS hf_token_vault(
                 id INTEGER PRIMARY KEY CHECK(id=1),
                 nonce BLOB NOT NULL,
                 ciphertext BLOB NOT NULL,
                 hint TEXT NOT NULL,
                 updated_at_ms INTEGER NOT NULL
             );",
        )?;
        conn.pragma_update(None, "user_version", SCHEMA_VERSION)?;
        fail_unreadable_jobs(&conn)?;
        backfill_model_metadata(&mut conn)?;
        Ok(Self {
            conn,
            _lock: Arc::new(DataLock(lock)),
            scratch: directory.canonicalize()?.join("scratch"),
            signals: Arc::new(StoreSignals::default()),
        })
    }

    fn reader(&self) -> Result<Self> {
        let conn = Connection::open_with_flags(
            self.scratch.with_file_name("controller.db"),
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.execute_batch("PRAGMA busy_timeout=5000;")?;
        Ok(Self {
            conn,
            _lock: Arc::clone(&self._lock),
            scratch: self.scratch.clone(),
            signals: Arc::clone(&self.signals),
        })
    }

    pub(crate) fn notify_feed(&self) {
        self.signals.feed.notify_waiters();
    }

    pub(crate) fn notify_job_change(&self) {
        self.signals.feed.notify_waiters();
        self.signals.dispatch.notify_waiters();
    }

    pub(crate) fn notify_hosts_change(&self) {
        self.signals
            .hosts_generation
            .fetch_add(1, Ordering::Release);
        self.signals.feed.notify_waiters();
        self.signals.dispatch.notify_waiters();
    }

    /// One view of the database for several reads, until the value is dropped.
    pub fn snapshot(&self) -> rusqlite::Result<Transaction<'_>> {
        self.conn.unchecked_transaction()
    }

    pub fn scratch_root(&self) -> &Path {
        &self.scratch
    }

    pub fn hf_token_vault_status(&self) -> Result<crate::hf_token_vault::HfTokenStatus> {
        let row: Option<(String, i64)> = self
            .conn
            .query_row(
                "SELECT hint, updated_at_ms FROM hf_token_vault WHERE id = 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        match row {
            Some((hint, updated_at_ms)) => Ok(crate::hf_token_vault::HfTokenStatus {
                configured: true,
                updated_at_ms: Some(u64::try_from(updated_at_ms)?),
                hint: Some(hint),
            }),
            None => Ok(crate::hf_token_vault::HfTokenStatus::unconfigured()),
        }
    }

    pub fn hf_token_vault_record(&self) -> Result<Option<crate::hf_token_vault::EncryptedToken>> {
        let row: Option<(Vec<u8>, Vec<u8>, String, i64)> = self
            .conn
            .query_row(
                "SELECT nonce, ciphertext, hint, updated_at_ms FROM hf_token_vault WHERE id = 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;
        match row {
            Some((nonce_vec, ciphertext, hint, updated_at_ms)) => {
                let nonce: [u8; crate::hf_token_vault::NONCE_LEN] = nonce_vec
                    .try_into()
                    .map_err(|_| "invalid HF token vault nonce length")?;
                Ok(Some(crate::hf_token_vault::EncryptedToken {
                    nonce,
                    ciphertext,
                    hint,
                    updated_at_ms: u64::try_from(updated_at_ms)?,
                }))
            }
            None => Ok(None),
        }
    }

    pub fn put_hf_token_vault(&self, token: &crate::hf_token_vault::EncryptedToken) -> Result<()> {
        self.conn.execute(
            "INSERT INTO hf_token_vault(id, nonce, ciphertext, hint, updated_at_ms)
             VALUES (1, ?1, ?2, ?3, ?4)
             ON CONFLICT(id) DO UPDATE SET
               nonce = excluded.nonce,
               ciphertext = excluded.ciphertext,
               hint = excluded.hint,
               updated_at_ms = excluded.updated_at_ms",
            params![
                token.nonce.as_slice(),
                token.ciphertext.as_slice(),
                token.hint,
                i64::try_from(token.updated_at_ms)?,
            ],
        )?;
        Ok(())
    }

    pub fn delete_hf_token_vault(&self) -> Result<()> {
        self.conn
            .execute("DELETE FROM hf_token_vault WHERE id = 1", [])?;
        Ok(())
    }

    pub fn is_scratch_path(&self, path: &Path) -> bool {
        path.starts_with(&self.scratch)
            || path
                .canonicalize()
                .is_ok_and(|path| path.starts_with(&self.scratch))
    }

    pub fn is_private_editor_path(&self, path: &Path) -> Result<bool> {
        let lanes = self.scratch.with_file_name("local-edit");
        let candidate = |path: &Path| -> Result<bool> {
            // Do not admit an enclosing directory as an HF or bundle source.
            let Ok(relative) = path.strip_prefix(&lanes) else {
                return Ok(lanes.starts_with(path));
            };
            if relative.components().count() <= 3 {
                return Ok(true);
            }
            let mut parts = relative.iter();
            parts.next(); // worker host
            if parts.next().and_then(|p| p.to_str()) != Some("worker")
                || parts.next().and_then(|p| p.to_str()) != Some("jobs")
            {
                return Ok(false);
            }
            let Some(id) = parts.next().and_then(|p| p.to_str()) else {
                return Ok(true);
            };
            Ok(self.job(id)?.is_some_and(|job| job.scratch_job))
        };
        Ok(candidate(path)?
            || match path.canonicalize() {
                Ok(path) => candidate(&path)?,
                Err(_) => false,
            })
    }

    pub fn scratch_has_jobs(&self, id: &str, kind: Option<&str>) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM jobs j WHERE j.state IN ('queued','running')
             AND (json_extract(j.body,'$.scratch_job') = 1
                  OR (json_extract(j.body,'$.kind') = 'publish_hf'
                      AND json_extract(j.envelope,'$.options.provenance.scratch_id') = ?1)
                  OR json_extract(j.body,'$.kind') = ?3
                  OR json_extract(j.body,'$.kind') = 'search_ablation'
                  OR (json_extract(j.body,'$.kind') IN ('behavior_direction', 'qwen4_ablation_screen')
                      AND json_extract(j.envelope,'$.scratch_pins') IS NOT NULL)
                  OR (json_extract(j.body,'$.format') = 'gguf'
                      AND json_extract(j.body,'$.remote_editor') IS NOT NULL
                      AND json_extract(j.envelope,'$.scratch_pins') IS NOT NULL))
             AND (?2 IS NULL OR json_extract(j.body,'$.kind') = ?2)
             AND (EXISTS(SELECT 1 FROM json_each(j.body,'$.input_ids') WHERE value = ?1)
                  OR (json_extract(j.body,'$.kind') IN (?4, ?5)
                      AND json_extract(j.envelope,'$.options.parent') = ?1)))",
            params![
                id,
                kind,
                brewery_worker::weight_spectra::JOB,
                brewery_worker::hgn_edit::JOB,
                brewery_worker::weight_source::scratch::indexed::JOB
            ],
            |row| row.get(0),
        )?)
    }

    pub fn scratch(&self, id: &str) -> Result<Option<Revision>> {
        read_one(
            &self.conn,
            "SELECT body FROM scratch_revisions WHERE id=?",
            id,
        )
    }

    pub fn has_scratch_children(&self, id: &str) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM scratch_revisions WHERE parent_id=? AND state <> 'discarded')",
            [id],
            |row| row.get(0),
        )?)
    }

    pub fn insert_scratch(
        &mut self,
        row: &Revision,
        submission: Option<&Submission<'_>>,
    ) -> Result<()> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO scratch_revisions(id,parent_id,state,body) VALUES(?,?,?,?)",
            params![
                row.id,
                row.provenance.parent_id,
                row.state.key(),
                encode(row)?
            ],
        )?;
        idempotency::record(&tx, submission, &row.id)?;
        tx.commit()?;
        self.notify_feed();
        Ok(())
    }

    pub fn update_scratch(
        &mut self,
        row: &Revision,
        old: RevisionState,
        library: Option<&Model>,
        submission: Option<&Submission<'_>>,
    ) -> Result<()> {
        let tx = self.conn.transaction()?;
        if tx.execute(
            "UPDATE scratch_revisions SET state=?, body=? WHERE id=? AND state=?",
            params![row.state.key(), encode(row)?, row.id, old.key()],
        )? != 1
        {
            return Err("scratch state changed before commit".into());
        }
        if let Some(model) = library {
            tx.execute(
                "INSERT INTO models(id, body) VALUES (?, ?)",
                params![model.id, encode(model)?],
            )?;
        }
        idempotency::record(&tx, submission, &row.id)?;
        tx.commit()?;
        self.notify_feed();
        Ok(())
    }

    /// Hosts, capabilities and eligibility do not all live in this database, so
    /// their writers report a change here, after the change is visible.
    pub(crate) fn record_hosts_changed(&self, host: &str) -> rusqlite::Result<()> {
        self.conn.execute(
            "INSERT INTO state_feed(kind, entity_id) VALUES ('hosts.changed', ?)",
            [host],
        )?;
        self.notify_hosts_change();
        Ok(())
    }

    pub fn feed_cursor(&self) -> rusqlite::Result<i64> {
        crate::feed::cursor(&self.conn)
    }

    pub fn evaluation_profile(&self, binding: &str) -> Result<Option<Settings>> {
        read_one(
            &self.conn,
            "SELECT body FROM host_evaluation_profiles WHERE binding = ?",
            binding,
        )
    }

    // The caller holds App's Store lock across revision comparison and write.
    pub fn save_evaluation_profile(&self, binding: &str, settings: &Settings) -> Result<()> {
        self.conn.execute(
            "INSERT INTO host_evaluation_profiles(binding, body) VALUES (?, ?)
             ON CONFLICT(binding) DO UPDATE SET body=excluded.body",
            params![binding, encode(settings)?],
        )?;
        Ok(())
    }

    pub fn feed_batch(&self, after: i64) -> rusqlite::Result<crate::feed::Batch> {
        crate::feed::batch(&self.conn, after)
    }

    // The caller holds the same Store lock from lookup through commit, and
    // open() excludes a second controller process from writing this database.
    pub fn replay(&self, submission: &Submission<'_>) -> Result<Replay> {
        Ok(submission.lookup(&self.conn)?)
    }

    pub fn add_model(&mut self, model: &Model, submission: Option<&Submission<'_>>) -> Result<()> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO models(id, body) VALUES (?, ?)",
            params![model.id, encode(model)?],
        )?;
        idempotency::record(&tx, submission, &model.id)?;
        tx.commit()?;
        self.notify_feed();
        Ok(())
    }
    pub fn model(&self, id: &str) -> Result<Option<Model>> {
        read_one(&self.conn, "SELECT body FROM models WHERE id = ?", id)
    }
    pub fn backend_publication(&self, model: &Model) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM jobs
             WHERE state='succeeded' AND result IS NOT NULL
               AND iif(json_valid(result), json_extract(result,'$.library_model_id'), NULL)=?2
               AND json_extract(body,'$.host')=?1
               AND json_extract(body,'$.kind') IN ('hf_download','weight_apply')
               AND json_extract(body,'$.cancel_requested')=0
               AND json_extract(result,'$.verified')=1
               AND json_extract(result,'$.artifact.path')=?3
               AND json_extract(result,'$.artifact.kind')=?4)",
            params![crate::backend_hf::ID, model.id, model.path, model.kind],
            |row| row.get(0),
        )?)
    }

    pub(crate) fn checked_gguf_output_id(&self, job_id: &str) -> Result<Option<String>> {
        Ok(self
            .conn
            .query_row(
                "SELECT json_extract(envelope,'$.inputs[1].id') FROM jobs
             WHERE id=?1 AND state='succeeded' AND json_extract(body,'$.kind')='verify'
               AND json_extract(body,'$.cancel_requested')=0",
                [job_id],
                |row| row.get(0),
            )
            .optional()?
            .flatten())
    }

    /// Diagnose a threshold failure only for the independently verified output.
    pub(crate) fn measured_gguf_runtime_failed(
        &self,
        runtime: &str,
        output: &str,
        sha256: &str,
    ) -> Result<bool> {
        let Some(job) = self.job(runtime)? else {
            return Ok(false);
        };
        if job.state != State::Succeeded
            || job.kind != brewery_worker::gguf_quality::STAGE
            || job.cancel_requested
        {
            return Ok(false);
        }
        let envelope = self.envelope(runtime)?;
        let result = self.job_result(runtime)?.unwrap_or_default();
        Ok(envelope
            .inputs
            .get(1)
            .is_some_and(|model| model.id == output)
            && result["candidate_sha256"] == sha256
            && crate::gguf::measured_runtime_ratio(&job, &envelope.options, &result)
                .is_ok_and(|(ratio, limit)| ratio > limit))
    }
    pub fn models(&self) -> Result<Vec<Model>> {
        read_list(&self.conn, "SELECT body FROM models ORDER BY rowid", [])
    }
    pub fn delete_model(&self, id: &str) -> Result<bool> {
        let deleted = self.conn.execute("DELETE FROM models WHERE id = ?", [id])? == 1;
        if deleted {
            self.notify_feed();
        }
        Ok(deleted)
    }
    pub fn add_prompt(
        &mut self,
        prompt: &Prompt,
        submission: Option<&Submission<'_>>,
    ) -> Result<()> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO prompts(id, body) VALUES (?, ?)",
            params![prompt.id, encode(prompt)?],
        )?;
        idempotency::record(&tx, submission, &prompt.id)?;
        tx.commit()?;
        self.notify_feed();
        Ok(())
    }
    pub fn prompt(&self, id: &str) -> Result<Option<Prompt>> {
        read_one(&self.conn, "SELECT body FROM prompts WHERE id = ?", id)
    }
    pub fn prompts(&self) -> Result<Vec<Prompt>> {
        read_list(&self.conn, "SELECT body FROM prompts ORDER BY rowid", [])
    }
    pub fn update_prompt(&self, prompt: &Prompt) -> Result<bool> {
        let updated = self.conn.execute(
            "UPDATE prompts SET body=? WHERE id=?",
            params![encode(prompt)?, prompt.id],
        )? == 1;
        if updated {
            self.notify_feed();
        }
        Ok(updated)
    }
    pub fn delete_prompt(&mut self, id: &str) -> Result<PromptDeletion> {
        let tx = self.conn.transaction()?;
        // A cancellation request leaves the job running until the worker
        // confirms a terminal state.
        let active = tx
            .query_row(
                "SELECT j.id FROM jobs j JOIN prompts p ON p.id=json_extract(j.body,'$.prompt_id')
                 WHERE p.id=? AND j.state IN ('queued','running') ORDER BY j.seq LIMIT 1",
                [id],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(job) = active {
            return Ok(PromptDeletion::InUse(job));
        }
        let deleted = tx.execute("DELETE FROM prompts WHERE id=?", [id])?;
        tx.commit()?;
        if deleted == 1 {
            self.notify_feed();
            Ok(PromptDeletion::Deleted)
        } else {
            Ok(PromptDeletion::Missing)
        }
    }
    // The web handler holds the Store lock and owns this transaction across
    // duplicate lookup, admission, and enqueue. Admission only reads the Store.
    pub fn submission_transaction(&self) -> rusqlite::Result<SubmissionTx<'_>> {
        Ok(SubmissionTx {
            tx: Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?,
            signals: &self.signals,
        })
    }

    pub fn enqueue(
        tx: &Transaction<'_>,
        job: &Job,
        envelope: &Envelope,
        submission: Option<&Submission<'_>>,
    ) -> Result<()> {
        insert_job(tx, job, envelope)?;
        idempotency::record(tx, submission, &job.id)?;
        Ok(())
    }
    pub fn conversions(&self) -> Result<Vec<Conversion>> {
        read_list(
            &self.conn,
            "SELECT body FROM conversions ORDER BY rowid",
            [],
        )
    }

    /// Whether the job is the current stage of a conversion that is under way.
    /// Such a stage is existing work, so a later host pause does not stop it.
    pub(crate) fn is_conversion_stage(&self, job: &str) -> rusqlite::Result<bool> {
        self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM conversions
                 WHERE state IN ('queued','running') AND current_job=?)",
            [job],
            |row| row.get(0),
        )
    }

    pub(crate) fn activation_busy(&self) -> rusqlite::Result<bool> {
        self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM jobs WHERE state IN ('queued','running'))
                 OR EXISTS(SELECT 1 FROM conversions WHERE state IN ('queued','running'))
                 OR EXISTS(SELECT 1 FROM flows WHERE status = 'running')
                 OR EXISTS(SELECT 1 FROM agent_sessions WHERE iif(json_valid(body), json_extract(body,'$.status'), NULL)='running')
                 OR EXISTS(SELECT 1 FROM findings WHERE iif(json_valid(body), json_extract(body,'$.state'), NULL)='running')",
            [],
            |row| row.get(0),
        )
    }
    pub fn profiles(&self) -> Result<Vec<crate::profiles::Profile>> {
        read_list(
            &self.conn,
            "SELECT body FROM profile_revisions ORDER BY rowid",
            [],
        )
    }
    pub fn profile(&self, revision: &str) -> Result<Option<crate::profiles::Profile>> {
        read_one(
            &self.conn,
            "SELECT body FROM profile_revisions WHERE revision=?",
            revision,
        )
    }
    pub fn save_profile(&self, profile: &crate::profiles::Profile) -> Result<bool> {
        Ok(self.conn.execute(
            "INSERT INTO profile_revisions(revision,body) VALUES(?,?) ON CONFLICT(revision) DO NOTHING",
            params![profile.revision(), encode(profile)?],
        )? == 1)
    }
    pub fn conversion(&self, id: &str) -> Result<Option<Conversion>> {
        read_one(&self.conn, "SELECT body FROM conversions WHERE id=?", id)
    }
    pub fn create_conversion(
        tx: &Transaction<'_>,
        row: &Conversion,
        job: &Job,
        envelope: &Envelope,
        submission: Option<&Submission<'_>>,
    ) -> Result<()> {
        insert_job(tx, job, envelope)?;
        tx.execute(
            "INSERT INTO conversions(id,state,current_job,body) VALUES (?,?,?,?)",
            params![row.id, row.state.key(), job.id, encode(row)?],
        )?;
        idempotency::record(tx, submission, &row.id)?;
        Ok(())
    }
    pub fn cancel_conversion(&mut self, id: &str) -> Result<Option<Conversion>> {
        let Some(mut row) = self.conversion(id)? else {
            return Ok(None);
        };
        if row.state.terminal() || row.cancel_requested {
            return Ok(Some(row));
        }
        let mut job = self
            .job(row.current_job())?
            .ok_or("conversion job is missing")?;
        let tx = self.conn.transaction()?;
        row.cancel_requested = true;
        row.updated_at = now();
        if request_cancel(&mut job) {
            update_job(&tx, &mut job, None)?;
        }
        if job.state.terminal() {
            row.finish(State::Cancelled, None);
        }
        save_conversion(&tx, &row)?;
        tx.commit()?;
        self.notify_job_change();
        Ok(Some(row))
    }
    pub fn advance_conversions(&mut self) -> Result<()> {
        let pending: Vec<Conversion> = read_list(&self.conn,
            "SELECT c.body FROM conversions c JOIN jobs j ON j.id=c.current_job
             WHERE c.state='running' AND j.state IN ('succeeded','failed','cancelled') ORDER BY c.rowid", [])?;
        let advanced = !pending.is_empty();
        for row in pending {
            let id = row.id.clone();
            if let Err(error) = self.advance_conversion(row) {
                if store_fatal(&*error) {
                    return Err(error);
                }
                let mut row: Conversion =
                    read_one(&self.conn, "SELECT body FROM conversions WHERE id=?", &id)?
                        .ok_or("conversion disappeared")?;
                row.finish(State::Failed, Some(error.to_string()));
                let tx = self.conn.transaction()?;
                save_conversion(&tx, &row)?;
                tx.commit()?;
            }
        }
        if advanced {
            self.notify_job_change();
        }
        Ok(())
    }
    /// Build the stage of a failed conversion again from its finished
    /// producers, when a restart left only that stage unstarted.
    pub(crate) fn resume_conversion(
        &mut self,
        id: &str,
        editor: Option<uuid::Uuid>,
    ) -> Result<std::result::Result<bool, String>> {
        const STAGES: [&str; 5] = [
            "inspect",
            "plan",
            "convert",
            "verify",
            brewery_worker::gguf_quality::STAGE,
        ];
        let Some(mut row) = self.conversion(id)? else {
            return Ok(Ok(false));
        };
        let Some(lost) = self.job(row.current_job())? else {
            return Ok(Ok(false));
        };
        let previous = STAGES
            .iter()
            .position(|stage| *stage == row.stage)
            .and_then(|at| {
                STAGES[..at]
                    .iter()
                    .rev()
                    .find_map(|stage| row.job_ids.get(*stage))
            });
        let Some(previous) = previous.cloned() else {
            return Ok(Ok(false));
        };
        if row.indexed_editor.is_none()
            || row.state != State::Failed
            || lost.cancel_requested
            || lost.error.as_deref() != Some(crate::dispatch::NEVER_RAN)
        {
            return Ok(Ok(false));
        }
        // The revision can have changed since the stage before this one.
        let source = row.input_ids.first().ok_or("conversion has no source")?;
        let pin = self.envelope(&lost.id)?.scratch_pins.into_values().next();
        match crate::scratch::indexed::gguf_source(self, source, &pin.unwrap_or_default()) {
            Err(error) => return Ok(Err(error.1)),
            Ok((_, made)) if row.indexed_editor != Some(made) || editor != Some(made) => {
                return Ok(Err("the remote editor of the revision changed".into()));
            }
            Ok(_) => {}
        }
        let producer = self
            .job(&previous)?
            .ok_or("conversion producer is missing")?;
        row.reopen_quality();
        let Ok(Some((next, envelope, None))) = self.next_conversion(&row, &producer)? else {
            return Ok(Ok(false));
        };
        row.resume(&next);
        let tx = self.conn.transaction()?;
        insert_job(&tx, &next, &envelope)?;
        save_conversion(&tx, &row)?;
        tx.commit()?;
        self.notify_job_change();
        Ok(Ok(true))
    }
    fn advance_conversion(&mut self, mut row: Conversion) -> Result<()> {
        let job = self
            .job(row.current_job())?
            .ok_or("conversion job is missing")?;
        let child_cancelled = job.cancel_requested || job.state == State::Cancelled;
        let next = if row.cancel_requested || child_cancelled {
            row.cancel_requested = true;
            row.finish(State::Cancelled, None);
            None
        } else if job.state == State::Failed {
            row.finish(
                State::Failed,
                job.error
                    .or_else(|| Some(format!("{} job failed", row.stage))),
            );
            None
        } else {
            match self.next_conversion(&row, &job)? {
                Ok(Some(next)) => Some(next),
                Ok(None) => {
                    row.finish(State::Succeeded, None);
                    None
                }
                Err(error) => {
                    row.finish(State::Failed, Some(error));
                    None
                }
            }
        };
        let verified_output = if row.state == State::Succeeded && row.indexed_editor.is_none() {
            let new_model = row.format == crate::gguf::Format::Gguf
                || row.format == crate::gguf::Format::Strata
                || row.native_layer_recipe();
            let model = if new_model {
                self.envelope(&job.id)?.inputs.into_iter().nth(1)
            } else if let Some(id) = &row.artifact_model_id {
                self.model(id)?
            } else {
                None
            };
            if let Some(mut model) = model {
                let producer = &row.job_ids["convert"];
                let result = self
                    .job_result(producer)?
                    .ok_or("conversion receipt missing")?;
                model.job_id = Some(producer.clone());
                model.attest_output(&result["artifact"]);
                if row.format == crate::gguf::Format::Gguf {
                    model.quality_status = row
                        .quality_status
                        .or(Some(conversion::QualityStatus::NotChecked));
                    model.quality_reason = row.quality_reason.clone().or_else(|| {
                        row.quality_status.is_none().then(|| {
                            "Quality not checked: this workflow predates the runtime gate.".into()
                        })
                    });
                }
                Some((model, new_model))
            } else if new_model {
                return Err("verified conversion output missing".into());
            } else {
                None
            }
        } else {
            None
        };
        let tx = self.conn.transaction()?;
        if let Some((model, new_model)) = verified_output {
            if new_model {
                tx.execute(
                    "INSERT INTO models(id,body) VALUES (?,?)",
                    params![model.id, encode(&model)?],
                )?;
                row.artifact_model_id = Some(model.id);
            } else {
                tx.execute(
                    "UPDATE models SET body=? WHERE id=?",
                    params![encode(&model)?, model.id],
                )?;
            }
        }
        if let Some((next, envelope, artifact)) = next {
            if let Some(mut model) = artifact {
                model.job_id = Some(job.id.clone());
                tx.execute(
                    "INSERT INTO models(id,body) VALUES (?,?)",
                    params![model.id, encode(&model)?],
                )?;
                row.artifact_model_id = Some(model.id);
            }
            insert_job(&tx, &next, &envelope)?;
            row.next(&next);
        }
        save_conversion(&tx, &row)?;
        tx.commit()?;
        Ok(())
    }
    fn next_conversion(
        &self,
        row: &Conversion,
        job: &Job,
    ) -> Result<std::result::Result<Option<NextConversion>, String>> {
        let result = self.job_result(&job.id)?.unwrap_or(Value::Null);
        if row.native_layer_recipe() {
            return self.next_hgn_recipe(row, job, &result);
        }
        if row.format == crate::gguf::Format::Gguf {
            return self.next_gguf(row, job, &result);
        }
        if row.format == crate::gguf::Format::Strata {
            return self.next_strata(row, job, &result);
        }
        if let Some(revision) = &job.profile_revision
            && (result["custom_profile"]["revision"].as_str() != Some(revision)
                || result["custom_profile"]["release_qualified"].as_bool() != Some(false))
        {
            return Ok(Err(
                "worker did not attest the saved custom profile revision".into(),
            ));
        }
        if job.kind == "verify" {
            let output = self
                .job_result(&row.job_ids["convert"])?
                .unwrap_or(Value::Null);
            return Ok(conversion::verification(&result, &output, &row.host).map(|_| None));
        }
        let inspect = self.envelope(&row.job_ids["inspect"])?;
        let inputs = inspect.inputs;
        let inspected = if job.kind == "inspect" {
            None
        } else {
            Some(
                self.job_result(&row.job_ids["inspect"])?
                    .unwrap_or(Value::Null),
            )
        };
        Ok((|| {
            if let Some(inspected) = inspected.as_ref() {
                conversion::same_component_source(inspected, &result)?;
            }
            let (next, artifact) = match job.kind.as_str() {
                "inspect" => {
                    conversion::preflight(&result, "inspect")?;
                    ("plan", None)
                }
                "plan" => {
                    conversion::preflight(&result, "plan")?;
                    ("convert", None)
                }
                "convert" => ("verify", Some(conversion::artifact(&result, job)?)),
                _ => return Err("unexpected workflow stage".into()),
            };
            let (next, envelope) = row.build(
                next,
                inputs,
                artifact.clone(),
                inspect.options.get("profile_recipe"),
            )?;
            Ok(Some((next, envelope, artifact)))
        })())
    }

    fn next_strata(
        &self,
        row: &Conversion,
        job: &Job,
        result: &Value,
    ) -> Result<std::result::Result<Option<NextConversion>, String>> {
        if job.kind == "verify" {
            let convert = row
                .job_ids
                .get("convert")
                .map(|id| self.job_result(id))
                .transpose()?
                .flatten()
                .unwrap_or(Value::Null);
            let inspected = self
                .job_result(&row.job_ids["inspect"])?
                .unwrap_or(Value::Null);
            return Ok(conversion::same_strata_source(&inspected, result)
                .and_then(|()| conversion::strata_verification(result, &convert, &row.host))
                .map(|_| None));
        }
        let inspect = self.envelope(&row.job_ids["inspect"])?;
        let inputs = inspect.inputs;
        let inspected = self
            .job_result(&row.job_ids["inspect"])?
            .unwrap_or(Value::Null);
        Ok((|| {
            if job.kind != "inspect" {
                conversion::same_strata_source(&inspected, result)?;
                conversion::same_strata_writer(&inspected, result)?;
            }
            let (stage, artifact) = match job.kind.as_str() {
                "inspect" => {
                    conversion::preflight(result, "inspect")?;
                    ("plan", None)
                }
                "plan" => {
                    conversion::preflight(result, "plan")?;
                    ("convert", None)
                }
                "convert" => ("verify", Some(conversion::strata_artifact(result, job)?)),
                _ => return Err("unexpected STRATA workflow stage".into()),
            };
            // Like the GGUF artifact, the pack is registered only after
            // verification passes; the verify stage receives it as input.
            let (next, envelope) = row.build(stage, inputs, artifact, None)?;
            Ok(Some((next, envelope, None)))
        })())
    }

    fn next_hgn_recipe(
        &self,
        row: &Conversion,
        job: &Job,
        result: &Value,
    ) -> Result<std::result::Result<Option<NextConversion>, String>> {
        use sha2::{Digest, Sha256};
        let inspect_id = &row.job_ids["inspect"];
        let inspect = self.envelope(inspect_id)?;
        let inspected = self.job_result(inspect_id)?.unwrap_or(Value::Null);
        let convert = row
            .job_ids
            .get("convert")
            .map(|id| self.job_result(id))
            .transpose()?
            .flatten();
        let current = self.envelope(&job.id)?;
        Ok((|| {
            let plan = &result["layer_recipe_plan"];
            let receipt = &result["layer_recipe_receipt"];
            let expected_sha = format!(
                "{:x}",
                Sha256::digest(serde_json::to_vec(plan).map_err(|_| "invalid native HGN plan")?)
            );
            let policy = inspect.options.get("layer_recipe").unwrap_or(&Value::Null);
            let inputs = result["inputs"]
                .as_array()
                .ok_or("missing native HGN input receipts")?;
            if result["kind"] != job.kind
                || result["host"] != job.host
                || result["output_format"] != "hgn"
                || result["report"]["passed"] != true
                || result["runtime_load_verified"] != false
                || result["release_qualified"] != false
                || inputs.len() != current.inputs.len()
                || inputs
                    .iter()
                    .zip(&current.inputs)
                    .any(|(actual, expected)| {
                        actual["id"] != expected.id
                            || actual["path"] != expected.path
                            || actual["host"] != expected.host
                            || actual["kind"] != expected.kind
                            || actual["source_host"] != expected.host
                    })
                || inputs[0]["sha256"] != policy["source_sha256"]
                || plan["recipe"] != *policy
                || plan["source_bundle_sha256"] != result["source_sha256"]
                || result["layer_plan_sha256"] != expected_sha
                || ![
                    "helper_sha256",
                    "exporter_sha256",
                    "python_sha256",
                    "safetensors_reader_sha256",
                    "source_bundle_sha256",
                ]
                .iter()
                .all(|key| plan[key].as_str().is_some_and(brewery_worker::is_digest))
                || !plan["compiled"]["tensors"]
                    .as_array()
                    .is_some_and(|t| !t.is_empty())
                || plan["calibration"] != "none"
            {
                return Err("worker did not attest the source-bound native HGN layer plan".into());
            }
            if job.id != *inspect_id
                && (inspected["layer_recipe_plan"] != *plan
                    || inspected["layer_plan_sha256"] != expected_sha)
            {
                return Err("native HGN layer plan changed after inspection".into());
            }
            if matches!(job.kind.as_str(), "convert" | "verify")
                && (result["structural_reader_verified"] != true
                    || receipt["structural_reader_verified"] != true
                    || receipt["runtime_load_verified"] != false
                    || receipt["format"] != "native_hgn_v2"
                    || receipt["source_sha256"] != policy["source_sha256"]
                    || receipt["trellis"] != plan["compiled"]["trellis"])
            {
                return Err("native HGN structural reader attestation missing".into());
            }
            let (stage, output) = match job.kind.as_str() {
                "inspect" | "plan" => {
                    if result["report"]["disk"]["fits"] != true {
                        return Err("native HGN layer recipe does not fit on disk".into());
                    }
                    (
                        if job.kind == "inspect" {
                            "plan"
                        } else {
                            "convert"
                        },
                        None,
                    )
                }
                "convert" => {
                    let a = &result["artifact"];
                    let path = a["path"].as_str().unwrap_or_default();
                    if a["kind"] != hgn_recipe::ARCHIVE
                        || !path.starts_with('/')
                        || !path.ends_with(&format!("/jobs/{}/work/{}", job.id, hgn_recipe::OUTPUT))
                        || path.contains('\\')
                        || path[1..].split('/').any(|s| matches!(s, "" | "." | ".."))
                        || !a["sha256"].as_str().is_some_and(brewery_worker::is_digest)
                        || !a["bytes"].as_u64().is_some_and(|n| n > 0)
                    {
                        return Err("worker did not return a valid native HGN archive".into());
                    }
                    (
                        "verify",
                        Some(
                            NewModel {
                                name: Some(format!("Structural HGN archive ({})", job.id)),
                                host: job.host.clone(),
                                kind: hgn_recipe::ARCHIVE.into(),
                                path: path.into(),
                            }
                            .validate()?,
                        ),
                    )
                }
                "verify" => {
                    let published = convert
                        .as_ref()
                        .ok_or("missing native HGN producer result")?;
                    let artifact = &published["artifact"];
                    let verdict = &result["file_verification"];
                    if verdict["status"] != "passed"
                        || verdict["scope"] != "structure_only"
                        || verdict["archive_sha256"] != artifact["sha256"]
                        || verdict["model_sha256"] != receipt["model"]["sha256"]
                        || receipt != &published["layer_recipe_receipt"]
                        || ["kind", "path", "sha256", "bytes", "files"]
                            .iter()
                            .any(|key| inputs[1][key] != artifact[key])
                    {
                        return Err("independent native HGN verification did not attest the producer archive".into());
                    }
                    return Ok(None);
                }
                _ => return Err("unexpected native HGN recipe stage".into()),
            };
            let (next, envelope) = row.build(
                stage,
                inspect.inputs,
                output,
                Some(&result["layer_plan_sha256"]),
            )?;
            Ok(Some((next, envelope, None)))
        })())
    }
    fn next_gguf(
        &self,
        row: &Conversion,
        job: &Job,
        result: &Value,
    ) -> Result<std::result::Result<Option<NextConversion>, String>> {
        if job.kind == brewery_worker::gguf_quality::STAGE {
            let gate = self.envelope(&job.id)?.options;
            return Ok(crate::gguf::runtime_verification(job, &gate, result).map(|_| None));
        }
        let inspect_id = &row.job_ids["inspect"];
        let inspect = self.envelope(inspect_id)?;
        let inspected = if job.id == *inspect_id {
            None
        } else {
            self.job_result(inspect_id)?
        };
        let published = if job.kind == "verify" {
            self.job_result(&row.job_ids["convert"])?
        } else {
            None
        };
        let after_verify = || -> Result<std::result::Result<Option<NextConversion>, String>> {
            let inputs = self.envelope(&job.id)?;
            Ok((|| {
                crate::gguf::verification(
                    result,
                    published.as_ref().ok_or("prior GGUF artifact missing")?,
                    &row.host,
                )?;
                if row.quality_status != Some(conversion::QualityStatus::Pending) {
                    return Ok(None);
                }
                let options = serde_json::to_value(row.runtime_gate(result))
                    .map_err(|_| "invalid GGUF runtime gate")?;
                brewery_worker::gguf_quality::Gate::parse(&options).map_err(|e| e.to_string())?;
                let (mut child, mut envelope) = crate::domain::NewJob {
                    kind: "verify".into(),
                    host: Some(row.host.clone()),
                    input_ids: job.input_ids.clone(),
                    options: Default::default(),
                    prompt: None,
                    prompt_id: None,
                }
                .build_for(
                    row.host.clone(),
                    inputs.inputs,
                    None,
                    crate::gguf::Format::Gguf,
                )?;
                child.kind = brewery_worker::gguf_quality::STAGE.into();
                child.remote_editor = row.indexed_editor;
                child.profile_revision.clone_from(&job.profile_revision);
                child.options = options.as_object().unwrap().clone();
                envelope.kind.clone_from(&child.kind);
                envelope.options.clone_from(&child.options);
                envelope.scratch_pins = inputs.scratch_pins;
                Ok(Some((child, envelope, None)))
            })())
        };
        let runtime = (job.kind == "verify").then(after_verify).transpose()?;
        if let Some(policy) = inspect.options.get("layer_recipe") {
            return Ok((|| {
                crate::gguf::layer_receipt(job, result, policy)?;
                if let Some(inspected) = &inspected {
                    conversion::same_component_source(inspected, result)?;
                    if inspected["layer_plan_sha256"] != result["layer_plan_sha256"]
                        || inspected["layer_recipe_plan"] != result["layer_recipe_plan"]
                    {
                        return Err("GGUF layer recipe plan changed after inspection".into());
                    }
                } else if job.id != *inspect_id {
                    return Err("prior GGUF layer recipe inspection missing".into());
                }
                let (stage, artifact) = match job.kind.as_str() {
                    "inspect" => {
                        conversion::preflight(result, "inspect")?;
                        ("plan", None)
                    }
                    "plan" => {
                        conversion::preflight(result, "plan")?;
                        ("convert", None)
                    }
                    "convert" => ("verify", Some(crate::gguf::artifact(job, result)?)),
                    "verify" => return runtime.expect("GGUF verify result"),
                    _ => return Err("unexpected GGUF layer recipe stage".into()),
                };
                let (next, envelope) = row.build(
                    stage,
                    inspect.inputs.clone(),
                    artifact,
                    Some(&result["layer_plan_sha256"]),
                )?;
                Ok(Some((next, envelope, None)))
            })());
        }
        let profile = job
            .profile_revision
            .as_deref()
            .map(|id| self.profile(id))
            .transpose()?
            .flatten();
        Ok((|| {
            if job.profile_revision.is_some() && profile.is_none() {
                return Err("saved GGUF profile missing".into());
            }
            let selection = row.gguf_selection(&inspect, profile.as_ref())?;
            selection.receipt(job, result)?;
            let qwen4 =
                result["report"]["hf_export"]["architecture"] == "Qwen4MoeForConditionalGeneration";
            if qwen4 && job.profile_revision.is_some() {
                return Err("Qwen4 MoE GGUF does not accept saved profiles".into());
            }
            if row.indexed_editor.is_some() {
                let source = &inspect.inputs[0];
                if !qwen4
                    || result["inputs"][0]["id"] != source.id
                    || result["inputs"][0]["sha256"].as_str()
                        != inspect.scratch_pins.get(&source.path).map(String::as_str)
                {
                    return Err(
                        "GGUF stage did not attest the pinned indexed scratch revision".into(),
                    );
                }
            }
            let component = inspect.options.get("component");
            if component.is_some_and(|c| c == "mmproj")
                && (result["backend_receipt"]["requested_options"]["component"] != "mmproj"
                    || result["report"]["hf_export"]["architecture"]
                        != "Qwen4MoeForConditionalGeneration")
            {
                return Err("worker did not attest the requested Qwen4 vision projector".into());
            }
            if job.id != *inspect_id {
                let inspected = inspected.as_ref().unwrap_or(&Value::Null);
                conversion::same_component_source(inspected, result)?;
                if selection.encoder_family.is_some()
                    && inspected["backend_receipt"]["executable_sha256"]
                        != result["backend_receipt"]["executable_sha256"]
                {
                    return Err("ROCmFPX executable changed after inspection".into());
                }
                if inspected["report"]["hf_export"]["architecture"]
                    == "Qwen4MoeForConditionalGeneration"
                    && inspected["backend_receipt"] != result["backend_receipt"]
                {
                    return Err("Qwen4 converter or quantizer changed after inspection".into());
                }
            }
            let (stage, artifact) = match job.kind.as_str() {
                "inspect" => {
                    conversion::preflight(result, "inspect")?;
                    ("plan", None)
                }
                "plan" => {
                    conversion::preflight(result, "plan")?;
                    ("convert", None)
                }
                "convert" => ("verify", Some(crate::gguf::artifact(job, result)?)),
                "verify" => return runtime.expect("GGUF verify result"),
                _ => return Err("unexpected GGUF stage".into()),
            };
            let recipe = serde_json::to_value(selection).map_err(|_| "invalid GGUF policy")?;
            let (next, envelope) = row.build(stage, inspect.inputs, artifact, Some(&recipe))?;
            // The private dispatcher can use the successful producer's output
            // before it is registered; only all required checks publish it.
            Ok(Some((next, envelope, None)))
        })())
    }

    /// A measurement job alone is not a publication check. Only a completed
    /// conversion's mandatory runtime stage may authorize its exact output.
    pub(crate) fn gguf_runtime_evidence(
        &self,
        producer_job_id: &str,
        output_model_id: &str,
        sha256: &str,
    ) -> Result<Option<Value>> {
        if !brewery_worker::is_digest(sha256) {
            return Ok(None);
        }
        let result: Option<String> = self
            .conn
            .query_row(
                "SELECT j.result FROM conversions c JOIN jobs j ON c.current_job=j.id
             WHERE c.state='succeeded' AND j.state='succeeded'
             AND json_extract(c.body,'$.quality_status')='passed'
             AND json_extract(c.body,'$.stage')='runtime'
             AND json_extract(c.body,'$.job_ids.runtime')=j.id
             AND json_extract(j.body,'$.cancel_requested')=0
             AND json_extract(c.body,'$.job_ids.convert')=?1
             AND ((json_extract(c.body,'$.indexed_editor') IS NULL
                 AND json_extract(c.body,'$.artifact_model_id')=?2)
               OR (json_extract(c.body,'$.indexed_editor') IS NOT NULL
                 AND json_extract(j.envelope,'$.inputs[1].id')=?2))
             AND json_extract(j.result,'$.candidate_sha256')=?3
             AND json_extract(j.result,'$.passed')=1
             AND json_extract(j.result,'$.reference_receipt.status')='approved'
             AND json_extract(j.result,'$.scored_tokens')>=100
             ORDER BY j.seq DESC LIMIT 1",
                params![producer_job_id, output_model_id, sha256],
                |row| row.get(0),
            )
            .optional()?;
        result
            .map(|raw| {
                let mut report: Value = serde_json::from_str(&raw)?;
                if let Some(reference) = report
                    .get_mut("reference_receipt")
                    .and_then(Value::as_object_mut)
                {
                    reference.retain(|key, _| {
                        matches!(
                            key.as_str(),
                            "status"
                                | "basis"
                                | "sha256"
                                | "ppl"
                                | "max_ppl"
                                | "ctx"
                                | "chunks"
                                | "scored_tokens"
                                | "corpus_sha256"
                                | "llama_cpp_revision"
                                | "executable_sha256"
                        )
                    });
                }
                Ok(Value::Object(
                    [
                        "candidate_sha256",
                        "reference_sha256",
                        "reference_receipt",
                        "corpus_sha256",
                        "ctx",
                        "chunks",
                        "scored_tokens",
                        "candidate_context",
                        "reference_context",
                        "candidate_ppl",
                        "reference_ppl",
                        "ppl_ratio",
                        "max_ratio",
                        "llama_cpp_revision",
                        "executable_sha256",
                        "release_qualified",
                    ]
                    .into_iter()
                    .map(|key| (key.into(), report[key].clone()))
                    .collect(),
                ))
            })
            .transpose()
    }
    pub fn job_result(&self, id: &str) -> Result<Option<Value>> {
        read_one(
            &self.conn,
            "SELECT result FROM jobs WHERE id=? AND result IS NOT NULL",
            id,
        )
    }
    pub fn job(&self, id: &str) -> Result<Option<Job>> {
        read_one(&self.conn, "SELECT body FROM jobs WHERE id = ?", id)
    }
    pub(crate) fn record_import(
        &self,
        job: &Job,
        envelope: &Envelope,
        result: &Value,
    ) -> Result<()> {
        let tx = self.submission_transaction()?;
        // An import is complete as soon as the store accepts it.
        let mut body = serde_json::to_value(job)?;
        body["finished_at"] = json!(job.created_at);
        tx.execute(
            "INSERT INTO jobs(id,state,body,envelope,result) VALUES (?,?,?,?,?)",
            params![
                job.id,
                job.state.key(),
                encode(&body)?,
                encode(envelope)?,
                encode(result)?
            ],
        )?;
        event(&tx, job)?;
        tx.commit()?;
        Ok(())
    }

    pub(crate) fn direction_summaries(&self) -> Result<Vec<Value>> {
        read_list(
            &self.conn,
            &format!(
                "SELECT json_object('id', id, 'version', json_extract(result,'$.schema_version'),
                     'origin', coalesce(json_extract(result,'$.origin'),'fitted'),
                     'model_id', json_extract(result,'$.model_id'),
                     'model_sha256', json_extract(result,'$.model_sha256'),
                     'created_at_ms', json_extract(body,'$.created_at'))
                 FROM jobs WHERE +state='succeeded' AND result IS NOT NULL AND
                     {} IN (?1, ?2) ORDER BY seq DESC LIMIT 200",
                history::JOB_KIND
            ),
            params![
                brewery_worker::behavior_direction::JOB,
                crate::directions::import::JOB
            ],
        )
    }

    pub(crate) fn append_direction_annotation(
        &self,
        id: &str,
        version: u32,
        entry: &Value,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT INTO direction_annotations(job_id,version,body) VALUES (?,?,?)",
            params![id, version, encode(entry)?],
        )?;
        Ok(())
    }

    pub(crate) fn direction_annotations(&self, id: &str, version: u32) -> Result<Vec<Value>> {
        read_list(
            &self.conn,
            "SELECT body FROM direction_annotations WHERE job_id=? AND version=? ORDER BY seq",
            params![id, version],
        )
    }
    pub fn detail(&self, id: &str) -> Result<Option<Value>> {
        let Some(mut data): Option<Value> = read_one(
            &self.conn,
            "SELECT json_set(body, '$.prompt_text',
                             CASE WHEN json_type(envelope, '$.prompt') = 'text'
                                  THEN json_extract(envelope, '$.prompt') END)
             FROM jobs WHERE id = ?",
            id,
        )?
        else {
            return Ok(None);
        };
        if let Some(result) = read_one::<Value>(
            &self.conn,
            "SELECT result FROM jobs WHERE id = ? AND result IS NOT NULL",
            id,
        )? {
            data["result"] = result;
        }
        data["events"] = json!(read_list::<Event>(
            &self.conn,
            "SELECT body FROM events WHERE job_id = ? ORDER BY seq",
            [id]
        )?);
        Ok(Some(data))
    }
    /// Keep the settings that a job was allocated with, or none.
    pub(crate) fn save_job_settings(
        &self,
        id: &str,
        settings: Option<&brewery_worker::worker_settings::Settings>,
    ) -> Result<()> {
        match settings {
            Some(settings) => self.conn.execute(
                "INSERT INTO job_settings(job_id,body) VALUES(?,?)
                 ON CONFLICT(job_id) DO UPDATE SET body=excluded.body",
                params![id, encode(settings)?],
            )?,
            None => self
                .conn
                .execute("DELETE FROM job_settings WHERE job_id=?", [id])?,
        };
        Ok(())
    }

    pub(crate) fn job_settings(
        &self,
        id: &str,
    ) -> Result<Option<brewery_worker::worker_settings::Settings>> {
        read_one(
            &self.conn,
            "SELECT body FROM job_settings WHERE job_id = ?",
            id,
        )
    }

    pub fn envelope(&self, id: &str) -> Result<Envelope> {
        Ok(
            read_one(&self.conn, "SELECT envelope FROM jobs WHERE id = ?", id)?
                .ok_or("job envelope missing")?,
        )
    }
    pub fn by_state(&self, state: State) -> Result<Vec<Job>> {
        read_list(
            &self.conn,
            "SELECT body FROM jobs WHERE state = ? ORDER BY seq",
            [state.key()],
        )
    }
    pub fn host_has_jobs(&self, host: &str) -> rusqlite::Result<bool> {
        self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM jobs WHERE state IN ('queued','running')
             AND (json_extract(body,'$.host') = ? OR json_extract(body,'$.host') = 'auto'))",
            [host],
            |row| row.get(0),
        )
    }
    pub fn ssh_host_in_use(&self, host: &str) -> rusqlite::Result<bool> {
        self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM jobs j WHERE
              (j.state IN ('queued','running') OR EXISTS(
                 SELECT 1 FROM conversions c WHERE c.current_job=j.id AND c.state IN ('queued','running')
              )) AND (json_extract(j.body,'$.host') IN (?1,'auto')
                OR EXISTS(SELECT 1 FROM json_each(j.envelope,'$.inputs')
                   WHERE json_extract(value,'$.host')=?1)))",
            [host],
            |row| row.get(0),
        )
    }

    pub fn host_has_history(&self, host: &str) -> rusqlite::Result<bool> {
        self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM models WHERE lower(json_extract(body,'$.host'))=lower(?1))
                 OR EXISTS(SELECT 1 FROM jobs WHERE lower(json_extract(body,'$.host'))=lower(?1)
                     OR EXISTS(SELECT 1 FROM json_each(jobs.envelope,'$.inputs')
                         WHERE lower(json_extract(value,'$.host'))=lower(?1)))",
            [host],
            |row| row.get(0),
        )
    }
    pub fn cancel(&mut self, id: &str) -> Result<Option<Job>> {
        let Some(mut job) = self.job(id)? else {
            return Ok(None);
        };
        if request_cancel(&mut job) {
            self.update(&mut job, None)?;
        }
        Ok(Some(job))
    }
    /// Write one progress sample for each job in one transaction, so that many
    /// running jobs cost one fsync.
    pub fn sample_all(&self, samples: crate::dispatch::Batch) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        let mut changed = false;
        for (id, (progress, detail)) in samples {
            changed |= self.sample_progress_inner(&id, progress.as_deref(), detail)?;
        }
        tx.commit()?;
        if changed {
            self.notify_feed();
        }
        Ok(())
    }

    pub fn sample_progress(
        &self,
        id: &str,
        progress: Option<&str>,
        detail: Option<crate::domain::ProgressDetail>,
    ) -> Result<()> {
        if self.sample_progress_inner(id, progress, detail)? {
            self.notify_feed();
        }
        Ok(())
    }

    fn sample_progress_inner(
        &self,
        id: &str,
        progress: Option<&str>,
        detail: Option<crate::domain::ProgressDetail>,
    ) -> Result<bool> {
        let Some(mut job) = self.job(id)? else {
            return Ok(false);
        };
        if job.state != State::Running || job.cancel_requested {
            return Ok(false);
        }
        let detail_changed = match (&job.progress_detail, &detail) {
            (Some(old), Some(new)) => !old.same_measurement(new),
            (None, None) => false,
            _ => true,
        };
        if !detail_changed
            && progress.is_none_or(|text| text == job.progress && job.error.is_none())
        {
            return Ok(false);
        }
        if let Some(text) = progress {
            job.progress = text.into();
            job.error = None;
        }
        if detail_changed {
            job.progress_detail = detail;
        }
        job.updated_at = now();
        // Keep only the latest sample; append-only history is for lifecycle
        // events, not every byte counter update during a long transfer.
        let updated = self.conn.execute(
            "UPDATE jobs SET body=? WHERE id=? AND state='running'",
            params![encode(&job)?, id],
        )?;
        Ok(updated > 0)
    }
    pub fn update(&mut self, job: &mut Job, result: Option<Value>) -> Result<()> {
        self.update_prepared(job, result, None)
    }

    /// `update` with the file work of a scratch job already done.
    pub(crate) fn update_prepared(
        &mut self,
        job: &mut Job,
        mut result: Option<Value>,
        prepared: Option<crate::scratch::Prepared>,
    ) -> Result<()> {
        // One transaction: no reader can see a terminal success without its immutable result.
        if job.state == State::Succeeded
            && matches!(
                job.kind.as_str(),
                brewery_worker::qwen4_direction::SCREEN | brewery_worker::behavior_direction::JOB
            )
        {
            let saved = self.envelope(&job.id)?;
            if let [input] = saved.inputs.as_slice()
                && brewery_worker::qwen4_direction::job(&job.kind, &input.kind)
            {
                let options = Value::Object(saved.options);
                let receipt = result.as_ref().unwrap_or(&Value::Null);
                let verified = if job.kind == brewery_worker::qwen4_direction::SCREEN {
                    brewery_worker::qwen4_direction::Screen::parse(&options)
                        .and_then(|request| request.verify(receipt, &input.id))
                } else {
                    brewery_worker::behavior_direction::Request::parse(&options).and_then(
                        |request| {
                            request.verify_result(
                                receipt,
                                &input.id,
                                &request.model_sha256,
                                &input.kind,
                            )
                        },
                    )
                };
                if job.cancel_requested || verified.is_err() {
                    job.state = if job.cancel_requested {
                        State::Cancelled
                    } else {
                        State::Failed
                    };
                    job.progress = "Qwen4 direction result not retained".into();
                    job.error = verified.err().map(|err| err.to_string());
                    job.has_result = false;
                    result = None;
                }
            }
        }
        if job.kind == brewery_worker::hf_download::PUBLISH && job.state == State::Succeeded {
            crate::hf_publish::settle(job, &self.envelope(&job.id)?, &mut result);
        }
        let mut scratch = None;
        let mut lora_export: Option<(crate::scratch::lora::LoraExport, String)> = None;
        let mut scratch_guard = None;
        let heretic_output = brewery_worker::heretic::job(&job.kind)
            .then(|| {
                let result = result.as_ref().unwrap_or(&Value::Null);
                crate::scratch::heretic::run_directory(self, job, result)
            })
            .flatten();
        if job.scratch_job && job.state == State::Succeeded {
            use crate::scratch::Work;
            let (mut locate, mut heretic, mut gguf, mut broken) = (None, None, None, None);
            match prepared {
                Some(Ok(Work::Locate(built))) => locate = Some(built),
                Some(Ok(Work::Heretic(built))) => heretic = Some(built),
                Some(Ok(Work::Gguf(file))) => gguf = Some(file),
                Some(Err(error)) => broken = Some(error),
                None => {}
            }
            let verified = if job.cancel_requested {
                job.state = State::Cancelled;
                job.progress = "Scratch job cancelled".into();
                Err("cancelled".into())
            } else if let Some(error) = broken {
                Err(error)
            } else if job.kind == brewery_worker::hgn_edit::JOB {
                crate::scratch::hgn_edit::finish(self, job, result.as_ref().unwrap_or(&Value::Null))
                    .map(Some)
            } else if job.kind == brewery_worker::hgn_checks::JOB {
                crate::scratch::hgn_checks::finish(
                    self,
                    job,
                    result.as_ref().unwrap_or(&Value::Null),
                )
                .map(Some)
            } else if job.kind == brewery_worker::weight_source::scratch::indexed::JOB {
                crate::scratch::indexed::finish(self, job, result.as_ref().unwrap_or(&Value::Null))
                    .map(Some)
            } else if job.kind == brewery_worker::contrastive_lora::JOB {
                crate::scratch::contrastive_lora::finish(
                    self,
                    job,
                    result.as_ref().unwrap_or(&Value::Null),
                )
                .map(Some)
            } else if job.kind == brewery_worker::weight_source::scratch::lora::JOB {
                match crate::scratch::lora::finish(
                    self,
                    job,
                    result.as_ref().unwrap_or(&Value::Null),
                ) {
                    Ok((export, dir, safe_result)) => {
                        lora_export = Some((export, dir));
                        result = Some(safe_result);
                        Ok(None)
                    }
                    Err(error) => Err(error),
                }
            } else if job.kind == brewery_worker::locate_edit::JOB {
                crate::scratch::locate::finish(
                    self,
                    job,
                    result.as_ref().unwrap_or(&Value::Null),
                    locate,
                )
                .map(|(revision, safe_result, guard)| {
                    scratch_guard = Some(guard);
                    Some((revision, safe_result))
                })
            } else if brewery_worker::heretic::job(&job.kind) {
                crate::scratch::heretic::finish(
                    self,
                    job,
                    result.as_ref().unwrap_or(&Value::Null),
                    heretic,
                )
                .map(|(revision, safe_result, guard)| {
                    scratch_guard = Some(guard);
                    Some((revision, safe_result))
                })
            } else {
                crate::scratch::jobs::finish(
                    self,
                    job,
                    result.as_ref().unwrap_or(&Value::Null),
                    gguf,
                )
            };
            match verified {
                Ok(Some((revision, safe_result))) => {
                    scratch = Some(revision);
                    result = Some(safe_result);
                }
                Ok(None) => {}
                Err(error) => {
                    if job.state != State::Cancelled {
                        job.state = State::Failed;
                        job.progress = "Scratch job result was not accepted".into();
                        job.error = Some(error.to_string());
                    }
                    job.has_result = false;
                    result = None;
                }
            }
        }
        if job.scratch_job && matches!(job.state, State::Failed | State::Cancelled) {
            crate::scratch::jobs::clean_failed_conversion(self, job);
        }
        if job.state == State::Succeeded && job.kind == brewery_worker::damage::JOB {
            use brewery_worker::damage;
            let envelope = self.envelope(&job.id)?;
            let check = (|| -> Result<()> {
                let request = damage::Request::parse(&Value::Object(envelope.options))?;
                let [a, b] = envelope.inputs.as_slice() else {
                    return Err("missing damage map inputs".into());
                };
                Ok(damage::check_result(
                    &request,
                    result.as_ref().unwrap_or(&Value::Null),
                    [&a.id, &b.id],
                )?)
            })();
            if let Err(error) = check {
                eprintln!(
                    "Rejected quantization damage artifact for {}: {error}",
                    job.id
                );
                job.state = State::Failed;
                job.progress = "Quantization damage artifact was not accepted".into();
                job.error = Some("Invalid quantization damage artifact".into());
                job.has_result = false;
                result = None;
            }
        }
        if job.state == State::Succeeded && job.kind == brewery_worker::sensitivity::JOB {
            let envelope = self.envelope(&job.id)?;
            match crate::sensitivity::check(job, &envelope, result.take().unwrap_or(Value::Null)) {
                Ok(receipt) => result = Some(serde_json::to_value(receipt)?),
                Err(error) => {
                    eprintln!("Rejected sensitivity artifact for {}: {error}", job.id);
                    job.state = State::Failed;
                    job.progress = "Sensitivity artifact was not accepted".into();
                    job.error = Some("Invalid sensitivity artifact".into());
                    job.has_result = false;
                }
            }
        }
        if job.state == State::Succeeded && job.kind == brewery_worker::circuit::JOB {
            let envelope = self.envelope(&job.id)?;
            match crate::circuit::check(&envelope, result.take().unwrap_or(Value::Null)) {
                Ok(receipt) => result = Some(serde_json::to_value(receipt)?),
                Err(error) => {
                    eprintln!("Rejected circuit artifact for {}: {error}", job.id);
                    job.state = State::Failed;
                    job.progress = "Circuit artifact was not accepted".into();
                    job.error = Some("Invalid circuit artifact".into());
                    job.has_result = false;
                }
            }
        }
        if job.state == State::Succeeded && job.kind == brewery_worker::exl3_layer::JOB {
            let receipt = result.as_ref().unwrap_or(&Value::Null);
            let envelope = self.envelope(&job.id)?;
            let observed = &receipt["inputs"][0];
            let check = brewery_worker::exl3_layer::Spec::parse(&Value::Object(envelope.options))
                .and_then(|spec| spec.check_receipt(&job.host, receipt));
            // cancel_requested is intent, not a worker acknowledgement. If
            // the worker committed success first, keep its verified receipt.
            if check.is_err()
                || !receipt["inputs"]
                    .as_array()
                    .is_some_and(|rows| rows.len() == 1)
                || !matches!(envelope.inputs.as_slice(), [source] if
                    observed["id"] == source.id
                    && observed["path"] == source.path
                    && observed["host"] == source.host
                    && observed["source_host"] == source.host
                    && observed["kind"] == source.kind
                    && receipt["artifact"]["path"] != source.path)
                || observed["sha256"] != receipt["source_sha256"]
            {
                job.state = State::Failed;
                job.progress = "EXL3 layer artifact was not accepted".into();
                job.error = Some("Invalid EXL3 layer receipt".into());
                job.has_result = false;
                result = None;
            }
        }
        if job.state == State::Succeeded
            && let Err(error) =
                crate::weights::check_source_receipt(job, result.as_ref().unwrap_or(&Value::Null))
        {
            job.state = State::Failed;
            job.progress = "Weight source fingerprint check failed".into();
            job.error = Some(error.into());
            job.has_result = false;
            result = None;
        }
        if job.state == State::Succeeded
            && job.kind != "weight_apply"
            && crate::weights::is_kind(&job.kind)
        {
            let receipt = result.as_ref().unwrap_or(&Value::Null);
            let envelope = self.envelope(&job.id)?;
            if let Err(error) = crate::weights::check_packed_receipt(job, &envelope, receipt)
                .and_then(|()| crate::weights::check_safetensors_receipt(job, &envelope, receipt))
            {
                job.state = State::Failed;
                job.progress = "Weight receipt check failed".into();
                job.error = Some(error.into());
                job.has_result = false;
                result = None;
            }
        }
        let artifact = if job.kind == "hf_download" && job.state == State::Succeeded {
            let checked = if job.cancel_requested {
                job.state = State::Cancelled;
                job.progress =
                    "Hugging Face download cancelled; artifact was not registered".into();
                None
            } else {
                match crate::hf_download::verified_artifact(
                    job,
                    result.as_ref().unwrap_or(&Value::Null),
                ) {
                    Ok(model) => {
                        result.as_mut().expect("validated receipt")["library_model_id"] =
                            json!(model.id);
                        Some(model)
                    }
                    Err(error) => {
                        job.state = State::Failed;
                        job.progress = "Hugging Face download artifact was not registered".into();
                        job.error = Some(error.into());
                        None
                    }
                }
            };
            if checked.is_none() {
                result = None;
                job.has_result = false;
            }
            checked
        } else if job.kind == brewery_worker::imatrix::JOB && job.state == State::Succeeded {
            let envelope = self.envelope(&job.id)?;
            let verified = crate::gguf::imatrix_artifact(
                job,
                &envelope,
                result.as_ref().unwrap_or(&Value::Null),
            );
            match verified {
                Ok(model) if !job.cancel_requested => {
                    result.as_mut().unwrap()["library_model_id"] = json!(model.id);
                    Some(model)
                }
                failure => {
                    job.state = if job.cancel_requested {
                        State::Cancelled
                    } else {
                        State::Failed
                    };
                    job.progress = "Importance matrix was not registered".into();
                    job.error = failure.err();
                    job.has_result = false;
                    result = None;
                    None
                }
            }
        } else if job.kind == brewery_worker::qsa::JOB && job.state == State::Succeeded {
            let envelope = self.envelope(&job.id)?;
            match crate::qsa::verified_artifact(
                job,
                &envelope,
                result.as_ref().unwrap_or(&Value::Null),
            ) {
                Ok(model) if !job.cancel_requested => {
                    result.as_mut().expect("validated receipt")["library_model_id"] =
                        json!(model.id);
                    Some(model)
                }
                outcome => {
                    job.state = if job.cancel_requested {
                        State::Cancelled
                    } else {
                        State::Failed
                    };
                    job.progress = "QSA indexer was not registered".into();
                    job.error = outcome.err();
                    job.has_result = false;
                    result = None;
                    None
                }
            }
        } else if job.kind == "weight_apply" && job.state == State::Succeeded {
            let envelope = self.envelope(&job.id)?;
            let proposal = job
                .options
                .get("proposal_job_id")
                .and_then(Value::as_str)
                .map(|id| self.job_result(id))
                .transpose()?
                .flatten();
            match crate::weights::verified_artifact(
                job,
                &envelope,
                result.as_ref().unwrap_or(&Value::Null),
                proposal.as_ref(),
            ) {
                Ok(model) if !job.cancel_requested => {
                    result.as_mut().expect("validated receipt")["library_model_id"] =
                        json!(model.id);
                    Some(model)
                }
                outcome => {
                    job.state = if job.cancel_requested {
                        State::Cancelled
                    } else {
                        State::Failed
                    };
                    job.progress = "Weight edit output was not registered".into();
                    job.error = outcome.err();
                    job.has_result = false;
                    result = None;
                    None
                }
            }
        } else {
            None
        };
        if job.kind == brewery_worker::hgn_checks::JOB && job.state == State::Failed {
            scratch = crate::scratch::hgn_checks::failed(self, job)?;
        }
        let tx = self.conn.transaction()?;
        if let Some(row) = scratch {
            if scratch_guard.is_some()
                || matches!(
                    job.kind.as_str(),
                    brewery_worker::hgn_edit::JOB
                        | brewery_worker::weight_source::scratch::indexed::JOB
                )
            {
                tx.execute(
                    "INSERT INTO scratch_revisions(id,parent_id,state,body) VALUES(?,?,?,?)",
                    params![
                        row.id,
                        row.provenance.parent_id,
                        row.state.key(),
                        encode(&row)?
                    ],
                )?;
            } else {
                tx.execute(
                    "UPDATE scratch_revisions SET body=? WHERE id=? AND state='scratch'",
                    params![encode(&row)?, row.id],
                )?;
            }
        }
        if let Some((export, dir)) = lora_export {
            Store::insert_lora_export_tx(&tx, &export, &dir)?;
        }
        if job.kind == brewery_worker::hf_download::REGISTER && job.state == State::Succeeded {
            let envelope: Envelope =
                read_one(&tx, "SELECT envelope FROM jobs WHERE id = ?", &job.id)?
                    .ok_or("missing registration envelope")?;
            let pinned = envelope
                .inputs
                .first()
                .ok_or("missing registration input")?;
            let checked =
                read_one::<Model>(&tx, "SELECT body FROM models WHERE id = ?", &pinned.id)?.filter(
                    |current| {
                        current.path == pinned.path
                            && current.kind == pinned.kind
                            && current.host == pinned.host
                            && current.sha256 == envelope.hf_register_input_sha256
                    },
                );
            match (checked, job.cancel_requested) {
                (Some(mut model), false)
                    if crate::hf_download::verified_registration(
                        job,
                        result.as_ref().unwrap_or(&Value::Null),
                        &model,
                    )
                    .is_ok() =>
                {
                    model.job_id = Some(job.id.clone());
                    model.attest_output(&result.as_ref().expect("validated receipt")["artifact"]);
                    tx.execute(
                        "UPDATE models SET body=? WHERE id=?",
                        params![encode(&model)?, model.id],
                    )?;
                }
                (_, cancelled) => {
                    job.state = if cancelled {
                        State::Cancelled
                    } else {
                        State::Failed
                    };
                    job.progress = "Hugging Face snapshot receipt was not registered".into();
                    if !cancelled {
                        job.error =
                            Some("Snapshot receipt or current Library entry did not match".into());
                    }
                    job.has_result = false;
                    result = None;
                }
            }
        }
        if let Some(mut model) = artifact {
            model.job_id = Some(job.id.clone());
            if let Some(receipt) = &result {
                model.attest_output(&receipt["artifact"]);
            }
            tx.execute(
                "INSERT INTO models(id,body) VALUES (?,?)",
                params![model.id, encode(&model)?],
            )?;
        }
        update_job(&tx, job, result)?;
        tx.commit()?;
        self.notify_job_change();
        if let Some(guard) = scratch_guard {
            guard.keep();
        }
        if let Some(path) = heretic_output {
            let _ = std::fs::remove_dir_all(path);
        }
        Ok(())
    }
}

type NextConversion = (Job, Envelope, Option<Model>);

fn backfill_model_metadata(conn: &mut Connection) -> Result<()> {
    // The controller creates these model-ID links only when it publishes an
    // output. Never infer identity from an arbitrary job input or path match.
    let tx = conn.transaction()?;
    {
        let mut query = tx.prepare(
            "WITH publications(model_id, job_id, artifact, verified, host) AS (
                SELECT json_extract(j.result,'$.library_model_id'), j.id,
                    json_extract(j.result,'$.artifact'), 1, json_extract(j.body,'$.host')
                FROM jobs j WHERE j.state='succeeded'
                    AND json_extract(j.body,'$.kind') IN ('hf_download','weight_apply')
                    AND json_extract(j.body,'$.cancel_requested')=0
                    AND json_extract(j.result,'$.verified')=1
                UNION ALL
                SELECT json_extract(c.body,'$.artifact_model_id'), j.id,
                    json_extract(j.result,'$.artifact'), c.state='succeeded', json_extract(j.body,'$.host')
                FROM conversions c JOIN jobs j ON j.id=json_extract(c.body,'$.job_ids.convert')
                WHERE j.state='succeeded' AND json_extract(j.body,'$.kind')='convert'
            )
            SELECT m.body, p.job_id, p.artifact, p.verified FROM publications p
            JOIN models m ON m.id=p.model_id
              AND json_extract(m.body,'$.host')=p.host
              AND json_extract(m.body,'$.path')=json_extract(p.artifact,'$.path')
              AND json_extract(m.body,'$.kind')=json_extract(p.artifact,'$.kind')
            WHERE json_extract(m.body,'$.job_id') IS NULL
               OR (p.verified AND json_extract(m.body,'$.sha256') IS NULL)",
        )?;
        let mut rows = query.query([])?;
        // Read the migration set before updating the table we are reading.
        let mut models = Vec::new();
        while let Some(row) = rows.next()? {
            let mut model: Model = serde_json::from_str(&row.get::<_, String>(0)?)?;
            model.job_id = Some(row.get(1)?);
            if row.get::<_, bool>(3)? {
                model.attest_output(&serde_json::from_str(&row.get::<_, String>(2)?)?);
            }
            models.push(model);
        }
        for model in models {
            tx.execute(
                "UPDATE models SET body=? WHERE id=?",
                params![encode(&model)?, model.id],
            )?;
        }
    }
    tx.commit()?;
    Ok(())
}

fn save_conversion(tx: &Transaction<'_>, row: &Conversion) -> Result<()> {
    tx.execute(
        "UPDATE conversions SET state=?,current_job=?,body=? WHERE id=?",
        params![row.state.key(), row.current_job(), encode(row)?, row.id],
    )?;
    Ok(())
}

#[cfg(test)]
mod runtime_evidence_tests {
    use super::*;

    #[test]
    fn a_panic_under_the_store_lock_does_not_poison_the_store() {
        let dir = tempfile::Builder::new()
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let store = super::StoreLock::new(Store::open(dir.path()).unwrap()).unwrap();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = store.lock().unwrap();
            panic!("handler bug");
        }));
        assert!(store.lock().unwrap().models().unwrap().is_empty());
        assert!(!store.write.is_poisoned());
    }
    #[test]
    fn the_last_store_frees_the_directory_while_a_copy_of_the_lock_file_is_open() {
        let dir = tempfile::Builder::new()
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let store = Store::open(dir.path()).unwrap();
        // A child process has such a copy between its fork and its exec.
        let copy = store._lock.try_clone().unwrap();
        let reader = store.reader().unwrap();
        drop(store);
        assert!(Store::open(dir.path()).is_err(), "a reader is still open");
        drop(reader);
        Store::open(dir.path()).unwrap();
        drop(copy);
    }
    #[test]
    fn a_running_finding_replay_keeps_the_controller_busy() {
        let dir = tempfile::Builder::new()
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let store = Store::open(dir.path()).unwrap();
        assert!(!store.activation_busy().unwrap());
        store
            .conn
            .execute(
                "INSERT INTO findings(id,body) VALUES ('f','{\"state\":\"running\"}')",
                [],
            )
            .unwrap();
        assert!(store.activation_busy().unwrap());
    }
    #[test]
    fn a_row_that_does_not_decode_does_not_fail_the_list() {
        let dir = tempfile::Builder::new()
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let store = Store::open(dir.path()).unwrap();
        store
            .conn
            .execute_batch(
                "INSERT INTO models(id,body) VALUES
                     ('bad','{\"format\":\"from-a-later-release\"}'),
                     ('good','{\"id\":\"good\",\"name\":\"g\",\"host\":\"a\",\"path\":\"/g\",\"kind\":\"gguf\"}');
                 INSERT INTO jobs(id,state,body,envelope) VALUES
                     ('j','running','{\"host\":\"a\",\"kind\":\"inspect\"}','{}');",
            )
            .unwrap();
        assert_eq!(store.models().unwrap().len(), 1);
        drop(store);
        // A job that cannot be read must not keep its compute slot.
        let store = Store::open(dir.path()).unwrap();
        let state: String = store
            .conn
            .query_row("SELECT state FROM jobs WHERE id='j'", [], |row| row.get(0))
            .unwrap();
        assert_eq!(state, "failed");
        store.conn.execute_batch("PRAGMA user_version=999").unwrap();
        drop(store);
        let error = Store::open(dir.path())
            .err()
            .expect("newer database")
            .to_string();
        assert!(error.contains("newer release"), "{error}");
    }
    #[test]
    fn indexed_gguf_runtime_evidence_requires_exact_output_identity() {
        let dir = tempfile::Builder::new()
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let store = Store::open(dir.path()).unwrap();
        let sha256 = "a".repeat(64);
        // The two output artifacts have identical bytes and share a scratch
        // source, but only B ran and passed the mandatory runtime check.
        for (key, stage, passed) in [("a", "verify", false), ("b", "runtime", true)] {
            let producer = format!("producer-{key}");
            let end_job = format!("{stage}-{key}");
            let output = format!("output-{key}");
            let conversion_id = format!("conversion-{key}");
            let result = json!({"candidate_sha256":sha256,"passed":passed,"scored_tokens":16368,
                "reference_receipt":{"status":"approved","sha256":sha256,"path":"/private/model.gguf"}});
            let envelope = json!({"inputs":[{"id":"scratch"},{"id":output}]});
            store.conn.execute(
                "INSERT INTO jobs(id,state,body,envelope,result) VALUES (?1,'succeeded',?2,?3,?4)",
                params![end_job, r#"{"cancel_requested":false}"#, encode(&envelope).unwrap(),
                    encode(&result).unwrap()],
            ).unwrap();
            let body = json!({"stage":stage,"indexed_editor":"fixture","input_ids":["scratch"],
                "quality_status":if passed {"passed"} else {"not_checked"},
                "job_ids":{"convert":producer,(stage):end_job}});
            store.conn.execute(
                "INSERT INTO conversions(id,state,current_job,body) VALUES (?1,'succeeded',?2,?3)",
                params![conversion_id, end_job, encode(&body).unwrap()],
            ).unwrap();
        }

        let different_sha = "b".repeat(64);
        for (producer, output, digest) in [
            ("producer-a", "output-a", &sha256),
            ("producer-a", "output-b", &sha256),
            ("producer-b", "output-a", &sha256),
            ("producer-b", "scratch", &sha256),
            ("producer-b", "output-b", &different_sha),
        ] {
            assert!(
                store
                    .gguf_runtime_evidence(producer, output, digest)
                    .unwrap()
                    .is_none(),
                "unexpected evidence for {producer}/{output}/{digest}"
            );
        }
        let evidence = store
            .gguf_runtime_evidence("producer-b", "output-b", &sha256)
            .unwrap()
            .unwrap();
        assert_eq!(evidence["candidate_sha256"], sha256);
        assert_eq!(
            evidence["reference_receipt"],
            json!({"status":"approved","sha256":sha256})
        );
    }

    #[test]
    fn sqlite_pragmas_and_reader_pool_allow_concurrent_reads() {
        let dir = tempfile::Builder::new()
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let store = StoreLock::new(Store::open(dir.path()).unwrap()).unwrap();
        {
            let writer = store.lock().unwrap();
            let journal: String = writer
                .conn
                .query_row("PRAGMA journal_mode", [], |r| r.get(0))
                .unwrap();
            let sync: i64 = writer
                .conn
                .query_row("PRAGMA synchronous", [], |r| r.get(0))
                .unwrap();
            let timeout: i64 = writer
                .conn
                .query_row("PRAGMA busy_timeout", [], |r| r.get(0))
                .unwrap();
            assert_eq!(journal.to_ascii_lowercase(), "wal");
            assert_eq!(sync, 1); // NORMAL
            assert_eq!(timeout, 5000);
        }
        // Acquire all 4 reader connections concurrently.
        let mut guards: Vec<_> = (0..READ_POOL_SIZE).map(|_| store.read()).collect();
        for guard in &guards {
            let timeout: i64 = guard
                .conn
                .query_row("PRAGMA busy_timeout", [], |r| r.get(0))
                .unwrap();
            assert_eq!(timeout, 5000);
            assert!(guard.models().unwrap().is_empty());
        }
        // A 5th reader blocks until one guard is released, then proceeds.
        std::thread::scope(|scope| {
            let fifth = scope.spawn(|| store.read().feed_cursor().unwrap());
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(!fifth.is_finished());
            guards.pop();
            assert_eq!(fifth.join().unwrap(), 0);
        });
    }

    #[tokio::test]
    async fn submission_tx_notifies_on_commit_only() {
        let dir = tempfile::Builder::new()
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let store = StoreLock::new(Store::open(dir.path()).unwrap()).unwrap();
        // Dropped (rolled back) SubmissionTx does not wake listeners.
        let feed_wait = store.feed_notified();
        tokio::pin!(feed_wait);
        feed_wait.as_mut().enable();
        {
            let guard = store.lock().unwrap();
            let tx = guard.submission_transaction().unwrap();
            tx.execute(
                "INSERT INTO prompts(id, body) VALUES ('rolled-back', '{}')",
                [],
            )
            .unwrap();
            // drop without commit
        }
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(30), &mut feed_wait)
                .await
                .is_err()
        );
        // Committed SubmissionTx wakes both feed and dispatch immediately.
        let dispatch_wait = store.dispatch_notified();
        tokio::pin!(dispatch_wait);
        dispatch_wait.as_mut().enable();
        {
            let guard = store.lock().unwrap();
            let tx = guard.submission_transaction().unwrap();
            tx.execute(
                "INSERT INTO prompts(id, body) VALUES ('committed', '{}')",
                [],
            )
            .unwrap();
            tx.commit().unwrap();
        }
        tokio::time::timeout(std::time::Duration::from_millis(100), feed_wait)
            .await
            .expect("feed notified");
        tokio::time::timeout(std::time::Duration::from_millis(100), dispatch_wait)
            .await
            .expect("dispatch notified");
    }
}

fn insert_job(tx: &Transaction<'_>, job: &Job, envelope: &Envelope) -> Result<()> {
    tx.execute(
        "INSERT INTO jobs(id,state,body,envelope) VALUES (?,?,?,?)",
        params![job.id, job.state.key(), encode(job)?, encode(envelope)?],
    )?;
    event(tx, job)
}

fn request_cancel(job: &mut Job) -> bool {
    if job.state.terminal() || job.cancel_requested {
        return false;
    }
    job.cancel_requested = true;
    job.progress_detail = None;
    job.error = None;
    if job.state == State::Queued {
        job.state = State::Cancelled;
        job.progress = "Cancelled before dispatch".into();
    } else {
        job.progress = "Cancellation requested; waiting for the worker".into();
    }
    true
}

fn update_job(tx: &Transaction<'_>, job: &mut Job, result: Option<Value>) -> Result<()> {
    job.updated_at = now();
    let previous: Option<String> = tx
        .query_row("SELECT state FROM jobs WHERE id=?", [&job.id], |row| {
            row.get(0)
        })
        .optional()?;
    // Record a time only when this write makes the transition.
    if previous.as_deref() == Some(State::Queued.key()) && job.state == State::Running {
        job.started_at = Some(job.updated_at);
    }
    if job.state.terminal() {
        job.finished_at = Some(job.updated_at);
    }
    let count = tx.execute(
        "UPDATE jobs SET state=?, body=?, result=? WHERE id=? AND state IN ('queued', 'running')",
        params![
            job.state.key(),
            encode(job)?,
            result.map(|r| encode(&r)).transpose()?,
            job.id
        ],
    )?;
    if count != 1 {
        return Err("cannot modify a terminal or missing job".into());
    }
    event(tx, job)
}

fn encode(row: &impl Serialize) -> Result<String> {
    Ok(serde_json::to_string(row)?)
}

fn event(tx: &Transaction<'_>, job: &Job) -> Result<()> {
    tx.execute(
        "INSERT INTO events(job_id, body) VALUES (?, ?)",
        params![job.id, encode(&Event::from(job))?],
    )?;
    Ok(())
}

fn read_one<T: DeserializeOwned>(conn: &Connection, sql: &str, key: &str) -> Result<Option<T>> {
    let text: Option<String> = conn.query_row(sql, [key], |r| r.get(0)).optional()?;
    Ok(text.map(|s| serde_json::from_str(&s)).transpose()?)
}

fn read_list<T: DeserializeOwned>(
    conn: &Connection,
    sql: &str,
    args: impl rusqlite::Params,
) -> Result<Vec<T>> {
    let mut statement = conn.prepare(sql)?;
    let rows = statement.query_map(args, |row| row.get::<_, String>(0))?;
    let mut list = Vec::new();
    for row in rows {
        // One row that does not decode must not hide all the others.
        match serde_json::from_str(&row?) {
            Ok(item) => list.push(item),
            Err(error) => eprintln!("Skipped an unreadable stored row: {error}"),
        }
    }
    Ok(list)
}
