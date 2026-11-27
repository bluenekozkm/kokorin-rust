//! Single runtime data layer: SQLite metadata plus a content-addressed blob
//! store. One `Store` owns `<data_dir>`: every file is named by its SHA-256
//! digest, bucketed by the first two digest characters —
//! `files/<xx>/<sha>.<ext>` — and every non-blob record (embed cache entries,
//! job history, job↔file references) lives in `<data_dir>/kokorin.db`.
//!
//! Concurrency: one `Connection` behind `Arc<Mutex<_>>` with WAL journal and a
//! busy timeout; all operations are short statements, so the lock is held
//! only for the query, never across model or image work.

mod error;
mod time;

pub use error::StoreError;
pub use time::{now_rfc3339, rfc3339_from_unix_millis, unix_millis_now};

use rusqlite::{params, Connection, OptionalExtension};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Schema version stamped into `PRAGMA user_version`.
const SCHEMA_VERSION: i64 = 1;

/// SQLite schema of version 1.
const SCHEMA_V1: &str = "
CREATE TABLE IF NOT EXISTS file(
    sha TEXT PRIMARY KEY,
    ext TEXT NOT NULL,
    size INTEGER NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS embed_entry(
    key TEXT PRIMARY KEY,
    payload BLOB NOT NULL,
    created_at INTEGER NOT NULL,
    last_used_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS job(
    job_id TEXT PRIMARY KEY,
    prompt TEXT NOT NULL,
    negative_prompt TEXT,
    seed INTEGER NOT NULL,
    steps INTEGER NOT NULL,
    height INTEGER NOT NULL,
    width INTEGER NOT NULL,
    refs INTEGER NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    created_at TEXT NOT NULL,
    duration_ms INTEGER,
    output_sha TEXT
);
CREATE TABLE IF NOT EXISTS job_ref(
    job_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    sha TEXT NOT NULL,
    PRIMARY KEY(job_id, idx)
);
CREATE TABLE IF NOT EXISTS job_preview(
    job_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    sha TEXT NOT NULL,
    PRIMARY KEY(job_id, step)
);
";

/// One settled job as stored in the `job` table.
#[derive(Clone, Debug, PartialEq)]
pub struct JobRow {
    pub job_id: String,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub seed: i64,
    pub steps: i64,
    pub height: i64,
    pub width: i64,
    /// Number of reference images the job ran with.
    pub refs: i64,
    /// Server job vocabulary: `done | cancelled | failed`.
    pub status: String,
    pub error: Option<String>,
    /// Submit time, UTC RFC3339.
    pub created_at: String,
    pub duration_ms: Option<i64>,
    /// Content hash of the output PNG when the job completed.
    pub output_sha: Option<String>,
}

/// Content-addressed blob store + SQLite metadata rooted at one data dir.
/// Cheap to clone: clones share the connection.
#[derive(Clone)]
pub struct Store {
    data_dir: PathBuf,
    conn: Arc<Mutex<Connection>>,
    /// Strictly increasing stamp for LRU ordering: unix millis alone tie
    /// inside one millisecond and make the prune order undefined.
    tick: Arc<std::sync::atomic::AtomicI64>,
}

impl std::fmt::Debug for Store {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Store")
            .field("data_dir", &self.data_dir)
            .finish_non_exhaustive()
    }
}

impl Store {
    /// Opens (creating when missing) the store rooted at `data_dir`.
    pub fn open(data_dir: PathBuf) -> Result<Self, StoreError> {
        std::fs::create_dir_all(&data_dir)?;
        std::fs::create_dir_all(data_dir.join("files"))?;
        let conn = Connection::open(data_dir.join("kokorin.db"))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "busy_timeout", 5000)?;
        migrate(&conn)?;
        Ok(Self {
            data_dir,
            conn: Arc::new(Mutex::new(conn)),
            tick: Arc::new(std::sync::atomic::AtomicI64::new(0)),
        })
    }

    /// Monotonic LRU stamp: `max(real clock, previous + 1)`.
    fn stamp(&self) -> i64 {
        let now = unix_millis_now();
        let previous = self
            .tick
            .try_update(
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
                |v| Some(v.max(now) + 1),
            )
            .unwrap_or(now);
        previous.max(now) + 1
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    pub fn files_dir(&self) -> PathBuf {
        self.data_dir.join("files")
    }

    pub fn db_path(&self) -> PathBuf {
        self.data_dir.join("kokorin.db")
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.conn
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    // ---- content-addressed files -------------------------------------------

    /// Stores `bytes` under its SHA-256 digest, returning the hex digest.
    /// Identical bytes are stored once (`INSERT OR IGNORE` + on-disk dedup).
    pub fn put_file(&self, bytes: &[u8], ext: &str) -> Result<String, StoreError> {
        let sha = sha256_hex(bytes);
        let ext = sanitize_ext(ext);
        let dir = self.files_dir().join(&sha[..2]);
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{sha}.{ext}"));
        if !path.exists() {
            std::fs::write(&path, bytes)?;
        }
        self.lock().execute(
            "INSERT OR IGNORE INTO file(sha, ext, size, created_at) VALUES(?1, ?2, ?3, ?4)",
            params![sha, ext, bytes.len() as i64, unix_millis_now()],
        )?;
        Ok(sha)
    }

    /// On-disk path recorded for a stored digest.
    pub fn path_of(&self, sha: &str) -> Result<PathBuf, StoreError> {
        validate_sha(sha)?;
        let ext: String = self
            .lock()
            .query_row("SELECT ext FROM file WHERE sha=?1", params![sha], |r| {
                r.get(0)
            })
            .optional()?
            .ok_or_else(|| StoreError::FileNotFound(sha.to_string()))?;
        Ok(self
            .files_dir()
            .join(&sha[..2])
            .join(format!("{sha}.{ext}")))
    }

    /// True when both the metadata row and the file on disk are present.
    pub fn file_exists(&self, sha: &str) -> bool {
        self.path_of(sha).is_ok_and(|path| path.is_file())
    }

    pub fn read_file(&self, sha: &str) -> Result<Vec<u8>, StoreError> {
        let path = self.path_of(sha)?;
        std::fs::read(&path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                StoreError::FileNotFound(sha.to_string())
            } else {
                StoreError::Io(e)
            }
        })
    }

    // ---- embed cache --------------------------------------------------------

    pub fn embed_contains(&self, key: &str) -> Result<bool, StoreError> {
        let found: Option<i64> = self
            .lock()
            .query_row(
                "SELECT 1 FROM embed_entry WHERE key=?1",
                params![key],
                |r| r.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    /// Reads an entry's payload and promotes its LRU position.
    pub fn embed_get(&self, key: &str) -> Result<Option<Vec<u8>>, StoreError> {
        let conn = self.lock();
        let payload: Option<Vec<u8>> = conn
            .query_row(
                "SELECT payload FROM embed_entry WHERE key=?1",
                params![key],
                |r| r.get(0),
            )
            .optional()?;
        if payload.is_some() {
            conn.execute(
                "UPDATE embed_entry SET last_used_at=?2 WHERE key=?1",
                params![key, self.stamp()],
            )?;
        }
        Ok(payload)
    }

    pub fn embed_put(&self, key: &str, payload: &[u8]) -> Result<(), StoreError> {
        let created = unix_millis_now();
        let used = self.stamp();
        self.lock().execute(
            "INSERT INTO embed_entry(key, payload, created_at, last_used_at) \
             VALUES(?1, ?2, ?3, ?4) \
             ON CONFLICT(key) DO UPDATE SET payload=excluded.payload, last_used_at=excluded.last_used_at",
            params![key, payload, created, used],
        )?;
        Ok(())
    }

    pub fn embed_count(&self) -> Result<usize, StoreError> {
        let n: i64 = self
            .lock()
            .query_row("SELECT COUNT(*) FROM embed_entry", [], |r| r.get(0))?;
        Ok(n.max(0) as usize)
    }

    /// All keys, least-recently-used first.
    pub fn embed_keys(&self) -> Result<Vec<String>, StoreError> {
        let conn = self.lock();
        let mut stmt = conn.prepare("SELECT key FROM embed_entry ORDER BY last_used_at ASC")?;
        let keys = stmt
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(keys)
    }

    /// Drops least-recently-used entries beyond `max_entries`, returning the
    /// number removed. `max_entries == 0` keeps everything.
    pub fn embed_prune(&self, max_entries: usize) -> Result<usize, StoreError> {
        if max_entries == 0 {
            return Ok(0);
        }
        let removed = self.lock().execute(
            "DELETE FROM embed_entry WHERE key IN ( \
               SELECT key FROM embed_entry ORDER BY last_used_at ASC \
               LIMIT MAX(0, (SELECT COUNT(*) FROM embed_entry) - ?1))",
            params![max_entries as i64],
        )?;
        Ok(removed)
    }

    // ---- jobs ----------------------------------------------------------------

    /// Inserts or replaces the job row, keeping the stored `output_sha` when
    /// the incoming row carries `None` (so a settle-time update never wipes a
    /// migrated output).
    pub fn record_job(&self, job: &JobRow) -> Result<(), StoreError> {
        self.lock().execute(
            "INSERT INTO job(job_id, prompt, negative_prompt, seed, steps, height, width, \
             refs, status, error, created_at, duration_ms, output_sha) \
             VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13) \
             ON CONFLICT(job_id) DO UPDATE SET \
               prompt=excluded.prompt, negative_prompt=excluded.negative_prompt, \
               seed=excluded.seed, steps=excluded.steps, height=excluded.height, \
               width=excluded.width, refs=excluded.refs, status=excluded.status, \
               error=excluded.error, created_at=excluded.created_at, \
               duration_ms=excluded.duration_ms, \
               output_sha=COALESCE(excluded.output_sha, job.output_sha)",
            params![
                job.job_id,
                job.prompt,
                job.negative_prompt,
                job.seed,
                job.steps,
                job.height,
                job.width,
                job.refs,
                job.status,
                job.error,
                job.created_at,
                job.duration_ms,
                job.output_sha,
            ],
        )?;
        Ok(())
    }

    pub fn job(&self, job_id: &str) -> Result<Option<JobRow>, StoreError> {
        Ok(self
            .lock()
            .query_row(
                "SELECT * FROM job WHERE job_id=?1",
                params![job_id],
                row_to_job,
            )
            .optional()?)
    }

    /// Newest first.
    pub fn list_jobs(&self, limit: usize) -> Result<Vec<JobRow>, StoreError> {
        let conn = self.lock();
        let mut stmt =
            conn.prepare("SELECT * FROM job ORDER BY created_at DESC, rowid DESC LIMIT ?1")?;
        let jobs = stmt
            .query_map(params![limit as i64], row_to_job)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(jobs)
    }

    pub fn set_job_output(&self, job_id: &str, sha: &str) -> Result<(), StoreError> {
        self.lock().execute(
            "UPDATE job SET output_sha=?2 WHERE job_id=?1",
            params![job_id, sha],
        )?;
        Ok(())
    }

    pub fn job_output_sha(&self, job_id: &str) -> Result<Option<String>, StoreError> {
        let sha: Option<Option<String>> = self
            .lock()
            .query_row(
                "SELECT output_sha FROM job WHERE job_id=?1",
                params![job_id],
                |r| r.get::<_, Option<String>>(0),
            )
            .ok();
        Ok(sha.flatten())
    }

    pub fn add_job_ref(&self, job_id: &str, idx: usize, sha: &str) -> Result<(), StoreError> {
        self.lock().execute(
            "INSERT INTO job_ref(job_id, idx, sha) VALUES(?1, ?2, ?3) \
             ON CONFLICT(job_id, idx) DO UPDATE SET sha=excluded.sha",
            params![job_id, idx as i64, sha],
        )?;
        Ok(())
    }

    /// Reference digests in upload-index order.
    pub fn list_job_refs(&self, job_id: &str) -> Result<Vec<(usize, String)>, StoreError> {
        let conn = self.lock();
        let mut stmt =
            conn.prepare("SELECT idx, sha FROM job_ref WHERE job_id=?1 ORDER BY idx ASC")?;
        let refs = stmt
            .query_map(params![job_id], |r| {
                Ok((r.get::<_, i64>(0)? as usize, r.get::<_, String>(1)?))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(refs)
    }

    pub fn add_job_preview(&self, job_id: &str, step: usize, sha: &str) -> Result<(), StoreError> {
        self.lock().execute(
            "INSERT INTO job_preview(job_id, step, sha) VALUES(?1, ?2, ?3) \
             ON CONFLICT(job_id, step) DO UPDATE SET sha=excluded.sha",
            params![job_id, step as i64, sha],
        )?;
        Ok(())
    }

    /// Preview digests ordered by step.
    pub fn list_job_previews(&self, job_id: &str) -> Result<Vec<(usize, String)>, StoreError> {
        let conn = self.lock();
        let mut stmt =
            conn.prepare("SELECT step, sha FROM job_preview WHERE job_id=?1 ORDER BY step ASC")?;
        let previews = stmt
            .query_map(params![job_id], |r| {
                Ok((r.get::<_, i64>(0)? as usize, r.get::<_, String>(1)?))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(previews)
    }

    /// Removes the job row and its reference/preview rows (files stay in the
    /// content-addressed store; other jobs may share them).
    pub fn delete_job(&self, job_id: &str) -> Result<(), StoreError> {
        let conn = self.lock();
        conn.execute("DELETE FROM job WHERE job_id=?1", params![job_id])?;
        conn.execute("DELETE FROM job_ref WHERE job_id=?1", params![job_id])?;
        conn.execute("DELETE FROM job_preview WHERE job_id=?1", params![job_id])?;
        Ok(())
    }
}

fn migrate(conn: &Connection) -> Result<(), StoreError> {
    let version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    if version < SCHEMA_VERSION {
        conn.execute_batch(SCHEMA_V1)?;
        conn.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    }
    Ok(())
}

fn row_to_job(r: &rusqlite::Row<'_>) -> rusqlite::Result<JobRow> {
    Ok(JobRow {
        job_id: r.get("job_id")?,
        prompt: r.get("prompt")?,
        negative_prompt: r.get("negative_prompt")?,
        seed: r.get("seed")?,
        steps: r.get("steps")?,
        height: r.get("height")?,
        width: r.get("width")?,
        refs: r.get("refs")?,
        status: r.get("status")?,
        error: r.get("error")?,
        created_at: r.get("created_at")?,
        duration_ms: r.get("duration_ms")?,
        output_sha: r.get("output_sha")?,
    })
}

/// Lowercase hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

fn validate_sha(sha: &str) -> Result<(), StoreError> {
    if sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(())
    } else {
        Err(StoreError::InvalidSha(sha.to_string()))
    }
}

fn sanitize_ext(ext: &str) -> String {
    let cleaned: String = ext
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(8)
        .collect();
    if cleaned.is_empty() {
        "bin".to_string()
    } else {
        cleaned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store() -> (tempfile::TempDir, Store) {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().to_path_buf()).unwrap();
        (dir, store)
    }

    #[test]
    fn open_creates_db_and_files_dir() {
        let (dir, store) = temp_store();
        assert!(store.db_path().is_file());
        assert!(store.files_dir().is_dir());
        assert!(dir.path().join("files").is_dir());
    }

    #[test]
    fn put_file_buckets_by_first_two_digest_chars() {
        let (dir, store) = temp_store();
        let sha = store.put_file(b"hello image bytes", "png").unwrap();
        assert_eq!(sha.len(), 64);
        let path = dir
            .path()
            .join("files")
            .join(&sha[..2])
            .join(format!("{sha}.png"));
        assert!(path.is_file(), "expected {path:?}");
        assert_eq!(store.read_file(&sha).unwrap(), b"hello image bytes");
        assert!(store.file_exists(&sha));
    }

    #[test]
    fn identical_bytes_are_deduped() {
        let (_, store) = temp_store();
        let a = store.put_file(b"same bytes", "png").unwrap();
        let b = store.put_file(b"same bytes", "png").unwrap();
        assert_eq!(a, b);
        let count: i64 = store
            .conn
            .lock()
            .unwrap()
            .query_row("SELECT COUNT(*) FROM file", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn missing_file_reads_as_not_found() {
        let (_, store) = temp_store();
        assert!(
            !store.file_exists("0000000000000000000000000000000000000000000000000000000000000000")
        );
        assert!(matches!(
            store.read_file("0000000000000000000000000000000000000000000000000000000000000000"),
            Err(StoreError::FileNotFound(_))
        ));
    }

    #[test]
    fn embed_round_trip_and_lru_prune() {
        let (_, store) = temp_store();
        store.embed_put("k1", b"p1").unwrap();
        store.embed_put("k2", b"p2").unwrap();
        store.embed_put("k3", b"p3").unwrap();
        assert!(store.embed_contains("k1").unwrap());
        assert_eq!(store.embed_count().unwrap(), 3);

        // Touching k1 makes it most-recently-used: pruning to 2 drops k2.
        assert_eq!(store.embed_get("k1").unwrap(), Some(b"p1".to_vec()));
        assert_eq!(store.embed_prune(2).unwrap(), 1);
        assert!(!store.embed_contains("k2").unwrap());
        assert_eq!(
            store.embed_keys().unwrap(),
            vec!["k3".to_string(), "k1".to_string()]
        );
        assert_eq!(store.embed_prune(0).unwrap(), 0);
    }

    #[test]
    fn job_row_round_trip_and_output_update() {
        let (_, store) = temp_store();
        let job = JobRow {
            job_id: "job_1".to_string(),
            prompt: "a cat".to_string(),
            negative_prompt: None,
            seed: 7,
            steps: 4,
            height: 832,
            width: 1216,
            refs: 0,
            status: "done".to_string(),
            error: None,
            created_at: now_rfc3339(),
            duration_ms: Some(1500),
            output_sha: None,
        };
        store.record_job(&job).unwrap();
        store.record_job(&job).unwrap();

        assert_eq!(store.job_output_sha("job_1").unwrap(), None);
        let sha = store.put_file(b"png bytes", "png").unwrap();
        store.set_job_output("job_1", &sha).unwrap();
        assert_eq!(store.job_output_sha("job_1").unwrap(), Some(sha.clone()));

        // A re-record without output_sha must keep the stored one.
        store.record_job(&job).unwrap();
        assert_eq!(store.job_output_sha("job_1").unwrap(), Some(sha));

        let listed = store.list_jobs(10).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].job_id, "job_1");
    }

    #[test]
    fn job_refs_and_previews_keep_order() {
        let (_, store) = temp_store();
        let s1 = store.put_file(b"ref one", "png").unwrap();
        let s2 = store.put_file(b"ref two", "png").unwrap();
        store.add_job_ref("job_a", 1, &s2).unwrap();
        store.add_job_ref("job_a", 0, &s1).unwrap();
        assert_eq!(
            store.list_job_refs("job_a").unwrap(),
            vec![(0, s1.clone()), (1, s2.clone())]
        );

        store.add_job_preview("job_a", 4, &s1).unwrap();
        store.add_job_preview("job_a", 2, &s2).unwrap();
        assert_eq!(
            store.list_job_previews("job_a").unwrap(),
            vec![(2, s2.clone()), (4, s1.clone())]
        );

        store.delete_job("job_a").unwrap();
        assert!(store.list_job_refs("job_a").unwrap().is_empty());
        assert!(store.list_job_previews("job_a").unwrap().is_empty());
        assert!(store.job("job_a").unwrap().is_none());
        // Files survive the job delete (content-addressed, possibly shared).
        assert!(store.file_exists(&s1));
    }

    #[test]
    fn reopen_is_idempotent_and_keeps_data() {
        let (dir, store) = temp_store();
        let sha = store.put_file(b"persist me", "png").unwrap();
        store.embed_put("k", b"v").unwrap();
        drop(store);
        let again = Store::open(dir.path().to_path_buf()).unwrap();
        assert_eq!(again.read_file(&sha).unwrap(), b"persist me");
        assert_eq!(again.embed_get("k").unwrap(), Some(b"v".to_vec()));
    }
}
