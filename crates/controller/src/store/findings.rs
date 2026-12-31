use super::{Result, Store, read_list, read_one};
use crate::{
    findings::{Finding, Summary},
    idempotency::{self, Submission},
};
use rusqlite::{Connection, params};

pub fn install(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS findings(
            id TEXT PRIMARY KEY NOT NULL,
            body TEXT NOT NULL
         );
         CREATE INDEX IF NOT EXISTS findings_running
             ON findings(id)
             WHERE iif(json_valid(body), json_extract(body, '$.state'), NULL) = 'running';
         UPDATE findings SET body=json_set(body, '$.state', 'failed',
             '$.error', 'The controller stopped before the replay completed.')
         WHERE json_extract(body, '$.state')='running';",
    )?;
    Ok(())
}

impl Store {
    /// Summaries older than the `cursor` finding, newest first.
    pub fn findings(&self, cursor: Option<&str>, limit: usize) -> Result<Vec<Summary>> {
        read_list(
            &self.conn,
            "SELECT json_remove(body, '$.experiments', '$.comparison', '$.provenance')
             FROM findings
             WHERE ?1 IS NULL OR rowid < (SELECT rowid FROM findings WHERE id=?1)
             ORDER BY rowid DESC LIMIT ?2",
            params![cursor, limit as i64],
        )
    }

    /// A version that already follows `parent` for this model. A failed
    /// replay does not count, so it can be repeated.
    pub fn finding_follows(&self, parent: &str, model: &str) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM findings WHERE json_extract(body,'$.parent_id')=?1
                 AND json_extract(body,'$.model.id')=?2 AND json_extract(body,'$.state')<>'failed')",
            [parent, model],
            |row| row.get(0),
        )?)
    }

    /// Whether the controller itself saw this model at this hash: a worker
    /// receipt, or a scratch copy that it made from it.
    pub fn recorded_model_hash(&self, model: &str, sha256: &str) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM jobs WHERE state='succeeded'
                   AND json_extract(result,'$.model_id')=?1
                   AND json_extract(result,'$.model_sha256')=?2)
                 OR EXISTS(SELECT 1 FROM scratch_revisions WHERE parent_id=?1
                   AND json_extract(body,'$.provenance.parent_sha256')=?2)",
            [model, sha256],
            |row| row.get(0),
        )?)
    }

    pub fn finding(&self, id: &str) -> Result<Option<Finding>> {
        read_one(&self.conn, "SELECT body FROM findings WHERE id=?", id)
    }

    pub fn add_finding(&mut self, row: &Finding, submission: &Submission<'_>) -> Result<()> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO findings(id,body) VALUES (?1,?2)",
            params![row.summary.id, serde_json::to_string(row)?],
        )?;
        idempotency::record(&tx, Some(submission), &row.summary.id)?;
        tx.commit()?;
        self.notify_feed();
        Ok(())
    }

    pub fn finish_finding(&self, row: &Finding) -> Result<()> {
        let updated = self.conn.execute(
            "UPDATE findings SET body=?2 WHERE id=?1 AND json_extract(body, '$.state')='running'",
            params![row.summary.id, serde_json::to_string(row)?],
        )?;
        if updated > 0 {
            self.notify_feed();
        }
        Ok(())
    }
}
