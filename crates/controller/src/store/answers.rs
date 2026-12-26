use super::{Result, Store, read_list, read_one};
use crate::scratch::answers::{CalibrationRecord, Run};
use rusqlite::{Connection, OptionalExtension, params};

pub(super) fn install(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS answer_runs(
             id TEXT PRIMARY KEY, scratch_id TEXT NOT NULL, body TEXT NOT NULL
         );
         CREATE INDEX IF NOT EXISTS answer_runs_scratch ON answer_runs(scratch_id);
         CREATE TABLE IF NOT EXISTS judge_calibrations(identity TEXT PRIMARY KEY, body TEXT NOT NULL);",
    )
}

impl Store {
    pub(crate) fn put_answer_run(&self, run: &Run) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO answer_runs(id, scratch_id, body) VALUES(?1, ?2, ?3)",
            params![run.id, run.scratch_id, serde_json::to_string(run)?],
        )?;
        Ok(())
    }

    pub(crate) fn answer_run(&self, id: &str) -> Result<Option<Run>> {
        read_one(&self.conn, "SELECT body FROM answer_runs WHERE id=?", id)
    }

    /// Newest first.
    pub(crate) fn answer_runs(&self, scratch_id: &str) -> Result<Vec<Run>> {
        read_list(
            &self.conn,
            "SELECT body FROM answer_runs WHERE scratch_id=? ORDER BY rowid DESC LIMIT 100",
            [scratch_id],
        )
    }

    /// The display name of a judge that a run used.
    pub(crate) fn judge_model(&self, identity: &str) -> Result<Option<String>> {
        Ok(self
            .conn
            .query_row(
                "SELECT json_extract(body,'$.judge_model') FROM answer_runs
                 WHERE json_extract(body,'$.judge_identity')=? LIMIT 1",
                [identity],
                |row| row.get(0),
            )
            .optional()?
            .flatten())
    }

    pub(crate) fn put_calibration(&self, record: &CalibrationRecord) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO judge_calibrations(identity, body) VALUES(?1, ?2)",
            params![record.calibration.identity, serde_json::to_string(record)?],
        )?;
        Ok(())
    }

    pub(crate) fn calibration(&self, identity: &str) -> Result<Option<CalibrationRecord>> {
        read_one(
            &self.conn,
            "SELECT body FROM judge_calibrations WHERE identity=?",
            identity,
        )
    }

    pub(crate) fn calibrations(&self) -> Result<Vec<CalibrationRecord>> {
        read_list(
            &self.conn,
            "SELECT body FROM judge_calibrations ORDER BY rowid DESC LIMIT 100",
            [],
        )
    }
}
