use super::{Result, Store, encode, read_list, read_one};
use crate::rotation_lists::Artifact;
use brewery_worker::weight_source::scratch::{indexed, lora, rotation::Pair};
use rusqlite::{Connection, OptionalExtension as _, params};
use serde_json::Value;

pub(super) fn install(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS rotation_lists(
           id TEXT PRIMARY KEY, body TEXT NOT NULL, pairs TEXT NOT NULL
         );",
    )?;
    Ok(())
}

impl Store {
    pub(crate) fn insert_rotation_list(&self, list: &Artifact, pairs: &[Pair]) -> Result<()> {
        self.conn.execute(
            "INSERT INTO rotation_lists(id,body,pairs) VALUES (?,?,?)",
            params![list.id, encode(list)?, serde_json::to_string(pairs)?],
        )?;
        Ok(())
    }

    /// Newest first, without the counts of each layer.
    pub(crate) fn rotation_lists(&self) -> Result<Vec<Value>> {
        read_list(
            &self.conn,
            "SELECT json_remove(body,'$.layers') FROM rotation_lists ORDER BY rowid DESC",
            [],
        )
    }

    pub(crate) fn rotation_list_count(&self) -> Result<u32> {
        Ok(self
            .conn
            .query_row("SELECT count(*) FROM rotation_lists", [], |row| row.get(0))?)
    }

    pub(crate) fn rotation_list(&self, id: &str) -> Result<Option<Artifact>> {
        read_one(&self.conn, "SELECT body FROM rotation_lists WHERE id=?", id)
    }

    pub(crate) fn rotation_pairs(&self, id: &str) -> Result<Vec<Pair>> {
        let text: Option<String> = self
            .conn
            .query_row("SELECT pairs FROM rotation_lists WHERE id=?", [id], |row| {
                row.get(0)
            })
            .optional()?;
        Ok(serde_json::from_str(
            &text.ok_or("rotation list is missing")?,
        )?)
    }

    /// True while a revision that can still be read, or a queued or running
    /// job, names the list.
    pub(crate) fn rotation_list_used(&self, id: &str) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM scratch_revisions
                 WHERE json_extract(body,'$.provenance.rotation.list_id') = ?1
                 AND (state <> 'discarded'
                      OR json_extract(body,'$.files_discarded_at_ms') IS NOT NULL))
             OR EXISTS(SELECT 1 FROM jobs
                 WHERE state IN ('queued','running')
                 AND ((json_extract(body,'$.kind') = ?2
                       AND json_extract(envelope,'$.options.rotation.list_id') = ?1)
                      OR (json_extract(body,'$.kind') = ?3
                          AND json_extract(envelope,'$.options.rotation_list_id') = ?1)))",
            params![id, indexed::JOB, lora::JOB],
            |row| row.get(0),
        )?)
    }

    pub(crate) fn delete_rotation_list(&self, id: &str) -> Result<()> {
        self.conn
            .execute("DELETE FROM rotation_lists WHERE id=?", [id])?;
        Ok(())
    }
}
