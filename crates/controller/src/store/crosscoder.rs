use super::{Result, Store, encode, read_one, sae};
use rusqlite::{Connection, params};
use serde_json::Value;
use std::path::PathBuf;

pub(super) fn install(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS crosscoder_artifacts(
            id TEXT PRIMARY KEY NOT NULL, body TEXT NOT NULL, weights BLOB NOT NULL
        );",
    )?;
    sae::migrate(conn, "crosscoder_artifacts", "'crosscoder-' || id")
}

impl Store {
    pub fn crosscoder(&self, id: &str) -> Result<Option<Value>> {
        read_one(
            &self.conn,
            "SELECT body FROM crosscoder_artifacts WHERE id=?",
            id,
        )
    }

    pub fn crosscoder_weights_path(&self, id: &str) -> PathBuf {
        self.weights_directory()
            .join(format!("crosscoder-{id}.safetensors"))
    }

    pub fn save_crosscoder(&self, id: &str, report: &Value, weights: &[u8]) -> Result<()> {
        self.publish_weights(&format!("crosscoder-{id}.safetensors"), weights)?;
        self.conn.execute(
            "INSERT INTO crosscoder_artifacts(id, body, weights) VALUES(?, ?, x'')",
            params![id, encode(report)?],
        )?;
        Ok(())
    }

    pub fn remove_crosscoder(&self, id: &str) -> Result<bool> {
        let removed = self
            .conn
            .execute("DELETE FROM crosscoder_artifacts WHERE id=?", [id])?
            == 1;
        if removed {
            sae::delete(&self.crosscoder_weights_path(id))?;
        }
        Ok(removed)
    }
}
