//! Persistence for verified LoRA adapter exports.
use super::{Result, Store, encode, read_list, read_one};
use crate::scratch::lora::LoraExport;
use rusqlite::{Connection, OptionalExtension as _, Transaction, params};

pub(super) fn install(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS lora_exports(
           id TEXT PRIMARY KEY,
           scratch_id TEXT,
           rotation_list_id TEXT,
           dir TEXT NOT NULL,
           body TEXT NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_lora_exports_scratch
           ON lora_exports(scratch_id) WHERE scratch_id IS NOT NULL;",
    )?;
    Ok(())
}

impl Store {
    pub(crate) fn insert_lora_export_tx(
        tx: &Transaction<'_>,
        export: &LoraExport,
        dir: &str,
    ) -> Result<()> {
        tx.execute(
            "INSERT INTO lora_exports(id,scratch_id,rotation_list_id,dir,body) VALUES(?,?,?,?,?)",
            params![
                export.id,
                export.scratch_id,
                export.rotation_list_id,
                dir,
                encode(export)?
            ],
        )?;
        Ok(())
    }

    pub(crate) fn update_lora_export(&self, export: &LoraExport) -> Result<()> {
        self.conn.execute(
            "UPDATE lora_exports SET body=? WHERE id=?",
            params![encode(export)?, export.id],
        )?;
        Ok(())
    }

    pub(crate) fn lora_export(&self, id: &str) -> Result<Option<LoraExport>> {
        read_one(&self.conn, "SELECT body FROM lora_exports WHERE id=?", id)
    }

    pub(crate) fn lora_export_with_dir(&self, id: &str) -> Result<Option<(LoraExport, String)>> {
        let row: Option<(String, String)> = self
            .conn
            .query_row("SELECT body, dir FROM lora_exports WHERE id=?", [id], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .optional()?;
        match row {
            Some((body, dir)) => Ok(Some((serde_json::from_str(&body)?, dir))),
            None => Ok(None),
        }
    }

    pub(crate) fn lora_exports(&self) -> Result<Vec<LoraExport>> {
        read_list(
            &self.conn,
            "SELECT body FROM lora_exports ORDER BY rowid DESC",
            [],
        )
    }

    pub(crate) fn lora_exports_for_scratch(&self, scratch_id: &str) -> Result<Vec<LoraExport>> {
        read_list(
            &self.conn,
            "SELECT body FROM lora_exports WHERE scratch_id=? ORDER BY rowid DESC",
            [scratch_id],
        )
    }

    pub(crate) fn lora_export_count(&self) -> Result<u32> {
        Ok(self
            .conn
            .query_row("SELECT count(*) FROM lora_exports", [], |r| r.get(0))?)
    }
}
