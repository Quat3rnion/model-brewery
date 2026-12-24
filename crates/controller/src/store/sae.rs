use super::{Result, Store, encode, read_list, read_one};
use crate::{
    idempotency::{self, Submission},
    sae::Artifact,
};
use rusqlite::{Connection, OptionalExtension as _, params};
use sha2::{Digest as _, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::Write as _,
    os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _},
    path::{Path, PathBuf},
};

/// Weights live in files beside the database. The `weights` column stays in
/// the table for old rows and is empty after the move.
const DIRECTORY: &str = "weights";

pub(super) fn install(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS sae_versions(
           id TEXT NOT NULL, version INTEGER NOT NULL, body TEXT NOT NULL, weights BLOB NOT NULL,
           PRIMARY KEY(id, version)
         );",
    )?;
    migrate(conn, "sae_versions", "'sae-' || id || '-' || version")
}

/// Move the weights of earlier releases into files. Each row is safe to repeat:
/// the file is durable before the column is emptied.
pub(super) fn migrate(conn: &Connection, table: &str, name: &str) -> Result<()> {
    let database = conn.path().ok_or("the database has no path")?;
    let directory = Path::new(database).with_file_name(DIRECTORY);
    let rows = conn
        .prepare(&format!(
            "SELECT rowid, {name} || '.safetensors', json_extract(body, '$.weights_sha256')
             FROM {table} WHERE length(weights) > 0"
        ))?
        .query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    for (rowid, file, digest) in rows {
        let weights: Vec<u8> = conn.query_row(
            &format!("SELECT weights FROM {table} WHERE rowid=?"),
            [rowid],
            |row| row.get(0),
        )?;
        if format!("{:x}", Sha256::digest(&weights)) != digest {
            // Keep the only copy of bytes that do not match their record.
            eprintln!("Kept {file} in the database: its digest does not match");
            continue;
        }
        publish(&directory, &file, &weights)?;
        conn.execute(
            &format!("UPDATE {table} SET weights=x'' WHERE rowid=?"),
            [rowid],
        )?;
    }
    Ok(())
}

/// Write one file atomically and durably, readable by the controller only.
fn publish(directory: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(directory)?;
    let temporary = directory.join(format!(".{name}.tmp"));
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&temporary)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    fs::rename(&temporary, directory.join(name))?;
    File::open(directory)?.sync_all()?;
    if let Some(parent) = directory.parent() {
        File::open(parent)?.sync_all()?;
    }
    Ok(())
}

pub(super) fn delete(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error.into()),
        _ => Ok(()),
    }
}

impl Store {
    pub(super) fn weights_directory(&self) -> PathBuf {
        self.scratch.with_file_name(DIRECTORY)
    }

    pub(super) fn publish_weights(&self, name: &str, bytes: &[u8]) -> Result<()> {
        publish(&self.weights_directory(), name, bytes)
    }

    pub fn sae_weights_path(&self, id: &str, version: u32) -> PathBuf {
        self.weights_directory()
            .join(format!("sae-{id}-{version}.safetensors"))
    }

    pub fn saes(&self) -> Result<Vec<Artifact>> {
        read_list(
            &self.conn,
            "SELECT body FROM sae_versions AS v WHERE version = (
               SELECT max(version) FROM sae_versions
               WHERE id = v.id AND json_extract(body, '$.removed_at_ms') IS NULL
             ) ORDER BY v.rowid",
            [],
        )
    }

    pub fn latest_sae(&self, id: &str) -> Result<Option<Artifact>> {
        read_one(
            &self.conn,
            "SELECT body FROM sae_versions WHERE id=? ORDER BY version DESC LIMIT 1",
            id,
        )
    }

    pub fn sae(&self, id: &str, version: u32) -> Result<Option<Artifact>> {
        let text: Option<String> = self
            .conn
            .query_row(
                "SELECT body FROM sae_versions WHERE id=? AND version=?",
                params![id, version],
                |row| row.get(0),
            )
            .optional()?;
        Ok(text.map(|text| serde_json::from_str(&text)).transpose()?)
    }

    pub fn insert_sae(
        &mut self,
        a: &Artifact,
        weights: &[u8],
        submission: Option<&Submission<'_>>,
    ) -> Result<()> {
        // A failed insert leaves only a file that the same version overwrites.
        self.publish_weights(&format!("sae-{}-{}.safetensors", a.id, a.version), weights)?;
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO sae_versions(id, version, body, weights) VALUES(?, ?, ?, x'')",
            params![a.id, a.version, encode(a)?],
        )?;
        idempotency::record(&tx, submission, &format!("{}/{}", a.id, a.version))?;
        tx.commit()?;
        Ok(())
    }

    /// Delete the weights of one version. The record stays, so the version
    /// number is not used again.
    pub fn remove_sae(&self, a: &Artifact) -> Result<()> {
        self.conn.execute(
            "UPDATE sae_versions SET body=?3, weights=x'' WHERE id=?1 AND version=?2",
            params![a.id, a.version, encode(a)?],
        )?;
        delete(&self.sae_weights_path(&a.id, a.version))
    }
}
