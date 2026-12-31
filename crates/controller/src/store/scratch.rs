//! Scratch revision listing, the revision limit and retention queries.
use super::{Result, Store, read_list};
use crate::scratch::Revision;
use brewery_worker::{
    contrastive_lora, heretic, hgn_edit, locate_edit, weight_source::scratch::indexed,
};
use rusqlite::params;

/// Published revisions (they keep a Library ID) and every ancestor of one.
const KEPT: &str = "WITH RECURSIVE kept(id) AS (
    SELECT id FROM scratch_revisions WHERE json_extract(body,'$.library_model_id') IS NOT NULL
    UNION SELECT s.parent_id FROM scratch_revisions s JOIN kept k ON s.id=k.id)";

impl Store {
    /// Listed revisions: live ones, and published lineage whose files are gone.
    pub fn scratches(&self) -> Result<Vec<Revision>> {
        read_list(
            &self.conn,
            "SELECT body FROM scratch_revisions WHERE state <> 'discarded'
             OR json_extract(body,'$.files_discarded_at_ms') IS NOT NULL ORDER BY rowid",
            [],
        )
    }

    /// Revisions that count against the limit. Published lineage does not.
    pub fn scratch_count(&self) -> Result<u32> {
        Ok(self.conn.query_row(
            &format!(
                "{KEPT} SELECT count(*) FROM scratch_revisions
                 WHERE state <> 'discarded' AND id NOT IN (SELECT id FROM kept)"
            ),
            [],
            |row| row.get(0),
        )?)
    }

    /// The count plus one place for each queued or running job that adds a revision.
    pub fn scratch_reserved(&self) -> Result<u32> {
        let pending: u32 = self.conn.query_row(
            "SELECT count(*) FROM jobs WHERE state IN ('queued','running')
             AND json_extract(body,'$.kind') IN (?1,?2,?3,?4,?5,?6)",
            params![
                locate_edit::JOB,
                heretic::RUN,
                heretic::REPRODUCE,
                hgn_edit::JOB,
                indexed::JOB,
                contrastive_lora::JOB
            ],
            |row| row.get(0),
        )?;
        Ok(self.scratch_count()?.saturating_add(pending))
    }

    pub fn scratch_is_published_lineage(&self, id: &str) -> Result<bool> {
        Ok(self.conn.query_row(
            &format!("{KEPT} SELECT EXISTS(SELECT 1 FROM kept WHERE id=?1)"),
            [id],
            |row| row.get(0),
        )?)
    }

    /// True while a queued or running job or conversion reads a file below
    /// `directory` or the published Library entry.
    pub fn scratch_files_in_use(&self, directory: &str, library: Option<&str>) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM jobs j, json_each(j.envelope,'$.inputs') i
                 WHERE j.state IN ('queued','running')
                 AND (instr(json_extract(i.value,'$.path'), ?1) = 1
                      OR json_extract(i.value,'$.id') = ?2))
             OR EXISTS(SELECT 1 FROM conversions c, json_each(c.body,'$.input_ids') i
                 WHERE c.state IN ('queued','running') AND i.value = ?2)",
            params![format!("{directory}/"), library],
            |row| row.get(0),
        )?)
    }
}
