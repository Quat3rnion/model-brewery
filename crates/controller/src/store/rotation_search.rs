use super::{Result, Store, read_list, read_one};
use crate::{idempotency, idempotency::Submission, scratch::rotation_search::Campaign};
use rusqlite::{Connection, OptionalExtension, Transaction, params};

pub(super) fn install(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS rotation_searches(id TEXT PRIMARY KEY, body TEXT NOT NULL);",
    )
}

impl Store {
    pub(crate) fn insert_rotation_search(
        tx: &Transaction<'_>,
        campaign: &Campaign,
        submission: Option<&Submission<'_>>,
    ) -> Result<()> {
        tx.execute(
            "INSERT INTO rotation_searches(id, body) VALUES(?1, ?2)",
            params![campaign.id, serde_json::to_string(campaign)?],
        )?;
        idempotency::record(tx, submission, &campaign.id)?;
        Ok(())
    }

    pub(crate) fn put_rotation_search(&self, campaign: &Campaign) -> Result<()> {
        self.conn.execute(
            "UPDATE rotation_searches SET body=?2 WHERE id=?1",
            params![campaign.id, serde_json::to_string(campaign)?],
        )?;
        Ok(())
    }

    pub(crate) fn rotation_search(&self, id: &str) -> Result<Option<Campaign>> {
        read_one(
            &self.conn,
            "SELECT body FROM rotation_searches WHERE id=?",
            id,
        )
    }

    /// Every search, newest first: an old one can still run or protect files.
    pub(crate) fn rotation_searches(&self) -> Result<Vec<Campaign>> {
        read_list(
            &self.conn,
            "SELECT body FROM rotation_searches ORDER BY rowid DESC",
            [],
        )
    }

    /// The newest ones, for the list route.
    pub(crate) fn recent_rotation_searches(&self) -> Result<Vec<Campaign>> {
        read_list(
            &self.conn,
            "SELECT body FROM rotation_searches ORDER BY rowid DESC LIMIT 100",
            [],
        )
    }

    /// The resource that was committed under one idempotency key of a search.
    pub(crate) fn submitted(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .conn
            .query_row(
                "SELECT resource_id FROM idempotent_submissions WHERE key=?",
                [key],
                |row| row.get(0),
            )
            .optional()?)
    }
}
