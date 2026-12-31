use super::{Result, Store, encode, read_list, read_one};
use crate::domain::now;
use crate::flow::{Flow, FlowStatus, FlowStep};
use crate::idempotency::{self, Submission};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub(super) fn install(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS flows(
             id TEXT PRIMARY KEY NOT NULL,
             status TEXT NOT NULL,
             created_at_ms INTEGER NOT NULL,
             updated_at_ms INTEGER NOT NULL,
             body TEXT NOT NULL
         );
         CREATE INDEX IF NOT EXISTS flows_status ON flows(status, updated_at_ms);
         CREATE TABLE IF NOT EXISTS flow_steps(
             flow_id TEXT NOT NULL REFERENCES flows(id) ON DELETE CASCADE,
             ordinal INTEGER NOT NULL,
             step_id TEXT NOT NULL,
             kind TEXT NOT NULL,
             status TEXT NOT NULL,
             body TEXT NOT NULL,
             PRIMARY KEY(flow_id, step_id)
         );
         CREATE INDEX IF NOT EXISTS flow_steps_order ON flow_steps(flow_id, ordinal);",
    )
}

#[derive(Deserialize, Serialize)]
struct FlowHeader {
    id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    status: FlowStatus,
    #[serde(default)]
    preauthorize_publish: bool,
    #[serde(default = "crate::flow::default_true")]
    fail_fast: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    authorized_by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    authorized_at_ms: Option<u64>,
    qualification: String,
    created_at_ms: u64,
    updated_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    finished_at_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

impl FlowHeader {
    fn from_flow(flow: &Flow) -> Self {
        Self {
            id: flow.id.clone(),
            name: flow.name.clone(),
            status: flow.status,
            preauthorize_publish: flow.preauthorize_publish,
            fail_fast: flow.fail_fast,
            authorized_by: flow.authorized_by.clone(),
            authorized_at_ms: flow.authorized_at_ms,
            qualification: flow.qualification.clone(),
            created_at_ms: flow.created_at_ms,
            updated_at_ms: flow.updated_at_ms,
            finished_at_ms: flow.finished_at_ms,
            error: flow.error.clone(),
        }
    }

    fn into_flow(self, steps: Vec<FlowStep>) -> Flow {
        Flow {
            id: self.id,
            name: self.name,
            status: self.status,
            preauthorize_publish: self.preauthorize_publish,
            fail_fast: self.fail_fast,
            authorized_by: self.authorized_by,
            authorized_at_ms: self.authorized_at_ms,
            qualification: self.qualification,
            created_at_ms: self.created_at_ms,
            updated_at_ms: self.updated_at_ms,
            finished_at_ms: self.finished_at_ms,
            error: self.error,
            steps,
        }
    }
}

impl Store {
    pub fn create_flow(&mut self, flow: &Flow, submission: Option<&Submission<'_>>) -> Result<()> {
        let header = FlowHeader::from_flow(flow);
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO flows(id, status, created_at_ms, updated_at_ms, body)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                flow.id,
                flow.status.key(),
                i64::try_from(flow.created_at_ms)?,
                i64::try_from(flow.updated_at_ms)?,
                encode(&header)?,
            ],
        )?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO flow_steps(flow_id, ordinal, step_id, kind, status, body)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )?;
            for (ordinal, step) in flow.steps.iter().enumerate() {
                stmt.execute(params![
                    flow.id,
                    i64::try_from(ordinal)?,
                    step.step_id,
                    step.kind.key(),
                    step.status.key(),
                    encode(step)?,
                ])?;
            }
        }
        idempotency::record(&tx, submission, &flow.id)?;
        tx.commit()?;
        Ok(())
    }

    pub fn flow(&self, id: &str) -> Result<Option<Flow>> {
        let Some(header): Option<FlowHeader> =
            read_one(&self.conn, "SELECT body FROM flows WHERE id = ?", id)?
        else {
            return Ok(None);
        };
        let steps: Vec<FlowStep> = read_list(
            &self.conn,
            "SELECT body FROM flow_steps WHERE flow_id = ? ORDER BY ordinal",
            [id],
        )?;
        Ok(Some(header.into_flow(steps)))
    }

    /// Flows older than `cursor`, newest first.
    pub fn list_flows(&self, cursor: Option<&str>, limit: usize) -> Result<Vec<Flow>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let headers: Vec<FlowHeader> = read_list(
            &self.conn,
            "SELECT body FROM flows
             WHERE ?1 IS NULL OR rowid < (SELECT rowid FROM flows WHERE id = ?1)
             ORDER BY rowid DESC LIMIT ?2",
            params![cursor, i64::try_from(limit)?],
        )?;
        self.load_steps_for_headers(headers)
    }

    /// Non-terminal flows in creation order for background reconciliation.
    pub fn active_flows(&self) -> Result<Vec<Flow>> {
        let headers: Vec<FlowHeader> = read_list(
            &self.conn,
            "SELECT body FROM flows
             WHERE status IN ('running', 'awaiting_approval')
             ORDER BY rowid ASC",
            [],
        )?;
        self.load_steps_for_headers(headers)
    }

    fn load_steps_for_headers(&self, headers: Vec<FlowHeader>) -> Result<Vec<Flow>> {
        if headers.is_empty() {
            return Ok(Vec::new());
        }
        let ids: Vec<&str> = headers.iter().map(|h| h.id.as_str()).collect();
        let mut by_flow: HashMap<String, Vec<FlowStep>> = HashMap::with_capacity(ids.len());
        let mut stmt = self.conn.prepare(
            "SELECT flow_id, body FROM flow_steps
             WHERE flow_id IN (SELECT value FROM json_each(?1))
             ORDER BY flow_id, ordinal",
        )?;
        let rows = stmt.query_map([serde_json::to_string(&ids)?], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        for row in rows {
            let (flow_id, body) = row?;
            match serde_json::from_str::<FlowStep>(&body) {
                Ok(step) => by_flow.entry(flow_id).or_default().push(step),
                Err(error) => eprintln!("Skipped an unreadable stored row: {error}"),
            }
        }
        Ok(headers
            .into_iter()
            .map(|header| {
                let steps = by_flow.remove(&header.id).unwrap_or_default();
                header.into_flow(steps)
            })
            .collect())
    }

    pub fn update_flow_step(&mut self, flow_id: &str, step: &FlowStep) -> Result<()> {
        let updated_at_ms = now();
        let tx = self.conn.transaction()?;
        let Some(mut header): Option<FlowHeader> =
            read_one(&tx, "SELECT body FROM flows WHERE id = ?", flow_id)?
        else {
            return Err("flow is missing".into());
        };
        if tx.execute(
            "UPDATE flow_steps SET status = ?1, body = ?2 WHERE flow_id = ?3 AND step_id = ?4",
            params![step.status.key(), encode(step)?, flow_id, step.step_id],
        )? != 1
        {
            return Err("flow step is missing".into());
        }
        header.updated_at_ms = updated_at_ms;
        tx.execute(
            "UPDATE flows SET updated_at_ms = ?1, body = ?2 WHERE id = ?3",
            params![i64::try_from(updated_at_ms)?, encode(&header)?, flow_id],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn update_flow_status(
        &mut self,
        flow_id: &str,
        status: FlowStatus,
        error: Option<&str>,
        finished_at_ms: Option<u64>,
    ) -> Result<()> {
        let updated_at_ms = now();
        let tx = self.conn.transaction()?;
        let Some(mut header): Option<FlowHeader> =
            read_one(&tx, "SELECT body FROM flows WHERE id = ?", flow_id)?
        else {
            return Err("flow is missing".into());
        };
        header.status = status;
        header.error = error.map(str::to_owned);
        header.finished_at_ms = finished_at_ms;
        header.updated_at_ms = updated_at_ms;
        tx.execute(
            "UPDATE flows SET status = ?1, updated_at_ms = ?2, body = ?3 WHERE id = ?4",
            params![
                status.key(),
                i64::try_from(updated_at_ms)?,
                encode(&header)?,
                flow_id
            ],
        )?;
        tx.commit()?;
        Ok(())
    }
}
