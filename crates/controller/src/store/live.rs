use super::{Result, Store, encode, read_list, read_one};
use crate::live::{
    INTERRUPTED_SESSION_MESSAGE, LiveEditRecord, LiveSelfEditRunRecord, LiveSessionRecord,
};
use rusqlite::{Connection, params};

pub(super) fn install(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS live_sessions(
             id TEXT PRIMARY KEY NOT NULL,
             state TEXT NOT NULL,
             body TEXT NOT NULL
         );
         CREATE INDEX IF NOT EXISTS live_sessions_state ON live_sessions(state);
         CREATE TABLE IF NOT EXISTS live_edits(
             seq INTEGER PRIMARY KEY AUTOINCREMENT,
             session_id TEXT NOT NULL,
             edit_id TEXT NOT NULL,
             body TEXT NOT NULL
         );
         CREATE INDEX IF NOT EXISTS live_edits_session ON live_edits(session_id, seq);
         CREATE TABLE IF NOT EXISTS live_self_edit_runs(
             id TEXT PRIMARY KEY NOT NULL,
             session_id TEXT NOT NULL,
             status TEXT NOT NULL,
             body TEXT NOT NULL
         );
         CREATE INDEX IF NOT EXISTS live_self_edit_runs_session
             ON live_self_edit_runs(session_id, id);
         CREATE INDEX IF NOT EXISTS live_self_edit_runs_status
             ON live_self_edit_runs(status);",
    )?;
    // The controller holds its data lock before migrations. Never resume an
    // interrupted live GPU session or self-edit run after a restart.
    conn.execute(
        "UPDATE live_sessions
            SET state = 'failed',
                body = CASE WHEN json_valid(body)
                            THEN json_set(body, '$.status', 'failed', '$.message', ?1, '$.last_error', ?1)
                            ELSE body END
          WHERE state IN ('attaching', 'ready', 'editing', 'restoring')",
        [INTERRUPTED_SESSION_MESSAGE],
    )?;
    conn.execute(
        "UPDATE live_self_edit_runs
            SET status = 'failed',
                body = CASE WHEN json_valid(body)
                            THEN json_set(body, '$.status', 'failed', '$.message', ?1)
                            ELSE body END
          WHERE status = 'running'",
        [INTERRUPTED_SESSION_MESSAGE],
    )?;
    Ok(())
}

#[allow(dead_code)]
impl Store {
    pub fn add_live_session(&mut self, row: &LiveSessionRecord) -> Result<()> {
        self.conn.execute(
            "INSERT INTO live_sessions(id, state, body) VALUES (?1, ?2, ?3)",
            params![row.id, row.status.key(), encode(row)?],
        )?;
        self.notify_feed();
        Ok(())
    }

    pub fn update_live_session(&self, row: &LiveSessionRecord) -> Result<()> {
        let updated = self.conn.execute(
            "UPDATE live_sessions SET state = ?2, body = ?3 WHERE id = ?1",
            params![row.id, row.status.key(), encode(row)?],
        )?;
        if updated != 1 {
            return Err("live session is missing".into());
        }
        self.notify_feed();
        Ok(())
    }

    pub fn live_session(&self, id: &str) -> Result<Option<LiveSessionRecord>> {
        read_one(
            &self.conn,
            "SELECT body FROM live_sessions WHERE id = ?",
            id,
        )
    }

    pub fn live_sessions(&self) -> Result<Vec<LiveSessionRecord>> {
        read_list(
            &self.conn,
            "SELECT body FROM live_sessions ORDER BY rowid DESC",
            [],
        )
    }

    pub fn add_live_edit(&mut self, row: &LiveEditRecord) -> Result<i64> {
        let mut stored = row.clone();
        stored.seq = None;
        self.conn.execute(
            "INSERT INTO live_edits(session_id, edit_id, body) VALUES (?1, ?2, ?3)",
            params![row.session_id, row.edit_id, encode(&stored)?],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn live_edits(&self, session_id: &str) -> Result<Vec<LiveEditRecord>> {
        let mut stmt = self
            .conn
            .prepare("SELECT seq, body FROM live_edits WHERE session_id = ?1 ORDER BY seq ASC")?;
        let rows = stmt.query_map([session_id], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (seq, body) = row?;
            match serde_json::from_str::<LiveEditRecord>(&body) {
                Ok(mut edit) => {
                    edit.seq = Some(seq);
                    out.push(edit);
                }
                Err(error) => eprintln!("Skipped an unreadable stored row: {error}"),
            }
        }
        Ok(out)
    }

    pub fn add_live_self_edit_run(&mut self, row: &LiveSelfEditRunRecord) -> Result<()> {
        self.conn.execute(
            "INSERT INTO live_self_edit_runs(id, session_id, status, body)
             VALUES (?1, ?2, ?3, ?4)",
            params![row.id, row.session_id, row.status.key(), encode(row)?],
        )?;
        self.notify_feed();
        Ok(())
    }

    pub fn update_live_self_edit_run(&self, row: &LiveSelfEditRunRecord) -> Result<()> {
        let updated = self.conn.execute(
            "UPDATE live_self_edit_runs
                SET session_id = ?2, status = ?3, body = ?4
              WHERE id = ?1",
            params![row.id, row.session_id, row.status.key(), encode(row)?],
        )?;
        if updated != 1 {
            return Err("live self-edit run is missing".into());
        }
        self.notify_feed();
        Ok(())
    }

    pub fn live_self_edit_run(&self, id: &str) -> Result<Option<LiveSelfEditRunRecord>> {
        read_one(
            &self.conn,
            "SELECT body FROM live_self_edit_runs WHERE id = ?",
            id,
        )
    }

    pub fn live_self_edit_runs(
        &self,
        session_id: Option<&str>,
    ) -> Result<Vec<LiveSelfEditRunRecord>> {
        match session_id {
            Some(sid) => read_list(
                &self.conn,
                "SELECT body FROM live_self_edit_runs WHERE session_id = ?1 ORDER BY rowid DESC",
                [sid],
            ),
            None => read_list(
                &self.conn,
                "SELECT body FROM live_self_edit_runs ORDER BY rowid DESC",
                [],
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feed::Batch;
    use crate::live::{LiveRunStatus, LiveSessionStatus};
    use brewery_live_daemon::protocol::{CheckpointFormat, NOT_RELEASE_QUALIFIED, SessionMode};
    use serde_json::json;
    use std::{fs::Permissions, os::unix::fs::PermissionsExt};

    fn temp_store() -> (tempfile::TempDir, Store) {
        let dir = tempfile::Builder::new()
            .permissions(Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let store = Store::open(dir.path()).unwrap();
        (dir, store)
    }

    fn sample_session(id: &str, status: LiveSessionStatus) -> LiveSessionRecord {
        LiveSessionRecord {
            id: id.into(),
            daemon_session_id: Some(format!("d-{id}")),
            host_id: "local".into(),
            mode: SessionMode::Attach,
            status,
            container_id: "cid-1".into(),
            container_name: "halogen-test".into(),
            checkpoint_path: "/models/test.hgn".into(),
            checkpoint_format: CheckpointFormat::Hgn,
            api_port: 18080,
            self_edit_allowed: true,
            cache_blocking_reason: None,
            prompt_cache_mode: "0".into(),
            cache_dir_set: false,
            total_tensors: 100,
            mapped_tensors: 100,
            editable_tensors: 80,
            readonly_tensors: 20,
            modified_tensors: Vec::new(),
            lease_ttl_secs: 60,
            lease_expires_at_ms: 5000,
            created_at_ms: 1000,
            updated_at_ms: 1000,
            message: None,
            last_error: None,
            release_qualified: false,
            qualification_notice: NOT_RELEASE_QUALIFIED.into(),
        }
    }

    fn sample_run(id: &str, session_id: &str, status: LiveRunStatus) -> LiveSelfEditRunRecord {
        LiveSelfEditRunRecord {
            id: id.into(),
            session_id: session_id.into(),
            status,
            config: json!({ "max_steps": 3 }),
            summary: None,
            steps: Vec::new(),
            random_controls: Vec::new(),
            message: None,
            created_at_ms: 1000,
            updated_at_ms: 1000,
            finished_at_ms: None,
            release_qualified: false,
            qualification_notice: NOT_RELEASE_QUALIFIED.into(),
        }
    }

    #[test]
    fn live_crud_ordered_edits_and_feed_triggers() {
        let (_dir, mut store) = temp_store();
        let start_cursor = store.feed_cursor().unwrap();

        let mut sess = sample_session("ls-1", LiveSessionStatus::Attaching);
        store.add_live_session(&sess).unwrap();
        assert_eq!(store.live_session("ls-1").unwrap(), Some(sess.clone()));
        assert_eq!(store.live_sessions().unwrap().len(), 1);

        sess.status = LiveSessionStatus::Ready;
        sess.modified_tensors.push("blk.0.attn_q.weight".into());
        sess.updated_at_ms = 2000;
        store.update_live_session(&sess).unwrap();
        assert_eq!(
            store.live_session("ls-1").unwrap().unwrap().status,
            LiveSessionStatus::Ready
        );

        let e1 = LiveEditRecord {
            seq: None,
            session_id: "ls-1".into(),
            edit_id: "edit-a".into(),
            tensor: "blk.0.attn_q.weight".into(),
            op: "add_rank1".into(),
            params: json!({ "alpha": 0.1 }),
            bytes_modified: 32,
            requested_norm: 1.0,
            stored_norm: 0.99,
            max_quant_error: 0.01,
            spill_check_ok: true,
            patches: Vec::new(),
            undone: false,
            created_at_ms: 2100,
        };
        let mut e2 = e1.clone();
        e2.edit_id = "edit-b".into();
        e2.created_at_ms = 2200;
        let seq1 = store.add_live_edit(&e1).unwrap();
        let seq2 = store.add_live_edit(&e2).unwrap();
        assert!(seq2 > seq1);

        let edits = store.live_edits("ls-1").unwrap();
        assert_eq!(edits.len(), 2);
        assert_eq!(edits[0].seq, Some(seq1));
        assert_eq!(edits[0].edit_id, "edit-a");
        assert_eq!(edits[1].seq, Some(seq2));
        assert_eq!(edits[1].edit_id, "edit-b");
        assert!(store.live_edits("other").unwrap().is_empty());

        let mut run = sample_run("lr-1", "ls-1", LiveRunStatus::Running);
        store.add_live_self_edit_run(&run).unwrap();
        assert_eq!(
            store.live_self_edit_run("lr-1").unwrap().unwrap().status,
            LiveRunStatus::Running
        );
        run.status = LiveRunStatus::Succeeded;
        run.finished_at_ms = Some(3000);
        store.update_live_self_edit_run(&run).unwrap();
        assert_eq!(store.live_self_edit_runs(Some("ls-1")).unwrap().len(), 1);
        assert!(store.live_self_edit_runs(Some("other")).unwrap().is_empty());
        assert_eq!(store.live_self_edit_runs(None).unwrap().len(), 1);

        let Batch::Changes(changes) = store.feed_batch(start_cursor).unwrap() else {
            panic!("expected feed changes");
        };
        let kinds: Vec<String> = changes
            .iter()
            .map(|c| {
                let v = serde_json::to_value(c).unwrap();
                format!(
                    "{}:{}:{}",
                    v["kind"].as_str().unwrap(),
                    v["entity_id"].as_str().unwrap(),
                    v["state"].as_str().unwrap_or("")
                )
            })
            .collect();
        assert_eq!(
            kinds,
            vec![
                "live.session.created:ls-1:attaching",
                "live.session.updated:ls-1:ready",
                "live.run.created:lr-1:running",
                "live.run.updated:lr-1:succeeded",
            ]
        );
    }

    #[test]
    fn startup_recovery_fails_interrupted_live_sessions_and_runs() {
        let dir = tempfile::Builder::new()
            .permissions(Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        {
            let mut store = Store::open(dir.path()).unwrap();
            for (id, status) in [
                ("s-attaching", LiveSessionStatus::Attaching),
                ("s-ready", LiveSessionStatus::Ready),
                ("s-editing", LiveSessionStatus::Editing),
                ("s-restoring", LiveSessionStatus::Restoring),
                ("s-closed", LiveSessionStatus::Closed),
                ("s-expired", LiveSessionStatus::Expired),
            ] {
                store.add_live_session(&sample_session(id, status)).unwrap();
            }
            store
                .add_live_self_edit_run(&sample_run(
                    "r-running",
                    "s-editing",
                    LiveRunStatus::Running,
                ))
                .unwrap();
            store
                .add_live_self_edit_run(&sample_run("r-done", "s-closed", LiveRunStatus::Succeeded))
                .unwrap();
        }

        let reopened = Store::open(dir.path()).unwrap();
        for id in ["s-attaching", "s-ready", "s-editing", "s-restoring"] {
            let s = reopened.live_session(id).unwrap().unwrap();
            assert_eq!(s.status, LiveSessionStatus::Failed, "session {id}");
            assert_eq!(s.message.as_deref(), Some(INTERRUPTED_SESSION_MESSAGE));
            assert_eq!(s.last_error.as_deref(), Some(INTERRUPTED_SESSION_MESSAGE));
        }
        assert_eq!(
            reopened.live_session("s-closed").unwrap().unwrap().status,
            LiveSessionStatus::Closed
        );
        assert_eq!(
            reopened.live_session("s-expired").unwrap().unwrap().status,
            LiveSessionStatus::Expired
        );
        let r_running = reopened.live_self_edit_run("r-running").unwrap().unwrap();
        assert_eq!(r_running.status, LiveRunStatus::Failed);
        assert_eq!(
            r_running.message.as_deref(),
            Some(INTERRUPTED_SESSION_MESSAGE)
        );
        assert_eq!(
            reopened
                .live_self_edit_run("r-done")
                .unwrap()
                .unwrap()
                .status,
            LiveRunStatus::Succeeded
        );
    }
}
