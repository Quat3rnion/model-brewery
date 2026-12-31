use crate::App;
use axum::response::sse::Event;
use futures_util::{Stream, StreamExt as _, stream};
use rusqlite::{Connection, params};
use serde::Serialize;
use std::{io, sync::Arc, time::Duration};
use tokio::{sync::OwnedSemaphorePermit, time::sleep};

pub const SUBSCRIBERS: usize = 16;
pub const HEARTBEAT: Duration = Duration::from_secs(15);
const FALLBACK_POLL: Duration = Duration::from_secs(2);
const RETAIN: i64 = 1024;
const BATCH: i64 = 128;

pub fn install(conn: &Connection) -> rusqlite::Result<()> {
    let tx = conn.unchecked_transaction()?;
    // This is an invalidation journal, separate from full immutable job logs.
    // Only IDs, change kinds, and current job states are persisted here.
    tx.execute_batch(&format!(
        "CREATE TABLE IF NOT EXISTS state_feed (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT NOT NULL,
            entity_id TEXT NOT NULL,
            state TEXT
        );
        CREATE TRIGGER IF NOT EXISTS state_feed_retain AFTER INSERT ON state_feed BEGIN
            DELETE FROM state_feed WHERE id <= NEW.id - {RETAIN};
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_model_insert AFTER INSERT ON models BEGIN
            INSERT INTO state_feed(kind, entity_id) VALUES ('model.created', NEW.id);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_model_delete AFTER DELETE ON models BEGIN
            INSERT INTO state_feed(kind, entity_id) VALUES ('model.deleted', OLD.id);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_model_update AFTER UPDATE OF body ON models BEGIN
            INSERT INTO state_feed(kind, entity_id) VALUES ('model.updated', NEW.id);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_prompt_insert AFTER INSERT ON prompts BEGIN
            INSERT INTO state_feed(kind, entity_id) VALUES ('prompt.created', NEW.id);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_prompt_update AFTER UPDATE OF body ON prompts
        WHEN OLD.body IS NOT NEW.body BEGIN
            INSERT INTO state_feed(kind, entity_id) VALUES ('prompt.updated', NEW.id);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_prompt_delete AFTER DELETE ON prompts BEGIN
            INSERT INTO state_feed(kind, entity_id) VALUES ('prompt.deleted', OLD.id);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_job_insert AFTER INSERT ON jobs BEGIN
            INSERT INTO state_feed(kind, entity_id, state) VALUES ('job.created', NEW.id, NEW.state);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_job_update AFTER UPDATE ON jobs
        WHEN OLD.state IS NOT NEW.state OR OLD.body IS NOT NEW.body OR OLD.result IS NOT NEW.result
        BEGIN
            INSERT INTO state_feed(kind, entity_id, state) VALUES ('job.updated', NEW.id, NEW.state);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_conversion_insert AFTER INSERT ON conversions BEGIN
            INSERT INTO state_feed(kind, entity_id, state)
                VALUES ('conversion.created', NEW.id, NEW.state);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_conversion_update AFTER UPDATE ON conversions
        WHEN OLD.state IS NOT NEW.state OR OLD.body IS NOT NEW.body BEGIN
            INSERT INTO state_feed(kind, entity_id, state)
                VALUES ('conversion.updated', NEW.id, NEW.state);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_scratch_insert AFTER INSERT ON scratch_revisions BEGIN
            INSERT INTO state_feed(kind, entity_id, state)
                VALUES ('scratch.created', NEW.id, NEW.state);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_scratch_update AFTER UPDATE ON scratch_revisions
        WHEN OLD.state IS NOT NEW.state OR OLD.body IS NOT NEW.body BEGIN
            INSERT INTO state_feed(kind, entity_id, state)
                VALUES ('scratch.updated', NEW.id, NEW.state);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_finding_insert AFTER INSERT ON findings BEGIN
            INSERT INTO state_feed(kind, entity_id) VALUES ('finding.created', NEW.id);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_finding_update AFTER UPDATE ON findings
        WHEN OLD.body IS NOT NEW.body BEGIN
            INSERT INTO state_feed(kind, entity_id) VALUES ('finding.updated', NEW.id);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_flow_insert AFTER INSERT ON flows BEGIN
            INSERT INTO state_feed(kind, entity_id, state)
                VALUES ('flow.created', NEW.id, NEW.status);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_flow_update AFTER UPDATE ON flows BEGIN
            INSERT INTO state_feed(kind, entity_id, state)
                VALUES ('flow.updated', NEW.id, NEW.status);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_live_session_insert AFTER INSERT ON live_sessions BEGIN
            INSERT INTO state_feed(kind, entity_id, state)
                VALUES ('live.session.created', NEW.id, NEW.state);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_live_session_update AFTER UPDATE ON live_sessions
        WHEN OLD.state IS NOT NEW.state OR OLD.body IS NOT NEW.body BEGIN
            INSERT INTO state_feed(kind, entity_id, state)
                VALUES ('live.session.updated', NEW.id, NEW.state);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_live_run_insert AFTER INSERT ON live_self_edit_runs BEGIN
            INSERT INTO state_feed(kind, entity_id, state)
                VALUES ('live.run.created', NEW.id, NEW.status);
        END;
        CREATE TRIGGER IF NOT EXISTS state_feed_live_run_update AFTER UPDATE ON live_self_edit_runs
        WHEN OLD.status IS NOT NEW.status OR OLD.body IS NOT NEW.body BEGIN
            INSERT INTO state_feed(kind, entity_id, state)
                VALUES ('live.run.updated', NEW.id, NEW.status);
        END;"
    ))?;
    tx.commit()
}

pub fn cursor(conn: &Connection) -> rusqlite::Result<i64> {
    conn.query_row("SELECT COALESCE(MAX(id), 0) FROM state_feed", [], |row| {
        row.get(0)
    })
}

#[derive(Serialize)]
pub struct Change {
    id: i64,
    kind: String,
    entity_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    state: Option<String>,
}

pub enum Batch {
    Changes(Vec<Change>),
    Resync {
        reason: &'static str,
        event_cursor: i64,
    },
}

pub fn batch(conn: &Connection, after: i64) -> rusqlite::Result<Batch> {
    // One SQLite read snapshot for the retention boundary and corresponding rows.
    let tx = conn.unchecked_transaction()?;
    let tip: i64 = tx.query_row("SELECT COALESCE(MAX(id), 0) FROM state_feed", [], |row| {
        row.get(0)
    })?;
    if after > tip {
        return Ok(Batch::Resync {
            reason: "ahead",
            event_cursor: tip,
        });
    }
    // `state_feed_retain` deletes `id <= NEW.id - RETAIN`. Any gap above that
    // boundary comes from a rolled-back SQLite transaction consuming an
    // AUTOINCREMENT ID, not from evicted history.
    let pruned_through = tip.saturating_sub(RETAIN);
    if after < pruned_through {
        return Ok(Batch::Resync {
            reason: "stale",
            event_cursor: tip,
        });
    }
    let mut stmt = tx.prepare(
        "SELECT id, kind, entity_id, state FROM state_feed WHERE id > ? ORDER BY id LIMIT ?",
    )?;
    let mut changes = Vec::new();
    let mut rows = stmt.query(params![after, BATCH])?;
    while let Some(row) = rows.next()? {
        changes.push(Change {
            id: row.get(0)?,
            kind: row.get(1)?,
            entity_id: row.get(2)?,
            state: row.get(3)?,
        });
    }
    Ok(Batch::Changes(changes))
}

struct Subscription {
    app: Arc<App>,
    _permit: OwnedSemaphorePermit,
    after: i64,
    pending: std::vec::IntoIter<Change>,
    closed: bool,
}

pub fn subscribe(
    app: Arc<App>,
    permit: OwnedSemaphorePermit,
    after: i64,
) -> impl Stream<Item = io::Result<Event>> + Send + 'static {
    let state = Subscription {
        app,
        _permit: permit,
        after,
        pending: Vec::new().into_iter(),
        closed: false,
    };
    stream::unfold(state, |mut state| async move {
        if state.closed {
            return None;
        }
        let result = loop {
            if let Some(change) = state.pending.next() {
                state.after = change.id;
                break json_event(
                    Event::default().event("change").id(change.id.to_string()),
                    change,
                );
            }
            let notified = state.app.store.feed_notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let batch = state
                .app
                .read_store(|store| store.feed_batch(state.after))
                .map_err(io::Error::other);
            match batch {
                Ok(Batch::Changes(changes)) if changes.is_empty() => {
                    tokio::select! {
                        () = notified => {}
                        () = sleep(FALLBACK_POLL) => {}
                    }
                }
                Ok(Batch::Changes(changes)) => state.pending = changes.into_iter(),
                Ok(Batch::Resync {
                    reason,
                    event_cursor,
                }) => {
                    state.closed = true;
                    break json_event(
                        Event::default().event("resync"),
                        serde_json::json!({
                            "reason": reason, "event_cursor": event_cursor,
                        }),
                    );
                }
                Err(error) => {
                    state.closed = true;
                    eprintln!("controller feed read error: {error}");
                    break Err(io::Error::other("state feed unavailable"));
                }
            }
        };
        Some((result, state))
    })
}

/// Drop the source, and so its subscriber slot, when the client does not take
/// an item within `limit`. A client that stops reading stalls the HTTP write,
/// and the server then does not poll the response body.
pub fn bounded<S>(source: S, limit: Duration) -> impl Stream<Item = S::Item> + Send
where
    S: Stream + Send + 'static,
    S::Item: Send,
{
    let (sender, mut receiver) = tokio::sync::mpsc::channel(1);
    tokio::spawn(async move {
        let mut source = std::pin::pin!(source);
        loop {
            let item = tokio::select! {
                item = source.next() => item,
                () = sender.closed() => None,
            };
            let Some(item) = item else { break };
            if sender.send_timeout(item, limit).await.is_err() {
                break;
            }
        }
    });
    stream::poll_fn(move |context| receiver.poll_recv(context))
}

fn json_event(event: Event, value: impl Serialize) -> io::Result<Event> {
    event.json_data(value).map_err(io::Error::other)
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Held(Arc<std::sync::atomic::AtomicBool>);
    impl Drop for Held {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn a_subscriber_that_stops_reading_releases_its_slot() {
        let released = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let source = stream::unfold(Held(released.clone()), |held| async { Some((1, held)) });
        let mut client = Box::pin(bounded(source, Duration::from_millis(50)));
        assert_eq!(client.next().await, Some(1));
        sleep(Duration::from_millis(300)).await;
        assert!(released.load(std::sync::atomic::Ordering::SeqCst));
    }

    fn feed_db() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE models(id TEXT PRIMARY KEY, body TEXT NOT NULL);
             CREATE TABLE prompts(id TEXT PRIMARY KEY, body TEXT NOT NULL);
             CREATE TABLE jobs(seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, state TEXT NOT NULL, body TEXT NOT NULL, envelope TEXT NOT NULL, result TEXT);
             CREATE TABLE conversions(id TEXT PRIMARY KEY, state TEXT NOT NULL, current_job TEXT NOT NULL, body TEXT NOT NULL);
             CREATE TABLE scratch_revisions(id TEXT PRIMARY KEY, parent_id TEXT NOT NULL, state TEXT NOT NULL, body TEXT NOT NULL);
             CREATE TABLE findings(id TEXT PRIMARY KEY, body TEXT NOT NULL);
             CREATE TABLE flows(id TEXT PRIMARY KEY, status TEXT NOT NULL, body TEXT NOT NULL);
             CREATE TABLE live_sessions(id TEXT PRIMARY KEY NOT NULL, state TEXT NOT NULL, body TEXT NOT NULL);
             CREATE TABLE live_self_edit_runs(id TEXT PRIMARY KEY NOT NULL, session_id TEXT NOT NULL, status TEXT NOT NULL, body TEXT NOT NULL);",
        )
        .unwrap();
        install(&conn).unwrap();
        conn
    }

    #[test]
    fn autoincrement_gaps_do_not_trigger_stale_resync() {
        let mut conn = feed_db();
        // Simulate an AUTOINCREMENT gap at id = 1 before the first committed row (id = 2).
        conn.execute(
            "INSERT INTO sqlite_sequence(name, seq) VALUES ('state_feed', 1)",
            [],
        )
        .unwrap();
        conn.execute("INSERT INTO prompts(id, body) VALUES ('p1', '{}')", [])
            .unwrap();
        match batch(&conn, 0).unwrap() {
            Batch::Changes(changes) => {
                assert_eq!(changes.len(), 1);
                assert_eq!(changes[0].id, 2);
                assert_eq!(changes[0].entity_id, "p1");
            }
            Batch::Resync { reason, .. } => panic!("unexpected resync: {reason}"),
        }

        // Simulate a gap in the middle (skipping id = 3), then commit id = 4.
        conn.execute(
            "UPDATE sqlite_sequence SET seq = seq + 1 WHERE name = 'state_feed'",
            [],
        )
        .unwrap();
        conn.execute("INSERT INTO prompts(id, body) VALUES ('p2', '{}')", [])
            .unwrap();
        match batch(&conn, 2).unwrap() {
            Batch::Changes(changes) => {
                assert_eq!(changes.len(), 1);
                assert_eq!(changes[0].id, 4);
                assert_eq!(changes[0].entity_id, "p2");
            }
            Batch::Resync { reason, .. } => panic!("unexpected resync: {reason}"),
        }

        // Also verify a rolled-back transaction followed by a committed row stays clean.
        {
            let tx = conn.transaction().unwrap();
            tx.execute("INSERT INTO prompts(id, body) VALUES ('aborted', '{}')", [])
                .unwrap();
            tx.rollback().unwrap();
        }
        conn.execute("INSERT INTO prompts(id, body) VALUES ('p3', '{}')", [])
            .unwrap();
        match batch(&conn, 4).unwrap() {
            Batch::Changes(changes) => {
                assert_eq!(changes.len(), 1);
                assert_eq!(changes[0].entity_id, "p3");
            }
            Batch::Resync { reason, .. } => panic!("unexpected resync: {reason}"),
        }

        let tip_now = cursor(&conn).unwrap();
        // Ahead cursor still triggers resync.
        assert!(matches!(
            batch(&conn, tip_now + 1).unwrap(),
            Batch::Resync {
                reason: "ahead",
                event_cursor
            } if event_cursor == tip_now
        ));

        // Exceeding RETAIN still triggers stale resync for cursors behind retained history.
        let tx = conn.transaction().unwrap();
        for index in 0..RETAIN + 5 {
            tx.execute(
                "INSERT INTO prompts(id, body) VALUES (?, '{}')",
                [format!("bulk-{index}")],
            )
            .unwrap();
        }
        tx.commit().unwrap();
        let tip = cursor(&conn).unwrap();
        assert!(matches!(
            batch(&conn, tip - RETAIN - 1).unwrap(),
            Batch::Resync {
                reason: "stale",
                event_cursor
            } if event_cursor == tip
        ));
        assert!(matches!(
            batch(&conn, tip - RETAIN).unwrap(),
            Batch::Changes(changes) if !changes.is_empty()
        ));
    }
}
