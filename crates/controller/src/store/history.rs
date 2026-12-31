//! Bounded reads of jobs and conversions. Both lists grow without limit, so no
//! reply reads or decodes a row that it does not contain.

use super::{Result, Store, read_list};
use crate::conversion::Conversion;
use crate::domain::Job;
use crate::model_availability::Producer;
use rusqlite::{Connection, params_from_iter, types::Value as Sql};
use serde::de::DeserializeOwned;
use std::collections::HashMap;

/// Ended jobs and conversions that a snapshot keeps beside the active rows.
pub(crate) const ENDED_KEPT: usize = 200;

// The queries below repeat these expressions exactly, so that SQLite uses the
// indexes. `iif` keeps a row that is not JSON from failing an index or a write.
const ENDED: &str = "state IN ('succeeded','failed','cancelled')";
const ACTIVE: &str = "state IN ('queued','running')";
const JOB_ENDED_AT: &str = "iif(json_valid(body), coalesce(json_extract(body,'$.finished_at'), \
     json_extract(body,'$.updated_at'), 0), 0)";
const CONVERSION_ENDED_AT: &str =
    "iif(json_valid(body), coalesce(json_extract(body,'$.updated_at'), 0), 0)";
pub(super) const JOB_KIND: &str = "iif(json_valid(body), json_extract(body,'$.kind'), NULL)";
const HOST: &str = "iif(json_valid(body), json_extract(body,'$.host'), NULL)";
const CONVERSION_FORMAT: &str =
    "iif(json_valid(body), coalesce(json_extract(body,'$.format'), 'hgn'), NULL)";

pub(super) fn install(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(&format!(
        "CREATE INDEX IF NOT EXISTS jobs_ended ON jobs({JOB_ENDED_AT}, seq) WHERE {ENDED};
         CREATE INDEX IF NOT EXISTS jobs_kind ON jobs({JOB_KIND}, seq);
         CREATE INDEX IF NOT EXISTS jobs_host ON jobs({HOST}, seq);
         CREATE INDEX IF NOT EXISTS conversions_ended
             ON conversions({CONVERSION_ENDED_AT}) WHERE {ENDED};
         CREATE INDEX IF NOT EXISTS conversions_host ON conversions({HOST});
         CREATE INDEX IF NOT EXISTS conversions_format ON conversions({CONVERSION_FORMAT});"
    ))
}

#[derive(Default)]
pub(crate) struct Filter<'a> {
    /// A state name, `active` or `ended`.
    pub state: Option<&'a str>,
    /// The job kind, or the conversion format.
    pub kind: Option<&'a str>,
    pub host: Option<&'a str>,
    pub prefix: Option<&'a str>,
    /// Jobs only, and only together with `kind`.
    pub input_id: Option<&'a str>,
    /// Rows older than this position.
    pub cursor: Option<i64>,
    pub limit: usize,
}

pub(crate) struct Page<T> {
    pub rows: Vec<T>,
    pub next_cursor: Option<i64>,
}

struct Columns {
    table: &'static str,
    position: &'static str,
    kind: &'static str,
    host: &'static str,
}

fn page_sql(columns: &Columns, filter: &Filter<'_>) -> (String, Vec<Sql>) {
    let Columns {
        table,
        position,
        kind,
        host,
    } = columns;
    let mut terms = Vec::new();
    let mut args: Vec<Sql> = Vec::new();
    let text = |value: &str| Sql::Text(value.to_owned());
    // A unary plus keeps a term away from the planner, so that it picks the
    // most selective index: prefix, then kind, host and state.
    let by_prefix = filter.prefix.is_some();
    let by_kind = by_prefix || filter.kind.is_some();
    let by_host = by_kind || filter.host.is_some();
    if let Some(prefix) = filter.prefix {
        terms.push("id >= ? AND id < ?".to_owned());
        args.extend([text(prefix), text(&format!("{prefix}\u{10ffff}"))]);
    }
    if let Some(value) = filter.kind {
        let plus = if by_prefix { "+" } else { "" };
        terms.push(format!("{plus}{kind} = ?"));
        args.push(text(value));
    }
    if let Some(value) = filter.host {
        let plus = if by_kind { "+" } else { "" };
        terms.push(format!("{plus}{host} = ?"));
        args.push(text(value));
    }
    if let Some(value) = filter.input_id {
        terms.push(
            "EXISTS(SELECT 1 FROM json_each(iif(json_valid(body), body, '{}'), '$.input_ids')
                 WHERE value = ?)"
                .into(),
        );
        args.push(text(value));
    }
    if let Some(state) = filter.state {
        let plus = if by_host { "+" } else { "" };
        match state {
            // Most rows are ended, so walk by position and test each one.
            "ended" => terms.push(format!("+{ENDED}")),
            "active" => terms.push(format!("{plus}{ACTIVE}")),
            _ => {
                terms.push(format!("{plus}state = ?"));
                args.push(text(state));
            }
        }
    }
    // With a prefix, sort the few matches and do not walk the whole table.
    let plus = if by_prefix { "+" } else { "" };
    if let Some(cursor) = filter.cursor {
        terms.push(format!("{plus}{position} < ?"));
        args.push(Sql::Integer(cursor));
    }
    let terms = if terms.is_empty() {
        String::new()
    } else {
        format!("WHERE {}", terms.join(" AND "))
    };
    args.push(Sql::Integer(filter.limit as i64 + 1));
    (
        format!(
            "SELECT {position}, body FROM {table} {terms} ORDER BY {plus}{position} DESC LIMIT ?"
        ),
        args,
    )
}

const JOB_COLUMNS: Columns = Columns {
    table: "jobs",
    position: "seq",
    kind: JOB_KIND,
    host: HOST,
};
const CONVERSION_COLUMNS: Columns = Columns {
    table: "conversions",
    position: "rowid",
    kind: CONVERSION_FORMAT,
    host: HOST,
};

fn snapshot_sql(table: &str, position: &str, ended_at: &str) -> String {
    // Without the hint, SQLite reads every ended row and then sorts.
    format!(
        "SELECT body FROM {table} WHERE {position} IN (
             SELECT {position} FROM {table} WHERE {ACTIVE}
             UNION ALL
             SELECT {position} FROM (SELECT {position} FROM {table} INDEXED BY {table}_ended
                 WHERE {ENDED}
                 ORDER BY {ended_at} DESC, {position} DESC LIMIT {ENDED_KEPT}))
         ORDER BY {position}"
    )
}

impl Store {
    fn page<T: DeserializeOwned>(&self, columns: &Columns, filter: &Filter<'_>) -> Result<Page<T>> {
        let (sql, args) = page_sql(columns, filter);
        let mut statement = self.conn.prepare(&sql)?;
        let mut found = statement
            .query_map(params_from_iter(args), |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let more = found.len() > filter.limit;
        found.truncate(filter.limit);
        let next_cursor = found.last().map(|(position, _)| *position).filter(|_| more);
        let rows = found
            .into_iter()
            .filter_map(|(_, body)| match serde_json::from_str(&body) {
                Ok(row) => Some(row),
                Err(error) => {
                    eprintln!("Skipped an unreadable stored row: {error}");
                    None
                }
            })
            .collect();
        Ok(Page { rows, next_cursor })
    }

    /// Jobs newest first.
    pub(crate) fn job_page(&self, filter: &Filter<'_>) -> Result<Page<Job>> {
        self.page(&JOB_COLUMNS, filter)
    }

    /// Conversions newest first.
    pub(crate) fn conversion_page(&self, filter: &Filter<'_>) -> Result<Page<Conversion>> {
        self.page(&CONVERSION_COLUMNS, filter)
    }

    /// Each active job and the last ended ones, in queue order.
    pub(crate) fn snapshot_jobs(&self) -> Result<Vec<Job>> {
        read_list(&self.conn, &snapshot_sql("jobs", "seq", JOB_ENDED_AT), [])
    }

    pub(crate) fn snapshot_conversions(&self) -> Result<Vec<Conversion>> {
        read_list(
            &self.conn,
            &snapshot_sql("conversions", "rowid", CONVERSION_ENDED_AT),
            [],
        )
    }

    pub(crate) fn ended_jobs(&self) -> rusqlite::Result<u64> {
        self.conn.query_row(
            &format!("SELECT count(*) FROM jobs WHERE {ENDED}"),
            [],
            |row| row.get(0),
        )
    }

    pub(crate) fn ended_conversions(&self) -> rusqlite::Result<u64> {
        self.conn.query_row(
            &format!("SELECT count(*) FROM conversions WHERE {ENDED}"),
            [],
            |row| row.get(0),
        )
    }

    /// What model availability needs from the jobs that made these models,
    /// however old they are.
    pub(crate) fn producers(&self, ids: &[&str]) -> Result<HashMap<String, Producer>> {
        let mut statement = self.conn.prepare(
            "SELECT id, coalesce(json_extract(body,'$.local_edit'),0),
                    json_extract(body,'$.remote_editor'), json_extract(body,'$.kind')
             FROM jobs WHERE id IN (SELECT value FROM json_each(?))",
        )?;
        let rows = statement.query_map([serde_json::to_string(ids)?], |row| {
            Ok((
                row.get::<_, String>(0)?,
                Producer {
                    local_edit: row.get(1)?,
                    remote_editor: row
                        .get::<_, Option<String>>(2)?
                        .and_then(|id| uuid::Uuid::parse_str(&id).ok()),
                    weight_apply: row.get::<_, Option<String>>(3)?.as_deref()
                        == Some("weight_apply"),
                },
            ))
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt as _;

    fn plan(conn: &Connection, sql: &str, args: Vec<Sql>) -> String {
        let mut statement = conn.prepare(&format!("EXPLAIN QUERY PLAN {sql}")).unwrap();
        statement
            .query_map(params_from_iter(args), |row| row.get::<_, String>(3))
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap()
            .join("; ")
    }

    #[test]
    fn history_reads_use_an_index() {
        let dir = tempfile::Builder::new()
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let store = Store::open(dir.path()).unwrap();
        for (table, position, at, index) in [
            ("jobs", "seq", JOB_ENDED_AT, "jobs_ended"),
            (
                "conversions",
                "rowid",
                CONVERSION_ENDED_AT,
                "conversions_ended",
            ),
        ] {
            let found = plan(&store.conn, &snapshot_sql(table, position, at), vec![]);
            assert!(found.contains(index), "{found}");
            let scan = format!("SCAN {table};");
            assert!(!format!("{found};").contains(&scan), "{found}");
        }
        for (filter, index) in [
            (
                Filter {
                    kind: Some("trace"),
                    host: Some("a"),
                    state: Some("failed"),
                    ..Filter::default()
                },
                "jobs_kind",
            ),
            (
                Filter {
                    host: Some("a"),
                    state: Some("failed"),
                    ..Filter::default()
                },
                "jobs_host",
            ),
            (
                Filter {
                    state: Some("failed"),
                    ..Filter::default()
                },
                "jobs_queue",
            ),
            (
                Filter {
                    prefix: Some("ab"),
                    kind: Some("trace"),
                    cursor: Some(9),
                    ..Filter::default()
                },
                "sqlite_autoindex_jobs",
            ),
        ] {
            let (sql, args) = page_sql(&JOB_COLUMNS, &filter);
            let found = plan(&store.conn, &sql, args);
            assert!(found.contains(index), "{sql}: {found}");
        }
        let dir_plan = plan(
            &store.conn,
            &format!(
                "SELECT id FROM jobs WHERE +state='succeeded' AND result IS NOT NULL AND {JOB_KIND} IN (?1, ?2) ORDER BY seq DESC LIMIT 200"
            ),
            vec![
                Sql::Text(brewery_worker::behavior_direction::JOB.into()),
                Sql::Text(crate::directions::import::JOB.into()),
            ],
        );
        assert!(dir_plan.contains("jobs_kind"), "{dir_plan}");
        assert!(!dir_plan.contains("SCAN jobs"), "{dir_plan}");
        let host_plan = plan(
            &store.conn,
            "SELECT EXISTS(SELECT 1 FROM jobs WHERE state IN ('queued','running') AND (json_extract(body,'$.host') = ? OR json_extract(body,'$.host') = 'auto'))",
            vec![Sql::Text("a".into())],
        );
        assert!(host_plan.contains("jobs_queue"), "{host_plan}");
        assert!(!host_plan.contains("SCAN jobs"), "{host_plan}");
        let busy_plan = plan(
            &store.conn,
            "SELECT EXISTS(SELECT 1 FROM jobs WHERE state IN ('queued','running'))
                 OR EXISTS(SELECT 1 FROM conversions WHERE state IN ('queued','running'))
                 OR EXISTS(SELECT 1 FROM agent_sessions WHERE iif(json_valid(body), json_extract(body,'$.status'), NULL)='running')
                 OR EXISTS(SELECT 1 FROM findings WHERE iif(json_valid(body), json_extract(body,'$.state'), NULL)='running')",
            vec![],
        );
        for index in [
            "jobs_queue",
            "conversions_active",
            "agent_sessions_running",
            "findings_running",
        ] {
            assert!(busy_plan.contains(index), "missing {index}: {busy_plan}");
        }
        for table in ["jobs", "conversions", "agent_sessions", "findings"] {
            assert!(
                !format!("{busy_plan};").contains(&format!("SCAN {table};")),
                "unexpected full table scan on {table}: {busy_plan}"
            );
        }
        let pub_plan = plan(
            &store.conn,
            "SELECT EXISTS(SELECT 1 FROM jobs
             WHERE state='succeeded' AND result IS NOT NULL
               AND iif(json_valid(result), json_extract(result,'$.library_model_id'), NULL)=?1)",
            vec![Sql::Text("m".into())],
        );
        assert!(pub_plan.contains("jobs_library_model"), "{pub_plan}");
        assert!(!pub_plan.contains("SCAN jobs"), "{pub_plan}");
    }
}
