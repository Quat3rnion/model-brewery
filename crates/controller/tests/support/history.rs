use super::*;

const JOBS: usize = 5000;
const CONVERSIONS: usize = 250;
/// The stated bound of `/api/state` with this history.
const STATE_BOUND: usize = 256 * 1024;

fn seeded_id(prefix: &str, index: usize) -> String {
    format!("{prefix}-0000-4000-8000-{index:012}")
}

/// Ended jobs and conversions, oldest first. Every tenth job failed on `beta`.
fn seed(app: &Fixture) {
    let mut db = rusqlite::Connection::open(app.path("state/controller.db")).unwrap();
    let tx = db.transaction().unwrap();
    for index in 0..JOBS {
        let failed = index % 10 == 0;
        let state = if failed { "failed" } else { "succeeded" };
        let id = seeded_id("aaaaaaaa", index);
        // The first job was created first and finished last.
        let finished = if index == 0 {
            10_000_000
        } else {
            1_000 + index
        };
        let body = json!({
            "id":id, "kind": if failed {"plan"} else {"inspect"},
            "host": if failed {"beta"} else {"alpha"}, "state":state,
            "progress":"Done. The worker finished this stage and wrote its receipt.",
            "input_ids":[format!("model-{}", index % 7)], "options":{"ctx":4096,"threads":8},
            "cancel_requested":false, "has_result":false,
            "created_at":1_000 + index, "updated_at":finished, "finished_at":finished,
        });
        tx.execute(
            "INSERT INTO jobs(id,state,body,envelope) VALUES (?,?,?,'{}')",
            rusqlite::params![id, state, body.to_string()],
        )
        .unwrap();
    }
    for index in 0..CONVERSIONS {
        let id = seeded_id("cccccccc", index);
        let job = seeded_id("aaaaaaaa", index);
        let body = json!({
            "id":id, "host":"alpha", "state":"succeeded", "stage":"verify",
            "job_ids":{"inspect":job,"verify":job}, "input_ids":["model-0"], "options":{},
            "cancel_requested":false, "created_at":index, "updated_at":index,
        });
        tx.execute(
            "INSERT INTO conversions(id,state,current_job,body) VALUES (?,'succeeded',?,?)",
            rusqlite::params![id, job, body.to_string()],
        )
        .unwrap();
    }
    tx.commit().unwrap();
}

fn head_and_body(app: &Fixture, path: &str, headers: &str) -> (String, Vec<u8>) {
    let mut conn = app.open_request("GET", path, None, headers);
    let mut data = Vec::new();
    conn.read_to_end(&mut data).unwrap();
    let split = data.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let body = data.split_off(split + 4);
    (String::from_utf8(data).unwrap().to_ascii_lowercase(), body)
}

fn ids(rows: &Value) -> Vec<&str> {
    rows.as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect()
}

#[test]
fn state_stays_bounded_and_history_pages_keep_every_ended_row() {
    let mut app = Fixture::new();
    app.launch();
    app.stop();
    seed(&app);
    app.launch();

    let (status, body) = app.request("GET", "/api/state", None, "");
    assert_eq!(status, 200);
    assert!(body.len() < STATE_BOUND, "{} bytes", body.len());
    let state: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(state["ended_jobs_total"], JOBS);
    let kept = ids(&state["jobs"]);
    assert_eq!(kept.len(), 200);
    // The last to finish, in creation order.
    assert_eq!(kept[0], seeded_id("aaaaaaaa", 0));
    assert_eq!(kept[1], seeded_id("aaaaaaaa", JOBS - 199));
    assert_eq!(kept[199], seeded_id("aaaaaaaa", JOBS - 1));

    // Each job is on exactly one page, newest first.
    let mut seen = Vec::new();
    let mut path = "/api/jobs?limit=200".to_owned();
    loop {
        let page = app.json("GET", &path, None, 200);
        assert_eq!(page["ended_jobs_total"], JOBS);
        seen.extend(ids(&page["jobs"]).into_iter().map(str::to_owned));
        let Some(cursor) = page["next_cursor"].as_str() else {
            break;
        };
        path = format!("/api/jobs?limit=200&cursor={cursor}");
    }
    let expected: Vec<_> = (0..JOBS)
        .rev()
        .map(|index| seeded_id("aaaaaaaa", index))
        .collect();
    assert_eq!(seen, expected);

    let page = app.json(
        "GET",
        "/api/jobs?state=failed&kind=plan&host=beta&limit=3",
        None,
        200,
    );
    assert_eq!(
        ids(&page["jobs"]),
        [4990, 4980, 4970].map(|index| seeded_id("aaaaaaaa", index))
    );
    let empty = app.json("GET", "/api/jobs?kind=plan&host=alpha", None, 200);
    assert_eq!(empty["jobs"], json!([]));
    assert_eq!(empty["next_cursor"], Value::Null);
    let ended = app.json("GET", "/api/jobs?state=ended&limit=1", None, 200);
    assert_eq!(ids(&ended["jobs"]), [seeded_id("aaaaaaaa", JOBS - 1)]);
    let active = app.json("GET", "/api/jobs?state=active", None, 200);
    assert_eq!(active["jobs"], json!([]));
    let found = app.json(
        "GET",
        "/api/jobs?prefix=aaaaaaaa-0000-4000-8000-00000000001",
        None,
        200,
    );
    assert_eq!(found["jobs"].as_array().unwrap().len(), 10);
    assert_eq!(found["jobs"][0]["id"], seeded_id("aaaaaaaa", 19));
    let input = app.json(
        "GET",
        "/api/jobs?kind=inspect&input_id=model-3&limit=1",
        None,
        200,
    );
    assert_eq!(ids(&input["jobs"]), [seeded_id("aaaaaaaa", 4994)]);
    for bad in [
        "state=done",
        "limit=0",
        "limit=201",
        "cursor=x",
        "prefix=%25",
        "input_id=model-3",
        "sort=id",
    ] {
        app.json("GET", &format!("/api/jobs?{bad}"), None, 400);
    }

    let recent = app.json("GET", "/api/conversions", None, 200);
    assert_eq!(recent.as_array().unwrap().len(), 200);
    assert_eq!(recent[0]["id"], seeded_id("cccccccc", CONVERSIONS - 200));
    let first = app.json("GET", "/api/conversions/history", None, 200);
    assert_eq!(first["ended_conversions_total"], CONVERSIONS);
    assert_eq!(first["conversions"].as_array().unwrap().len(), 50);
    assert_eq!(
        first["conversions"][0]["id"],
        seeded_id("cccccccc", CONVERSIONS - 1)
    );
    let next = first["next_cursor"].as_str().unwrap();
    let second = app.json(
        "GET",
        &format!("/api/conversions/history?cursor={next}&limit=200"),
        None,
        200,
    );
    assert_eq!(second["conversions"].as_array().unwrap().len(), 200);
    assert_eq!(second["next_cursor"], Value::Null);
    let filtered = app.json(
        "GET",
        "/api/conversions/history?state=succeeded&host=alpha&format=hgn&prefix=cccccccc-0000-4000-8000-00000000000",
        None,
        200,
    );
    assert_eq!(filtered["conversions"].as_array().unwrap().len(), 10);

    let (head, small) = head_and_body(&app, "/api/state", "Accept-Encoding: gzip\r\n");
    assert!(head.contains("content-encoding: gzip"), "{head}");
    assert!(small.len() < body.len() / 4, "{}", small.len());
    // An event stream is never compressed.
    let conn = app.open_request("GET", "/api/events", None, "Accept-Encoding: gzip\r\n");
    let mut reader = std::io::BufReader::new(conn);
    let mut head = String::new();
    while !head.ends_with("\r\n\r\n") {
        assert!(std::io::BufRead::read_line(&mut reader, &mut head).unwrap() > 0);
    }
    let head = head.to_ascii_lowercase();
    assert!(head.contains("text/event-stream"), "{head}");
    assert!(!head.contains("content-encoding"), "{head}");
    let listed = mcp::call(&app, "list_jobs", json!({"kind":"plan", "limit":2}));
    let listed = &listed["result"]["structuredContent"];
    assert_eq!(listed["jobs"].as_array().unwrap().len(), 2, "{listed}");
    let older = mcp::call(
        &app,
        "list_jobs",
        json!({"kind":"plan", "limit":2, "cursor":listed["next_cursor"]}),
    );
    assert_eq!(
        older["result"]["structuredContent"]["jobs"][0]["id"],
        seeded_id("aaaaaaaa", 4970)
    );
    let conversions = mcp::call(&app, "list_conversions", json!({"limit":200}));
    let conversions = &conversions["result"]["structuredContent"];
    assert_eq!(conversions["ended_conversions_total"], CONVERSIONS);
    assert!(conversions["next_cursor"].is_string(), "{conversions}");
}
