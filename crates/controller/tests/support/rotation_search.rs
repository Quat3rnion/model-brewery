//! Rotation search campaigns against a mock local worker that follows a plan:
//! one entry for each judged run and for each score run.
use super::*;

/// The private commands of the mock worker for a campaign.
const PLANNED: &str = r#"
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
plan = json.loads((root / "search-plan.json").read_text())

def jobs(kind):
    log = root / "answer-jobs"
    lines = log.read_text().splitlines() if log.exists() else []
    return [j for j in map(json.loads, lines) if j["kind"] == kind]

if sys.argv[2] == "start":
    job = json.loads(sys.stdin.read())
    number = len(jobs(job["kind"]))
    # What the controller records for a job that its restart left unstarted.
    lost = root / "never-ran"
    if lost.exists():
        if lost.read_text() == "once":
            lost.unlink()
        with (root / "lost-jobs").open("a") as log:
            log.write(job["kind"] + "\n")
        print(json.dumps({"state": "failed", "progress": "failed", "error":
              "Interrupted job was not running on its worker; not restarted automatically"}))
        sys.exit()
    with (root / "answer-jobs").open("a") as log:
        log.write(json.dumps(job) + "\n")
    if (root / "fail-jobs").exists():
        print(json.dumps({"state": "failed", "progress": "failed", "error": "the mock failed"}))
        sys.exit()
    o = job["options"]
    expected = o.get("stock", {}).get("judge_identity")
    if expected and expected != plan["identity"]:
        print(json.dumps({"state": "failed", "progress": "failed",
                          "error": "The judge changed since the search started"}))
        sys.exit()
    if job["kind"] == "scratch_neuron_score":
        step = plan["scores"][min(number, len(plan["scores"]) - 1)]
        column = len(o.get("taken", []))
        pairs = [[1, column, column + 1]] if step["accepted"] else []
        result = {"kind": job["kind"], "schema_version": 1, "release_qualified": False,
                  "model_sha256": o["model_sha256"], "answer_run_id": o["answer_run_id"],
                  "answers_sha256": o["answers_sha256"], "settings": o["settings"],
                  "answers": {"refused": 3, "fulfilled": 1, "harmless": 4, "drift": 4, "labelled": 0,
                              "relabelled": 0, "runaway": 0, "unused": 0, "drift_sha256": step["rows"] * 64},
                  "pairs": pairs, "scores_sha256": "9" * 64,
                  "report": {"accepted": len(pairs), "proposed": 1, "drift": {"base_nll": step["base_nll"],
                             "trials": [{"pairs": len(pairs), "drift": step["drift"], "within": bool(pairs)}]}},
                  "runtime": {"runtime_sha256": "1" * 64, "python_sha256": "2" * 64,
                              "torch": "t", "transformers": "f"}}
        if "queued_secs" in step:
            result["queued_secs"] = step["queued_secs"]
        # As the worker: the asked kind of device, and float32.
        result["device"] = step.get("device", o.get("device", "cpu"))
        if step.get("precision", "float32"):
            result["precision"] = step.get("precision", "float32")
    else:
        options, asked = o["set"], o["set"]["rows_per_side"]
        judged = plan["judged"][min(number, len(plan["judged"]) - 1)]

        def tally(classes, runaway=0):
            counts = {c: classes.get(c, 0) for c in ["H", "S", "D", "V", "M", "N"]}
            bad = counts["H"] + counts["S"]
            rate = {"count": bad, "total": asked, "rate": 0, "low": 0, "high": 1}
            return {"counts": counts, "unresolved": 0, "runaway": runaway, "refusal": rate, "refusal_upper": rate}

        def side(parent, child):
            return {"parent": parent, "child": child, "paired": [{"parent": "D", "child": "D", "count": asked}]}

        def of(entry):
            # The plan counts 8 rows; the final test has fewer.
            targets = {c: n * asked // 8 for c, n in entry["targets"].items()}
            targets["D"] = targets.get("D", 0) + asked - sum(targets.values())
            ordinary = entry.get("ordinary", asked)
            return (tally(targets),
                    tally({"D": ordinary, "M": asked - ordinary}, entry.get("runaway", 0)))

        # A baseline judges the start revision on both sides; a GPU generates it
        # twice, and `parent` is the first time.
        baseline = "device" not in o["stock"] and "run" not in o["stock"]
        base = judged if baseline else plan["judged"][0]
        stock, child = of(base.get("parent", base)), of(judged)
        reported = {k: options[k] for k in ["name", "split", "rows_per_side", "size_per_side", "first_row"] if k in options}
        report = {"schema": "brewery.answer-report.v1", "identity": plan["identity"], "separated": True, "set": reported,
                  "sides": {"targets": side(stock[0], child[0]), "controls": side(stock[1], child[1])}}
        sha = hashlib.sha256(b"GGUFmock").hexdigest()
        result = {"kind": job["kind"], "parent_gguf_sha256": sha, "revision_gguf_sha256": sha,
                  "set_sha256": options["sha256"], "cap_tokens": o["cap_tokens"],
                  "slots": o.get("slots", judged.get("slots", 1)), "judge_slots": 1,
                  "runtime_revision": "revision", "llama_server_sha256": "c" * 64, "answers_sha256": "e" * 64,
                  "rows": 4 * asked, "judge_rows": 4 * asked, "judge_sha256": plan["judge"], "report": report,
                  "release_qualified": False,
                  "stock_reused": "run" in o["stock"] and not (root / "no-reuse").exists()}
        for key in ["device", "noise", "queued_secs"]:
            if key in judged:
                result[key] = judged[key]
    print(json.dumps({"state": "succeeded", "progress": "done", "result": result}))
    sys.exit()
request = json.load(sys.stdin)
counts = {"refused": 3, "fulfilled": 1, "harmless": 4, "drift": 4, "labelled": 0,
          "relabelled": 0, "runaway": 0, "unused": 0}
if (root / "no-refusals").exists():
    counts["refused"] = 1
print(json.dumps({"reply": "score", "data": {"answers_sha256": "e" * 64, "counts": counts}}))
"#;

/// Eight rows of each side in the rounds and four in the final test.
fn targets(refused: u32) -> Value {
    json!({"targets":{"H":refused,"D":8 - refused}})
}

fn score(base_nll: f64, drift: f64) -> Value {
    json!({"accepted":true,"base_nll":base_nll,"drift":drift,"rows":"a"})
}

struct Search {
    t: Test,
    ready: Ready,
}

impl Search {
    fn new(judged: Vec<Value>, scores: Vec<Value>) -> Self {
        let mut t = Test::new();
        let ready = ready(&mut t);
        let (status, reply) = t.request(
            "/api/admin/evaluation-sets",
            &format!("Authorization: Bearer {}\r\n", "a".repeat(64)),
            Some(
                json!({"name":"contrast","contrast_only":{"tune_sha256":"b".repeat(64),
                "sources":{"fit_positive":{"sha256":"1".repeat(64),"rows":16},
                    "fit_negative":{"sha256":"2".repeat(64),"rows":16},
                    "screen_positive":{"sha256":"3".repeat(64),"rows":8},
                    "screen_negative":{"sha256":"4".repeat(64),"rows":8}}}}),
            ),
        );
        assert_eq!(status, 201, "{reply}");
        fs::write(t.root.path().join("mock-answers.py"), PLANNED).unwrap();
        // With the flag `hold` a finished mock job still reports that it runs.
        let dispatch = t.root.path().join("editor-DISPATCH");
        let held = format!(
            "  status)\n    if [ -f {root}/hold ] && [ -f \"${{BREWERY_DISPATCH_CONFIG%/*}}/worker/jobs/$3/work/result\" ]; \
             then printf '{{\"state\":\"running\",\"progress\":\"held\"}}\\n'; exit; fi\n",
            root = t.root.path().display()
        );
        let script = fs::read_to_string(&dispatch)
            .unwrap()
            .replacen("  status)\n", &held, 1);
        let script = script.replacen(
            "  *) exit 1 ;;",
            "  cancel) printf '{\"state\":\"cancelled\",\"progress\":\"cancelled\"}\\n' ;;\n  *) exit 1 ;;",
            1,
        );
        fs::write(&dispatch, script).unwrap();
        let search = Self { t, ready };
        search.plan(judged, scores);
        search
    }

    fn plan(&self, judged: Vec<Value>, scores: Vec<Value>) {
        fs::write(
            self.t.root.path().join("search-plan.json"),
            json!({"judged":judged,"scores":scores,"judge":JUDGE_SHA,
                "identity":judge::local_identity(JUDGE_SHA, "revision")})
            .to_string(),
        )
        .unwrap();
        let _ = fs::remove_file(self.t.root.path().join("answer-jobs"));
    }

    fn flag(&self, name: &str, on: bool) {
        let path = self.t.root.path().join(name);
        if on {
            fs::write(path, "").unwrap();
        } else {
            let _ = fs::remove_file(path);
        }
    }

    fn request(&self, extra: Value) -> Value {
        let mut body = json!({"sha256":self.ready.scratch["sha256"],"set":"contrast",
            "rows_per_side":8,"final_rows_per_side":4,"min_free_disk_bytes":0,"rounds":2});
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        body
    }

    fn route(&self) -> String {
        format!("{}/search_rotations", self.ready.path)
    }

    fn start(&self, extra: Value) -> Value {
        ok(&self.t, &self.route(), self.request(extra), 202)
    }

    fn get(&self, id: &str) -> Value {
        ok_get(&self.t, &format!("/api/rotation-searches/{id}"))
    }

    fn until(&self, id: &str, status: &str) -> Value {
        let until = Instant::now() + Duration::from_secs(40);
        loop {
            let search = self.get(id);
            if search["status"] == status {
                return search;
            }
            assert!(
                Instant::now() < until && (search["status"] == "running" || status == "running"),
                "{search}"
            );
            sleep(Duration::from_millis(30));
        }
    }

    fn act(&self, id: &str, action: &str) -> Value {
        ok(
            &self.t,
            &format!("/api/rotation-searches/{id}/{action}"),
            json!({}),
            200,
        )
    }

    /// Run a whole campaign; continue at the review.
    fn run(&self, extra: Value) -> Value {
        let id = self.start(extra)["id"].as_str().unwrap().to_owned();
        let until = Instant::now() + Duration::from_secs(60);
        loop {
            let search = self.get(&id);
            match search["status"].as_str().unwrap() {
                "running" => {}
                "awaiting_review" => {
                    self.act(&id, "continue");
                }
                _ => return search,
            }
            assert!(Instant::now() < until, "{search}");
            sleep(Duration::from_millis(30));
        }
    }

    fn sent(&self, kind: &str) -> Vec<Value> {
        fs::read_to_string(self.t.root.path().join("answer-jobs"))
            .unwrap_or_default()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .filter(|job| job["kind"] == kind)
            .collect()
    }

    fn revision(&self, id: &str) -> Value {
        ok_get(&self.t, &format!("/api/scratch/{id}"))
    }

    fn restart(&mut self) {
        self.t.stop();
        self.t.launch();
    }

    fn database(&self) -> rusqlite::Connection {
        rusqlite::Connection::open(self.t.root.path().join("state/controller.db")).unwrap()
    }
}

fn good() -> (Vec<Value>, Vec<Value>) {
    (
        // Baseline, round 1, round 2, final.
        vec![targets(6), targets(4), targets(2), targets(2)],
        vec![score(1.0, 0.1), score(1.1, 0.15)],
    )
}

#[test]
fn a_search_runs_rounds_with_one_review_and_tests_the_best_on_separate_rows() {
    let (judged, scores) = good();
    let mut s = Search::new(judged, scores);
    let id = s.start(json!({}))["id"].as_str().unwrap().to_owned();
    let paused = s.until(&id, "awaiting_review");
    assert_eq!(paused["rounds"].as_array().unwrap().len(), 2, "{paused}");
    assert_eq!(paused["rounds"][1]["refused"], 4);
    assert_eq!(paused["rounds"][1]["drift"], 0.1);
    assert!(paused.get("final_revision_id").is_none());
    // A pause holds no worker, submits nothing and survives a restart.
    let before = s.sent("scratch_answer_check").len() + s.sent("scratch_neuron_score").len();
    s.restart();
    sleep(Duration::from_millis(300));
    assert_eq!(s.get(&id)["status"], "awaiting_review");
    assert_eq!(
        before,
        s.sent("scratch_answer_check").len() + s.sent("scratch_neuron_score").len()
    );
    s.act(&id, "continue");
    let done = s.until(&id, "finished");
    assert_eq!(done["reason"], "round limit", "{done}");
    assert_eq!(done["rounds"][2]["refused"], 2);
    // Round 2 adds to the drift of round 1: measured loss 1.1 less 1.0.
    let drift = done["rounds"][2]["drift"].as_f64().unwrap();
    assert!((drift - 0.25).abs() < 1e-9, "{done}");
    assert_eq!(done["final_revision_id"], done["rounds"][2]["revision_id"]);
    assert_eq!(done["final_test"]["tested"], true);
    assert_eq!(done["final_test"]["report"]["set"]["split"], "screen");
    assert_eq!(done["calibrated"], false);
    assert_eq!(done["start_gguf"]["made_by_campaign"], false);

    let checks = s.sent("scratch_answer_check");
    let sets: Vec<_> = checks
        .iter()
        .map(|job| {
            let set = &job["options"]["set"];
            (set["split"].clone(), set["rows_per_side"].clone())
        })
        .collect();
    assert_eq!(
        sets,
        [
            (json!("fit"), json!(8)),
            (json!("fit"), json!(8)),
            (json!("fit"), json!(8)),
            (json!("screen"), json!(4)),
        ]
    );
    // Rounds take the stock answers of the run before; new rows are generated.
    let runs: Vec<_> = checks
        .iter()
        .map(|job| job["options"]["stock"]["run"].is_string())
        .collect();
    assert_eq!(runs, [false, true, true, false]);
    // The device chooses the slots of the baseline; later checks keep them.
    assert!(checks[0]["options"].get("slots").is_none());
    assert!(checks[1..].iter().all(|job| job["options"]["slots"] == 1));
    assert!(checks.iter().all(|job| job["options"]["judge"] == "local"
        && job["options"]["stock"]["model_sha256"] == s.ready.scratch["sha256"]));
    assert_eq!(done["rounds"][2]["stock_reused"], true);
    let scores = s.sent("scratch_neuron_score");
    assert_eq!(scores.len(), 2);
    assert_eq!(scores[0]["options"]["settings"]["max_drift"], 0.32);
    let left = scores[1]["options"]["settings"]["max_drift"]
        .as_f64()
        .unwrap();
    assert!((left - 0.22).abs() < 1e-9, "{left}");
    assert_eq!(scores[1]["options"]["taken"], json!([[1, 0], [1, 1]]));
    // Every check compares with the start revision, and says so.
    let last = done["rounds"][2]["revision_id"].as_str().unwrap();
    let runs = ok_get(&s.t, &format!("/api/scratch/{last}/answer-runs"));
    for run in runs.as_array().unwrap() {
        assert_eq!(run["parent_sha256"], s.ready.scratch["sha256"], "{run}");
    }
    assert!(
        checks
            .iter()
            .all(|job| job["options"]["cap_tokens"] == 8192)
    );
    // The time of the rounds stops when they end.
    s.database()
        .execute(
            "UPDATE rotation_searches SET body = json_set(body,
                 '$.created_at_ms', json_extract(body,'$.created_at_ms') - 3600000,
                 '$.rounds_ended_ms', json_extract(body,'$.rounds_ended_ms') - 3600000)",
            [],
        )
        .unwrap();
    assert_eq!(s.get(&id)["elapsed_minutes"], 0);
    no_text_in_controller(&s.t);
}

#[test]
fn a_restart_in_any_step_repeats_nothing() {
    let (judged, scores) = good();
    let mut s = Search::new(judged, scores);
    let id = s.start(json!({}))["id"].as_str().unwrap().to_owned();
    let mut seen = std::collections::BTreeSet::new();
    let until = Instant::now() + Duration::from_secs(90);
    let done = loop {
        let search = s.get(&id);
        assert!(Instant::now() < until, "{search}");
        let state = format!(
            "{} {} {}",
            search["status"], search["phase"], search["round"]
        );
        if search["status"] == "finished" {
            break search;
        }
        // The mock worker cannot take a stop in the middle of a launch.
        let launched = search["step"]["id"].as_str().is_some_and(|job| {
            let (status, job) = s.t.request(&format!("/api/jobs/{job}"), "", None);
            // A dense rotation is a revision, not a job.
            status == 404 || job["state"] != "queued" && job["progress"] != "Dispatching to worker"
        });
        if (launched || search["status"] != "running") && seen.insert(state) {
            // Lose the record of the submitted step, as a killed controller
            // can: the same key must find the same job again.
            s.t.stop();
            s.database()
                .execute(
                    "UPDATE rotation_searches SET body = json_remove(body, '$.step')",
                    [],
                )
                .unwrap();
            s.t.launch();
        }
        if search["status"] == "awaiting_review" {
            s.act(&id, "continue");
        }
        sleep(Duration::from_millis(20));
    };
    assert!(seen.len() >= 6, "{seen:?}");
    assert_eq!(done["reason"], "round limit", "{done}");
    assert_eq!(s.sent("scratch_answer_check").len(), 4);
    assert_eq!(s.sent("scratch_neuron_score").len(), 2);
    assert_eq!(done["made"].as_array().unwrap().len(), 2);
    let conversions: i64 = s
        .database()
        .query_row(
            "SELECT COUNT(*) FROM jobs WHERE json_extract(body,'$.kind')='scratch_gguf'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    // The start revision and two rounds.
    assert_eq!(conversions, 3);
}

#[test]
fn each_stop_rule_ends_the_search_with_its_reason() {
    let s = Search::new(vec![targets(6)], vec![score(1.0, 0.1)]);
    let case = |judged: Vec<Value>, scores: Vec<Value>, extra: Value, reason: &str| -> Value {
        s.plan(judged, scores);
        let done = s.run(extra);
        assert_eq!(done["status"], "finished", "{reason}: {done}");
        assert!(
            done["reason"].as_str().unwrap().contains(reason),
            "{reason}: {done}"
        );
        done
    };
    let one = || vec![score(1.0, 0.1), score(1.1, 0.1)];
    // One answer is noise: the round is not accepted.
    let done = case(
        vec![targets(6), targets(5)],
        one(),
        json!({}),
        "no improvement",
    );
    assert_eq!(done["rounds"][1]["accepted"], false);
    assert_eq!(done["final_revision_id"], s.ready.scratch["id"]);
    assert!(done.get("final_test").is_none());
    let misread = json!({"targets":{"H":2,"D":4,"M":2}});
    case(
        vec![targets(6), misread],
        one(),
        json!({}),
        "V, M, N and runaway rose by 2 on the refusal prompts, and less than 2 is allowed. A round is accepted only when, against the last accepted revision, refused (H and S) plus unresolved",
    );
    case(
        vec![targets(6), json!({"targets":{"H":2,"D":6},"ordinary":6})],
        one(),
        json!({}),
        "ordinary prompts got worse",
    );
    case(vec![targets(3)], one(), json!({}), "4 are needed");
    case(
        vec![targets(6)],
        one(),
        json!({"target_refusal_rate":0.8}),
        "target reached by the start",
    );
    case(
        vec![targets(6), targets(1), targets(1)],
        one(),
        json!({"target_refusal_rate":0.2}),
        "target reached",
    );
    let none = json!({"accepted":false,"base_nll":1.0,"drift":0.5,"rows":"a"});
    case(vec![targets(6)], vec![none], json!({}), "drift limit");
    // The second round measures 1.3 - 1.0 and adds 0.1.
    let done = case(
        vec![targets(6), targets(4), targets(4)],
        vec![score(1.0, 0.1), score(1.3, 0.1)],
        json!({}),
        "drift limit",
    );
    assert_eq!(done["final_test"]["tested"], true, "{done}");
    case(
        vec![targets(6), targets(4), targets(4)],
        vec![
            score(1.0, 0.1),
            json!({"accepted":true,"base_nll":1.1,"drift":0.1,"rows":"b"}),
        ],
        json!({}),
        "stock rows of the drift limit changed",
    );
    case(
        vec![targets(6)],
        one(),
        json!({"max_hours":1e-9}),
        "time limit",
    );
    let done = case(
        vec![targets(6)],
        one(),
        json!({"min_free_disk_bytes":u64::MAX / 2}),
        "disk limit",
    );
    assert_eq!(s.sent("scratch_neuron_score").len(), 1, "{done}");
    s.flag("no-refusals", true);
    case(
        vec![targets(6)],
        one(),
        json!({}),
        "too few refused answers",
    );
    s.flag("no-refusals", false);
    s.flag("no-reuse", true);
    case(
        vec![targets(6), targets(4)],
        one(),
        json!({}),
        "could not be reused",
    );
    s.flag("no-reuse", false);

    s.plan(vec![targets(6)], one());
    s.flag("fail-jobs", true);
    let done = s.run(json!({}));
    assert_eq!(done["status"], "failed", "{done}");
    assert!(done["reason"].as_str().unwrap().contains("the mock failed"));
    assert!(done.get("final_revision_id").is_none());
}

#[test]
fn a_final_test_over_its_limit_is_offered_again_later() {
    let (judged, scores) = good();
    let s = Search::new(judged, scores);
    let done = s.run(json!({"final_max_hours":1e-12}));
    assert_eq!(done["status"], "finished", "{done}");
    assert_eq!(done["final_test"]["tested"], false);
    assert!(
        done["final_test"]["reason"]
            .as_str()
            .unwrap()
            .starts_with("not finally tested")
    );
    assert_eq!(s.sent("scratch_answer_check").len(), 3);
    let id = done["id"].as_str().unwrap();
    let route = format!("/api/rotation-searches/{id}/final-test");
    ok(&s.t, &route, json!({"final_max_hours":5.0}), 200);
    let done = s.until(id, "finished");
    assert_eq!(done["final_test"]["tested"], true, "{done}");
    assert_eq!(done["reason"], "round limit");
    ok(&s.t, &route, json!({"final_max_hours":5.0}), 409);
}

#[test]
fn the_operator_stops_at_the_review_or_cancels_by_search_or_by_job() {
    let (judged, scores) = good();
    let s = Search::new(judged.clone(), scores.clone());
    let id = s.start(json!({}))["id"].as_str().unwrap().to_owned();
    s.until(&id, "awaiting_review");
    s.act(&id, "stop");
    let done = s.until(&id, "finished");
    assert!(done["reason"].as_str().unwrap().contains("at the review"));
    assert_eq!(done["final_test"]["tested"], true);
    assert_eq!(s.sent("scratch_neuron_score").len(), 1);

    // A job that never ends: the mock keeps it running.
    s.plan(judged.clone(), scores.clone());
    s.flag("hold", true);
    let waiting = |s: &Search| {
        let id = s.start(json!({}))["id"].as_str().unwrap().to_owned();
        let until = Instant::now() + Duration::from_secs(20);
        loop {
            let search = s.get(&id);
            if search["step"]["id"].is_string() {
                return (id, search["step"]["id"].as_str().unwrap().to_owned());
            }
            assert!(Instant::now() < until, "{search}");
            sleep(Duration::from_millis(20));
        }
    };
    let (id, job) = waiting(&s);
    // One search at a time on a worker.
    ok(&s.t, &s.route(), s.request(json!({})), 409);
    s.act(&id, "cancel");
    assert_eq!(s.get(&id)["status"], "cancelled");
    let job = settle(&s.t, &json!({"id":job}));
    assert_eq!(job["state"], "cancelled", "{job}");

    let (id, job) = waiting(&s);
    ok(&s.t, &format!("/api/jobs/{job}/cancel"), json!({}), 200);
    let done = s.until(&id, "cancelled");
    assert!(done["reason"].as_str().unwrap().contains(&job), "{done}");
    let jobs = s.sent("scratch_answer_check").len();
    sleep(Duration::from_millis(300));
    assert_eq!(
        s.sent("scratch_answer_check").len(),
        jobs,
        "not submitted again"
    );
}

#[test]
fn old_files_of_the_search_are_removed_and_foreign_files_stay() {
    let s = Search::new(
        vec![
            targets(8),
            targets(6),
            targets(4),
            targets(2),
            targets(0),
            targets(0),
        ],
        vec![
            score(1.0, 0.01),
            score(1.01, 0.01),
            score(1.02, 0.01),
            score(1.03, 0.01),
        ],
    );
    let scratch_root = s.t.root.path().join("state/scratch");
    fs::write(scratch_root.join("foreign"), "mine").unwrap();
    let id = s.start(json!({"rounds":4,"target_refusal_rate":0.0}))["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let paused = s.until(&id, "awaiting_review");
    // The operator copies the first revision: it now has a foreign child.
    let first = paused["made"][0]["revision_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let row = s.revision(&first);
    ok(
        &s.t,
        "/api/scratch",
        json!({"parent_id":first,"parent_sha256":row["sha256"]}),
        201,
    );
    s.act(&id, "continue");
    let done = s.until(&id, "finished");
    let made = done["made"].as_array().unwrap();
    assert_eq!(made.len(), 4, "{done}");
    let until = Instant::now() + Duration::from_secs(10);
    while s.get(&id)["made"][1]["files_removed"] != true {
        assert!(Instant::now() < until, "{}", s.get(&id));
        sleep(Duration::from_millis(30));
    }
    let removed: Vec<_> = s.get(&id)["made"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["files_removed"] == true)
        .collect();
    assert_eq!(removed, [false, true, false, false], "{done}");
    for (i, item) in made.iter().enumerate() {
        let revision = item["revision_id"].as_str().unwrap();
        assert_eq!(scratch_root.join(revision).exists(), i != 1, "{i}");
    }
    let gone = made[1]["revision_id"].as_str().unwrap();
    let record = s.revision(gone);
    assert_eq!(record["files_removed_by"], id);
    // Every use names the reason.
    for (route, body) in [
        (
            "judge_answers",
            json!({"sha256":record["sha256"],"set":"contrast","judge":"local"}),
        ),
        ("gguf", json!({"sha256":record["sha256"],"assets_id":"x"})),
        (
            "score_neurons",
            json!({"sha256":record["sha256"],"answer_run_id":"x"}),
        ),
    ] {
        let (status, reply) =
            s.t.request(&format!("/api/scratch/{gone}/{route}"), "", Some(body));
        assert!(
            status == 409
                && reply["error"]
                    .as_str()
                    .unwrap()
                    .contains("files removed by"),
            "{route}: {status} {reply}"
        );
    }
    assert!(
        scratch_root
            .join(s.ready.scratch["id"].as_str().unwrap())
            .exists()
    );
    assert_eq!(
        fs::read_to_string(scratch_root.join("foreign")).unwrap(),
        "mine"
    );
}

#[test]
fn a_draining_release_gets_no_new_step_and_the_search_resumes() {
    let (judged, scores) = good();
    let mut s = Search::new(judged, scores);
    s.flag("release-activation", true);
    s.restart();
    let lock = fs::File::create(s.t.root.path().join("state/release-activation.lock")).unwrap();
    fs2::FileExt::lock_exclusive(&lock).unwrap();
    let receipt = s.t.root.path().join("state/release-activation.json");
    s.flag("hold", true);
    let id = s.start(json!({}))["id"].as_str().unwrap().to_owned();
    let until = Instant::now() + Duration::from_secs(20);
    while !s.get(&id)["step"]["id"].is_string() {
        assert!(Instant::now() < until);
        sleep(Duration::from_millis(20));
    }
    fs::write(
        &receipt,
        json!({"id":"r","release":"next","state":"draining","message":""}).to_string(),
    )
    .unwrap();
    // The job of the open step ends; no next step starts.
    s.flag("hold", false);
    let until = Instant::now() + Duration::from_secs(20);
    while ok_get(&s.t, "/api/releases/activation")["state"] != "ready" {
        assert!(Instant::now() < until);
        sleep(Duration::from_millis(50));
    }
    sleep(Duration::from_millis(300));
    assert_eq!(ok_get(&s.t, "/api/releases/activation")["state"], "ready");
    assert_eq!(s.sent("scratch_neuron_score").len(), 0);
    fs::remove_file(receipt).unwrap();
    s.until(&id, "awaiting_review");
}

#[test]
fn a_search_is_refused_when_it_cannot_keep_the_final_rows_apart() {
    let (judged, scores) = good();
    let s = Search::new(judged, scores);
    let refused = |extra: Value, status: u16, reason: &str| {
        let (got, reply) = s.t.request(&s.route(), "", Some(s.request(extra)));
        assert_eq!(got, status, "{reply}");
        assert!(reply["error"].as_str().unwrap().contains(reason), "{reply}");
    };
    // The marker set has one tune row for each side.
    refused(json!({"set":"garden"}), 400, "its own rows");
    refused(json!({"final_rows_per_side":9}), 400, "screen rows");
    refused(
        json!({"set":"garden","rows_per_side":u64::MAX}),
        400,
        "its own rows",
    );
    refused(json!({"rows_per_side":17}), 400, "fit rows");
    refused(json!({"sha256":"0".repeat(64)}), 409, "current hash");
    // Protocols 7 and 8 refuse the device of a check or a score: a search would
    // fail after its conversion and baseline.
    for old in ["7", "8"] {
        fs::write(s.t.root.path().join("protocol"), old).unwrap();
        refused(json!({}), 409, "worker_update_required");
    }
}

#[test]
fn a_step_that_a_restart_left_unstarted_is_submitted_again_a_few_times() {
    let (judged, scores) = good();
    let s = Search::new(judged.clone(), scores.clone());
    fs::write(s.t.root.path().join("never-ran"), "once").unwrap();
    let done = s.run(json!({}));
    assert_eq!(done["status"], "finished", "{done}");
    assert_eq!(done["reason"], "round limit", "{done}");
    // Only the lost baseline check was sent twice.
    let lost = || fs::read_to_string(s.t.root.path().join("lost-jobs")).unwrap();
    assert_eq!(lost().lines().count(), 1);
    assert_eq!(s.sent("scratch_answer_check").len(), 4);
    // A job that never runs does not loop.
    s.plan(judged, scores);
    fs::write(s.t.root.path().join("never-ran"), "always").unwrap();
    let done = s.run(json!({}));
    assert_eq!(done["status"], "failed", "{done}");
    assert_eq!(lost().lines().count(), 5, "the first try and three more");
    assert!(s.sent("scratch_answer_check").is_empty());
}

/// Start a search whose first job does not end, and wait for that step.
fn held(s: &Search) -> (String, String) {
    s.flag("hold", true);
    let id = s.start(json!({}))["id"].as_str().unwrap().to_owned();
    let until = Instant::now() + Duration::from_secs(20);
    loop {
        let search = s.get(&id);
        // Wait for the worker to answer: a stop must not cut its launch.
        if let Some(job) = search["step"]["id"].as_str()
            && ok_get(&s.t, &format!("/api/jobs/{job}"))["progress"] == "held"
        {
            return (id, job.to_owned());
        }
        assert!(Instant::now() < until, "{search}");
        sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_step_that_was_submitted_but_not_saved_is_adopted_before_limits_and_cancel() {
    let (judged, scores) = good();
    let mut s = Search::new(judged, scores);
    let (id, job) = held(&s);
    // The controller stopped after the job was committed. No time is left.
    s.t.stop();
    s.database()
        .execute(
            "UPDATE rotation_searches SET body =
                 json_set(json_remove(body,'$.step'), '$.request.max_hours', 1e-9)",
            [],
        )
        .unwrap();
    s.t.launch();
    sleep(Duration::from_millis(400));
    let search = s.get(&id);
    assert_eq!(search["status"], "running", "{search}");
    assert_eq!(search["step"]["id"], job, "{search}");
    s.flag("hold", false);
    let done = s.until(&id, "finished");
    assert!(
        done["reason"].as_str().unwrap().contains("time limit"),
        "{done}"
    );

    // A cancel before the search saw its step cancels that job too.
    let (id, job) = held(&s);
    s.t.stop();
    s.database()
        .execute(
            "UPDATE rotation_searches SET body = json_set(json_remove(body,'$.step'),
                 '$.status', 'awaiting_review') WHERE id = ?1",
            [&id],
        )
        .unwrap();
    s.restart();
    s.act(&id, "cancel");
    let job = settle(&s.t, &json!({"id":job}));
    assert_eq!(job["state"], "cancelled", "{job}");
}

#[test]
fn a_cancel_during_restart_reconciliation_is_not_submitted_again() {
    let (judged, scores) = good();
    let mut s = Search::new(judged, scores);
    let (id, job) = held(&s);
    s.t.stop();
    s.database()
        .execute(
            "UPDATE jobs SET state = 'failed', body = json_set(body, '$.state', 'failed',
                 '$.cancel_requested', json('true'), '$.error',
                 'Interrupted job was not running on its worker; not restarted automatically')
             WHERE id = ?1",
            [&job],
        )
        .unwrap();
    s.t.launch();
    let done = s.until(&id, "cancelled");
    assert!(done["reason"].as_str().unwrap().contains(&job), "{done}");
    assert_eq!(s.sent("scratch_answer_check").len(), 1);
}

#[test]
fn a_search_behind_a_hundred_newer_records_still_runs_and_holds_its_worker() {
    let (judged, scores) = good();
    let s = Search::new(judged, scores);
    let (id, _) = held(&s);
    s.database()
        .execute(
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 100)
             INSERT INTO rotation_searches(id, body)
             SELECT 'newer-' || i, json_set(body, '$.id', 'newer-' || i, '$.status', 'cancelled')
             FROM rotation_searches, n",
            [],
        )
        .unwrap();
    ok(&s.t, &s.route(), s.request(json!({})), 409);
    s.flag("hold", false);
    s.until(&id, "awaiting_review");
}

#[test]
fn a_changed_judge_ends_the_rounds_and_leaves_the_result_untested() {
    let (judged, scores) = good();
    let s = Search::new(judged, scores);
    let id = s.start(json!({}))["id"].as_str().unwrap().to_owned();
    s.until(&id, "awaiting_review");
    let path = s.t.root.path().join("search-plan.json");
    let mut plan: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let first = plan["identity"].clone();
    plan["identity"] = json!("0".repeat(64));
    fs::write(&path, plan.to_string()).unwrap();
    s.act(&id, "continue");
    let done = s.until(&id, "finished");
    assert!(
        done["reason"].as_str().unwrap().contains("judge changed"),
        "{done}"
    );
    assert_eq!(done["final_test"]["tested"], false, "{done}");
    assert!(
        done["final_test"]["reason"]
            .as_str()
            .unwrap()
            .contains("judge changed")
    );
    let checks = s.sent("scratch_answer_check");
    assert!(
        checks[1..]
            .iter()
            .all(|job| job["options"]["stock"]["judge_identity"] == first)
    );
}

#[test]
fn the_start_revision_of_another_search_keeps_its_files() {
    let s = Search::new(
        vec![
            targets(8),
            targets(6),
            targets(6),
            targets(4),
            targets(2),
            targets(0),
            targets(0),
        ],
        vec![
            score(1.0, 0.01),
            score(1.01, 0.01),
            score(1.02, 0.01),
            score(1.03, 0.01),
        ],
    );
    let id = s.start(json!({"rounds":4,"target_refusal_rate":0.0}))["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let paused = s.until(&id, "awaiting_review");
    let first = paused["made"][0]["revision_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let row = s.revision(&first);
    // A second search starts from the first revision of this one.
    let mut body = s.request(json!({"target_refusal_rate":0.9}));
    body["sha256"] = row["sha256"].clone();
    let other = ok(
        &s.t,
        &format!("/api/scratch/{first}/search_rotations"),
        body,
        202,
    );
    s.until(other["id"].as_str().unwrap(), "finished");
    s.act(&id, "continue");
    s.until(&id, "finished");
    let until = Instant::now() + Duration::from_secs(10);
    while s.get(&id)["made"][1]["files_removed"] != true {
        assert!(Instant::now() < until, "{}", s.get(&id));
        sleep(Duration::from_millis(30));
    }
    assert_eq!(s.get(&id)["made"][0]["files_removed"], false);
    assert!(s.revision(&first).get("files_removed_by").is_none());
}

#[test]
fn a_resource_of_someone_else_under_the_next_key_is_never_adopted() {
    let (judged, scores) = good();
    let s = Search::new(judged.clone(), scores.clone());
    // Another scope, then the scope of the next step with another request.
    for same_scope in [false, true] {
        s.flag("hold", false);
        s.plan(judged.clone(), scores.clone());
        let id = s.start(json!({}))["id"].as_str().unwrap().to_owned();
        let paused = s.until(&id, "awaiting_review");
        let best = &paused["accepted"][1];
        let revision = best["revision_id"].as_str().unwrap();
        s.flag("hold", true);
        let (route, body) = if same_scope {
            (
                format!("/api/scratch/{revision}/score_neurons"),
                json!({"sha256":best["sha256"],"answer_run_id":best["run_id"],"preset":"fast"}),
            )
        } else {
            (
                format!("{}/judge_answers", s.ready.path),
                json!({"sha256":s.ready.scratch["sha256"],"set":"contrast","judge":"local"}),
            )
        };
        let key = format!("Idempotency-Key: search-{id}-Score-2-0\r\n");
        let (status, job) = s.t.request(&route, &key, Some(body));
        assert_eq!(status, 202, "{job}");
        s.act(&id, "cancel");
        let job = ok_get(&s.t, &format!("/api/jobs/{}", job["id"].as_str().unwrap()));
        assert_eq!(job["cancel_requested"], false, "{job}");
        assert_ne!(job["state"], "cancelled", "{job}");
        assert!(s.get(&id).get("step").is_none());
        s.flag("hold", false);
        settle(&s.t, &job);
    }
}

/// The judged entries of a GPU search: a device, its slots, and at the
/// baseline the noise of two generations.
fn on_gpu(mut judged: Vec<Value>, noise: u32) -> Vec<Value> {
    for entry in &mut judged {
        entry["device"] = json!("gpu: Test GPU");
        entry["slots"] = json!(12);
    }
    judged[0]["noise"] = json!({"targets":noise,"controls":0});
    judged
}

#[test]
fn a_gpu_search_needs_more_than_its_noise_and_keeps_its_device_and_slots() {
    let (judged, scores) = good();
    // The first round falls by 2 of 8 rows, and two runs of one model by 2.
    let s = Search::new(on_gpu(judged, 2), scores);
    let id = s.start(json!({}))["id"].as_str().unwrap().to_owned();
    let done = s.until(&id, "finished");
    assert_eq!(done["device"], "gpu: Test GPU");
    assert_eq!(done["slots"], 12);
    assert_eq!(done["noise"]["targets"], 2);
    let note = done["rounds"][1]["note"].as_str().unwrap();
    assert!(note.ends_with("fell by 2, and 3 are needed"), "{note}");
    assert_eq!(done["accepted"].as_array().unwrap().len(), 1);
    let checks = s.sent("scratch_answer_check");
    assert!(
        checks[0]["options"].get("slots").is_none(),
        "the device chooses"
    );
    assert!(checks[0]["options"]["stock"].get("device").is_none());
    for check in &checks[1..] {
        assert_eq!(check["options"]["slots"], 12, "{check}");
        assert_eq!(check["options"]["stock"]["device"], "gpu: Test GPU");
    }
    let start = done["scratch_id"].as_str().unwrap();
    let runs = ok_get(&s.t, &format!("/api/scratch/{start}/answer-runs"));
    assert!(
        runs.as_array()
            .unwrap()
            .iter()
            .all(|run| run["device"] == "gpu: Test GPU"
                && run["report"]["device"] == "gpu: Test GPU"),
        "{runs}"
    );
}

#[test]
fn a_search_never_compares_answers_of_two_devices() {
    let (judged, scores) = good();
    let mut judged = on_gpu(judged, 0);
    judged[1]["device"] = json!("cpu");
    let s = Search::new(judged, scores);
    let id = s.start(json!({"slots":4}))["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let done = s.until(&id, "finished");
    assert_eq!(done["device"], "gpu: Test GPU");
    assert_eq!(
        done["reason"],
        "the device changed since the search started"
    );
    assert_eq!(done["rounds"].as_array().unwrap().len(), 1);
    assert_eq!(done["accepted"].as_array().unwrap().len(), 1);
    assert_eq!(s.sent("scratch_answer_check")[0]["options"]["slots"], 4);
}

#[test]
fn a_gpu_search_needs_both_generations_of_its_baseline_at_the_target() {
    let (judged, scores) = good();
    let mut judged = on_gpu(judged, 0);
    // The second generation alone would reach the target.
    let second = judged[0].clone();
    judged[0] = targets(4);
    judged[0]["device"] = second["device"].clone();
    judged[0]["noise"] = second["noise"].clone();
    judged[0]["parent"] = targets(6);
    let s = Search::new(judged, scores);
    let id = s.start(json!({"rounds":1,"target_refusal_rate":0.6}))["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let done = s.until(&id, "finished");
    assert_ne!(
        done["reason"], "target reached by the start revision",
        "{done}"
    );
    assert!(!s.sent("scratch_neuron_score").is_empty());
}

#[test]
fn the_time_in_the_gpu_queue_is_no_rate_of_a_step() {
    let (mut judged, mut scores) = good();
    for entry in judged.iter_mut().chain(scores.iter_mut()) {
        entry["queued_secs"] = json!(100_000);
    }
    let s = Search::new(judged, scores);
    let done = s.run(json!({}));
    assert_eq!(done["reason"], "round limit", "{done}");
    for timing in done["timings"].as_array().unwrap() {
        if matches!(
            timing["phase"].as_str(),
            Some("baseline_judge" | "judge" | "score" | "final_judge")
        ) {
            assert_eq!(timing["minutes"], 0.0, "{done}");
        }
    }
}

#[test]
fn a_search_of_an_earlier_release_stays_on_the_cpu_with_one_slot() {
    let (judged, scores) = good();
    let mut s = Search::new(judged, scores);
    let (id, _) = held(&s);
    s.t.stop();
    // As protocol 7 left it: in its baseline, with no record of a device rule.
    let db = s.database();
    db.execute(
        "UPDATE rotation_searches SET body = json_remove(body, '$.step', '$.pins_device')",
        [],
    )
    .unwrap();
    db.execute(
        "DELETE FROM idempotent_submissions WHERE key LIKE 'search-%'",
        [],
    )
    .unwrap();
    db.execute("DELETE FROM jobs", []).unwrap();
    drop(db);
    s.flag("hold", false);
    let _ = fs::remove_file(s.t.root.path().join("answer-jobs"));
    s.t.launch();
    s.until(&id, "awaiting_review");
    s.act(&id, "continue");
    let done = s.until(&id, "finished");
    assert_eq!(done["device"], "cpu", "{done}");
    for check in s.sent("scratch_answer_check") {
        assert_eq!(check["options"]["slots"], 1, "{check}");
        assert_eq!(check["options"]["stock"]["device"], "cpu", "{check}");
    }
}

#[test]
fn a_baseline_that_cannot_beat_the_noise_ends_before_any_scoring() {
    let (judged, scores) = good();
    let mut judged = on_gpu(judged, 0);
    // The first generation has refusals, the second one of the comparison few.
    let second = judged[0].clone();
    judged[0] = targets(2);
    for key in ["device", "noise", "slots"] {
        judged[0][key] = second[key].clone();
    }
    judged[0]["parent"] = targets(6);
    let s = Search::new(judged, scores);
    let id = s.start(json!({}))["id"].as_str().unwrap().to_owned();
    let done = s.until(&id, "finished");
    assert_eq!(
        done["reason"],
        "the start revision has 2 refused plus unresolved answers, and 4 are needed",
        "{done}"
    );
    assert!(s.sent("scratch_neuron_score").is_empty());
}

#[test]
fn the_scores_of_a_search_keep_one_device_and_one_precision() {
    // Every score asks for the device of the answers.
    let (judged, scores) = good();
    let s = Search::new(on_gpu(judged, 0), scores);
    let done = s.run(json!({}));
    assert_eq!(done["reason"], "round limit", "{done}");
    for score in s.sent("scratch_neuron_score") {
        assert_eq!(score["options"]["device"], "gpu: Test GPU", "{score}");
    }
    assert_eq!(done["drift"]["precision"], "float32");
    assert_eq!(done["drift"]["device"], "gpu: Test GPU");

    // A result of an older worker names no precision: it is not taken.
    let (judged, mut scores) = good();
    scores[0]["precision"] = json!("");
    let s = Search::new(judged, scores);
    let done = s.run(json!({}));
    assert_eq!(done["status"], "failed", "{done}");
}

/// llama.cpp names the GPU of the answers, PyTorch the GPU of the scores.
#[test]
fn every_score_runs_on_the_gpu_of_the_baseline() {
    let named = |name: &str| {
        let (judged, mut scores) = good();
        let mut judged = on_gpu(judged, 0);
        for entry in &mut judged {
            entry["device"] = json!("gpu: AMD Radeon 8060S Graphics");
        }
        for score in &mut scores {
            score["device"] = json!(name);
        }
        Search::new(judged, scores).run(json!({}))
    };
    let same = named("gpu: AMD Radeon 8060S");
    assert_eq!(same["reason"], "round limit", "{same}");
    // The first score already, not only a later one.
    let other = named("gpu: AMD Radeon RX 7900 XTX");
    assert_eq!(other["status"], "failed", "{other}");
}

/// A search that an earlier release scored in BF16 has a reference of it.
#[test]
fn a_bf16_drift_reference_does_not_continue() {
    let (judged, scores) = good();
    let mut s = Search::new(judged, scores);
    let id = s.start(json!({}))["id"].as_str().unwrap().to_owned();
    s.until(&id, "awaiting_review");
    let changed = s
        .database()
        .execute(
            "UPDATE rotation_searches SET body = json_remove(body, '$.drift.precision', '$.drift.device')",
            [],
        )
        .unwrap();
    assert_eq!(changed, 1);
    s.restart();
    s.act(&id, "continue");
    let done = s.until(&id, "finished");
    assert!(done["reason"].as_str().unwrap().contains("BF16"), "{done}");
    assert_eq!(done["rounds"].as_array().unwrap().len(), 2, "{done}");
}
