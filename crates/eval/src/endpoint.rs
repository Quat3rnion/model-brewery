use crate::{
    bounded,
    gsm8k::{Predictions, Question, MAX_TOKENS},
    hash_ok, precision_ok, read, Result,
};
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs::File,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    url: String,
    model: String,
    source_sha256: String,
    runtime_id: String,
    precision: Option<String>,
    #[serde(default)]
    bf16_attested: bool,
    bearer_env: Option<String>,
    #[serde(default)]
    synthetic: bool,
    /// Time limit of one completion request. The default is 120 seconds.
    timeout_seconds: Option<u64>,
    /// Bounded in-flight completion requests (1..=32). Defaults to 1 unless
    /// configured here or via `BREWERY_EVAL_CONCURRENCY`.
    #[serde(default)]
    concurrency: Option<usize>,
}

const ATTEMPTS: u32 = 4;
const MAX_CONCURRENCY: usize = 32;
const CONCURRENCY_ENV: &str = "BREWERY_EVAL_CONCURRENCY";

fn id_ok(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b))
}

fn resolve_concurrency(configured: Option<usize>) -> Result<usize> {
    if let Some(n) = configured {
        if !(1..=MAX_CONCURRENCY).contains(&n) {
            return Err("invalid baseline endpoint concurrency".into());
        }
        return Ok(n);
    }
    match std::env::var(CONCURRENCY_ENV) {
        Ok(raw) => {
            let n: usize = raw
                .parse()
                .map_err(|_| format!("invalid {CONCURRENCY_ENV}"))?;
            if !(1..=MAX_CONCURRENCY).contains(&n) {
                return Err(format!("{CONCURRENCY_ENV} must be 1..={MAX_CONCURRENCY}").into());
            }
            Ok(n)
        }
        Err(std::env::VarError::NotPresent) => Ok(1),
        Err(_) => Err(format!("invalid {CONCURRENCY_ENV}").into()),
    }
}

fn classify_transport_error(error: &ureq::Error) -> (bool, String) {
    match error {
        ureq::Error::StatusCode(code) => (*code == 429 || *code >= 500, format!("HTTP {code}")),
        ureq::Error::Timeout(_) => (true, "timeout".into()),
        ureq::Error::Io(_) => (true, "connection error".into()),
        _ => (true, "transport error".into()),
    }
}

pub fn load(id: &str) -> Result<Source> {
    if !id_ok(id) {
        return Err("invalid baseline source ID".into());
    }
    let path =
        std::env::var_os("BREWERY_BASELINE_CONFIG").ok_or("no baseline endpoint configuration")?;
    let mut config: BTreeMap<String, Source> = read(File::open(path)?, 64 * 1024)
        .map_err(|_| "invalid operator baseline configuration")?;
    config
        .remove(id)
        .ok_or_else(|| "baseline source is not configured".into())
}

impl Source {
    fn fetch_row(
        &self,
        client: &ureq::Agent,
        url: &ureq::http::Uri,
        secret: Option<&str>,
        index: usize,
        q: &Question,
    ) -> std::result::Result<String, String> {
        // Temperature zero makes a repeated request give the same row.
        let mut attempt = 1;
        let body = loop {
            let request = client.post(url.clone());
            let request = if let Some(secret) = secret {
                request.header("Authorization", format!("Bearer {secret}"))
            } else {
                request
            };
            let sent = request.send_json(json!({
                "model": self.model,
                "prompt": q.prompt,
                "temperature": 0,
                "max_tokens": MAX_TOKENS,
                "stream": false,
                "n": 1
            }));
            let (transient, reason) = match sent {
                Ok(mut response) => {
                    let status = response.status().as_u16();
                    let exact = |key, expected| {
                        let mut values = response.headers().get_all(key).iter();
                        values.next().and_then(|v| v.to_str().ok()) == Some(expected)
                            && values.next().is_none()
                    };
                    if status != 200 {
                        return Err(format!(
                            "baseline endpoint returned unexpected HTTP {status} at row {}",
                            index + 1
                        ));
                    }
                    // Another identity is never retried.
                    if !exact("X-Brewery-Source-Sha256", self.source_sha256.as_str())
                        || !exact("X-Brewery-Runtime-Id", self.runtime_id.as_str())
                    {
                        return Err(format!(
                            "baseline endpoint identity was not verified at row {}",
                            index + 1
                        ));
                    }
                    match bounded(response.body_mut().as_reader(), 256 * 1024) {
                        Ok(body) => break body,
                        Err(_) => (true, "response body read or size error".into()),
                    }
                }
                Err(error) => classify_transport_error(&error),
            };
            if !transient || attempt == ATTEMPTS {
                return Err(format!(
                    "baseline endpoint request failed at row {} ({reason})",
                    index + 1
                ));
            }
            thread::sleep(Duration::from_secs(1 << (attempt - 1)));
            attempt += 1;
        };
        #[derive(Deserialize)]
        struct Reply {
            model: String,
            choices: Vec<Choice>,
        }
        #[derive(Deserialize)]
        struct Choice {
            text: String,
            finish_reason: String,
        }
        let response: Reply = serde_json::from_slice(&body)
            .map_err(|_| format!("invalid baseline completion at row {}", index + 1))?;
        let [choice] = response.choices.as_slice() else {
            return Err("expected one baseline completion".into());
        };
        if response.model != self.model
            || !matches!(choice.finish_reason.as_str(), "length" | "stop")
        {
            return Err("baseline completion model or finish reason differs from protocol".into());
        }
        Ok(choice.text.clone())
    }

    pub fn run(
        &self,
        id: &str,
        questions: &[Question],
        synthetic: bool,
        progress: &crate::progress::Progress,
    ) -> Result<Predictions> {
        if self.synthetic != synthetic {
            return Err("baseline endpoint synthetic designation does not match job".into());
        }
        let url = self
            .url
            .parse::<ureq::http::Uri>()
            .map_err(|_| "invalid baseline endpoint configuration")?;
        let local = matches!(url.host(), Some("127.0.0.1" | "[::1]"));
        if !(url.scheme_str() == Some("https") || (local && url.scheme_str() == Some("http")))
            || url.authority().is_none_or(|a| a.as_str().contains('@'))
            || url.query().is_some()
            || self.url.contains('#')
            || url.path() != "/v1/completions"
            || !hash_ok(&self.source_sha256)
            || !id_ok(&self.runtime_id)
            || self.model.is_empty()
            || self.model.len() > 256
            || self.model.chars().any(char::is_control)
            || self.precision.as_deref().is_some_and(|p| !precision_ok(p))
            || (self.bf16_attested && (synthetic || self.precision.as_deref() != Some("bf16")))
            || self
                .timeout_seconds
                .is_some_and(|s| !(1..=3600).contains(&s))
        {
            return Err("invalid baseline endpoint or identity configuration".into());
        }
        let concurrency = resolve_concurrency(self.concurrency)?;
        let secret = self
            .bearer_env
            .as_ref()
            .map(|name| {
                if !name.starts_with("BREWERY_BASELINE_TOKEN_") {
                    return Err("invalid baseline token environment variable");
                }
                std::env::var(name).map_err(|_| "baseline endpoint token is unavailable")
            })
            .transpose()?;
        let client: ureq::Agent = ureq::Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .timeout_global(Some(Duration::from_secs(
                self.timeout_seconds.unwrap_or(120),
            )))
            .build()
            .into();
        let mut phase = progress.start(
            "baseline_questions",
            "questions",
            Some(questions.len() as u64),
        );
        let workers = concurrency.min(questions.len().max(1));
        let texts = if workers <= 1 {
            let mut texts = Vec::with_capacity(questions.len());
            for (index, q) in questions.iter().enumerate() {
                let text = self
                    .fetch_row(&client, &url, secret.as_deref(), index, q)
                    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                texts.push(text);
                phase.advance(1);
            }
            texts
        } else {
            let next = AtomicUsize::new(0);
            let stop = AtomicBool::new(false);
            let mut slots: Vec<Option<String>> = vec![None; questions.len()];
            let mut first_error: Option<(usize, String)> = None;
            thread::scope(|scope| {
                let (send, recv) = mpsc::channel::<(usize, std::result::Result<String, String>)>();
                for _ in 0..workers {
                    let send = send.clone();
                    let next = &next;
                    let stop = &stop;
                    let client = &client;
                    let url = &url;
                    let secret = secret.as_deref();
                    scope.spawn(move || {
                        while !stop.load(Ordering::Acquire) {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(q) = questions.get(index) else {
                                break;
                            };
                            let outcome = self.fetch_row(client, url, secret, index, q);
                            if outcome.is_err() {
                                stop.store(true, Ordering::Release);
                            }
                            if send.send((index, outcome)).is_err() {
                                break;
                            }
                        }
                    });
                }
                drop(send);
                for (index, outcome) in recv {
                    match outcome {
                        Ok(text) => {
                            slots[index] = Some(text);
                            phase.advance(1);
                        }
                        Err(err) => {
                            stop.store(true, Ordering::Release);
                            if first_error.as_ref().is_none_or(|(prev, _)| index < *prev) {
                                first_error = Some((index, err));
                            }
                        }
                    }
                }
            });
            if let Some((_, err)) = first_error {
                return Err(err.into());
            }
            slots
                .into_iter()
                .map(|slot| slot.ok_or_else(|| "missing baseline completion".into()))
                .collect::<Result<Vec<_>>>()?
        };
        phase.finish();
        let mut provenance = json!({
            "method":if synthetic {"synthetic-endpoint-fixture"} else if self.bf16_attested {
                "operator-bf16-endpoint"
            } else {"operator-reference-endpoint"},
            "baseline_source":id,"runtime_id":self.runtime_id,
            "model":self.model,"source_evidence":"matched-response-headers"
        });
        if let Some(precision) = &self.precision {
            provenance["precision"] = json!(precision);
        }
        if self.bf16_attested {
            provenance["bf16_attested"] = json!(true);
        }
        Predictions::new(
            self.source_sha256.clone(),
            provenance,
            questions,
            texts,
            synthetic,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::Progress;
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
    };

    const SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    fn sample_questions(n: usize) -> Vec<Question> {
        crate::gsm8k::test().unwrap().into_iter().take(n).collect()
    }

    fn source(url: String, concurrency: Option<usize>) -> Source {
        Source {
            url,
            model: "fixture-model".into(),
            source_sha256: SHA.into(),
            runtime_id: "fixture-runtime".into(),
            precision: Some("bf16".into()),
            bf16_attested: false,
            bearer_env: None,
            synthetic: true,
            timeout_seconds: Some(10),
            concurrency,
        }
    }

    #[test]
    fn concurrent_endpoint_requests_preserve_deterministic_row_order() {
        let questions = sample_questions(12);
        let prompt_to_idx: BTreeMap<String, usize> = questions
            .iter()
            .enumerate()
            .map(|(i, q)| (q.prompt.clone(), i))
            .collect();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1/completions", listener.local_addr().unwrap());
        let total = questions.len();
        let server = thread::spawn(move || {
            let map = &prompt_to_idx;
            thread::scope(|scope| {
                for _ in 0..total {
                    let (mut conn, _) = listener.accept().unwrap();
                    scope.spawn(move || {
                        conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                        let mut reader = BufReader::new(&mut conn);
                        let mut len = 0usize;
                        loop {
                            let mut line = String::new();
                            reader.read_line(&mut line).unwrap();
                            if line == "\r\n" {
                                break;
                            }
                            if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:")
                            {
                                len = v.trim().parse().unwrap();
                            }
                        }
                        let mut body = vec![0u8; len];
                        reader.read_exact(&mut body).unwrap();
                        let req: serde_json::Value = serde_json::from_slice(&body).unwrap();
                        let prompt = req["prompt"].as_str().unwrap();
                        let idx = map[prompt];
                        // Delay earlier rows more so responses complete out of order.
                        if idx.is_multiple_of(3) {
                            thread::sleep(Duration::from_millis(40));
                        }
                        let reply = json!({
                            "model": "fixture-model",
                            "choices": [{"text": format!("#### {}", idx + 10), "finish_reason": "stop"}]
                        })
                        .to_string();
                        write!(
                            conn,
                            "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\nX-Brewery-Source-Sha256: {SHA}\r\nX-Brewery-Runtime-Id: fixture-runtime\r\n\r\n{reply}",
                            reply.len()
                        )
                        .unwrap();
                    });
                }
            });
        });
        let dir = tempfile::tempdir().unwrap();
        let progress = Progress::new(dir.path(), std::iter::empty::<&std::path::Path>());
        let preds = source(url, Some(4))
            .run("fixture", &questions, true, &progress)
            .unwrap();
        server.join().unwrap();
        assert_eq!(preds.predictions.len(), 12);
        for (i, pred) in preds.predictions.iter().enumerate() {
            assert_eq!(pred.id, i + 1);
            assert_eq!(pred.question_sha256, questions[i].sha256);
            assert_eq!(pred.text, format!("#### {}", i + 10));
        }
    }

    #[test]
    fn endpoint_errors_preserve_http_status_class() {
        let questions = sample_questions(1);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1/completions", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(&mut conn);
            let mut len = 0usize;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" {
                    break;
                }
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap();
                }
            }
            let mut body = vec![0u8; len];
            reader.read_exact(&mut body).unwrap();
            write!(
                conn,
                "HTTP/1.1 401 Unauthorized\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
            )
            .unwrap();
        });
        let dir = tempfile::tempdir().unwrap();
        let progress = Progress::new(dir.path(), std::iter::empty::<&std::path::Path>());
        let err = source(url, Some(1))
            .run("fixture", &questions, true, &progress)
            .err()
            .unwrap()
            .to_string();
        server.join().unwrap();
        assert!(err.contains("row 1") && err.contains("HTTP 401"), "{err}");
    }

    #[test]
    fn resolve_concurrency_checks_configured_bounds() {
        assert_eq!(resolve_concurrency(Some(1)).unwrap(), 1);
        assert_eq!(
            resolve_concurrency(Some(MAX_CONCURRENCY)).unwrap(),
            MAX_CONCURRENCY
        );
        assert!(resolve_concurrency(Some(0)).is_err());
        assert!(resolve_concurrency(Some(MAX_CONCURRENCY + 1)).is_err());
        if std::env::var_os(CONCURRENCY_ENV).is_none() {
            assert_eq!(resolve_concurrency(None).unwrap(), 1);
        }
    }

    #[test]
    fn classify_transport_error_distinguishes_transient_and_permanent() {
        assert_eq!(
            classify_transport_error(&ureq::Error::StatusCode(429)),
            (true, "HTTP 429".into())
        );
        assert_eq!(
            classify_transport_error(&ureq::Error::StatusCode(503)),
            (true, "HTTP 503".into())
        );
        assert_eq!(
            classify_transport_error(&ureq::Error::StatusCode(400)),
            (false, "HTTP 400".into())
        );
        assert_eq!(
            classify_transport_error(&ureq::Error::Timeout(ureq::Timeout::Global)),
            (true, "timeout".into())
        );
        assert_eq!(
            classify_transport_error(&ureq::Error::Io(std::io::Error::new(
                std::io::ErrorKind::ConnectionReset,
                "reset"
            ))),
            (true, "connection error".into())
        );
        assert_eq!(
            classify_transport_error(&ureq::Error::TooManyRedirects),
            (true, "transport error".into())
        );
    }

    #[test]
    fn endpoint_rejects_invalid_configs_and_protocol_mismatches() {
        let questions = sample_questions(1);
        let dir = tempfile::tempdir().unwrap();
        let progress = Progress::new(dir.path(), std::iter::empty::<&std::path::Path>());

        let mismatch = source("http://127.0.0.1:1/v1/completions".into(), Some(1))
            .run("fixture", &questions, false, &progress);
        assert!(mismatch.is_err());

        let bad_url = source("http://127.0.0.1:1/wrong".into(), Some(1))
            .run("fixture", &questions, true, &progress);
        assert!(bad_url.is_err());

        let mut bad_token = source("http://127.0.0.1:1/v1/completions".into(), Some(1));
        bad_token.bearer_env = Some("NOT_ALLOWED_PREFIX".into());
        assert!(bad_token
            .run("fixture", &questions, true, &progress)
            .is_err());

        let cases: [(&str, &str, &str); 4] = [
            ("", "{}", "identity was not verified"),
            (
                "X-Brewery-Source-Sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\r\nX-Brewery-Runtime-Id: fixture-runtime\r\n",
                "notjson",
                "invalid baseline completion",
            ),
            (
                "X-Brewery-Source-Sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\r\nX-Brewery-Runtime-Id: fixture-runtime\r\n",
                "{\"model\":\"fixture-model\",\"choices\":[]}",
                "expected one baseline completion",
            ),
            (
                "X-Brewery-Source-Sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\r\nX-Brewery-Runtime-Id: fixture-runtime\r\n",
                "{\"model\":\"other-model\",\"choices\":[{\"text\":\"x\",\"finish_reason\":\"content_filter\"}]}",
                "differs from protocol",
            ),
        ];

        for (headers, payload, expected) in cases {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}/v1/completions", listener.local_addr().unwrap());
            let reply = format!(
                "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n{headers}\r\n{payload}",
                payload.len()
            );
            let server = thread::spawn(move || {
                let (mut conn, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(&mut conn);
                let mut len = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0u8; len];
                reader.read_exact(&mut body).unwrap();
                conn.write_all(reply.as_bytes()).unwrap();
            });
            let err = source(url, Some(1))
                .run("fixture", &questions, true, &progress)
                .err()
                .unwrap()
                .to_string();
            server.join().unwrap();
            assert!(err.contains(expected), "expected {expected:?} in {err:?}");
        }
    }

    #[test]
    fn concurrent_endpoint_errors_propagate_failure() {
        let questions = sample_questions(4);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1/completions", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            listener.set_nonblocking(false).unwrap();
            for _ in 0..4 {
                let Ok((mut conn, _)) = listener.accept() else {
                    break;
                };
                let _ = conn.set_read_timeout(Some(Duration::from_secs(2)));
                let mut reader = BufReader::new(&mut conn);
                let mut len = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap_or(0);
                    }
                }
                let mut body = vec![0u8; len];
                let _ = reader.read_exact(&mut body);
                let _ = write!(
                    conn,
                    "HTTP/1.1 403 Forbidden\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
                );
            }
        });
        let dir = tempfile::tempdir().unwrap();
        let progress = Progress::new(dir.path(), std::iter::empty::<&std::path::Path>());
        let err = source(url, Some(4))
            .run("fixture", &questions, true, &progress)
            .err()
            .unwrap()
            .to_string();
        drop(server);
        assert!(err.contains("HTTP 403"), "{err}");
    }
}
