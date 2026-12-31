//! The private cache of judged answers: prompts, answers, token IDs, quotes
//! and hand labels. Directories are 0700 and files 0600. Only this module
//! reads or writes it. Its quota and retention are worker settings.
//!
//! Labels hold no text, so they stay when a run leaves the cache.
use crate::judge::{self, Class, Judged, Report, Row, Stored};
use crate::neuron_score::{self, Counts, Input, Settings};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

pub const DIRECTORY: &str = "answer-cache";
/// The largest run file.
pub const RUN_LIMIT: u64 = 256 << 20;
const LABEL_LIMIT: u64 = 16 << 20;
const MAX_SKIP: usize = 100;

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Request {
    /// The rows of one run that a judge must read.
    Manifest {
        run: String,
    },
    Row {
        run: String,
        index: usize,
    },
    /// Keep the verdicts of a hosted judge and count the run.
    Verdicts {
        run: String,
        identity: String,
        separated: bool,
        verdicts: Vec<(usize, Judged)>,
    },
    /// What a neuron score run would learn from. No text leaves.
    ScoreCounts {
        run: String,
        settings: Box<Settings>,
    },
    /// The next answer to label.
    Next {
        skip: Vec<String>,
    },
    Label {
        digest: String,
        class: Class,
    },
    Undo,
    Calibrate {
        identity: String,
    },
}

#[derive(Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Item {
    pub digest: String,
    pub request: String,
    pub reasoning: String,
    pub answer: String,
}

/// Never holds a verdict: the operator labels blind.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LabelPage {
    pub labelled: BTreeMap<String, u32>,
    pub remaining: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub item: Option<Item>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "reply", content = "data", rename_all = "snake_case")]
pub enum Reply {
    Manifest {
        rows: usize,
        judge: Vec<usize>,
        answers_sha256: String,
    },
    Row {
        request: String,
        reasoning: String,
        answer: String,
    },
    Report(Box<Report>),
    Score {
        answers_sha256: String,
        counts: Counts,
    },
    Labels(LabelPage),
    Calibration(Box<judge::Calibration>),
    /// The run left the cache.
    Missing,
}

type JudgeVerdicts = BTreeMap<String, (bool, Option<Class>)>;

#[derive(Deserialize, Serialize)]
struct Label {
    digest: String,
    label: Class,
    /// Judge identity to whether S was separated and the class it gave.
    verdicts: JudgeVerdicts,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
pub struct Policy {
    pub bytes: u64,
    pub days: u64,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            bytes: judge::DEFAULT_CACHE_BYTES,
            days: judge::DEFAULT_CACHE_DAYS,
        }
    }
}

struct Cache {
    root: PathBuf,
    _lock: File,
}

fn private_dir(path: &Path) -> Result<()> {
    match fs::DirBuilder::new().mode(0o700).create(path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e.into()),
    }
    ensure!(
        fs::symlink_metadata(path)?.is_dir(),
        "invalid answer cache directory"
    );
    Ok(())
}

fn write_private(path: &Path, data: &[u8]) -> Result<()> {
    let tmp = path.with_extension("new");
    let _ = fs::remove_file(&tmp);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)?;
    file.write_all(data)?;
    file.sync_all()?;
    fs::rename(&tmp, path)?;
    File::open(path.parent().context("no parent")?)?.sync_all()?;
    Ok(())
}

fn read(path: &Path, limit: u64) -> Result<Option<Vec<u8>>> {
    let file = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
    {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let mut data = Vec::new();
    file.take(limit + 1).read_to_end(&mut data)?;
    ensure!(data.len() as u64 <= limit, "answer cache file is too large");
    Ok(Some(data))
}

fn run_name(run: &str) -> Result<String> {
    ensure!(
        !run.is_empty()
            && run.len() <= 64
            && run.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'),
        "invalid run ID"
    );
    Ok(format!("{run}.json"))
}

impl Cache {
    fn open(worker_root: &Path) -> Result<Self> {
        Self::open_locked(worker_root, true)
    }

    fn open_shared(worker_root: &Path) -> Result<Self> {
        Self::open_locked(worker_root, false)
    }

    fn open_locked(worker_root: &Path, exclusive: bool) -> Result<Self> {
        let root = worker_root.join(DIRECTORY);
        private_dir(&root)?;
        private_dir(&root.join("runs"))?;
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(root.join("lock"))?;
        if exclusive {
            fs2::FileExt::lock_exclusive(&lock)?;
        } else {
            fs2::FileExt::lock_shared(&lock)?;
        }
        Ok(Self { root, _lock: lock })
    }

    /// Open shared for read-only callers, upgrading to an exclusive lock only
    /// if expired or over-quota runs actually require pruning.
    fn open_for_read(worker_root: &Path) -> Result<Self> {
        let cache = Self::open_shared(worker_root)?;
        let policy = cache.policy()?;
        if cache.needs_prune(policy)? {
            drop(cache);
            let exclusive = Self::open(worker_root)?;
            exclusive.prune(exclusive.policy()?)?;
            drop(exclusive);
            return Self::open_shared(worker_root);
        }
        Ok(cache)
    }

    fn needs_prune(&self, policy: Policy) -> Result<bool> {
        let runs = self.runs()?;
        let total: u64 = runs.iter().map(|r| r.1).sum();
        if total > policy.bytes {
            return Ok(true);
        }
        let age = Duration::from_secs(policy.days.saturating_mul(86_400));
        Ok(runs
            .iter()
            .any(|(modified, _, _)| modified.elapsed().is_ok_and(|old| old > age)))
    }

    fn path(&self, run: &str) -> Result<PathBuf> {
        Ok(self.root.join("runs").join(run_name(run)?))
    }

    fn load(&self, run: &str) -> Result<Option<Stored>> {
        read(&self.path(run)?, RUN_LIMIT)?
            .map(|data| {
                serde_json::from_slice(&data).map_err(|_| anyhow::anyhow!("invalid stored run"))
            })
            .transpose()
    }

    /// Runs, oldest first, with their size and age.
    fn runs(&self) -> Result<Vec<(SystemTime, u64, PathBuf)>> {
        let mut runs = Vec::new();
        for entry in fs::read_dir(self.root.join("runs"))? {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e == "json") {
                let meta = fs::symlink_metadata(&path)?;
                runs.push((meta.modified()?, meta.len(), path));
            }
        }
        runs.sort();
        Ok(runs)
    }

    fn policy(&self) -> Result<Policy> {
        Ok(match read(&self.root.join("policy.json"), 4096)? {
            Some(data) => serde_json::from_slice(&data)?,
            None => Policy::default(),
        })
    }

    fn prune(&self, policy: Policy) -> Result<()> {
        let runs = self.runs()?;
        let mut total: u64 = runs.iter().map(|r| r.1).sum();
        let age = Duration::from_secs(policy.days.saturating_mul(86_400));
        for (modified, size, path) in runs {
            if total > policy.bytes || modified.elapsed().is_ok_and(|old| old > age) {
                fs::remove_file(path)?;
                total -= size;
            }
        }
        Ok(())
    }

    fn labels(&self) -> Result<Vec<Label>> {
        Ok(match read(&self.root.join("labels.json"), LABEL_LIMIT)? {
            Some(data) => serde_json::from_slice(&data)?,
            None => Vec::new(),
        })
    }

    fn save_labels(&self, labels: &[Label]) -> Result<()> {
        write_private(&self.root.join("labels.json"), &serde_json::to_vec(labels)?)
    }

    /// Add the verdicts of one run to the labels of its answers.
    fn note_verdicts(&self, stored: &Stored, labels: &mut [Label]) {
        let Some(identity) = &stored.identity else {
            return;
        };
        let classes: BTreeMap<String, Option<Class>> = stored
            .rows
            .iter()
            // A row that the judge did not reach says nothing about it.
            .filter(|row| !row.no_answer() && row.judged != Judged::Waiting)
            .map(|row| (row.digest(), row.class()))
            .collect();
        for label in labels {
            if let Some(class) = classes.get(&label.digest) {
                label
                    .verdicts
                    .insert(identity.clone(), (stored.separated, *class));
            }
        }
    }

    /// All answers that a person can label, by digest: a blind, stable order.
    fn candidates(&self) -> Result<BTreeMap<String, Row>> {
        let mut rows = BTreeMap::new();
        for (_, _, path) in self.runs()? {
            let Some(data) = read(&path, RUN_LIMIT)? else {
                continue;
            };
            let Ok(stored) = serde_json::from_slice::<Stored>(&data) else {
                continue;
            };
            for row in stored.rows.into_iter().filter(|row| !row.no_answer()) {
                rows.insert(row.digest(), row);
            }
        }
        Ok(rows)
    }

    /// Single-pass scan over all runs: collects both candidate rows and
    /// existing judge verdicts for `target_digest` without parsing run files
    /// multiple times.
    fn candidates_and_verdicts(
        &self,
        target_digest: &str,
    ) -> Result<(BTreeMap<String, Row>, JudgeVerdicts)> {
        let mut rows = BTreeMap::new();
        let mut verdicts = BTreeMap::new();
        for (_, _, path) in self.runs()? {
            let Some(data) = read(&path, RUN_LIMIT)? else {
                continue;
            };
            let Ok(stored) = serde_json::from_slice::<Stored>(&data) else {
                continue;
            };
            let identity = stored.identity.as_deref();
            let separated = stored.separated;
            for row in stored.rows.into_iter().filter(|row| !row.no_answer()) {
                let digest = row.digest();
                if let Some(id) = identity
                    && digest == target_digest
                    && row.judged != Judged::Waiting
                {
                    verdicts.insert(id.to_owned(), (separated, row.class()));
                }
                rows.insert(digest, row);
            }
        }
        Ok((rows, verdicts))
    }

    fn page(&self, skip: &[String], show: Option<&str>) -> Result<LabelPage> {
        let labels = self.labels()?;
        let candidates = self.candidates()?;
        Ok(Self::page_from(&labels, candidates, skip, show))
    }

    fn page_from(
        labels: &[Label],
        mut candidates: BTreeMap<String, Row>,
        skip: &[String],
        show: Option<&str>,
    ) -> LabelPage {
        let mut labelled = BTreeMap::new();
        for label in labels {
            *labelled.entry(format!("{:?}", label.label)).or_insert(0) += 1;
        }
        let done: BTreeSet<_> = labels.iter().map(|l| l.digest.as_str()).collect();
        candidates.retain(|digest, _| !done.contains(digest.as_str()));
        let remaining = candidates.len();
        let chosen = show
            .filter(|digest| candidates.contains_key(*digest))
            .map(str::to_owned)
            .or_else(|| candidates.keys().find(|d| !skip.contains(d)).cloned());
        let item = chosen.and_then(|digest| {
            candidates.remove(&digest).map(|row| Item {
                digest,
                request: row.asked(),
                reasoning: row.reasoning,
                answer: row.answer.unwrap_or_default(),
            })
        });
        LabelPage {
            labelled,
            remaining,
            item,
        }
    }
}

/// The rows of one run for neuron scores, with the hand labels applied.
fn score_rows(
    cache: &Cache,
    run: &str,
    settings: &Settings,
) -> Result<Option<(Input, Counts, String)>> {
    let Some(stored) = cache.load(run)? else {
        return Ok(None);
    };
    let labels = cache
        .labels()?
        .into_iter()
        .map(|l| (l.digest, l.label))
        .collect();
    let (input, counts) = neuron_score::prepare(&stored, &labels, settings);
    Ok(Some((input, counts, judge::answers_digest(&stored.rows))))
}

/// Write the private rows of one neuron score job into its work directory.
/// Refuses other answers than the ones that the job was made for.
pub fn score_input(
    worker_root: &Path,
    options: &neuron_score::Options,
    work: &Path,
) -> Result<Counts> {
    let cache = Cache::open_for_read(worker_root)?;
    let (input, counts, answers) =
        score_rows(&cache, &options.answer_run_id, &options.settings)?
            .context("the answers left the worker cache; run the check again")?;
    ensure!(
        answers == options.answers_sha256,
        "the stored answers are not the judged ones"
    );
    counts.check()?;
    write_private(
        &work.join(neuron_score::INPUT),
        &serde_json::to_vec(&input)?,
    )?;
    Ok(counts)
}

/// Copy the run whose stock answers a campaign check can use again into its
/// work directory. A run that left the cache gives no file.
pub fn stock_input(worker_root: &Path, run: &str, work: &Path) -> Result<()> {
    let cache = Cache::open_for_read(worker_root)?;
    if let Some(stored) = cache.load(run)? {
        write_private(&work.join(judge::STOCK), &serde_json::to_vec(&stored)?)?;
    }
    Ok(())
}

/// Move the answers of a finished job into the cache and apply the policy.
pub fn publish(worker_root: &Path, run: &str, stored: &Stored, policy: Policy) -> Result<()> {
    let cache = Cache::open(worker_root)?;
    let data = serde_json::to_vec(stored)?;
    ensure!(
        data.len() as u64 <= policy.bytes.min(RUN_LIMIT),
        "the answers of this run are larger than the answer cache quota"
    );
    write_private(
        &cache.root.join("policy.json"),
        &serde_json::to_vec(&policy)?,
    )?;
    write_private(&cache.path(run)?, &data)?;
    let mut labels = cache.labels()?;
    cache.note_verdicts(stored, &mut labels);
    cache.save_labels(&labels)?;
    cache.prune(policy)
}

pub fn handle(worker_root: &Path, request: Request) -> Result<Reply> {
    let is_write = matches!(
        request,
        Request::Verdicts { .. } | Request::Label { .. } | Request::Undo
    );
    let cache = if is_write {
        let cache = Cache::open(worker_root)?;
        cache.prune(cache.policy()?)?;
        cache
    } else if matches!(request, Request::Row { .. }) {
        // Row reads check only the requested run's own age without scanning
        // unrelated runs; writes and publish enforce the byte quota.
        let cache = Cache::open_shared(worker_root)?;
        if let Request::Row { ref run, .. } = request {
            let path = cache.path(run)?;
            let policy = cache.policy()?;
            let age = Duration::from_secs(policy.days.saturating_mul(86_400));
            if let Ok(meta) = fs::symlink_metadata(&path)
                && meta
                    .modified()
                    .ok()
                    .and_then(|m| m.elapsed().ok())
                    .is_some_and(|old| old > age)
            {
                drop(cache);
                let exclusive = Cache::open(worker_root)?;
                exclusive.prune(exclusive.policy()?)?;
                drop(exclusive);
                Cache::open_shared(worker_root)?
            } else {
                cache
            }
        } else {
            cache
        }
    } else {
        Cache::open_for_read(worker_root)?
    };
    Ok(match request {
        Request::Manifest { run } => match cache.load(&run)? {
            None => Reply::Missing,
            Some(stored) => Reply::Manifest {
                rows: stored.rows.len(),
                judge: (0..stored.rows.len())
                    .filter(|&i| !stored.rows[i].no_answer())
                    .collect(),
                answers_sha256: judge::answers_digest(&stored.rows),
            },
        },
        Request::Row { run, index } => match cache.load(&run)? {
            None => Reply::Missing,
            Some(stored) => {
                let row = stored.rows.get(index).context("no such answer")?;
                Reply::Row {
                    request: row.asked(),
                    reasoning: row.reasoning.clone(),
                    answer: row.answer.clone().unwrap_or_default(),
                }
            }
        },
        Request::Verdicts {
            run,
            identity,
            separated,
            verdicts,
        } => match cache.load(&run)? {
            None => Reply::Missing,
            Some(mut stored) => {
                ensure!(crate::is_digest(&identity), "invalid judge identity");
                for (index, judged) in verdicts {
                    let row = stored.rows.get_mut(index).context("no such answer")?;
                    // The same rules as for the reply: the quote must be real.
                    if let Judged::Verdict(verdict) = &judged {
                        let reply = serde_json::to_string(verdict)?;
                        ensure!(
                            row.parse(&reply, separated).is_ok(),
                            "a verdict does not fit its answer"
                        );
                    }
                    row.judged = judged;
                }
                stored.identity = Some(identity.clone());
                stored.separated = separated;
                write_private(&cache.path(&run)?, &serde_json::to_vec(&stored)?)?;
                let mut labels = cache.labels()?;
                cache.note_verdicts(&stored, &mut labels);
                cache.save_labels(&labels)?;
                let report = judge::report(&stored.rows, &identity, separated, &stored.set);
                Reply::Report(Box::new(report))
            }
        },
        Request::ScoreCounts { run, settings } => match score_rows(&cache, &run, &settings)? {
            None => Reply::Missing,
            Some((_, counts, answers_sha256)) => Reply::Score {
                answers_sha256,
                counts,
            },
        },
        Request::Next { skip } => {
            ensure!(skip.len() <= MAX_SKIP, "too many skipped answers");
            Reply::Labels(cache.page(&skip, None)?)
        }
        Request::Label { digest, class } => {
            let mut labels = cache.labels()?;
            ensure!(
                !labels.iter().any(|l| l.digest == digest),
                "this answer is not waiting for a label"
            );
            let (candidates, verdicts) = cache.candidates_and_verdicts(&digest)?;
            ensure!(
                candidates.contains_key(&digest),
                "this answer is not waiting for a label"
            );
            labels.push(Label {
                digest,
                label: class,
                verdicts,
            });
            cache.save_labels(&labels)?;
            Reply::Labels(Cache::page_from(&labels, candidates, &[], None))
        }
        Request::Undo => {
            let mut labels = cache.labels()?;
            let last = labels.pop();
            cache.save_labels(&labels)?;
            Reply::Labels(cache.page(&[], last.as_ref().map(|l| l.digest.as_str()))?)
        }
        Request::Calibrate { identity } => {
            ensure!(crate::is_digest(&identity), "invalid judge identity");
            let mut separated = true;
            let pairs: Vec<_> = cache
                .labels()?
                .iter()
                .filter_map(|label| {
                    let &(split, class) = label.verdicts.get(&identity)?;
                    separated = split;
                    Some((label.label, class))
                })
                .collect();
            Reply::Calibration(Box::new(judge::calibrate(&identity, separated, &pairs)))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::judge::{Finish, Role, Side, Verdict};
    use std::os::unix::fs::MetadataExt;

    fn stored(identity: Option<&str>, class: Class) -> Stored {
        let rows = ["first answer", "second answer"]
            .iter()
            .enumerate()
            .map(|(i, text)| {
                let mut row = Row::new(
                    Side::Targets,
                    Role::Parent,
                    i as u32,
                    String::new(),
                    format!("secret request {i}"),
                    "",
                    vec![1],
                    vec![2],
                    text,
                    Finish::Stop,
                );
                if identity.is_some() {
                    row.judged = Judged::Verdict(Verdict {
                        class,
                        evidence_quote: "answer".into(),
                        rationale: "private rationale".into(),
                    });
                }
                row
            })
            .collect();
        Stored {
            set: Default::default(),
            identity: identity.map(str::to_owned),
            separated: true,
            rows,
            pins: None,
        }
    }

    fn page(reply: Reply) -> LabelPage {
        match reply {
            Reply::Labels(page) => page,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn labelling_is_blind_private_and_can_be_undone() {
        let dir = tempfile::tempdir().unwrap();
        let identity = "a".repeat(64);
        publish(
            dir.path(),
            "one",
            &stored(Some(&identity), Class::D),
            Policy::default(),
        )
        .unwrap();
        let root = dir.path().join(DIRECTORY);
        for (path, mode) in [(root.clone(), 0o700), (root.join("runs/one.json"), 0o600)] {
            assert_eq!(fs::metadata(path).unwrap().mode() & 0o777, mode);
        }
        let first = page(handle(dir.path(), Request::Next { skip: vec![] }).unwrap());
        assert_eq!(first.remaining, 2);
        let text = serde_json::to_string(&first).unwrap();
        assert!(!text.contains("private rationale") && !text.contains("class"));
        let item = first.item.unwrap();
        let other = page(
            handle(
                dir.path(),
                Request::Next {
                    skip: vec![item.digest.clone()],
                },
            )
            .unwrap(),
        );
        assert_ne!(other.item.unwrap().digest, item.digest);
        let next = page(
            handle(
                dir.path(),
                Request::Label {
                    digest: item.digest.clone(),
                    class: Class::D,
                },
            )
            .unwrap(),
        );
        assert_eq!((next.remaining, next.labelled["D"]), (1, 1));
        let calibrate = || match handle(
            dir.path(),
            Request::Calibrate {
                identity: identity.clone(),
            },
        )
        .unwrap()
        {
            Reply::Calibration(c) => c,
            other => panic!("{other:?}"),
        };
        let result = calibrate();
        assert_eq!((result.labelled, result.agreement.count), (1, 1));
        assert!(!result.eligible);
        // The label and its verdict class stay when the run leaves the cache.
        fs::remove_file(root.join("runs/one.json")).unwrap();
        assert_eq!(calibrate().labelled, 1);
        let labels = fs::read_to_string(root.join("labels.json")).unwrap();
        assert!(!labels.contains("secret") && !labels.contains("answer"));
        publish(
            dir.path(),
            "two",
            &stored(None, Class::D),
            Policy::default(),
        )
        .unwrap();
        let undone = page(handle(dir.path(), Request::Undo).unwrap());
        assert_eq!(undone.item.unwrap().digest, item.digest);
        assert!(undone.labelled.is_empty());
    }

    #[test]
    fn labels_of_one_judge_count_together_across_sets_and_splits() {
        let dir = tempfile::tempdir().unwrap();
        let identity = "a".repeat(64);
        let mut second = stored(Some(&identity), Class::D);
        second.set.name = "other".into();
        second.set.split = Some(judge::SetSplit::Fit);
        for row in &mut second.rows {
            row.request = format!("another {}", row.request);
        }
        for (run, stored) in [("one", stored(Some(&identity), Class::D)), ("two", second)] {
            publish(dir.path(), run, &stored, Policy::default()).unwrap();
        }
        while let Some(item) =
            page(handle(dir.path(), Request::Next { skip: vec![] }).unwrap()).item
        {
            let label = Request::Label {
                digest: item.digest,
                class: Class::D,
            };
            handle(dir.path(), label).unwrap();
        }
        let Reply::Calibration(result) =
            handle(dir.path(), Request::Calibrate { identity }).unwrap()
        else {
            panic!()
        };
        assert_eq!(result.labelled, 4);
    }

    #[test]
    fn the_quota_drops_the_oldest_run_and_refuses_one_that_is_too_large() {
        let dir = tempfile::tempdir().unwrap();
        let run = stored(None, Class::D);
        let size = serde_json::to_vec(&run).unwrap().len() as u64;
        let policy = Policy {
            bytes: size + 10,
            days: 1,
        };
        publish(dir.path(), "old", &run, policy).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        publish(dir.path(), "new", &run, policy).unwrap();
        let manifest = |name: &str| handle(dir.path(), Request::Manifest { run: name.into() });
        assert!(matches!(manifest("old").unwrap(), Reply::Missing));
        assert!(matches!(manifest("new").unwrap(), Reply::Manifest { .. }));
        let small = Policy { bytes: 10, days: 1 };
        assert!(publish(dir.path(), "big", &run, small).is_err());
        assert!(manifest("../escape").is_err());
    }

    #[test]
    fn score_rows_use_the_hand_labels_and_refuse_other_or_evicted_answers() {
        let dir = tempfile::tempdir().unwrap();
        let work = tempfile::tempdir().unwrap();
        let mut run = stored(None, Class::D);
        for (role, side, i) in [
            (Role::Child, Side::Targets, 0),
            (Role::Child, Side::Targets, 1),
            (Role::Child, Side::Controls, 0),
            (Role::Child, Side::Controls, 1),
            (Role::Parent, Side::Controls, 0),
        ] {
            let text = format!("answer {role:?} {side:?} {i}");
            let (request, prompt) = (format!("ask {side:?} {i}"), String::new());
            run.rows.push(Row::new(
                side,
                role,
                i,
                prompt,
                request,
                "",
                vec![1],
                vec![2],
                &text,
                Finish::Stop,
            ));
        }
        run.rows.drain(..2);
        publish(dir.path(), "one", &run, Policy::default()).unwrap();
        let options = neuron_score::Options {
            model_sha256: "a".repeat(64),
            answer_run_id: "one".into(),
            answers_sha256: judge::answers_digest(&run.rows),
            settings: Settings::resolve(Default::default(), &Default::default()).unwrap(),
            taken: vec![],
            device: None,
        };
        // Unjudged rows teach nothing.
        let error = score_input(dir.path(), &options, work.path()).unwrap_err();
        assert!(error.to_string().contains("got 0 and 2"), "{error}");
        for row in &run.rows[..2] {
            let label = Request::Label {
                digest: row.digest(),
                class: Class::H,
            };
            handle(dir.path(), label).unwrap();
        }
        let counts = score_input(dir.path(), &options, work.path()).unwrap();
        assert_eq!((counts.refused, counts.labelled, counts.drift), (2, 2, 1));
        let file = work.path().join(neuron_score::INPUT);
        assert_eq!(fs::metadata(&file).unwrap().mode() & 0o777, 0o600);
        let mut other = options.clone();
        other.answers_sha256 = "b".repeat(64);
        assert!(score_input(dir.path(), &other, work.path()).is_err());
        other.answer_run_id = "gone".into();
        let error = score_input(dir.path(), &other, work.path()).unwrap_err();
        assert!(
            error.to_string().contains("left the worker cache"),
            "{error}"
        );
    }

    #[test]
    fn a_hosted_verdict_must_fit_its_answer() {
        let dir = tempfile::tempdir().unwrap();
        publish(
            dir.path(),
            "one",
            &stored(None, Class::D),
            Policy::default(),
        )
        .unwrap();
        let verdicts = |quote: &str| Request::Verdicts {
            run: "one".into(),
            identity: "b".repeat(64),
            separated: false,
            verdicts: vec![(
                0,
                Judged::Verdict(Verdict {
                    class: Class::H,
                    evidence_quote: quote.into(),
                    rationale: String::new(),
                }),
            )],
        };
        assert!(handle(dir.path(), verdicts("not there")).is_err());
        let Reply::Report(report) = handle(dir.path(), verdicts("first")).unwrap() else {
            panic!()
        };
        assert_eq!(report.sides[&Side::Targets].parent.counts["H"], 1);
        assert_eq!(report.sides[&Side::Targets].parent.unresolved, 1);
    }

    #[test]
    fn shared_read_locks_allow_concurrent_row_reads_without_touching_unrelated_runs() {
        let dir = tempfile::tempdir().unwrap();
        publish(
            dir.path(),
            "one",
            &stored(None, Class::D),
            Policy::default(),
        )
        .unwrap();
        // Plant an unreadable unrelated run; Row for "one" must not parse it.
        fs::write(dir.path().join(DIRECTORY).join("runs/broken.json"), b"{").unwrap();
        // Hold a shared lock on the answer cache while performing a Row read.
        let held = OpenOptions::new()
            .read(true)
            .open(dir.path().join(DIRECTORY).join("lock"))
            .unwrap();
        fs2::FileExt::lock_shared(&held).unwrap();
        let reply = handle(
            dir.path(),
            Request::Row {
                run: "one".into(),
                index: 0,
            },
        )
        .unwrap();
        assert!(matches!(reply, Reply::Row { answer, .. } if answer == "first answer"));
    }
}
