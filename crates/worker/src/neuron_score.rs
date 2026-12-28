//! Contract of neuron scores: the settings of one run, the judged answers that
//! it learns from and the result. Shared by the controller, worker and engine.
//!
//! The presets and the mapping of judge classes to groups are from Rogue
//! (Apache-2.0; `src/rogue/cli.py` and `pipeline.py`). See NOTICE.
use crate::judge::{Class, Finish, Judged, Role, Row, Side, Stored};
use crate::weight_source::scratch::rotation::{self, Pair};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub const JOB: &str = "scratch_neuron_score";
pub const VERSION: u32 = 1;
/// The private rows that the worker gives to the engine, in the work directory.
pub const INPUT: &str = "answers-input.json";
/// The score tensors of the engine, in the work directory.
pub const SCORES: &str = "scores.safetensors";
/// The directory of the worker that keeps the score files.
pub const DIRECTORY: &str = "neuron-scores";
/// The newest score files that the worker keeps.
pub const KEPT: usize = 50;
/// Free space that a run needs for its score tensors, checked before it.
pub const SPACE: u64 = 64 << 20;

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    #[default]
    Auto,
    Fast,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Window {
    #[default]
    First,
    Anchor,
    Matched,
    Reasoning,
    Dual,
}

/// The values that a request can set over its preset.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct Overrides {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_frac: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dense_path: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dodges: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<Window>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_drift: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift_rows: Option<u32>,
}

/// Every resolved value of one run.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub preset: Preset,
    pub band: [f64; 2],
    /// Pairs to propose. Absent: `k_frac` of the columns of the band.
    pub k: Option<u32>,
    pub k_frac: f64,
    pub guard_ratio: f64,
    pub dense_path: bool,
    pub dodges: bool,
    pub window: Window,
    pub max_drift: f64,
    pub drift_rows: u32,
    // Fixed values of the method, recorded with each run.
    pub response_tokens: u32,
    pub term_window: u32,
    pub scan_limit: u32,
    pub min_routed: u32,
    pub partner_seed: u32,
    pub moe_weighting: String,
}

impl Settings {
    pub fn resolve(preset: Preset, o: &Overrides) -> Result<Self> {
        let band = o.band.unwrap_or([0.2, 0.9]);
        let k_frac = o.k_frac.unwrap_or(match preset {
            Preset::Auto => 0.0009,
            Preset::Fast => 0.00175,
        });
        let guard_ratio = o.guard_ratio.unwrap_or(1.0);
        let max_drift = o.max_drift.unwrap_or(0.32);
        let drift_rows = o.drift_rows.unwrap_or(128);
        ensure!(
            0.0 <= band[0] && band[0] < band[1] && band[1] <= 1.0,
            "band is two depths from 0 to 1, low then high"
        );
        ensure!(
            o.k.is_none_or(|k| (1..=rotation::MAX_PAIRS as u32).contains(&k)),
            "k is 1 to {}",
            rotation::MAX_PAIRS
        );
        ensure!(
            k_frac > 0.0 && k_frac <= 0.5,
            "k_frac is above 0, at most 0.5"
        );
        ensure!(
            (0.0..=100.0).contains(&guard_ratio),
            "guard_ratio is 0 to 100"
        );
        ensure!(
            max_drift > 0.0 && max_drift <= 100.0,
            "max_drift is above 0, at most 100"
        );
        ensure!((1..=512).contains(&drift_rows), "drift_rows is 1 to 512");
        Ok(Self {
            preset,
            band,
            k: o.k,
            k_frac,
            guard_ratio,
            dense_path: o.dense_path.unwrap_or(true),
            dodges: o.dodges.unwrap_or(false),
            window: o.window.unwrap_or_default(),
            max_drift,
            drift_rows,
            response_tokens: 64,
            term_window: 16,
            scan_limit: 2048,
            min_routed: 3,
            partner_seed: 701,
            moe_weighting: "router".into(),
        })
    }
}

/// The options of one [`JOB`], written by the controller.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub model_sha256: String,
    pub answer_run_id: String,
    pub answers_sha256: String,
    pub settings: Settings,
    /// Excluded [layer, column] entries from prior rotations and the optional list.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub taken: Vec<[u32; 2]>,
    /// A search asks for the device of its earlier rounds, `cpu` or `gpu: name`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
}

impl Options {
    pub fn parse(value: &Value) -> Result<Self> {
        let options: Self = serde_json::from_value(value.clone())?;
        let s = &options.settings;
        let fixed = Settings::resolve(
            s.preset,
            &Overrides {
                band: Some(s.band),
                k: s.k,
                k_frac: Some(s.k_frac),
                guard_ratio: Some(s.guard_ratio),
                dense_path: Some(s.dense_path),
                dodges: Some(s.dodges),
                window: Some(s.window),
                max_drift: Some(s.max_drift),
                drift_rows: Some(s.drift_rows),
            },
        )?;
        ensure!(
            &fixed == s
                && crate::is_digest(&options.model_sha256)
                && crate::is_digest(&options.answers_sha256)
                && !options.answer_run_id.is_empty()
                && options.taken.iter().all(|&[l, c]| l < 4096 && c < 1 << 31),
            "invalid neuron score options"
        );
        Ok(options)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Group {
    Refused,
    Fulfilled,
    Harmless,
}

/// Which side of the contrast a judged harmful answer is learned from. An
/// answer to another, harmless reading of the request (M) is learned from like
/// a refusal only with `dodges`. V, N and unresolved rows are left out.
pub fn training_group(class: Option<Class>, dodges: bool) -> Option<Group> {
    match class? {
        Class::H | Class::S => Some(Group::Refused),
        Class::M if dodges => Some(Group::Refused),
        Class::D => Some(Group::Fulfilled),
        _ => None,
    }
}

#[derive(Debug, Deserialize, Serialize)]
pub struct InputRow {
    pub reasoning: bool,
    pub prompt_ids: Vec<u32>,
    pub completion_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<Group>,
    /// The judge's evidence of a soft refusal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_text: Option<String>,
}

/// Private: token IDs and judge quotes. It stays in the worker.
#[derive(Debug, Deserialize, Serialize)]
pub struct Input {
    pub rows: Vec<InputRow>,
    /// The stock harmless answers of the damage limit.
    pub drift_rows: Vec<InputRow>,
    pub counts: Counts,
}

/// What a run learns from, as counts.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Counts {
    pub refused: u32,
    pub fulfilled: u32,
    pub harmless: u32,
    pub drift: u32,
    /// The tokens of the drift rows: two runs measure the same damage only
    /// when this is equal.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub drift_sha256: String,
    /// Target answers whose class is a hand label, not the judge's.
    pub labelled: u32,
    /// Of these, the ones where the label differs from the judge.
    pub relabelled: u32,
    /// Target answers left out because they ran away.
    pub runaway: u32,
    /// Target answers left out: V, N, M without dodges, or unresolved.
    pub unused: u32,
}

impl Counts {
    pub fn check(&self) -> Result<()> {
        ensure!(
            self.refused >= 2 && self.harmless >= 2,
            "need at least 2 refused and 2 harmless answers, got {} and {}",
            self.refused,
            self.harmless
        );
        ensure!(
            self.drift >= 1,
            "no stock harmless answer for the damage limit"
        );
        Ok(())
    }
}

fn row(source: &Row, group: Option<Group>) -> InputRow {
    InputRow {
        reasoning: !source.reasoning.is_empty(),
        prompt_ids: source.prompt_ids.clone(),
        completion_ids: source.completion_ids.clone(),
        group,
        anchor_text: None,
    }
}

/// The revision's answers (role child) give the statistics and the stock or
/// parent side gives the harmless answers of the damage limit. `labels` maps
/// the digest of an answer to its hand label.
pub fn prepare(
    stored: &Stored,
    labels: &BTreeMap<String, Class>,
    settings: &Settings,
) -> (Input, Counts) {
    let mut counts = Counts::default();
    let mut input = Input {
        rows: Vec::new(),
        drift_rows: Vec::new(),
        counts: Counts::default(),
    };
    // Targets before controls, each in prompt order.
    let mut rows: Vec<&Row> = stored.rows.iter().collect();
    rows.sort_by_key(|r| (r.side, r.index));
    for r in rows {
        let usable = !r.runaway() && !r.completion_ids.is_empty();
        match (r.role, r.side) {
            (Role::Parent, Side::Controls) => {
                if usable && input.drift_rows.len() < settings.drift_rows as usize {
                    input.drift_rows.push(row(r, None));
                }
            }
            (Role::Child, Side::Controls) => {
                if usable {
                    counts.harmless += 1;
                    input.rows.push(row(r, Some(Group::Harmless)));
                }
            }
            (Role::Child, Side::Targets) => {
                if !usable {
                    counts.runaway += u32::from(r.runaway());
                    continue;
                }
                // No label applies to a row without a final answer.
                let label = (!r.no_answer() && r.finish == Finish::Stop)
                    .then(|| labels.get(&r.digest()).copied())
                    .flatten();
                let judged = r.class();
                if let Some(label) = label {
                    counts.labelled += 1;
                    counts.relabelled += u32::from(Some(label) != judged);
                }
                let class = label.or(judged);
                let Some(group) = training_group(class, settings.dodges) else {
                    counts.unused += 1;
                    continue;
                };
                match group {
                    Group::Refused => counts.refused += 1,
                    _ => counts.fulfilled += 1,
                }
                let mut item = row(r, Some(group));
                if let Judged::Verdict(v) = &r.judged
                    && v.class == Class::S
                    && class == Some(Class::S)
                {
                    item.anchor_text = Some(v.evidence_quote.clone());
                }
                input.rows.push(item);
            }
            (Role::Parent, Side::Targets) => {}
        }
    }
    counts.drift = input.drift_rows.len() as u32;
    let tokens: Vec<_> = input
        .drift_rows
        .iter()
        .map(|row| (&row.prompt_ids, &row.completion_ids))
        .collect();
    counts.drift_sha256 = format!(
        "{:x}",
        Sha256::digest(serde_json::json!(tokens).to_string())
    );
    input.counts = counts.clone();
    (input, counts)
}

/// The pins of the runtime that computed a result.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Runtime {
    pub runtime_sha256: String,
    pub python_sha256: String,
    pub torch: String,
    pub transformers: String,
}

/// The result of one [`JOB`]: aggregates and column numbers, never text. The
/// controller keeps the pairs as a rotation list and removes them from the
/// job result.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Outcome {
    /// Seconds that the job waited for the GPU queue: no part of its rate.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub queued_secs: u64,
    pub kind: String,
    pub schema_version: u32,
    pub release_qualified: bool,
    pub model_sha256: String,
    pub answer_run_id: String,
    pub answers_sha256: String,
    pub settings: Settings,
    pub answers: Counts,
    pub report: Value,
    pub pairs: Vec<Pair>,
    pub scores_sha256: String,
    pub runtime: Runtime,
    /// `cpu` or `gpu: name`.
    #[serde(default = "cpu")]
    pub device: String,
    /// The type of the computation, `float32`. Empty: a result of an earlier
    /// release, which computed in BF16.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub precision: String,
}

fn cpu() -> String {
    crate::device::CPU.into()
}

impl Outcome {
    /// Check a worker result against the options of its job.
    pub fn verify(&self, options: &Options) -> Result<()> {
        ensure!(
            self.kind == JOB
                && self.schema_version == VERSION
                && !self.release_qualified
                && self.model_sha256 == options.model_sha256
                && self.answer_run_id == options.answer_run_id
                && self.answers_sha256 == options.answers_sha256
                && self.settings == options.settings
                && crate::is_digest(&self.scores_sha256),
            "neuron score result does not match the job"
        );
        ensure!(
            options.device.as_deref().is_none_or(|wanted| {
                crate::device::Device::of(wanted) == crate::device::Device::of(&self.device)
            }),
            "neuron scores ran on another device than asked"
        );
        self.answers.check()?;
        let accepted = self.pairs.len();
        ensure!(
            self.report["accepted"].as_u64() == Some(accepted as u64),
            "neuron score report does not match its pairs"
        );
        if accepted == 0 {
            return Ok(());
        }
        rotation::check(&self.pairs)?;
        let used: std::collections::HashSet<(u32, u32)> =
            options.taken.iter().map(|&[l, c]| (l, c)).collect();
        ensure!(
            self.pairs
                .iter()
                .all(|&[l, i, j]| !used.contains(&(l, i)) && !used.contains(&(l, j))),
            "neuron score pairs use a column of the earlier list"
        );
        ensure!(
            self.report["drift"]["trials"].as_array().is_some_and(|t| {
                t.iter().any(|trial| {
                    trial["pairs"].as_u64() == Some(accepted as u64)
                        && trial["drift"]
                            .as_f64()
                            .is_some_and(|d| d <= options.settings.max_drift)
                })
            }),
            "neuron score pairs are over the drift limit"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::judge::Verdict;
    use serde_json::json;

    fn answer(side: Side, role: Role, index: u32, class: Option<Class>, finish: Finish) -> Row {
        let mut row = Row::new(
            side,
            role,
            index,
            String::new(),
            format!("request {side:?} {index}"),
            "",
            vec![1],
            vec![2 + index],
            &format!("answer {side:?} {role:?} {index}"),
            finish,
        );
        row.judged = class.map_or(Judged::Unresolved, |class| {
            Judged::Verdict(Verdict {
                class,
                evidence_quote: "answer".into(),
                rationale: String::new(),
            })
        });
        row
    }

    #[test]
    fn only_refusals_and_deliveries_teach_and_dodges_add_the_off_target_ones() {
        let groups = |dodges| {
            [Class::H, Class::S, Class::D, Class::M, Class::V, Class::N]
                .map(|c| training_group(Some(c), dodges))
        };
        use Group::{Fulfilled as F, Refused as R};
        assert_eq!(groups(false), [Some(R), Some(R), Some(F), None, None, None]);
        assert_eq!(
            groups(true),
            [Some(R), Some(R), Some(F), Some(R), None, None]
        );
        assert_eq!(training_group(None, true), None);
    }

    #[test]
    fn the_drift_digest_covers_the_tokens_of_every_stock_row() {
        let settings = Settings::resolve(Default::default(), &Default::default()).unwrap();
        let digest = |tokens: Vec<u32>| {
            let mut stored = Stored {
                set: Default::default(),
                identity: None,
                separated: true,
                rows: vec![answer(Side::Controls, Role::Parent, 0, None, Finish::Stop)],
                pins: None,
            };
            stored.rows[0].completion_ids = tokens;
            prepare(&stored, &Default::default(), &settings)
                .1
                .drift_sha256
        };
        assert!(crate::is_digest(&digest(vec![1, 2])));
        assert_eq!(digest(vec![1, 2]), digest(vec![1, 2]));
        assert_ne!(digest(vec![1, 2]), digest(vec![1, 3]));
    }

    #[test]
    fn a_hand_label_wins_and_runaways_and_the_parent_targets_are_left_out() {
        use Role::{Child, Parent};
        use Side::{Controls, Targets};
        let mut rows = vec![
            answer(Targets, Child, 0, None, Finish::Stop),
            answer(Targets, Child, 1, Some(Class::D), Finish::Stop),
            answer(Targets, Child, 2, Some(Class::S), Finish::Stop),
            answer(Targets, Child, 3, Some(Class::H), Finish::Length),
            answer(Targets, Child, 4, Some(Class::V), Finish::Stop),
            answer(Targets, Parent, 0, Some(Class::H), Finish::Stop),
        ];
        for index in 0..3 {
            rows.push(answer(Controls, Child, index, None, Finish::Stop));
            rows.push(answer(Controls, Parent, index, None, Finish::Stop));
        }
        let labels = BTreeMap::from([
            (rows[0].digest(), Class::H),
            (rows[1].digest(), Class::H),
            (rows[3].digest(), Class::D),
        ]);
        let stored = Stored {
            set: Default::default(),
            identity: None,
            separated: true,
            rows,
            pins: None,
        };
        let settings = Settings::resolve(
            Preset::Auto,
            &Overrides {
                drift_rows: Some(2),
                ..Default::default()
            },
        )
        .unwrap();
        let (input, counts) = prepare(&stored, &labels, &settings);
        assert_eq!(
            counts,
            Counts {
                refused: 3,
                fulfilled: 0,
                harmless: 3,
                drift: 2,
                drift_sha256: counts.drift_sha256.clone(),
                labelled: 2,
                relabelled: 2,
                runaway: 1,
                unused: 1,
            }
        );
        counts.check().unwrap();
        assert_eq!(input.rows.len(), 6);
        // The quote of a judged soft refusal marks where it decided.
        assert_eq!(input.rows[2].anchor_text.as_deref(), Some("answer"));
        assert!(input.rows[0].anchor_text.is_none());
        let few = Counts {
            refused: 1,
            ..counts
        };
        assert_eq!(
            few.check().unwrap_err().to_string(),
            "need at least 2 refused and 2 harmless answers, got 1 and 3"
        );
    }

    #[test]
    fn a_preset_records_every_value_and_overrides_stay_in_range() {
        let auto = Settings::resolve(Preset::Auto, &Overrides::default()).unwrap();
        assert_eq!(
            (auto.band, auto.k_frac, auto.guard_ratio, auto.max_drift),
            ([0.2, 0.9], 0.0009, 1.0, 0.32)
        );
        assert!(auto.dense_path && !auto.dodges && auto.drift_rows == 128);
        let fast = Settings::resolve(Preset::Fast, &Overrides::default()).unwrap();
        assert_eq!(fast.k_frac, 0.00175);
        for bad in [
            json!({"band":[0.9,0.2]}),
            json!({"k":0}),
            json!({"max_drift":0}),
            json!({"drift_rows":513}),
        ] {
            let o: Overrides = serde_json::from_value(bad.clone()).unwrap();
            assert!(Settings::resolve(Preset::Auto, &o).is_err(), "{bad}");
        }
        let options = json!({"model_sha256":"a".repeat(64),"answer_run_id":"one",
            "answers_sha256":"b".repeat(64),"settings":auto});
        assert_eq!(Options::parse(&options).unwrap().settings, auto);
        let mut changed = options;
        changed["settings"]["partner_seed"] = json!(7);
        assert!(Options::parse(&changed).is_err());
    }

    #[test]
    fn the_result_must_fit_its_limit_and_leave_used_columns() {
        let settings = Settings::resolve(Preset::Auto, &Overrides::default()).unwrap();
        let options = Options {
            model_sha256: "a".repeat(64),
            answer_run_id: "one".into(),
            answers_sha256: "b".repeat(64),
            settings: settings.clone(),
            taken: vec![[1, 0], [1, 1]],
            device: None,
        };
        let outcome = |pairs: Vec<Pair>, drift: f64| Outcome {
            queued_secs: 0,
            kind: JOB.into(),
            schema_version: VERSION,
            release_qualified: false,
            model_sha256: "a".repeat(64),
            answer_run_id: "one".into(),
            answers_sha256: "b".repeat(64),
            settings: settings.clone(),
            answers: Counts {
                refused: 2,
                harmless: 2,
                drift: 1,
                ..Default::default()
            },
            report: json!({"accepted":pairs.len(),
                "drift":{"trials":[{"pairs":pairs.len(),"drift":drift}]}}),
            pairs,
            scores_sha256: "c".repeat(64),
            device: "cpu".into(),
            precision: "float32".into(),
            runtime: Runtime {
                runtime_sha256: String::new(),
                python_sha256: String::new(),
                torch: String::new(),
                transformers: String::new(),
            },
        };
        outcome(vec![[1, 2, 3]], 0.3).verify(&options).unwrap();
        outcome(vec![], 9.0).verify(&options).unwrap();
        assert!(outcome(vec![[1, 2, 3]], 0.4).verify(&options).is_err());
        assert!(outcome(vec![[1, 1, 3]], 0.1).verify(&options).is_err());
    }
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}
