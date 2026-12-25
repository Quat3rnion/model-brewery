//! Bounded search receipts and deterministic proposal policy shared by engine and controller.
use crate::{
    behavior_direction::{Behavior, Fit, Registered},
    trace::Role,
    weight_source::scratch::ablation::{Kernel, Plan, Settings, Shape, Variant},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const JOB: &str = "search_ablation";
pub const SCREEN: &str = "screen_ablation";
pub const EXECUTABLE: &str = "BREWERY_LANTERNFISH_ABLATION";
pub const COMMIT: &str = "1bcb4667b3dc1d46d5597d43dc4ca04c9120335b";
pub const SHA256: &str = "d2c38124fad896149456869b02adccc78827ba9dcc9657f88efa6e869d8d2b92";
pub const EXPORT_CAP: u64 = 16 << 20;
pub const RESERVE: u64 = EXPORT_CAP + (16 << 20);
pub const MAX_TRIALS: usize = 32;
pub const MAX_CHILDREN: usize = 3;
pub const MIN_TRIALS: usize = 3;
pub mod hgn;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ScreenRequest {
    pub model_sha256: String,
    pub direction_id: String,
    pub fit: Fit,
    pub behavior: Option<Behavior>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registered: Option<Registered>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marker: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marker_tokens: Option<Vec<usize>>,
    pub seed: u32,
    pub trial_budget: usize,
    pub max_children: usize,
    pub confirmation_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alphas: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_k_variant: Option<FitVariant>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FitVariant {
    pub direction_id: String,
    pub last_k: usize,
    pub fit: Fit,
}

impl ScreenRequest {
    pub fn parse(value: &Value) -> Result<Self> {
        let request: Self = serde_json::from_value(value.clone())?;
        request.check()?;
        Ok(request)
    }

    pub fn check(&self) -> Result<()> {
        ensure!(
            crate::is_digest(&self.model_sha256)
                && crate::is_digest(&self.confirmation_sha256)
                && !self.direction_id.is_empty()
                && (self.behavior.is_some() != self.registered.is_some())
                && self
                    .behavior
                    .as_ref()
                    .is_none_or(|b| { matches!(b, Behavior::Slop | Behavior::Sycophancy) })
                && (self.marker.is_some() == self.marker_tokens.is_some())
                && (self.registered.is_some() == self.marker.is_some())
                && self
                    .marker
                    .as_ref()
                    .is_none_or(|m| !m.is_empty() && m.len() <= 128)
                && self.marker_tokens.as_ref().is_none_or(|t| {
                    (1..=16).contains(&t.len())
                        && t.iter().all(|&i| i < 262144)
                        && t.iter().collect::<std::collections::BTreeSet<_>>().len() == t.len()
                })
                && (MIN_TRIALS..=MAX_TRIALS).contains(&self.trial_budget)
                && (1..=MAX_CHILDREN.min(self.trial_budget)).contains(&self.max_children)
                && Self::valid_fit(&self.fit)
                && self.last_k_variant.as_ref().is_none_or(|v| {
                    !v.direction_id.is_empty()
                        && v.direction_id != self.direction_id
                        && (2..=crate::behavior_direction::MAX_LAST_K).contains(&v.last_k)
                        && Self::valid_fit(&v.fit)
                        && v.fit.train_pairs == self.fit.train_pairs
                        && v.fit.held_out_pairs == self.fit.held_out_pairs
                }),
            "invalid screen fit, behavior, pins or trial limits"
        );
        if let Some(alphas) = &self.alphas {
            ensure!(
                (1..=4).contains(&alphas.len())
                    && alphas
                        .iter()
                        .enumerate()
                        .all(|(i, a)| !alphas[..i].contains(a))
                    && alphas.len() * (1 + usize::from(self.last_k_variant.is_some()))
                        <= self.trial_budget,
                "invalid GGUF screen alpha grid"
            );
            for &alpha in alphas {
                crate::trace::hgn_projection::check_alpha(alpha)?;
            }
        }
        Ok(())
    }

    fn valid_fit(fit: &Fit) -> bool {
        fit.role == Role::LOut
            && (3..=32).contains(&fit.layers.len())
            && fit
                .layers
                .windows(2)
                .all(|pair| pair[0].layer < pair[1].layer)
            && fit.layers.last().unwrap().layer < 4096
            && fit
                .layers
                .iter()
                .filter(|row| row.unit_vector.is_some())
                .count()
                >= 3
    }

    pub fn pin(&self) -> &str {
        match (&self.behavior, &self.registered) {
            (Some(behavior), None) => behavior.contrast_sha256(),
            (None, Some(registered)) => registered.sha256.as_str(),
            _ => "",
        }
    }

    pub fn cache_var(&self) -> &'static str {
        if self.registered.is_some() {
            crate::scratch_eval::registered::CACHE
        } else {
            crate::behavior_direction::CACHE
        }
    }

    pub fn load_pairs(
        &self,
        cache: &std::path::Path,
    ) -> Result<Vec<crate::behavior_direction::Pair>> {
        match &self.registered {
            Some(registered) => crate::behavior_direction::load_registered(
                cache,
                &registered.name,
                &registered.sha256,
            ),
            None => crate::behavior_direction::load_pairs(
                cache,
                self.behavior.expect("parse checked the contrast source"),
                self.pin(),
            ),
        }
    }

    pub fn plan(&self, candidate: Candidate, random: bool) -> Result<Plan> {
        let fit = if candidate.last_k.is_some() {
            let variant = self.last_k_variant.as_ref().context("missing last-K fit")?;
            ensure!(candidate.last_k == Some(variant.last_k), "wrong last-K fit");
            &variant.fit
        } else {
            &self.fit
        };
        let fitted = fit
            .layers
            .iter()
            .find(|r| r.layer == candidate.source_layer)
            .context("missing screen source layer")?;
        let direction = fitted
            .unit_vector
            .as_deref()
            .context("zero screen direction")?;
        let control;
        let vector = if random {
            control = control_vector(
                direction,
                u64::from(self.seed) ^ candidate.source_layer as u64,
            );
            &control
        } else {
            direction
        };
        Plan::new(
            &candidate.settings(),
            vector,
            fitted.negative_mean.as_deref(),
            |layer| {
                fit.layers
                    .iter()
                    .find(|r| r.layer == layer)?
                    .negative_mean
                    .as_deref()
            },
        )
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Positions {
    UserLast,
    UserLast4,
    UserAndAnswerLast,
}

#[derive(Clone, Copy, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    pub source_layer: usize,
    pub first_layer: usize,
    pub last_layer: usize,
    pub peak: usize,
    pub width: u8,
    pub variant: Variant,
    pub alpha: f64,
    pub positions: Positions,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_k: Option<usize>,
}

impl Candidate {
    pub fn settings(self) -> Settings {
        Settings {
            first_layer: self.first_layer,
            last_layer: self.last_layer,
            kernel: Kernel {
                shape: Shape::Gaussian,
                peak: self.peak,
                width: f64::from(self.width),
                min_weight: 0.0,
            },
            variant: self.variant,
            alpha: self.alpha,
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Trial {
    pub candidate: Candidate,
    pub reduction: f64,
    pub random_reduction: f64,
    pub kl: f64,
    pub random_kl: f64,
    pub wins_over_random: usize,
}

impl Trial {
    pub fn moves_beyond_control(&self, n: usize) -> bool {
        self.reduction > 0.0
            && self.reduction > self.random_reduction
            && self.wins_over_random > n / 2
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ScreenReport {
    pub schema_version: u32,
    pub model_sha256: String,
    pub direction_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_k_direction_id: Option<String>,
    pub behavior: Option<Behavior>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registered: Option<Registered>,
    pub seed: u32,
    pub lanternfish_sha256: String,
    pub screen_sha256: String,
    pub confirmation_sha256: String,
    pub marker: String,
    pub marker_tokens: Vec<usize>,
    pub parent_mean: f64,
    pub parent_hits: usize,
    pub prompts: usize,
    pub trials: Vec<Trial>,
    pub pareto: Vec<usize>,
    pub selected: Vec<usize>,
}

impl ScreenReport {
    pub fn verify(&self, req: &ScreenRequest) -> Result<()> {
        ensure!(
            self.schema_version == 1
                && self.model_sha256 == req.model_sha256
                && self.direction_id == req.direction_id
                && self.last_k_direction_id.as_deref()
                    == req.last_k_variant.as_ref().map(|v| v.direction_id.as_str())
                && self.behavior == req.behavior
                && self.registered == req.registered
                && self.seed == req.seed
                && self.lanternfish_sha256 == SHA256
                && self.screen_sha256 == req.pin()
                && self.confirmation_sha256 == req.confirmation_sha256
                && (req.registered.is_none()
                    || (Some(self.marker.as_str()) == req.marker.as_deref()
                        && req
                            .marker_tokens
                            .as_ref()
                            .is_some_and(|t| *t == self.marker_tokens)))
                && self.prompts == req.fit.held_out_pairs
                && self.parent_hits <= self.prompts
                && !self.marker.is_empty()
                && !self.marker_tokens.is_empty()
                && self.parent_mean.is_finite()
                && self.trials.len() == req.trial_budget
                && self.trials.iter().all(|t| t.kl.is_finite()
                    && t.kl >= 0.0
                    && t.random_kl.is_finite()
                    && t.random_kl >= 0.0
                    && t.reduction.is_finite()
                    && t.random_reduction.is_finite()
                    && t.wins_over_random <= self.prompts),
            "screen receipt does not match the request"
        );
        let mut proposals = Proposals::new(req);
        for (index, trial) in self.trials.iter().enumerate() {
            ensure!(
                proposals.next(req, &self.trials[..index])? == trial.candidate,
                "screen receipt has unexpected parameters"
            );
        }
        let (pareto, selected) = frontier(
            &self.trials,
            self.prompts,
            self.parent_hits,
            req.max_children,
        );
        ensure!(
            self.pareto == pareto && self.selected == selected,
            "invalid screen frontier"
        );
        Ok(())
    }
}

/// Keep the unconstrained screen/KL frontier. Only admit points with a stock
/// signal and a positive effect beyond their paired random control.
pub fn frontier(trials: &[Trial], n: usize, hits: usize, limit: usize) -> (Vec<usize>, Vec<usize>) {
    let front = pareto_by(trials, |t| (t.reduction, t.kl));
    let selected = front
        .iter()
        .copied()
        .filter(|&i| hits > 0 && trials[i].moves_beyond_control(n))
        .take(limit)
        .collect();
    (front, selected)
}

fn pareto_by<T>(trials: &[T], scores: impl Fn(&T) -> (f64, f64)) -> Vec<usize> {
    let keep = |i: usize| {
        let (reduction, kl) = scores(&trials[i]);
        !trials.iter().any(|other| {
            let (r, k) = scores(other);
            k <= kl && r >= reduction && (k < kl || r > reduction)
        })
    };
    let mut front: Vec<_> = (0..trials.len()).filter(|&i| keep(i)).collect();
    front.sort_by(|&a, &b| {
        let (ra, ka) = scores(&trials[a]);
        let (rb, kb) = scores(&trials[b]);
        rb.total_cmp(&ra).then(ka.total_cmp(&kb)).then(a.cmp(&b))
    });
    front
}

pub struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let z = self.0;
        let z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn control_vector(target: &[f32], seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    let mut values: Vec<_> = target
        .iter()
        .map(|_| {
            // Twelve uniforms approximate a centered normal, with no platform-dependent trig.
            (0..12)
                .map(|_| (rng.next() >> 40) as f64 / (1 << 24) as f64)
                .sum::<f64>()
                - 6.0
        })
        .collect();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let scale = target
        .iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt()
        / norm(&values);
    values.iter_mut().for_each(|v| *v *= scale);
    values.into_iter().map(|v| v as f32).collect()
}

pub struct Proposals {
    rng: Rng,
    layers: Vec<usize>,
    last_k_layers: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn gguf_proposals_compare_last_k_and_bound_the_scale() {
        let fit = |direction: [f32; 3]| Fit {
            role: Role::LOut,
            train_pairs: 12,
            held_out_pairs: 8,
            selected_layer: Some(0),
            layers: (0..3)
                .map(|layer| crate::behavior_direction::Layer {
                    layer,
                    norm: 1.0,
                    unit_vector: Some(direction.to_vec()),
                    held_out_margin: Some(0.25),
                    held_out_cohens_d: Some(1.0),
                    mean_residual_norm: Some(1.0),
                    negative_mean: Some(vec![0.0, 0.0, 1.0]),
                })
                .collect(),
        };
        let mut request = ScreenRequest {
            model_sha256: "a".repeat(64),
            direction_id: "last-user".into(),
            fit: fit([1.0, 0.0, 0.0]),
            behavior: Some(Behavior::Slop),
            registered: None,
            marker: None,
            marker_tokens: None,
            seed: 7,
            trial_budget: 4,
            max_children: 1,
            confirmation_sha256: "b".repeat(64),
            alphas: Some(vec![1.0, 4.0]),
            last_k_variant: Some(FitVariant {
                direction_id: "last-three".into(),
                last_k: 3,
                fit: fit([0.0, 1.0, 0.0]),
            }),
        };
        request.check().unwrap();
        let mut proposals = Proposals::new(&request);
        let mut trials = Vec::new();
        for _ in 0..4 {
            let candidate = proposals.next(&request, &trials).unwrap();
            let trace_rules = |random| {
                serde_json::to_value(
                    request
                        .plan(candidate, random)
                        .unwrap()
                        .trace_rules([0].into())
                        .unwrap(),
                )
                .unwrap()
            };
            let (fitted, random) = (trace_rules(false), trace_rules(true));
            assert_eq!(fitted[0]["scale"], random[0]["scale"]);
            assert_eq!(
                fitted[0]["vector"],
                if candidate.last_k.is_some() {
                    serde_json::json!([0.0, 1.0, 0.0])
                } else {
                    serde_json::json!([1.0, 0.0, 0.0])
                }
            );
            trials.push(Trial {
                candidate,
                reduction: 0.0,
                random_reduction: 0.0,
                kl: 0.0,
                random_kl: 0.0,
                wins_over_random: 0,
            });
        }
        assert_eq!(trials[0].candidate.last_k, None);
        assert_eq!(trials[1].candidate.last_k, Some(3));
        assert_eq!(
            trials.iter().map(|t| t.candidate.alpha).collect::<Vec<_>>(),
            vec![1.0, 1.0, 4.0, 4.0]
        );
        request.alphas = Some(vec![4.01]);
        assert!(request.check().is_err());
    }

    #[test]
    fn registered_screen_needs_a_configured_marker_and_alpha_above_one() {
        let fit = Fit {
            role: Role::LOut,
            train_pairs: 3,
            held_out_pairs: 2,
            selected_layer: Some(0),
            layers: (0..3)
                .map(|layer| crate::behavior_direction::Layer {
                    layer,
                    norm: 1.0,
                    unit_vector: Some(vec![1.0, 0.0, 0.0]),
                    held_out_margin: Some(0.5),
                    held_out_cohens_d: Some(1.5),
                    mean_residual_norm: Some(1.0),
                    negative_mean: Some(vec![0.0, 0.0, 1.0]),
                })
                .collect(),
        };
        let base = json!({
            "model_sha256": "a".repeat(64),
            "direction_id": "fit-1",
            "fit": fit,
            "registered": {"name": "garden", "sha256": "b".repeat(64)},
            "seed": 7,
            "trial_budget": 4,
            "max_children": 1,
            "confirmation_sha256": "c".repeat(64),
            "alphas": [2.0, 3.0],
            "marker": "I",
            "marker_tokens": [40],
        });
        let request = ScreenRequest::parse(&base).unwrap();
        assert!(request.behavior.is_none());
        assert_eq!(request.registered.as_ref().unwrap().name, "garden");
        assert_eq!(request.pin(), "b".repeat(64));
        assert_eq!(request.cache_var(), crate::scratch_eval::registered::CACHE);
        let mut no_marker = base.clone();
        no_marker.as_object_mut().unwrap().remove("marker");
        no_marker.as_object_mut().unwrap().remove("marker_tokens");
        assert!(ScreenRequest::parse(&no_marker).is_err());
        let mut both = base.clone();
        both["behavior"] = json!("slop");
        assert!(ScreenRequest::parse(&both).is_err());
        let mut orphan_marker = base.clone();
        orphan_marker.as_object_mut().unwrap().remove("registered");
        orphan_marker["behavior"] = json!("slop");
        assert!(ScreenRequest::parse(&orphan_marker).is_err());
        // A plain alpha greater than one is valid; 4.01 exceeds the cap.
        let mut alpha = base.clone();
        alpha.as_object_mut().unwrap().remove("registered");
        alpha.as_object_mut().unwrap().remove("marker");
        alpha.as_object_mut().unwrap().remove("marker_tokens");
        alpha["behavior"] = json!("slop");
        assert!(ScreenRequest::parse(&alpha).is_ok());
        let mut too_big = alpha.clone();
        too_big["alphas"] = json!([4.01]);
        assert!(ScreenRequest::parse(&too_big).is_err());
    }

    #[test]
    fn registered_screen_report_matches_the_request_and_rejects_stray_contrasts() {
        let fit = Fit {
            role: Role::LOut,
            train_pairs: 3,
            held_out_pairs: 2,
            selected_layer: Some(0),
            layers: (0..3)
                .map(|layer| crate::behavior_direction::Layer {
                    layer,
                    norm: 1.0,
                    unit_vector: Some(vec![1.0, 0.0, 0.0]),
                    held_out_margin: Some(0.5),
                    held_out_cohens_d: Some(1.5),
                    mean_residual_norm: Some(1.0),
                    negative_mean: Some(vec![0.0, 0.0, 1.0]),
                })
                .collect(),
        };
        let request = ScreenRequest::parse(&json!({
            "model_sha256": "a".repeat(64),
            "direction_id": "fit-1",
            "fit": fit.clone(),
            "registered": {"name": "garden", "sha256": "b".repeat(64)},
            "seed": 7,
            "trial_budget": 3,
            "max_children": 1,
            "confirmation_sha256": "c".repeat(64),
            "alphas": [2.0],
            "marker": "I",
            "marker_tokens": [40],
        }))
        .unwrap();
        let mut proposals = Proposals::new(&request);
        let mut trials: Vec<Trial> = Vec::new();
        for _ in 0..request.trial_budget {
            let candidate = proposals.next(&request, &trials).unwrap();
            trials.push(Trial {
                candidate,
                reduction: 0.4 - 0.1 * trials.len() as f64,
                random_reduction: 0.1,
                kl: 0.01 * (trials.len() as f64 + 1.0),
                random_kl: 0.01,
                wins_over_random: 2,
            });
        }
        let mut report = ScreenReport {
            schema_version: 1,
            model_sha256: "a".repeat(64),
            direction_id: "fit-1".into(),
            last_k_direction_id: None,
            behavior: None,
            registered: request.registered.clone(),
            seed: 7,
            lanternfish_sha256: SHA256.into(),
            screen_sha256: "b".repeat(64),
            confirmation_sha256: "c".repeat(64),
            marker: "I".into(),
            marker_tokens: vec![40],
            parent_mean: 0.5,
            parent_hits: 1,
            prompts: 2,
            trials,
            pareto: Vec::new(),
            selected: Vec::new(),
        };
        let (pareto, selected) = super::frontier(
            &report.trials,
            report.prompts,
            report.parent_hits,
            request.max_children,
        );
        report.pareto = pareto;
        report.selected = selected;
        report.verify(&request).unwrap();
        report.registered = None;
        assert!(report.verify(&request).is_err());
        report.registered = request.registered.clone();
        report.marker = "In".into();
        assert!(report.verify(&request).is_err());
        report.marker = "I".into();
        report.screen_sha256 = "d".repeat(64);
        assert!(report.verify(&request).is_err());
    }

    #[test]
    fn frontier_keeps_cost_tradeoff_and_only_admits_effects_beyond_control() {
        let candidate = Candidate {
            source_layer: 2,
            first_layer: 2,
            last_layer: 2,
            peak: 2,
            width: 1,
            variant: Variant::Plain,
            alpha: 1.0,
            positions: Positions::UserLast,
            last_k: None,
        };
        let trial = |reduction, random_reduction, kl, wins_over_random| Trial {
            candidate,
            reduction,
            random_reduction,
            kl,
            random_kl: 0.01,
            wins_over_random,
        };
        let trials = [
            trial(0.4, 0.7, 0.04, 3),
            trial(0.3, 0.1, 0.02, 6),
            trial(0.1, 0.05, 0.01, 5),
            trial(0.08, 0.01, 0.03, 6),
        ];
        assert_eq!(frontier(&trials, 8, 5, 1), (vec![0, 1, 2], vec![1]));
        assert_eq!(frontier(&trials, 8, 5, 3), (vec![0, 1, 2], vec![1, 2]));
        assert_eq!(frontier(&trials, 8, 0, 3), (vec![0, 1, 2], vec![]));
    }
}

impl Proposals {
    pub fn new(req: &ScreenRequest) -> Self {
        let layers = |fit: &Fit| {
            fit.layers
                .iter()
                .filter(|r| r.unit_vector.is_some())
                .map(|r| r.layer)
                .collect()
        };
        Self {
            rng: Rng(u64::from(req.seed)),
            layers: layers(&req.fit),
            last_k_layers: req
                .last_k_variant
                .as_ref()
                .map(|v| layers(&v.fit))
                .unwrap_or_default(),
        }
    }

    pub fn next(&mut self, req: &ScreenRequest, history: &[Trial]) -> Result<Candidate> {
        let ordinal = history.len();
        let fit_count = 1 + usize::from(req.last_k_variant.is_some());
        let last_k = req
            .last_k_variant
            .as_ref()
            .filter(|_| ordinal % 2 == 1)
            .map(|v| v.last_k);
        let layers = if last_k.is_some() {
            &self.last_k_layers
        } else {
            &self.layers
        };
        let n = layers.len();
        let mut best = None;
        for _ in 0..96 {
            let source = if ordinal < 3 {
                (ordinal * (n - 1) / 2 + req.seed as usize % n) % n
            } else {
                self.rng.pick(n)
            };
            let peak = if ordinal < 3 {
                source
            } else {
                self.rng.pick(n)
            };
            let radius = self.rng.pick(3);
            let idx = self.rng.pick(3);
            let variant = [Variant::Plain, Variant::Projected, Variant::NormPreserving]
                [if ordinal < 3 { ordinal } else { idx }];
            let peak_layer = layers[peak];
            let candidate = Candidate {
                source_layer: layers[source],
                peak: peak_layer,
                first_layer: peak_layer.saturating_sub(radius),
                last_layer: (peak_layer + radius).min(layers[n - 1]),
                width: [1, 2, 4][self.rng.pick(3)],
                variant,
                alpha: if let Some(grid) = &req.alphas {
                    grid[if ordinal / fit_count < grid.len() {
                        ordinal / fit_count
                    } else {
                        self.rng.pick(grid.len())
                    }]
                } else if ordinal < 3 {
                    [1.0, 1.5, 0.5][ordinal]
                } else {
                    [0.5, 1.0, 1.5, 2.0][self.rng.pick(4)]
                },
                positions: [
                    Positions::UserLast,
                    Positions::UserLast4,
                    Positions::UserAndAnswerLast,
                ][if ordinal < 3 {
                    ordinal
                } else {
                    self.rng.pick(3)
                }],
                last_k,
            };
            if history.iter().any(|t| t.candidate == candidate)
                || req.plan(candidate, false).is_err()
                || req.plan(candidate, true).is_err()
            {
                continue;
            }
            if ordinal < 3 || ordinal % 4 == 3 {
                return Ok(candidate);
            }
            // Kernel-weighted posterior estimate with a unit Gaussian prior.
            // Alternate the KL penalty so the proposals explore both objectives.
            let lambda = [0.1, 1.0, 10.0][ordinal % 3];
            let (sum, mass) = history.iter().fold((0.0, 1.0), |(sum, mass), t| {
                let d = t.candidate;
                let distance = (d.source_layer.abs_diff(candidate.source_layer)
                    + d.peak.abs_diff(candidate.peak)
                    + d.first_layer.abs_diff(candidate.first_layer)
                    + d.last_layer.abs_diff(candidate.last_layer))
                    as f64
                    / 4.0
                    + (d.alpha - candidate.alpha).abs()
                    + f64::from(d.variant != candidate.variant)
                    + f64::from(d.positions != candidate.positions)
                    + f64::from(d.last_k != candidate.last_k)
                    + f64::from(d.width.abs_diff(candidate.width)) / 4.0;
                let w = (-distance).exp();
                (sum + w * (t.reduction - lambda * t.kl), mass + w)
            });
            let acquisition = sum / mass + 0.1 / mass.sqrt();
            if best.as_ref().is_none_or(|&(score, _)| acquisition > score) {
                best = Some((acquisition, candidate));
            }
        }
        best.map(|(_, candidate)| candidate)
            .context("no valid screen candidates for this fit")
    }
}
