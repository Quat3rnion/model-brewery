use crate::domain::{
    Envelope, Host, Job, Model, NewJob, NewModel, Reason, State, conversion_candidate_blocker,
    cpu_conversion_reason, id, input_blocker, now,
};
use crate::gguf::{Format, Selection};
use crate::profiles::Profile;
use brewery_worker::gguf_quality;
use brewery_worker::hgn_recipe;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;

const STAGES: &[&str] = &["inspect", "plan", "convert", "verify"];
const AUXILIARIES: &[&str] = &["assets", "ngram", "vision", "mtp"];

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NewConversion {
    #[serde(default, skip_serializing_if = "Format::is_hgn")]
    pub format: Format,
    pub host: Option<String>,
    pub input_ids: Vec<String>,
    #[serde(default)]
    pub options: Map<String, Value>,
    pub decode_backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile_revision: Option<String>,
}

const QUALITY_ENDED: &str = "Quality not checked: the workflow ended before the check passed.";

#[derive(Deserialize, Serialize)]
pub struct Conversion {
    #[serde(default, skip_serializing_if = "Format::is_hgn")]
    pub format: Format,
    pub id: String,
    pub host: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    requested_host: Option<String>,
    pub state: State,
    pub stage: String,
    pub job_ids: BTreeMap<String, String>,
    pub input_ids: Vec<String>,
    options: Map<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    decode_backend: Option<String>,
    pub cancel_requested: bool,
    pub created_at: u64,
    pub updated_at: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    finished_at: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_model_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    profile_revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    profile_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) indexed_editor: Option<uuid::Uuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality_status: Option<QualityStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality_reason: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum QualityStatus {
    NotChecked,
    Pending,
    Passed,
    Failed,
}

pub enum StartError {
    Invalid(String),
    Blocked(Reason),
}

fn custom_profile_blocker(
    source: &Model,
    decode_backend: Option<&str>,
    options: &Map<String, Value>,
) -> Option<Reason> {
    (source.kind != "hf"
        || decode_backend.is_some_and(|b| b != "cpu")
        || ["ht_backend", "i4r_backend", "q4cp_backend"]
            .iter()
            .any(|key| options.get(*key).is_some_and(|backend| backend != "cpu")))
    .then(|| {
        Reason::link(
            "Select an HF source and CPU backends to use a custom profile.",
            "#/convert",
        )
    })
}

impl Conversion {
    pub fn start(
        request: NewConversion,
        inputs: Vec<Model>,
        hosts: &[Host],
        active: &[Job],
        profile: Option<&Profile>,
    ) -> Result<(Self, Job, Envelope), StartError> {
        let (mut row, convert, envelope, recipe) =
            Self::prepare(request, inputs, profile).map_err(StartError::Invalid)?;
        let mut destinations: Vec<_> = hosts
            .iter()
            .filter(|host| row.host == "auto" || host.id == row.host)
            .collect();
        if row.host == "auto" {
            destinations.sort_by_key(|host| host.id != envelope.inputs[0].host);
        }
        let mut blocked = None;
        let eligible = destinations
            .into_iter()
            .filter(|host| {
                let reasons = Self::host_blockers(
                    host,
                    &convert,
                    &envelope,
                    row.decode_backend.as_deref(),
                    hosts,
                );
                let unsupported_quality = row.quality_blocker(host, &envelope);
                if let Some(reason) = reasons.into_iter().next().or(unsupported_quality) {
                    blocked.get_or_insert(reason);
                    false
                } else {
                    true
                }
            })
            .collect::<Vec<_>>();
        let host = eligible
            .iter()
            .find(|host| active.iter().all(|job| job.host != host.id))
            .or_else(|| eligible.first())
            .ok_or_else(|| {
                StartError::Blocked(blocked.unwrap_or_else(|| {
                    Reason::link(
                        "Approve a worker in Settings > Infrastructure > Runtime enrollment.",
                        "#/settings/infrastructure",
                    )
                }))
            })?;
        row.host = host.id.clone();
        row.configure_quality(host, &envelope);
        row.require_configured_quality(host, &envelope)?;
        let (job, envelope) = row
            .build("inspect", envelope.inputs, None, recipe.as_ref())
            .map_err(StartError::Invalid)?;
        row.job_ids.insert(row.stage.clone(), job.id.clone());
        Ok((row, job, envelope))
    }

    pub(crate) fn start_indexed_scratch(
        request: NewConversion,
        source: Model,
        host: &Host,
        generation: uuid::Uuid,
    ) -> Result<(Self, Job, Envelope), StartError> {
        if request.format != Format::Gguf
            || request.profile_revision.is_some()
            || request.input_ids.len() != 1
            || request.host.as_ref().is_some_and(|h| h != &source.host)
            || request.options.contains_key("layer_recipe")
            || request.options.get("preset").is_some_and(|preset| {
                !matches!(
                    preset.as_str(),
                    Some("BF16" | "Q8_0" | "Q6_K" | "Q5_K_M" | "Q4_K_M")
                )
            })
        {
            return Err(StartError::Invalid(
                "indexed scratch GGUF needs one pinned scratch source and its own worker without a saved profile".into(),
            ));
        }
        if host.remote_editor != Some(generation)
            || host
                .capabilities
                .get(crate::gguf::INDEXED_SCRATCH_CAPABILITY)
                != Some(&true)
            || host.scheduling_paused
        {
            return Err(StartError::Blocked(Reason::link(
                "Configure indexed scratch GGUF for the source editor generation.",
                "#/settings/infrastructure",
            )));
        }
        let (mut row, _, env, recipe) =
            Self::prepare(request, vec![source], None).map_err(StartError::Invalid)?;
        row.indexed_editor = Some(generation);
        row.configure_quality(host, &env);
        row.require_configured_quality(host, &env)?;
        let (job, env) = row
            .build("inspect", env.inputs, None, recipe.as_ref())
            .map_err(StartError::Invalid)?;
        row.job_ids.insert(row.stage.clone(), job.id.clone());
        Ok((row, job, env))
    }

    pub(crate) fn host_blockers(
        host: &Host,
        convert: &Job,
        envelope: &Envelope,
        decode_backend: Option<&str>,
        hosts: &[Host],
    ) -> Vec<Reason> {
        if let Some(reason) = input_blocker(convert, envelope, hosts) {
            return vec![reason];
        }
        if host.scheduling_paused {
            return vec![Reason::settings(host, "policy", "Resume job scheduling")];
        }
        let stages: Vec<_> = STAGES
            .iter()
            .filter(|&&stage| !host.capabilities[stage])
            .map(|stage| host.capability_reason(stage))
            .collect();
        if !stages.is_empty() {
            return stages;
        }
        if let Some(reason) = conversion_candidate_blocker(host, convert, envelope, hosts) {
            return vec![reason];
        }
        if host.component_cpu_only && decode_backend.is_some_and(|b| b != "cpu") {
            return vec![cpu_conversion_reason(host)];
        }
        Vec::new()
    }

    pub(crate) fn prepare(
        request: NewConversion,
        inputs: Vec<Model>,
        profile: Option<&Profile>,
    ) -> Result<(Self, Job, Envelope, Option<Value>), String> {
        if request
            .decode_backend
            .as_deref()
            .is_some_and(|v| !matches!(v, "cpu" | "hip" | "cuda"))
        {
            return Err("invalid decode_backend".into());
        }
        let source = inputs.first().ok_or("a source model is required")?;
        if profile.is_some_and(|p| p.format() != request.format) {
            return Err("saved profile format does not match conversion format".into());
        }
        if request.format == Format::Strata {
            // The balanced writer is the only Strata target so far: one edited
            // BF16 source on its own worker, tier balanced, and nothing else.
            if inputs.len() != 1 || source.kind != "hf" {
                return Err("STRATA conversion needs one edited BF16 HF source".into());
            }
            if request.profile_revision.is_some() {
                return Err("STRATA conversion does not accept a saved profile".into());
            }
            if request.decode_backend.is_some() {
                return Err("STRATA conversion does not accept a decode backend".into());
            }
            let tier = request.options.get("tier").and_then(Value::as_str);
            if request.options.len() != 1 || tier != Some(brewery_worker::strata::TIER) {
                return Err("STRATA conversion accepts only options.tier \"balanced\"".into());
            }
            if request
                .host
                .as_deref()
                .is_some_and(|host| host == "auto" || host != source.host)
            {
                return Err("STRATA conversion must run on the source worker".into());
            }
        }
        let layer_recipe = request.options.get("layer_recipe");
        if let Some(policy) = layer_recipe {
            if request.options.keys().any(|key| {
                key != "layer_recipe" && !(request.format == Format::Gguf && key == "ppl_max_ratio")
            }) || request.profile_revision.is_some()
                || request.decode_backend.is_some()
            {
                return Err("layer_recipe cannot be combined with other options, a profile or a decode backend".into());
            }
            let allowed_source = if request.format == Format::Gguf {
                matches!(source.kind.as_str(), "hf" | "safetensors" | "gguf")
            } else {
                matches!(source.kind.as_str(), "hf" | "safetensors")
            };
            if !allowed_source
                || request
                    .host
                    .as_deref()
                    .is_some_and(|host| host != source.host)
                || inputs.iter().any(|input| input.host != source.host)
            {
                return Err("layer_recipe requires a supported source on the source worker".into());
            }
            if request.format.is_hgn() {
                hgn_recipe::policy(policy)?;
                if !hgn_recipe::layout(
                    false,
                    inputs
                        .iter()
                        .map(|input| (input.kind.as_str(), input.host.as_str())),
                ) {
                    return Err("native HGN recipes require one indexed HF source or standalone SafeTensors with registered assets".into());
                }
            } else {
                let matrix = crate::gguf::input_layout(&inputs, false)?;
                let meta = crate::gguf::layer_recipe(policy)?;
                if meta.requires_imatrix && matrix.is_none() {
                    return Err("this GGUF layer recipe requires a registered imatrix".into());
                }
            }
        }
        let gguf = if request.format == Format::Gguf && layer_recipe.is_none() {
            if request.decode_backend.is_some()
                || request.options.keys().any(|key| {
                    !matches!(
                        key.as_str(),
                        "preset" | "threads" | "component" | "scratch_sha256" | "ppl_max_ratio"
                    )
                })
                || request
                    .options
                    .get("threads")
                    .is_some_and(|value| !value.as_u64().is_some_and(|n| (1..=64).contains(&n)))
            {
                return Err(
                    "GGUF conversion accepts preset, threads, component and ppl_max_ratio options"
                        .into(),
                );
            }
            let selection = if let Some(profile) = profile {
                if request.options.contains_key("preset") {
                    return Err("profile_revision cannot be combined with options.preset".into());
                }
                profile.gguf().ok_or("saved GGUF profile is missing")?
            } else {
                let preset = request
                    .options
                    .get("preset")
                    .map(|v| v.as_str().ok_or("GGUF preset must be a string"))
                    .transpose()?;
                Selection::new(preset, BTreeMap::new())?
            };
            selection.validate_revision()?;
            selection.inputs(&inputs, false)?;
            if let Some(component) = request.options.get("component")
                && (source.kind != "hf"
                    || !matches!(component.as_str(), Some("text" | "mmproj"))
                    || profile.is_some()
                    || (component == "mmproj" && (selection.preset != "BF16" || inputs.len() != 1)))
            {
                return Err("GGUF component selection requires an HF source without a saved profile; mmproj requires BF16 without an imatrix".into());
            }
            Some(selection)
        } else {
            None
        };
        if request.options.get("ppl_max_ratio").is_some_and(|value| {
            request.format.is_hgn() || !value.as_f64().is_some_and(gguf_quality::valid_ratio)
        }) {
            return Err("ppl_max_ratio requires GGUF and a number from 1 through 100".into());
        }
        if profile.is_some() && request.format.is_hgn() {
            if request.options.contains_key("profile") {
                return Err("profile_revision cannot be combined with options.profile".into());
            }
            if let Some(reason) =
                custom_profile_blocker(source, request.decode_backend.as_deref(), &request.options)
            {
                return Err(reason.text);
            }
        }
        let host = request.host.unwrap_or_else(|| source.host.clone());
        let requested_host = (host == "auto").then(|| host.clone());
        let created_at = now();
        let row = Self {
            format: request.format,
            id: id(),
            host,
            requested_host,
            state: State::Running,
            stage: "inspect".into(),
            job_ids: BTreeMap::new(),
            input_ids: request.input_ids,
            options: request.options,
            decode_backend: request.decode_backend,
            cancel_requested: false,
            created_at,
            updated_at: created_at,
            finished_at: None,
            error: None,
            artifact_model_id: None,
            profile_revision: profile.map(|profile| profile.revision().into()),
            profile_name: profile.map(|profile| profile.name().into()),
            indexed_editor: None,
            quality_status: None,
            quality_reason: None,
        };
        // Validate the complete conversion options and role layout before
        // choosing a worker or enqueuing the first stage.
        let recipe = if let Some(selection) = gguf {
            Some(serde_json::to_value(selection).map_err(|_| "invalid GGUF policy")?)
        } else {
            profile.and_then(Profile::recipe)
        };
        let (convert, envelope) = row.build("convert", inputs, None, recipe.as_ref())?;
        Ok((row, convert, envelope, recipe))
    }

    pub fn build(
        &self,
        stage: &str,
        mut inputs: Vec<Model>,
        output: Option<Model>,
        recipe: Option<&Value>,
    ) -> Result<(Job, Envelope), String> {
        if self.native_layer_recipe() {
            if stage == "verify" {
                inputs.insert(1, output.ok_or("native HGN archive missing")?);
            }
            let (mut job, mut envelope) = NewJob {
                kind: stage.into(),
                host: Some(self.host.clone()),
                input_ids: inputs.iter().map(|input| input.id.clone()).collect(),
                options: Map::new(),
                prompt_id: None,
                prompt: None,
            }
            .build_hgn_recipe(self.host.clone(), inputs)?;
            job.options = self.options.clone();
            envelope.options = self.options.clone();
            envelope
                .options
                .insert("output_format".into(), hgn_recipe::FORMAT.into());
            if let Some(plan) = recipe {
                envelope
                    .options
                    .insert("layer_plan_sha256".into(), plan.clone());
            }
            return Ok((job, envelope));
        }
        if self.format == Format::Gguf {
            let verify = stage == "verify";
            if verify {
                inputs.insert(1, output.ok_or("GGUF output missing")?);
            }
            if let Some(policy) = self.options.get("layer_recipe") {
                let matrix = crate::gguf::input_layout(&inputs, verify)?;
                let meta = crate::gguf::layer_recipe(policy)?;
                let (mut job, mut envelope) = NewJob {
                    kind: stage.into(),
                    host: Some(self.host.clone()),
                    input_ids: inputs.iter().map(|model| model.id.clone()).collect(),
                    options: Map::new(),
                    prompt_id: None,
                    prompt: None,
                }
                .build_for(self.host.clone(), inputs, None, self.format)?;
                job.options.insert("layer_recipe".into(), policy.clone());
                envelope.options = job.options.clone();
                envelope
                    .options
                    .insert("output_format".into(), "gguf".into());
                if let Some(index) = matrix {
                    envelope.options.insert("imatrix".into(), json!(index));
                }
                if let Some(family) = meta.encoder_family {
                    envelope
                        .options
                        .insert("encoder_family".into(), json!(family));
                    envelope
                        .options
                        .insert("encoder_revision".into(), json!(meta.encoder_revision));
                }
                if let Some(plan) = recipe {
                    envelope
                        .options
                        .insert("layer_plan_sha256".into(), plan.clone());
                }
                return Ok((job, envelope));
            }
            let selection: Selection =
                serde_json::from_value(recipe.ok_or("GGUF policy missing")?.clone())
                    .map_err(|_| "invalid GGUF policy")?;
            let matrix = selection.inputs(&inputs, verify)?;
            let mut options = selection.options(self.options.get("threads"), matrix);
            if let Some(component) = self.options.get("component") {
                options.insert("component".into(), component.clone());
            }
            let (mut job, mut envelope) = NewJob {
                kind: stage.into(),
                host: Some(self.host.clone()),
                input_ids: inputs.iter().map(|m| m.id.clone()).collect(),
                options: Map::new(),
                prompt_id: None,
                prompt: None,
            }
            .build_for(self.host.clone(), inputs, None, self.format)?;
            job.profile_revision.clone_from(&self.profile_revision);
            job.options =
                Map::from_iter([("preset".into(), Value::from(selection.preset.clone()))]);
            if let Some(editor) = self.indexed_editor {
                job.remote_editor = Some(editor);
                envelope.scratch_pins.insert(
                    envelope.inputs[0].path.clone(),
                    self.options
                        .get("scratch_sha256")
                        .and_then(Value::as_str)
                        .ok_or("missing scratch pin")?
                        .into(),
                );
            }
            envelope.options = options;
            return Ok((job, envelope));
        }
        if self.format == Format::Strata {
            // Every STRATA stage carries the tier; the envelope additionally
            // carries the output format marker. The verify stage adds the
            // converted pack as its second input.
            let mut inputs = inputs;
            if stage == "verify" {
                inputs.insert(1, output.ok_or("STRATA artifact is missing")?);
            }
            let (job, mut envelope) = NewJob {
                kind: stage.into(),
                host: Some(self.host.clone()),
                input_ids: inputs.iter().map(|input| input.id.clone()).collect(),
                options: Map::from_iter([(
                    "tier".into(),
                    Value::from(brewery_worker::strata::TIER),
                )]),
                prompt_id: None,
                prompt: None,
            }
            .build_for(self.host.clone(), inputs, None, self.format)?;
            envelope.options.insert(
                "output_format".into(),
                brewery_worker::strata::FORMAT.into(),
            );
            return Ok((job, envelope));
        }
        let mut options = self.options.clone();
        match stage {
            "inspect" => {
                options.retain(|key, _| !matches!(key.as_str(), "seed" | "threads" | "ht_beam"))
            }
            "verify" => {
                options.retain(|key, _| AUXILIARIES.contains(&key.as_str()));
                for index in options.values_mut() {
                    *index =
                        Value::from(index.as_u64().ok_or("invalid stored auxiliary index")? + 1);
                }
                if let Some(backend) = &self.decode_backend {
                    options.insert("decode_backend".into(), backend.as_str().into());
                }
                inputs.insert(1, output.ok_or("conversion artifact is missing")?);
            }
            _ => {}
        }
        if let Some(recipe) = recipe
            && stage != "verify"
        {
            options.insert("profile".into(), recipe["base"].clone());
        }
        let (mut job, mut envelope) = NewJob {
            kind: stage.into(),
            host: Some(self.host.clone()),
            input_ids: inputs.iter().map(|input| input.id.clone()).collect(),
            options,
            prompt_id: None,
            prompt: None,
        }
        .build(self.host.clone(), inputs, None)?;
        if let Some(revision) = &self.profile_revision {
            let recipe = recipe.ok_or("saved profile policy is missing")?;
            if recipe["revision"] != *revision {
                return Err("saved profile identity changed".into());
            }
            job.profile_revision = Some(revision.clone());
            envelope
                .options
                .insert("profile_recipe".into(), recipe.clone());
        }
        Ok((job, envelope))
    }

    pub fn current_job(&self) -> &str {
        &self.job_ids[&self.stage]
    }

    pub fn native_layer_recipe(&self) -> bool {
        self.format.is_hgn() && self.options.contains_key("layer_recipe")
    }

    pub fn gguf_selection(
        &self,
        inspect: &Envelope,
        profile: Option<&Profile>,
    ) -> Result<Selection, String> {
        let preset = inspect
            .options
            .get("gguf_type")
            .and_then(Value::as_str)
            .ok_or("stored GGUF preset missing")?;
        let overrides: BTreeMap<String, String> = serde_json::from_value(
            inspect
                .options
                .get("tensor_types")
                .cloned()
                .unwrap_or_default(),
        )
        .map_err(|_| "invalid stored GGUF overrides")?;
        let selection = if let Some(profile) = profile {
            let selection = profile.gguf().ok_or("stored GGUF profile missing")?;
            if selection.preset != preset || selection.overrides != overrides {
                return Err("saved GGUF profile does not match workflow snapshot".into());
            }
            selection.validate_revision()?;
            selection
        } else {
            Selection::new(Some(preset), overrides)?
        };
        if !selection.matches_encoder(&inspect.options) {
            return Err("GGUF workflow encoder revision does not match its snapshot".into());
        }
        Ok(selection)
    }

    /// Before a lost stage is built again: its end gave up on a quality check
    /// that waits, or failed the one that never ran.
    pub fn reopen_quality(&mut self) {
        let ended = self.quality_status == Some(QualityStatus::NotChecked)
            && self.quality_reason.as_deref() == Some(QUALITY_ENDED);
        let lost =
            self.quality_status == Some(QualityStatus::Failed) && self.stage == gguf_quality::STAGE;
        if ended || lost {
            self.quality_status = Some(QualityStatus::Pending);
            self.quality_reason = None;
        }
    }

    /// Run again after a stage that never started.
    pub fn resume(&mut self, job: &Job) {
        self.state = State::Running;
        self.error = None;
        self.finished_at = None;
        self.next(job);
    }

    pub fn next(&mut self, job: &Job) {
        self.stage.clone_from(&job.kind);
        self.job_ids.insert(self.stage.clone(), job.id.clone());
        self.updated_at = now();
    }

    fn configure_quality(&mut self, host: &Host, conversion: &Envelope) {
        if self.format.is_hgn() {
            return;
        }
        if self.format == Format::Strata {
            // The STRATA workflow has no runtime quality stage. This is set
            // here, where quality is decided, not in prepare: every caller
            // runs configure_quality after prepare and would overwrite it.
            self.quality_reason = Some(
                "Quality not checked: the STRATA workflow has no runtime quality gate.".into(),
            );
            self.quality_status = Some(QualityStatus::NotChecked);
            return;
        }
        self.quality_reason = Self::quality_skip_reason(host, conversion).map(str::to_owned);
        self.quality_status = Some(if self.quality_reason.is_none() {
            QualityStatus::Pending
        } else {
            QualityStatus::NotChecked
        });
    }

    fn quality_skip_reason(host: &Host, conversion: &Envelope) -> Option<&'static str> {
        if conversion
            .options
            .get("component")
            .is_some_and(|c| c == "mmproj")
        {
            Some("Quality not checked: a vision projector is not a text model.")
        } else if conversion.options.contains_key("encoder_family") {
            Some("Quality not checked: the stock llama.cpp runner cannot load this fork format.")
        } else if !host.gguf_quality_required {
            Some("Quality not checked: GGUF quality is not enabled on this worker.")
        } else {
            None
        }
    }

    fn quality_blocker(&self, host: &Host, conversion: &Envelope) -> Option<Reason> {
        if self.format.is_hgn() || self.format == Format::Strata {
            // Neither workflow has a runtime quality gate to be ready for.
            return None;
        }
        if let Some(reason) = Self::quality_skip_reason(host, conversion) {
            return self
                .options
                .contains_key("ppl_max_ratio")
                .then(|| Reason::link(reason, "#/convert"));
        }
        let capability = crate::domain::quality_capability(self.indexed_editor.is_some());
        let blocked = if host.capabilities.get(gguf_quality::JOB) != Some(&true) {
            Some(host.capability_reason(gguf_quality::JOB).text)
        } else if host.capabilities.get(capability) != Some(&true) {
            Some(host.capability_reason(capability).text)
        } else {
            None
        };
        blocked.map(|reason| {
            Reason::link(
                &format!("Quality required, not ready: {reason}"),
                "#/convert",
            )
        })
    }

    fn require_configured_quality(
        &self,
        host: &Host,
        conversion: &Envelope,
    ) -> Result<(), StartError> {
        self.quality_blocker(host, conversion)
            .map_or(Ok(()), |reason| Err(StartError::Blocked(reason)))
    }

    pub(crate) fn runtime_gate(&self, verified: &Value) -> gguf_quality::Gate {
        gguf_quality::Gate {
            candidate_sha256: verified["inputs"][1]["sha256"]
                .as_str()
                .unwrap_or_default()
                .into(),
            source_sha256: verified["source_sha256"]
                .as_str()
                .unwrap_or_default()
                .into(),
            max_ratio: self
                .options
                .get("ppl_max_ratio")
                .and_then(Value::as_f64)
                .unwrap_or(gguf_quality::DEFAULT_MAX_RATIO),
            threads: self.options.get("threads").and_then(Value::as_u64),
            qwen4_export: verified["report"]["hf_export"]["architecture"]
                == "Qwen4MoeForConditionalGeneration",
        }
    }

    pub fn finish(&mut self, state: State, error: Option<String>) {
        if self.quality_status == Some(QualityStatus::Pending) {
            match (self.stage.as_str(), state) {
                (gguf_quality::STAGE, State::Succeeded) => {
                    self.quality_status = Some(QualityStatus::Passed)
                }
                (gguf_quality::STAGE, State::Failed) => {
                    self.quality_status = Some(QualityStatus::Failed)
                }
                _ => {
                    self.quality_status = Some(QualityStatus::NotChecked);
                    self.quality_reason = Some(QUALITY_ENDED.into());
                }
            }
        }
        self.state = state;
        self.error = error;
        self.updated_at = now();
        self.finished_at = Some(self.updated_at);
    }
}

pub fn preflight(result: &Value, stage: &str) -> Result<(), String> {
    if result["kind"] != stage || result["disk_preflight"]["fits"].as_bool() != Some(true) {
        return Err(format!(
            "{stage} did not confirm that the conversion fits on disk"
        ));
    }
    Ok(())
}

pub fn artifact(result: &Value, job: &Job) -> Result<Model, String> {
    let invalid =
        || "convert did not return a valid published HGN artifact on its producer".to_string();
    let artifact = &result["artifact"];
    let path = artifact["path"].as_str().ok_or_else(invalid)?;
    let suffix = format!("/jobs/{}/work/converted", job.id);
    if result["kind"] != "convert"
        || result["host"].as_str() != Some(job.host.as_str())
        || result["report"]["published"].as_bool() != Some(true)
        || artifact["kind"] != "hgn"
        || !digest(&artifact["sha256"])
        || !positive(&artifact["bytes"])
        || !path.starts_with('/')
        || !path.ends_with(&suffix)
        || path.contains('\\')
        || path[1..]
            .split('/')
            .any(|part| matches!(part, "" | "." | ".."))
    {
        return Err(invalid());
    }
    NewModel {
        name: Some(format!("Converted HGN ({})", job.id)),
        host: job.host.clone(),
        path: path.into(),
        kind: "hgn".into(),
    }
    .validate()
    .map_err(|_| invalid())
}

pub fn verification(result: &Value, convert: &Value, host: &str) -> Result<(), String> {
    let report = &result["report"];
    let artifact = &convert["artifact"];
    let output = &result["inputs"][1];
    if result["kind"] != "verify"
        || result["host"].as_str() != Some(host)
        || report["passed"].as_bool() != Some(true)
        || report["manifest_schema"].as_u64() != Some(2)
        || report["provenance_attested"].as_bool() != Some(true)
        || !positive(&report["source_tensors"])
        || !positive(&report["output_tensors"])
        || !positive(&report["payload_bytes"])
        || !report["errors"].is_object()
        || result["file_verification"]["status"] != "passed"
        || !digest(&convert["source_sha256"])
        || result["source_sha256"] != convert["source_sha256"]
        || output["kind"] != "hgn"
        || output["host"].as_str() != Some(host)
        || output["path"] != artifact["path"]
        || output["sha256"] != artifact["sha256"]
        || output["bytes"] != artifact["bytes"]
    {
        return Err(
            "verification did not return a passing native result for this artifact and source"
                .into(),
        );
    }
    Ok(())
}

/// True for six well-formed section records sorted by id.
fn strata_sections(value: &Value) -> bool {
    value.as_array().is_some_and(|sections| {
        sections.len() == 6
            && sections.iter().enumerate().all(|(index, section)| {
                section["id"].as_u64() == Some(index as u64)
                    && section["offset"].as_u64().is_some()
                    && positive(&section["bytes"])
                    && digest(&section["sha256"])
            })
    })
}

/// The STRATA convert stage must report the pack it wrote, the writer receipt
/// it captured, and the per-section SHA-256 values from that receipt.
pub fn strata_artifact(result: &Value, job: &Job) -> Result<Model, String> {
    let invalid = || "convert did not return a valid STRATA artifact on its producer".to_string();
    let artifact = &result["artifact"];
    let path = artifact["path"].as_str().ok_or_else(invalid)?;
    let suffix = format!("/jobs/{}/work/converted.strata", job.id);
    if result["kind"] != "convert"
        || result["host"].as_str() != Some(job.host.as_str())
        || result["output_format"] != brewery_worker::strata::FORMAT
        || result["tier"] != brewery_worker::strata::TIER
        || artifact["kind"] != brewery_worker::strata::KIND
        || !digest(&artifact["sha256"])
        || !positive(&artifact["bytes"])
        || !path.starts_with('/')
        || !path.ends_with(&suffix)
        || path.contains('\\')
        || path[1..]
            .split('/')
            .any(|part| matches!(part, "" | "." | ".."))
        || !strata_sections(&result["sections"])
        || result["writer"]["receipt"]["sha256"] != artifact["sha256"]
        || result["writer"]["receipt"]["bytes"] != artifact["bytes"]
    {
        return Err(invalid());
    }
    NewModel {
        name: Some(format!("Converted STRATA ({})", job.id)),
        host: job.host.clone(),
        path: path.into(),
        kind: brewery_worker::strata::KIND.into(),
    }
    .validate()
    .map_err(|_| invalid())
}

/// The STRATA verify stage independently re-hashes the pack. Its whole-file
/// SHA-256 must match the convert artifact, and its per-section SHA-256 values
/// must match the writer receipt recorded at convert.
pub fn strata_verification(result: &Value, convert: &Value, host: &str) -> Result<(), String> {
    let artifact = &convert["artifact"];
    let output = &result["inputs"][1];
    if result["kind"] != "verify"
        || result["host"].as_str() != Some(host)
        || result["output_format"] != brewery_worker::strata::FORMAT
        || result["tier"] != brewery_worker::strata::TIER
        || result["coverage"] != "structural_only"
        || result["whole_file_hashed"] != true
        || result["verified_sections"] != json!([0, 1, 2, 3, 4, 5])
        || result["runtime_status"] != "unmeasured"
        || result["provenance_status"] != "not_established"
        || result["release_qualified"] != false
        || result["sha256"] != artifact["sha256"]
        || output["kind"] != brewery_worker::strata::KIND
        || output["host"].as_str() != Some(host)
        || output["path"] != artifact["path"]
        || output["sha256"] != artifact["sha256"]
        || output["bytes"] != artifact["bytes"]
        || !strata_sections(&result["sections"])
        || result["sections"] != convert["sections"]
    {
        return Err(
            "STRATA verification did not independently match the written pack and writer receipt"
                .into(),
        );
    }
    Ok(())
}

/// Every STRATA stage receipt identifies the source tree it read as its first
/// input. A source that changes after inspection must not be written or verified.
pub fn same_strata_source(inspect: &Value, current: &Value) -> Result<(), String> {
    let source = &inspect["inputs"][0]["sha256"];
    if !digest(source) || current["inputs"][0]["sha256"] != *source {
        return Err("source checkpoint changed after inspection".into());
    }
    Ok(())
}

/// Each writer stage names the script it ran. A worker that changes its
/// writer after inspection must not convert.
pub fn same_strata_writer(inspect: &Value, current: &Value) -> Result<(), String> {
    let writer = &inspect["writer"]["script_sha256"];
    if !digest(writer) || current["writer"]["script_sha256"] != *writer {
        return Err("STRATA writer changed or was not reported after inspection".into());
    }
    Ok(())
}

fn positive(value: &Value) -> bool {
    value.as_u64().is_some_and(|n| n > 0)
}

fn digest(value: &Value) -> bool {
    value.as_str().is_some_and(|s| {
        s.len() == 64
            && s.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

pub fn same_component_source(inspect: &Value, current: &Value) -> Result<(), String> {
    if !digest(&inspect["source_sha256"]) || current["source_sha256"] != inspect["source_sha256"] {
        return Err("base checkpoint or selected component bytes changed after inspection".into());
    }
    Ok(())
}
