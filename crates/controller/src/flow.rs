use crate::domain::{id, now};
use crate::gguf::Format;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

pub const MAX_STEPS: usize = 16;
pub const QUALIFICATION: &str = "not release-qualified";

pub(crate) fn default_true() -> bool {
    true
}

#[cfg_attr(not(test), allow(dead_code))]
fn empty_object() -> Value {
    Value::Object(Map::new())
}

fn format_name(format: Format) -> &'static str {
    match format {
        Format::Hgn => "hgn",
        Format::Gguf => "gguf",
        Format::Strata => "strata",
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(not(test), allow(dead_code))]
pub enum FlowStatus {
    Running,
    AwaitingApproval,
    Succeeded,
    Failed,
    Cancelled,
}

#[cfg_attr(not(test), allow(dead_code))]
impl FlowStatus {
    pub fn key(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::AwaitingApproval => "awaiting_approval",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(not(test), allow(dead_code))]
pub enum FlowStepKind {
    Convert,
    CreateScratch,
    RotationSearch,
    ApprovalGate,
    PublishHf,
}

#[cfg_attr(not(test), allow(dead_code))]
impl FlowStepKind {
    pub fn key(self) -> &'static str {
        match self {
            Self::Convert => "convert",
            Self::CreateScratch => "create_scratch",
            Self::RotationSearch => "rotation_search",
            Self::ApprovalGate => "approval_gate",
            Self::PublishHf => "publish_hf",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(not(test), allow(dead_code))]
pub enum StepStatus {
    Pending,
    WaitingApproval,
    Running,
    Succeeded,
    Failed,
    Cancelled,
    Skipped,
}

#[cfg_attr(not(test), allow(dead_code))]
impl StepStatus {
    pub fn key(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::WaitingApproval => "waiting_approval",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Skipped => "skipped",
        }
    }

    pub fn terminal(self) -> bool {
        matches!(
            self,
            Self::Succeeded | Self::Failed | Self::Cancelled | Self::Skipped
        )
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(not(test), allow(dead_code))]
pub enum StepOutputKind {
    ArtifactModelId,
    ScratchId,
    FinalRevisionId,
    PrivateGguf,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(untagged, deny_unknown_fields)]
#[cfg_attr(not(test), allow(dead_code))]
pub enum ArtifactBinding {
    Model {
        model_id: String,
    },
    FromStep {
        from_step: String,
        output: StepOutputKind,
    },
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(not(test), allow(dead_code))]
pub enum ChildRef {
    #[serde(rename = "conversion_id")]
    Conversion(String),
    #[serde(rename = "rotation_search_id")]
    RotationSearch(String),
    #[serde(rename = "scratch_id")]
    Scratch(String),
    #[serde(rename = "job_id")]
    Job(String),
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(not(test), allow(dead_code))]
pub struct NewFlowStep {
    pub step_id: String,
    pub kind: FlowStepKind,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default = "empty_object")]
    pub config: Value,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(not(test), allow(dead_code))]
pub struct NewFlow {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default)]
    pub preauthorize_publish: bool,
    #[serde(default = "default_true")]
    pub fail_fast: bool,
    pub steps: Vec<NewFlowStep>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[cfg_attr(not(test), allow(dead_code))]
pub struct FlowStep {
    pub step_id: String,
    pub kind: FlowStepKind,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default = "empty_object")]
    pub config: Value,
    pub status: StepStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child_ref: Option<ChildRef>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub outputs: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approved_by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approved_at_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at_ms: Option<u64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[cfg_attr(not(test), allow(dead_code))]
pub struct Flow {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub status: FlowStatus,
    #[serde(default)]
    pub preauthorize_publish: bool,
    #[serde(default = "default_true")]
    pub fail_fast: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorized_by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorized_at_ms: Option<u64>,
    pub qualification: String,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub steps: Vec<FlowStep>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl Flow {
    pub fn from_new(req: &NewFlow, authorized_by: Option<String>) -> Result<Self, String> {
        validate_flow_dag(req)?;
        let timestamp = now();
        let (authorized_by, authorized_at_ms) = if req.preauthorize_publish {
            (authorized_by, Some(timestamp))
        } else {
            (None, None)
        };
        let steps = req
            .steps
            .iter()
            .map(|step| FlowStep {
                step_id: step.step_id.clone(),
                kind: step.kind,
                depends_on: step.depends_on.clone(),
                config: step.config.clone(),
                status: StepStatus::Pending,
                child_ref: None,
                outputs: BTreeMap::new(),
                error: None,
                override_reason: None,
                approved_by: None,
                approved_at_ms: None,
                started_at_ms: None,
                finished_at_ms: None,
            })
            .collect();
        Ok(Self {
            id: id(),
            name: req.name.clone(),
            status: FlowStatus::Running,
            preauthorize_publish: req.preauthorize_publish,
            fail_fast: req.fail_fast,
            authorized_by,
            authorized_at_ms,
            qualification: QUALIFICATION.into(),
            created_at_ms: timestamp,
            updated_at_ms: timestamp,
            finished_at_ms: None,
            error: None,
            steps,
        })
    }
}

#[derive(Clone, Copy)]
enum StepOutput {
    None,
    ArtifactModel { format: Option<Format> },
    Scratch,
    FinalRevision,
    PrivateGguf,
}

fn valid_step_id(step_id: &str) -> bool {
    (1..=64).contains(&step_id.len())
        && step_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn source_binding(step_id: &str, config: &Value) -> Result<ArtifactBinding, String> {
    let obj = config
        .as_object()
        .ok_or_else(|| format!("step '{step_id}': config must be a JSON object"))?;
    let raw = obj
        .get("source")
        .ok_or_else(|| format!("step '{step_id}': config.source binding is required"))?;
    let binding: ArtifactBinding = serde_json::from_value(raw.clone())
        .map_err(|_| format!("step '{step_id}': invalid config.source artifact binding"))?;
    match &binding {
        ArtifactBinding::Model { model_id } if model_id.trim().is_empty() => {
            return Err(format!(
                "step '{step_id}': source model_id must not be empty"
            ));
        }
        ArtifactBinding::FromStep { from_step, .. } if from_step.trim().is_empty() => {
            return Err(format!(
                "step '{step_id}': source from_step must not be empty"
            ));
        }
        _ => {}
    }
    Ok(binding)
}

fn convert_format(step_id: &str, config: &Value) -> Result<Format, String> {
    match config.get("format") {
        None => Ok(Format::Hgn),
        Some(value) => serde_json::from_value::<Format>(value.clone()).map_err(|_| {
            format!(
                "step '{step_id}': invalid convert format (expected 'hgn', 'gguf', or 'strata')"
            )
        }),
    }
}

fn check_optional_bool(step_id: &str, config: &Value, key: &str) -> Result<(), String> {
    if let Some(value) = config.get(key)
        && !value.is_boolean()
    {
        return Err(format!("step '{step_id}': config.{key} must be a boolean"));
    }
    Ok(())
}

fn require_ancestor(
    step_idx: usize,
    step_id: &str,
    from_step: &str,
    by_id: &HashMap<&str, usize>,
    ancestors: &[u16],
) -> Result<usize, String> {
    let &src_idx = by_id
        .get(from_step)
        .ok_or_else(|| format!("step '{step_id}': unknown from_step '{from_step}'"))?;
    if ancestors[step_idx] & (1u16 << src_idx) == 0 {
        return Err(format!(
            "step '{step_id}': from_step '{from_step}' must be an ancestor in depends_on"
        ));
    }
    Ok(src_idx)
}

/// Validates step count, IDs, acyclic `depends_on` edges, ancestor bindings,
/// output compatibility, and format restrictions for a new flow request.
#[cfg_attr(not(test), allow(dead_code))]
pub fn validate_flow_dag(req: &NewFlow) -> Result<(), String> {
    if req.steps.is_empty() || req.steps.len() > MAX_STEPS {
        return Err(format!("flow must contain between 1 and {MAX_STEPS} steps"));
    }

    let mut by_id = HashMap::with_capacity(req.steps.len());
    for (idx, step) in req.steps.iter().enumerate() {
        if !valid_step_id(&step.step_id) {
            return Err(format!(
                "invalid step_id '{}': use 1-64 ASCII letters, digits, '_' or '-'",
                step.step_id
            ));
        }
        if by_id.insert(step.step_id.as_str(), idx).is_some() {
            return Err(format!("duplicate step_id '{}'", step.step_id));
        }
    }

    let n = req.steps.len();
    let mut indegree = vec![0usize; n];
    let mut dependents = vec![Vec::new(); n];
    let mut dep_indices = vec![Vec::new(); n];
    for (idx, step) in req.steps.iter().enumerate() {
        let mut seen = BTreeSet::new();
        for dep in &step.depends_on {
            if dep == &step.step_id {
                return Err(format!("step '{}' cannot depend on itself", step.step_id));
            }
            if !seen.insert(dep.as_str()) {
                return Err(format!(
                    "step '{}' lists duplicate dependency '{dep}'",
                    step.step_id
                ));
            }
            let &dep_idx = by_id.get(dep.as_str()).ok_or_else(|| {
                format!("step '{}' depends on unknown step '{dep}'", step.step_id)
            })?;
            indegree[idx] += 1;
            dependents[dep_idx].push(idx);
            dep_indices[idx].push(dep_idx);
        }
    }

    let mut queue: VecDeque<usize> = indegree
        .iter()
        .enumerate()
        .filter_map(|(idx, &deg)| (deg == 0).then_some(idx))
        .collect();
    let mut order = Vec::with_capacity(n);
    while let Some(node) = queue.pop_front() {
        order.push(node);
        for &next in &dependents[node] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                queue.push_back(next);
            }
        }
    }
    if order.len() != n {
        return Err("flow dependency graph contains a cycle".into());
    }

    let mut ancestors = vec![0u16; n];
    let mut resolved = vec![StepOutput::None; n];
    for idx in order {
        let step = &req.steps[idx];
        for &dep_idx in &dep_indices[idx] {
            ancestors[idx] |= ancestors[dep_idx] | (1u16 << dep_idx);
        }
        if !step.config.is_object() {
            return Err(format!(
                "step '{}': config must be a JSON object",
                step.step_id
            ));
        }

        resolved[idx] = match step.kind {
            FlowStepKind::Convert => {
                let format = convert_format(&step.step_id, &step.config)?;
                match source_binding(&step.step_id, &step.config)? {
                    ArtifactBinding::Model { .. } => StepOutput::ArtifactModel {
                        format: Some(format),
                    },
                    ArtifactBinding::FromStep { from_step, output } => {
                        let src_idx =
                            require_ancestor(idx, &step.step_id, &from_step, &by_id, &ancestors)?;
                        match (output, resolved[src_idx]) {
                            (StepOutputKind::ArtifactModelId, StepOutput::ArtifactModel { .. }) => {
                                StepOutput::ArtifactModel {
                                    format: Some(format),
                                }
                            }
                            (StepOutputKind::ScratchId, StepOutput::Scratch)
                            | (StepOutputKind::FinalRevisionId, StepOutput::FinalRevision) => {
                                if format != Format::Gguf {
                                    return Err(format!(
                                        "step '{}': scratch convert only supports 'gguf' format, not '{}'",
                                        step.step_id,
                                        format_name(format)
                                    ));
                                }
                                StepOutput::PrivateGguf
                            }
                            _ => {
                                return Err(format!(
                                    "step '{}': incompatible source output from step '{from_step}' for convert",
                                    step.step_id
                                ));
                            }
                        }
                    }
                }
            }
            FlowStepKind::CreateScratch => {
                match source_binding(&step.step_id, &step.config)? {
                    ArtifactBinding::Model { .. } => {}
                    ArtifactBinding::FromStep { from_step, output } => {
                        let src_idx =
                            require_ancestor(idx, &step.step_id, &from_step, &by_id, &ancestors)?;
                        if !matches!(
                            (output, resolved[src_idx]),
                            (
                                StepOutputKind::ArtifactModelId,
                                StepOutput::ArtifactModel { .. }
                            )
                        ) {
                            return Err(format!(
                                "step '{}': create_scratch requires a Library model or artifact_model_id output from '{from_step}'",
                                step.step_id
                            ));
                        }
                    }
                }
                StepOutput::Scratch
            }
            FlowStepKind::RotationSearch => {
                check_optional_bool(&step.step_id, &step.config, "auto_continue_round1")?;
                match source_binding(&step.step_id, &step.config)? {
                    ArtifactBinding::Model { .. } => {
                        return Err(format!(
                            "step '{}': rotation_search requires an upstream scratch_id or final_revision_id",
                            step.step_id
                        ));
                    }
                    ArtifactBinding::FromStep { from_step, output } => {
                        let src_idx =
                            require_ancestor(idx, &step.step_id, &from_step, &by_id, &ancestors)?;
                        if !matches!(
                            (output, resolved[src_idx]),
                            (StepOutputKind::ScratchId, StepOutput::Scratch)
                                | (StepOutputKind::FinalRevisionId, StepOutput::FinalRevision)
                        ) {
                            return Err(format!(
                                "step '{}': incompatible source output from step '{from_step}' for rotation_search",
                                step.step_id
                            ));
                        }
                    }
                }
                StepOutput::FinalRevision
            }
            FlowStepKind::ApprovalGate => {
                check_optional_bool(&step.step_id, &step.config, "skippable_when_preauthorized")?;
                if step.config.get("source").is_some() {
                    return Err(format!(
                        "step '{}': approval_gate does not accept config.source",
                        step.step_id
                    ));
                }
                StepOutput::None
            }
            FlowStepKind::PublishHf => {
                match source_binding(&step.step_id, &step.config)? {
                    ArtifactBinding::Model { .. } => {}
                    ArtifactBinding::FromStep { from_step, output } => {
                        let src_idx =
                            require_ancestor(idx, &step.step_id, &from_step, &by_id, &ancestors)?;
                        match (output, resolved[src_idx]) {
                            (
                                StepOutputKind::ArtifactModelId,
                                StepOutput::ArtifactModel {
                                    format: Some(Format::Gguf) | None,
                                },
                            )
                            | (StepOutputKind::PrivateGguf, StepOutput::PrivateGguf) => {}
                            (
                                StepOutputKind::ArtifactModelId,
                                StepOutput::ArtifactModel { format: Some(fmt) },
                            ) => {
                                return Err(format!(
                                    "step '{}': publish_hf cannot publish convert output with format '{}'; only 'gguf' is supported",
                                    step.step_id,
                                    format_name(fmt)
                                ));
                            }
                            _ => {
                                return Err(format!(
                                    "step '{}': incompatible source output from step '{from_step}' for publish_hf",
                                    step.step_id
                                ));
                            }
                        }
                    }
                }
                StepOutput::None
            }
        };
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::idempotency::{Replay, Submission};
    use crate::store::Store;
    use serde_json::json;
    use std::os::unix::fs::PermissionsExt as _;

    fn step(step_id: &str, kind: FlowStepKind, depends_on: &[&str], config: Value) -> NewFlowStep {
        NewFlowStep {
            step_id: step_id.into(),
            kind,
            depends_on: depends_on.iter().map(|s| (*s).into()).collect(),
            config,
        }
    }

    fn branching_stock_and_abliterated_req() -> NewFlow {
        NewFlow {
            name: Some("sample-release".into()),
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step(
                    "stock_q8",
                    FlowStepKind::Convert,
                    &[],
                    json!({
                        "source": { "model_id": "lib-source-1" },
                        "format": "gguf",
                        "gguf_type": "Q8_0"
                    }),
                ),
                step(
                    "scratch",
                    FlowStepKind::CreateScratch,
                    &[],
                    json!({
                        "source": { "model_id": "lib-source-1" }
                    }),
                ),
                step(
                    "rogue",
                    FlowStepKind::RotationSearch,
                    &["scratch"],
                    json!({
                        "source": { "from_step": "scratch", "output": "scratch_id" },
                        "rows_per_side": 64,
                        "auto_continue_round1": false
                    }),
                ),
                step(
                    "ablit_q8",
                    FlowStepKind::Convert,
                    &["rogue"],
                    json!({
                        "source": { "from_step": "rogue", "output": "final_revision_id" },
                        "format": "gguf",
                        "gguf_type": "Q8_0"
                    }),
                ),
                step(
                    "gate",
                    FlowStepKind::ApprovalGate,
                    &["stock_q8", "ablit_q8"],
                    json!({
                        "skippable_when_preauthorized": true
                    }),
                ),
                step(
                    "upload_stock",
                    FlowStepKind::PublishHf,
                    &["gate"],
                    json!({
                        "source": { "from_step": "stock_q8", "output": "artifact_model_id" },
                        "repo_id": "example-org/model-q8"
                    }),
                ),
                step(
                    "upload_ablit",
                    FlowStepKind::PublishHf,
                    &["gate"],
                    json!({
                        "source": { "from_step": "ablit_q8", "output": "private_gguf" },
                        "repo_id": "example-org/model-ablit-q8"
                    }),
                ),
            ],
        }
    }

    #[test]
    fn accepts_branching_stock_and_abliterated_hf_dag() {
        let req = branching_stock_and_abliterated_req();
        assert_eq!(validate_flow_dag(&req), Ok(()));

        let flow = Flow::from_new(&req, None).expect("build flow");
        assert_eq!(flow.status, FlowStatus::Running);
        assert_eq!(flow.qualification, QUALIFICATION);
        assert_eq!(flow.authorized_by, None);
        assert_eq!(flow.authorized_at_ms, None);
        assert_eq!(flow.steps.len(), 7);
        assert!(flow.steps.iter().all(|s| s.status == StepStatus::Pending));

        let preauth = NewFlow {
            preauthorize_publish: true,
            ..req
        };
        let preauth_flow =
            Flow::from_new(&preauth, Some("operator-1".into())).expect("build preauth flow");
        assert!(preauth_flow.preauthorize_publish);
        assert_eq!(preauth_flow.authorized_by.as_deref(), Some("operator-1"));
        assert!(preauth_flow.authorized_at_ms.is_some());
    }

    #[test]
    fn rejects_cycle_unknown_dependency_and_over_16_steps() {
        let cycle = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step("a", FlowStepKind::ApprovalGate, &["b"], json!({})),
                step("b", FlowStepKind::ApprovalGate, &["a"], json!({})),
            ],
        };
        assert!(validate_flow_dag(&cycle).unwrap_err().contains("cycle"));

        let self_cycle = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![step("a", FlowStepKind::ApprovalGate, &["a"], json!({}))],
        };
        assert!(validate_flow_dag(&self_cycle).is_err());

        let unknown_dep = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![step(
                "a",
                FlowStepKind::ApprovalGate,
                &["missing"],
                json!({}),
            )],
        };
        assert!(
            validate_flow_dag(&unknown_dep)
                .unwrap_err()
                .contains("missing")
        );

        let too_many = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: (0..=MAX_STEPS)
                .map(|i| step(&format!("s{i}"), FlowStepKind::ApprovalGate, &[], json!({})))
                .collect(),
        };
        assert!(validate_flow_dag(&too_many).is_err());

        let empty = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![],
        };
        assert!(validate_flow_dag(&empty).is_err());
    }

    #[test]
    fn rejects_hgn_or_strata_to_publish_hf_and_scratch_to_hgn() {
        for fmt in ["hgn", "strata"] {
            let convert_to_publish = NewFlow {
                name: None,
                preauthorize_publish: false,
                fail_fast: true,
                steps: vec![
                    step(
                        "conv",
                        FlowStepKind::Convert,
                        &[],
                        json!({
                            "source": { "model_id": "lib-1" },
                            "format": fmt
                        }),
                    ),
                    step("gate", FlowStepKind::ApprovalGate, &["conv"], json!({})),
                    step(
                        "pub",
                        FlowStepKind::PublishHf,
                        &["gate"],
                        json!({
                            "source": { "from_step": "conv", "output": "artifact_model_id" },
                            "repo_id": "example-org/model"
                        }),
                    ),
                ],
            };
            let err = validate_flow_dag(&convert_to_publish).unwrap_err();
            assert!(err.contains(fmt), "expected {fmt} in error: {err}");

            let scratch_convert = NewFlow {
                name: None,
                preauthorize_publish: false,
                fail_fast: true,
                steps: vec![
                    step(
                        "scratch",
                        FlowStepKind::CreateScratch,
                        &[],
                        json!({ "source": { "model_id": "lib-1" } }),
                    ),
                    step(
                        "conv",
                        FlowStepKind::Convert,
                        &["scratch"],
                        json!({
                            "source": { "from_step": "scratch", "output": "scratch_id" },
                            "format": fmt
                        }),
                    ),
                ],
            };
            let err = validate_flow_dag(&scratch_convert).unwrap_err();
            assert!(err.contains("gguf"), "expected gguf in error: {err}");
        }

        // Omitted format defaults to hgn and must also be rejected for publish_hf and scratch convert.
        let omitted_to_publish = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step(
                    "conv",
                    FlowStepKind::Convert,
                    &[],
                    json!({ "source": { "model_id": "lib-1" } }),
                ),
                step(
                    "pub",
                    FlowStepKind::PublishHf,
                    &["conv"],
                    json!({ "source": { "from_step": "conv", "output": "artifact_model_id" } }),
                ),
            ],
        };
        assert!(validate_flow_dag(&omitted_to_publish).is_err());

        let omitted_scratch_convert = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step(
                    "scratch",
                    FlowStepKind::CreateScratch,
                    &[],
                    json!({ "source": { "model_id": "lib-1" } }),
                ),
                step(
                    "conv",
                    FlowStepKind::Convert,
                    &["scratch"],
                    json!({ "source": { "from_step": "scratch", "output": "scratch_id" } }),
                ),
            ],
        };
        assert!(validate_flow_dag(&omitted_scratch_convert).is_err());
    }

    #[test]
    fn rejects_invalid_ids_non_ancestors_and_incompatible_bindings() {
        let dup_id = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step("s1", FlowStepKind::ApprovalGate, &[], json!({})),
                step("s1", FlowStepKind::ApprovalGate, &[], json!({})),
            ],
        };
        assert!(validate_flow_dag(&dup_id).is_err());

        let bad_id = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![step("bad/id", FlowStepKind::ApprovalGate, &[], json!({}))],
        };
        assert!(validate_flow_dag(&bad_id).is_err());

        let dup_dep = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step("a", FlowStepKind::ApprovalGate, &[], json!({})),
                step("b", FlowStepKind::ApprovalGate, &["a", "a"], json!({})),
            ],
        };
        assert!(validate_flow_dag(&dup_dep).is_err());

        // `from_step` must be in transitive `depends_on` ancestry.
        let non_ancestor = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step(
                    "scratch",
                    FlowStepKind::CreateScratch,
                    &[],
                    json!({ "source": { "model_id": "lib-1" } }),
                ),
                step(
                    "rogue",
                    FlowStepKind::RotationSearch,
                    &[],
                    json!({ "source": { "from_step": "scratch", "output": "scratch_id" } }),
                ),
            ],
        };
        assert!(
            validate_flow_dag(&non_ancestor)
                .unwrap_err()
                .contains("depends_on")
        );

        // `publish_hf` cannot consume `scratch_id` directly.
        let raw_scratch_publish = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step(
                    "scratch",
                    FlowStepKind::CreateScratch,
                    &[],
                    json!({ "source": { "model_id": "lib-1" } }),
                ),
                step(
                    "pub",
                    FlowStepKind::PublishHf,
                    &["scratch"],
                    json!({ "source": { "from_step": "scratch", "output": "scratch_id" } }),
                ),
            ],
        };
        assert!(validate_flow_dag(&raw_scratch_publish).is_err());

        // `rotation_search` cannot consume a Library `model_id`.
        let rotation_from_lib = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![step(
                "rogue",
                FlowStepKind::RotationSearch,
                &[],
                json!({ "source": { "model_id": "lib-1" } }),
            )],
        };
        assert!(validate_flow_dag(&rotation_from_lib).is_err());

        // `from_step` cannot reference an `approval_gate`.
        let from_gate = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step("gate", FlowStepKind::ApprovalGate, &[], json!({})),
                step(
                    "pub",
                    FlowStepKind::PublishHf,
                    &["gate"],
                    json!({ "source": { "from_step": "gate", "output": "artifact_model_id" } }),
                ),
            ],
        };
        assert!(validate_flow_dag(&from_gate).is_err());

        // Unknown fields on `ArtifactBinding` are rejected.
        assert!(
            serde_json::from_value::<ArtifactBinding>(json!({
                "model_id": "lib-1",
                "extra": true
            }))
            .is_err()
        );
    }

    #[test]
    fn flow_types_round_trip_serde_with_spec_names() {
        assert_eq!(
            serde_json::to_value(FlowStatus::AwaitingApproval).unwrap(),
            json!("awaiting_approval")
        );
        assert_eq!(
            serde_json::to_value(FlowStepKind::CreateScratch).unwrap(),
            json!("create_scratch")
        );
        assert_eq!(
            serde_json::to_value(FlowStepKind::RotationSearch).unwrap(),
            json!("rotation_search")
        );
        assert_eq!(
            serde_json::to_value(FlowStepKind::ApprovalGate).unwrap(),
            json!("approval_gate")
        );
        assert_eq!(
            serde_json::to_value(FlowStepKind::PublishHf).unwrap(),
            json!("publish_hf")
        );
        assert_eq!(
            serde_json::to_value(StepStatus::WaitingApproval).unwrap(),
            json!("waiting_approval")
        );
        assert!(!FlowStatus::Running.terminal());
        assert!(!FlowStatus::AwaitingApproval.terminal());
        assert!(FlowStatus::Succeeded.terminal());
        assert!(FlowStatus::Failed.terminal());
        assert!(FlowStatus::Cancelled.terminal());
        assert!(!StepStatus::Pending.terminal());
        assert!(!StepStatus::WaitingApproval.terminal());
        assert!(!StepStatus::Running.terminal());
        assert!(StepStatus::Succeeded.terminal());
        assert!(StepStatus::Failed.terminal());
        assert!(StepStatus::Cancelled.terminal());
        assert!(StepStatus::Skipped.terminal());
        let gate: NewFlowStep =
            serde_json::from_value(json!({ "step_id": "gate", "kind": "approval_gate" })).unwrap();
        assert_eq!(gate.config, json!({}));
        assert_eq!(
            serde_json::to_value(ChildRef::RotationSearch("rs-1".into())).unwrap(),
            json!({ "rotation_search_id": "rs-1" })
        );
        let binding: ArtifactBinding = serde_json::from_value(json!({
            "from_step": "ablit_q8",
            "output": "private_gguf"
        }))
        .unwrap();
        assert_eq!(
            binding,
            ArtifactBinding::FromStep {
                from_step: "ablit_q8".into(),
                output: StepOutputKind::PrivateGguf
            }
        );
    }

    #[test]
    fn store_persists_flows_steps_idempotency_and_emits_feed_events() {
        let dir = tempfile::Builder::new()
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let mut store = Store::open(dir.path()).unwrap();
        let start_cursor = store.feed_cursor().unwrap();

        let req1 = branching_stock_and_abliterated_req();
        let flow1 = Flow::from_new(&req1, None).unwrap();
        let sub1 = Submission::new("flows", "key-1", &req1).unwrap();
        store.create_flow(&flow1, Some(&sub1)).unwrap();

        assert!(matches!(
            store.replay(&sub1).unwrap(),
            Replay::Matched(ref id) if id == &flow1.id
        ));
        let conflict = Submission::new(
            "flows",
            "key-1",
            &NewFlow {
                name: Some("different".into()),
                ..req1.clone()
            },
        )
        .unwrap();
        assert!(matches!(store.replay(&conflict).unwrap(), Replay::Conflict));

        let mut req2 = req1.clone();
        req2.name = Some("second-flow".into());
        let flow2 = Flow::from_new(&req2, None).unwrap();
        store.create_flow(&flow2, None).unwrap();

        // Reload and verify order and step persistence.
        let loaded = store.flow(&flow1.id).unwrap().expect("flow1 exists");
        assert_eq!(loaded, flow1);
        assert!(store.flow("nonexistent").unwrap().is_none());

        let page1 = store.list_flows(None, 1).unwrap();
        assert_eq!(page1.len(), 1);
        assert_eq!(page1[0].id, flow2.id);
        let page2 = store.list_flows(Some(&flow2.id), 10).unwrap();
        assert_eq!(page2.len(), 1);
        assert_eq!(page2[0].id, flow1.id);

        // Update a step twice (potentially within the same millisecond) and update flow status.
        let mut step0 = loaded.steps[0].clone();
        step0.status = StepStatus::Running;
        step0.child_ref = Some(ChildRef::Conversion("conv-1".into()));
        step0.started_at_ms = Some(1000);
        store.update_flow_step(&flow1.id, &step0).unwrap();

        step0.status = StepStatus::Succeeded;
        step0.finished_at_ms = Some(2000);
        step0
            .outputs
            .insert("artifact_model_id".into(), json!("model-out-1"));
        step0.outputs.insert("sha256".into(), json!("a".repeat(64)));
        store.update_flow_step(&flow1.id, &step0).unwrap();

        store
            .update_flow_status(&flow1.id, FlowStatus::AwaitingApproval, None, None)
            .unwrap();

        let reloaded = store.flow(&flow1.id).unwrap().unwrap();
        assert_eq!(reloaded.status, FlowStatus::AwaitingApproval);
        assert_eq!(reloaded.steps[0], step0);
        assert_eq!(reloaded.steps[1].status, StepStatus::Pending);

        // Missing flow / step errors.
        assert!(store.update_flow_step("missing", &step0).is_err());
        let mut missing_step = step0.clone();
        missing_step.step_id = "missing".into();
        assert!(store.update_flow_step(&flow1.id, &missing_step).is_err());

        // Verify change-feed events emitted: created(flow1), created(flow2), updated x3.
        let crate::feed::Batch::Changes(changes) = store.feed_batch(start_cursor).unwrap() else {
            panic!("expected change batch");
        };
        let encoded: Vec<Value> = changes
            .iter()
            .map(|c| serde_json::to_value(c).unwrap())
            .collect();
        let summary: Vec<(&str, &str, &str)> = encoded
            .iter()
            .map(|v| {
                (
                    v["kind"].as_str().unwrap(),
                    v["entity_id"].as_str().unwrap(),
                    v["state"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            vec![
                ("flow.created", flow1.id.as_str(), "running"),
                ("flow.created", flow2.id.as_str(), "running"),
                ("flow.updated", flow1.id.as_str(), "running"),
                ("flow.updated", flow1.id.as_str(), "running"),
                ("flow.updated", flow1.id.as_str(), "awaiting_approval"),
            ]
        );
    }
}
