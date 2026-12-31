use crate::{
    conversion::{Conversion, NewConversion},
    domain::{
        Host, Model, NewModel, Reason, SIMPLE_WORKFLOWS, manual_registration_blocker,
        standard_job_host_blocker,
    },
    gguf::Format,
    profiles::Profile,
};
use serde::Serialize;
use serde_json::{Map, Value};
use sha2::{Digest as _, Sha256};
use std::{
    collections::BTreeMap,
    io,
    sync::{Arc, RwLock},
};

#[derive(Serialize)]
pub struct Entry {
    eligible: bool,
    reasons: Vec<Reason>,
}

impl Entry {
    pub fn new(reasons: Vec<Reason>) -> Self {
        Self {
            eligible: reasons.is_empty(),
            reasons,
        }
    }

    fn any<'a>(entries: impl Iterator<Item = &'a Entry>) -> Self {
        let mut reasons = Vec::new();
        for entry in entries {
            if entry.eligible {
                return Self::new(Vec::new());
            }
            for reason in &entry.reasons {
                if !reasons.contains(reason) {
                    reasons.push(reason.clone());
                }
            }
        }
        if reasons.is_empty() {
            reasons.push(Reason::link(
                "Add a worker in Settings > Infrastructure.",
                "#/settings/infrastructure",
            ));
        }
        Self::new(reasons)
    }
}

#[derive(Serialize)]
pub struct Snapshot {
    global: BTreeMap<&'static str, Entry>,
    hosts: BTreeMap<String, HostWorkflows>,
}

#[derive(Default)]
pub struct Cache(RwLock<Option<([u8; 32], Arc<Snapshot>)>>);

impl Cache {
    pub fn get(&self, hosts: &[Host]) -> Arc<Snapshot> {
        let fingerprint = hosts_fingerprint(hosts);
        if let Some((cached, snapshot)) = self.0.read().expect("eligibility cache lock").as_ref()
            && *cached == fingerprint
        {
            return Arc::clone(snapshot);
        }
        let computed = Arc::new(snapshot(hosts));
        *self.0.write().expect("eligibility cache lock") =
            Some((fingerprint, Arc::clone(&computed)));
        computed
    }
}

struct Sha256Writer(Sha256);

impl io::Write for Sha256Writer {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn hosts_fingerprint(hosts: &[Host]) -> [u8; 32] {
    let mut writer = Sha256Writer(Sha256::new());
    serde_json::to_writer(&mut writer, hosts).expect("Host serialization is infallible");
    writer.0.finalize().into()
}

#[derive(Serialize)]
struct HostWorkflows {
    #[serde(flatten)]
    entries: BTreeMap<&'static str, Entry>,
    gguf_output_by_kind: BTreeMap<&'static str, Entry>,
    gguf_rocmfpx_by_kind: BTreeMap<&'static str, Entry>,
}

const CONVERSION_WORKFLOWS: &[&str] = &[
    "managed_conversion",
    "component_conversion",
    "custom_profile_conversion",
    "pool_conversion",
    "pool_component_conversion",
    "pool_custom_profile_conversion",
    "gguf_output",
    "register_manual",
];

pub fn snapshot(hosts: &[Host]) -> Snapshot {
    let by_host: BTreeMap<_, _> = hosts
        .iter()
        .map(|host| {
            let mut entries: BTreeMap<_, _> = SIMPLE_WORKFLOWS
                .iter()
                .map(|&kind| {
                    (
                        kind,
                        Entry::new(standard_job_host_blocker(host, kind).into_iter().collect()),
                    )
                })
                .collect();
            entries.insert(
                "register_manual",
                Entry::new(
                    manual_registration_blocker(&host.id, "gguf")
                        .into_iter()
                        .collect(),
                ),
            );
            for (name, pooled, components, custom) in [
                ("managed_conversion", false, false, false),
                ("component_conversion", false, true, false),
                ("custom_profile_conversion", false, false, true),
                ("pool_conversion", true, false, false),
                ("pool_component_conversion", true, true, false),
                ("pool_custom_profile_conversion", true, false, true),
            ] {
                let profile = if custom {
                    Profile::eligibility_example()
                } else {
                    None
                };
                if custom && profile.is_none() {
                    entries.insert(
                        name,
                        Entry::new(vec![Reason::link(
                            "Check the custom profile catalog.",
                            "#/profiles",
                        )]),
                    );
                    continue;
                }
                entries.insert(
                    name,
                    conversion(
                        host,
                        hosts,
                        Format::Hgn,
                        "hf",
                        components,
                        pooled,
                        profile,
                        None,
                    ),
                );
            }
            let gguf = |preset| {
                ["gguf", "hf", "safetensors"]
                    .into_iter()
                    .map(|kind| {
                        (
                            kind,
                            conversion(
                                host,
                                hosts,
                                Format::Gguf,
                                kind,
                                kind == "safetensors",
                                false,
                                None,
                                preset,
                            ),
                        )
                    })
                    .collect::<BTreeMap<_, _>>()
            };
            let gguf_output_by_kind = gguf(None);
            let gguf_rocmfpx_by_kind = gguf(Some("Q8_0_ROCMFPX"));
            entries.insert("gguf_output", Entry::any(gguf_output_by_kind.values()));
            (
                host.id.clone(),
                HostWorkflows {
                    entries,
                    gguf_output_by_kind,
                    gguf_rocmfpx_by_kind,
                },
            )
        })
        .collect();
    let global = SIMPLE_WORKFLOWS
        .iter()
        .chain(CONVERSION_WORKFLOWS)
        .map(|&kind| {
            (
                kind,
                Entry::any(by_host.values().map(|entry| &entry.entries[kind])),
            )
        })
        .collect();
    Snapshot {
        global,
        hosts: by_host,
    }
}

// Run the actual admission rules for representative, well-formed inputs.
// Eligibility is independent of saved model inventory and does not queue work.
// It does not replace validation of the model IDs or options on submission.
#[allow(clippy::too_many_arguments)]
fn conversion(
    host: &Host,
    hosts: &[Host],
    format: Format,
    kind: &str,
    components: bool,
    pooled: bool,
    profile: Option<&Profile>,
    preset: Option<&str>,
) -> Entry {
    let model = |kind: &str| -> Model {
        NewModel {
            name: Some(kind.into()),
            host: host.id.clone(),
            path: format!("/eligibility/{kind}"),
            kind: kind.into(),
        }
        .validate()
        .expect("eligibility example model")
    };
    let mut inputs = vec![model(kind)];
    let mut options = Map::new();
    if components {
        inputs.push(model("assets"));
        if format.is_hgn() {
            options.insert("assets".into(), Value::from(1));
        }
    }
    if let Some(preset) = preset {
        options.insert("preset".into(), preset.into());
    }
    let request = NewConversion {
        format,
        host: Some(if pooled {
            "auto".into()
        } else {
            host.id.clone()
        }),
        input_ids: inputs.iter().map(|input| input.id.clone()).collect(),
        options,
        decode_backend: None,
        profile_revision: profile.map(|p| p.revision().into()),
    };
    match Conversion::prepare(request, inputs, profile) {
        Ok((_, job, envelope, _)) => Entry::new(Conversion::host_blockers(
            host, &job, &envelope, None, hosts,
        )),
        Err(message) => Entry::new(vec![Reason::link(&message, "#/convert")]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn cache_reuses_snapshot_for_same_hosts_and_refreshes_on_change() {
        let cache = Cache::default();
        let mut hosts = vec![Host::from_config("alpha", &json!({"local": true})).unwrap()];
        let first = cache.get(&hosts);
        let second = cache.get(&hosts);
        assert!(Arc::ptr_eq(&first, &second));
        assert!(first.hosts["alpha"].entries["transfer"].eligible);

        hosts[0].scheduling_paused = true;
        let third = cache.get(&hosts);
        assert!(!Arc::ptr_eq(&first, &third));
        assert!(!third.hosts["alpha"].entries["transfer"].eligible);
    }
}
