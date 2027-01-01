use super::*;
use std::fs;

fn baseline() -> Baseline {
    Baseline {
        root: "/srv/state".into(),
        source_roots: vec!["/srv/models".into()],
        disk_reserve_bytes: 1 << 30,
        engine_deadline_secs: 100,
        engine_stall_secs: 50,
        engine_log_cap_bytes: 8192,
        engine_env: BTreeMap::from([
            ("BREWERY_WEIGHT_PACKED".into(), "1".into()),
            ("BREWERY_GGUF_PERPLEXITY".into(), "/opt/old".into()),
            ("BREWERY_GGUF_PERPLEXITY_SHA256".into(), "a".repeat(64)),
        ]),
        fields: BTreeMap::from([(ToolId::Admission, "/opt/queue".into())]),
        ..Baseline::default()
    }
}

fn choice(path: &str) -> ToolChoice {
    ToolChoice {
        path: path.into(),
        sha256: None,
    }
}

#[test]
fn empty_overrides_change_nothing() {
    let (out, effective) = apply(&baseline(), &Overrides::default()).unwrap();
    assert_eq!(out, baseline());
    assert!(
        effective
            .values
            .values()
            .all(|v| v.source == Source::Baseline)
    );
    assert_eq!(effective.values["formats.packed"].value, json!(true));
    assert_eq!(effective.values["cpu_threads"].value, json!(4));
    assert_eq!(effective.protocol, crate::PROTOCOL);
}

#[test]
fn overrides_replace_values_formats_folders_and_tools() {
    let overrides = Overrides {
        formats: Some(Formats {
            packed: Some(false),
            safetensors: Some(true),
            ..Formats::default()
        }),
        cpu_threads: Some(12),
        concurrency: Some(2),
        verify_bytes: Some(1024),
        engine_stall_secs: Some(60),
        directories: Some(vec!["/srv/other".into()]),
        tools: Some(BTreeMap::from([
            (ToolId::GgufPerplexity, choice("/opt/new")),
            (ToolId::Admission, choice("/opt/queue2")),
        ])),
        ..Overrides::default()
    };
    let (out, effective) = apply(&baseline(), &overrides).unwrap();
    assert_eq!(out.engine_env["BREWERY_WEIGHT_PACKED"], "0");
    assert_eq!(out.engine_env["BREWERY_WEIGHT_SAFETENSORS"], "1");
    assert_eq!(out.engine_env["BREWERY_CPU_THREADS"], "12");
    assert_eq!(
        out.engine_env["BREWERY_WEIGHT_SAFETENSORS_VERIFY_BYTES"],
        "1024"
    );
    assert_eq!((out.concurrency, out.engine_stall_secs), (Some(2), 60));
    assert_eq!(out.source_roots, [PathBuf::from("/srv/other")]);
    assert_eq!(out.engine_env["BREWERY_GGUF_PERPLEXITY"], "/opt/new");
    // A new path without a new digest keeps the old pin.
    assert_eq!(
        out.engine_env["BREWERY_GGUF_PERPLEXITY_SHA256"],
        "a".repeat(64)
    );
    assert_eq!(out.fields[&ToolId::Admission], PathBuf::from("/opt/queue2"));
    assert!(!effective.tools[&ToolId::GgufPerplexity].ok);
    assert_eq!(effective.values["concurrency"].source, Source::Override);
}

#[test]
fn installation_bounds_clamp_and_fixed_ranges_reject() {
    let mut base = baseline();
    base.resource_bounds = Some(resources::Bounds::standard(true));
    let overrides = Overrides {
        cpu_threads: Some(32),
        ..Overrides::default()
    };
    let (out, effective) = apply(&base, &overrides).unwrap();
    assert_eq!(out.engine_env["BREWERY_CPU_THREADS"], "4");
    assert_eq!(effective.values["cpu_threads"].source, Source::Clamped);
    assert_eq!(effective.bounds["cpu_threads"].max, 4);

    for (overrides, field) in [
        (
            Overrides {
                verify_bytes: Some(MAX_VERIFY_BYTES + 1),
                ..Overrides::default()
            },
            "verify_bytes",
        ),
        (
            Overrides {
                directories: Some(vec!["relative".into()]),
                ..Overrides::default()
            },
            "directories",
        ),
        (
            Overrides {
                directories: Some(vec!["/srv".into()]),
                ..Overrides::default()
            },
            "directories",
        ),
        (
            Overrides {
                tools: Some(BTreeMap::from([(ToolId::Hfr, choice("/opt/hfr"))])),
                ..Overrides::default()
            },
            "tools.hfr",
        ),
    ] {
        let error = apply(&base, &overrides).unwrap_err();
        assert_eq!(error.downcast::<Invalid>().unwrap().field, field);
    }
}

#[test]
fn digest_is_canonical_and_covers_every_field() {
    let settings = Settings::new(Lane::Editor, 3, "binding", Overrides::default(), None).unwrap();
    assert_eq!(
        settings.digest,
        format!(
            "{:x}",
            Sha256::digest(
                br#"{"binding":"binding","lane":"editor","overrides":{},"revision":3,"schema":1}"#
            )
        )
    );
    let mut changed = settings.clone();
    changed.revision = 4;
    assert!(changed.verify().is_err());
    let mut value = serde_json::to_value(&settings).unwrap();
    value["extra"] = json!(1);
    assert!(serde_json::from_value::<Settings>(value).is_err());
}

/// Every `BREWERY_*` name in the code that runs on a worker is either a setting
/// or in [`NOT_EDITABLE`].
#[test]
fn every_brewery_key_is_listed() {
    let mut listed: BTreeSet<&str> = NOT_EDITABLE.iter().map(|(name, _)| *name).collect();
    listed.extend([CPU_THREADS_KEY, crate::weight_source::VERIFY_BYTES]);
    listed.extend(Formats::default().entries().map(|(_, key, _)| key));
    for id in ToolId::ALL {
        if let ToolTarget::Env { key, sha } = id.target() {
            listed.insert(key);
            listed.extend(sha);
        }
    }
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut pending: Vec<PathBuf> = [
        "worker",
        "engine",
        "eval",
        "hash-pool",
        "halogen-proof",
        "trace-parity",
    ]
    .iter()
    .map(|name| crates.join(name).join("src"))
    .collect();
    let mut missing = BTreeSet::new();
    while let Some(path) = pending.pop() {
        if path.is_dir() {
            pending.extend(fs::read_dir(&path).unwrap().map(|e| e.unwrap().path()));
            continue;
        }
        if path.extension().is_none_or(|e| e != "rs") {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap();
        for (start, _) in text.match_indices("BREWERY_") {
            let name: String = text[start..]
                .chars()
                .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_')
                .collect();
            let prefixed = listed
                .iter()
                .filter_map(|n| n.strip_suffix('*'))
                .any(|prefix| name.starts_with(prefix));
            if name != "BREWERY_"
                && !name.starts_with("BREWERY_TEST_")
                && !prefixed
                && !listed.contains(name.as_str())
            {
                missing.insert(name);
            }
        }
    }
    assert!(
        missing.is_empty(),
        "add to ToolId or NOT_EDITABLE: {missing:?}"
    );
}

#[test]
fn every_configuration_field_is_listed() {
    let source = include_str!("worker.rs");
    let body = source
        .split_once("\nstruct Config {")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    let editable = [
        "source_roots",
        "disk_reserve_bytes",
        "engine_deadline_secs",
        "engine_stall_secs",
        "engine_log_cap_bytes",
        "admission",
        "hf_gguf_build_queue",
        "exl3_gpu_queue",
    ];
    for field in body
        .lines()
        .filter_map(|line| line.strip_prefix("    ")?.split_once(':'))
        .map(|(name, _)| name)
    {
        assert!(
            editable.contains(&field) || NOT_EDITABLE.iter().any(|(name, _)| *name == field),
            "worker.json field {field} is in neither list"
        );
    }
}

#[test]
fn live_daemon_settings_defaults_bounds_and_readonly_entries() {
    let (_out, effective) = apply(&baseline(), &Overrides::default()).unwrap();
    assert_eq!(effective.values["live_lease_ttl_secs"].value, json!(60));
    assert_eq!(
        effective.values["live_max_edit_bytes"].value,
        json!(67_108_864)
    );
    assert_eq!(
        effective.values["live_random_controls_default"].value,
        json!(10)
    );
    assert_eq!(effective.values["live_drain_timeout_secs"].value, json!(15));
    assert_eq!(
        effective.values["live_isolated_enabled"].value,
        json!(false)
    );

    for overrides in [
        Overrides {
            live_lease_ttl_secs: Some(15),
            live_max_edit_bytes: Some(4096),
            live_random_controls_default: Some(3),
            live_drain_timeout_secs: Some(1),
            live_isolated_enabled: Some(true),
            ..Overrides::default()
        },
        Overrides {
            live_lease_ttl_secs: Some(600),
            live_max_edit_bytes: Some(268_435_456),
            live_random_controls_default: Some(20),
            live_drain_timeout_secs: Some(120),
            live_isolated_enabled: Some(false),
            ..Overrides::default()
        },
    ] {
        let (out, applied) = apply(&baseline(), &overrides).unwrap();
        assert_eq!(
            out.engine_env["BREWERY_LIVE_LEASE_TTL_SECS"],
            overrides.live_lease_ttl_secs.unwrap().to_string()
        );
        assert_eq!(
            out.engine_env["BREWERY_LIVE_MAX_EDIT_BYTES"],
            overrides.live_max_edit_bytes.unwrap().to_string()
        );
        assert_eq!(
            out.engine_env["BREWERY_LIVE_RANDOM_CONTROLS_DEFAULT"],
            overrides.live_random_controls_default.unwrap().to_string()
        );
        assert_eq!(
            out.engine_env["BREWERY_LIVE_DRAIN_TIMEOUT_SECS"],
            overrides.live_drain_timeout_secs.unwrap().to_string()
        );
        assert_eq!(
            out.engine_env["BREWERY_LIVE_ISOLATED_ENABLED"],
            if overrides.live_isolated_enabled.unwrap() {
                "1"
            } else {
                "0"
            }
        );
        assert_eq!(
            applied.values["live_isolated_enabled"].source,
            Source::Override
        );
    }

    for (overrides, field) in [
        (
            Overrides {
                live_lease_ttl_secs: Some(5),
                ..Overrides::default()
            },
            "live_lease_ttl_secs",
        ),
        (
            Overrides {
                live_lease_ttl_secs: Some(601),
                ..Overrides::default()
            },
            "live_lease_ttl_secs",
        ),
        (
            Overrides {
                live_max_edit_bytes: Some(4095),
                ..Overrides::default()
            },
            "live_max_edit_bytes",
        ),
        (
            Overrides {
                live_max_edit_bytes: Some(268_435_457),
                ..Overrides::default()
            },
            "live_max_edit_bytes",
        ),
        (
            Overrides {
                live_random_controls_default: Some(2),
                ..Overrides::default()
            },
            "live_random_controls_default",
        ),
        (
            Overrides {
                live_random_controls_default: Some(21),
                ..Overrides::default()
            },
            "live_random_controls_default",
        ),
        (
            Overrides {
                live_drain_timeout_secs: Some(0),
                ..Overrides::default()
            },
            "live_drain_timeout_secs",
        ),
        (
            Overrides {
                live_drain_timeout_secs: Some(121),
                ..Overrides::default()
            },
            "live_drain_timeout_secs",
        ),
    ] {
        let error = apply(&baseline(), &overrides).unwrap_err();
        assert_eq!(error.downcast::<Invalid>().unwrap().field, field);
    }

    for (key, expected_reason) in [
        ("BREWERY_HALOGEN_IMAGE_ID", "mandated runtime pin"),
        ("BREWERY_LIVE_DAEMON_SOCKET", "host-provisioned transport"),
        ("BREWERY_LIVE_DAEMON_TOKEN_PATH", "credential path"),
        ("BREWERY_LIVE_PROBE_IMAGE_ID", "mandated runtime pin"),
        (
            "BREWERY_LIVE_ALLOWED_CONTAINER_PREFIX",
            "host operator policy",
        ),
    ] {
        let entry = NOT_EDITABLE
            .iter()
            .find(|(name, _)| *name == key)
            .unwrap_or_else(|| panic!("missing NOT_EDITABLE entry for {key}"));
        assert_eq!(entry.1, expected_reason);
    }
}
