use super::{Fixture, Read, Value};
use serde_json::json;
use std::collections::BTreeSet;

const CONTRACT: &str = include_str!("../../../../api/openapi.json");

#[test]
fn discovery_serves_json_under_the_loopback_guard() {
    let mut app = Fixture::new();
    app.launch();
    let mut conn = app.open_request("GET", "/api/openapi.json", None, "");
    let mut response = String::new();
    conn.read_to_string(&mut response).unwrap();
    let (head, body) = response.split_once("\r\n\r\n").unwrap();
    assert_eq!(head.split_whitespace().nth(1), Some("200"), "{head}");
    let headers = head.to_ascii_lowercase();
    assert!(
        headers
            .lines()
            .any(|line| line == "content-type: application/json")
    );
    assert!(
        headers
            .lines()
            .any(|line| line == "cache-control: no-cache")
    );
    let tag = head
        .lines()
        .find_map(|line| line.strip_prefix("etag: "))
        .expect("a fixed document has an ETag");
    let (status, empty) = app.request(
        "GET",
        "/api/openapi.json",
        None,
        &format!("If-None-Match: {tag}\r\n"),
    );
    assert_eq!((status, empty.as_str()), (304, ""));
    assert_eq!(body, CONTRACT);
    let (status, _) = app.request(
        "GET",
        "/api/openapi.json",
        None,
        "Origin: http://foreign.invalid\r\n",
    );
    assert_eq!(status, 403);
}

#[test]
fn contract_covers_the_controller_operations_and_resolves_local_refs() {
    let contract: Value = serde_json::from_str(CONTRACT).unwrap();
    assert_eq!(contract["openapi"], "3.1.0");
    assert_eq!(
        contract["paths"]["/api/scratch/{id}/ablate_direction"]["post"]["responses"]["202"]["content"]
            ["application/json"]["schema"]["$ref"],
        "#/components/schemas/Job"
    );
    let schemas = &contract["components"]["schemas"];
    assert_eq!(
        schemas["AblationSearchRequest"]["oneOf"][1]["required"],
        json!(["targets", "source_layer"])
    );
    assert_eq!(
        schemas["TraceOptions"]["properties"]["hgn_projection"]["$ref"],
        "#/components/schemas/HgnTraceProjection"
    );
    assert_eq!(
        schemas["TraceOptions"]["properties"]["gguf_projection"]["$ref"],
        "#/components/schemas/GgufTraceProjection"
    );
    assert_eq!(schemas["ProjectionAlpha"]["maximum"], 4);
    assert_eq!(
        schemas["AblationSearchRequest"]["properties"]["alphas"]["items"]["$ref"],
        "#/components/schemas/ProjectionAlpha"
    );
    assert_eq!(
        schemas["HgnScreenResult"]["properties"]["configurations"]["maxItems"],
        32
    );
    assert_eq!(
        schemas["AblationSearchRequest"]["properties"]["registered"]["$ref"],
        "#/components/schemas/RegisteredContrast"
    );
    assert!(schemas["AblationSearchRequest"]["properties"]["marker"].is_object());
    assert!(schemas["AblationSearchRequest"]["properties"]["marker_tokens"].is_object());
    assert_eq!(
        schemas["BehaviorDirectionOptions"]["properties"]["registered"]["$ref"],
        "#/components/schemas/RegisteredContrast"
    );
    assert_eq!(
        schemas["BehaviorDirectionOptions"]["required"],
        json!(["model_sha256", "layers"])
    );
    assert_eq!(schemas["RegisteredContrast"]["required"], json!(["name"]));
    assert_eq!(schemas["RegisteredContrast"]["additionalProperties"], false);
    assert_eq!(
        schemas["DirectionV2Export"]["properties"]["version"]["const"],
        2
    );
    let operations = contract["paths"]
        .as_object()
        .unwrap()
        .iter()
        .flat_map(|(path, item)| {
            item.as_object()
                .unwrap()
                .iter()
                .map(move |(method, operation)| {
                    let id = operation["operationId"].as_str().unwrap();
                    assert!(operation["responses"].is_object(), "{id}");
                    (method.as_str(), path.as_str(), id)
                })
        })
        .collect::<BTreeSet<_>>();
    let served = served_routes();
    let documented: BTreeSet<_> = operations
        .iter()
        .map(|(method, path, _)| (method.to_string(), unnamed_parameters(path)))
        .collect();
    let missing: Vec<_> = served.difference(&documented).collect();
    let unserved: Vec<_> = documented.difference(&served).collect();
    assert!(
        missing.is_empty() && unserved.is_empty(),
        "served and not documented: {missing:?}; documented and not served: {unserved:?}"
    );
    for (route, schema) in [
        ("/api/interventions", "CreateIntervention"),
        ("/api/interventions/{id}/versions", "NewInterventionVersion"),
    ] {
        let request = &contract["paths"][route]["post"]["requestBody"]["content"]["application/json"]
            ["schema"];
        assert_eq!(request["$ref"], format!("#/components/schemas/{schema}"));
        assert_eq!(
            contract["components"]["schemas"][schema]["properties"]["direction_rules"]["$ref"],
            "#/components/schemas/DirectionInterventionRules"
        );
    }
    let check = &contract["paths"]["/api/scratch/{id}/checks"]["post"]["requestBody"]["content"]["application/json"]
        ["schema"];
    assert_eq!(check["required"], json!(["sha256"]));
    assert_eq!(
        check["properties"]["behavior_direction"]["$ref"],
        "#/components/schemas/BehaviorDirectionConfig"
    );
    let schemas = &contract["components"]["schemas"];
    assert_eq!(
        schemas["ScratchCheckBundle"]["properties"]["hgn_stored"]["$ref"],
        "#/components/schemas/HgnStoredChecksReport",
    );
    assert_eq!(
        schemas["Job"]["properties"]["kind"]["anyOf"][1]["enum"],
        json!([
            "scratch_gguf",
            "scratch_checks",
            "scratch_locate_edit",
            "scratch_hgn_ablation",
            "scratch_hgn_checks",
            "scratch_indexed_hf",
            "scratch_export_lora",
            "weight_spectra",
            "scratch_answer_check",
            "scratch_neuron_score",
            "search_ablation",
            "screen_ablation",
            "screen_hgn_ablation",
            "qwen4_ablation_screen",
            "heretic",
            "heretic_reproduce",
            "contrastive_lora",
            "imported_direction",
            "runtime",
            "weight_prepare"
        ])
    );
    assert_eq!(
        schemas["BehaviorDirectionJob"]["properties"]["input_ids"]["x-brewery-input-kinds"],
        json!([["gguf", "hgn", "hgn-v2", "hf"]])
    );
    assert!(schemas["BehaviorDirectionResult"]["properties"]["runtime_sha256"].is_object());
    let ids: BTreeSet<_> = operations.iter().map(|entry| entry.2).collect();
    assert_eq!(ids.len(), operations.len());
    walk_refs(&contract, &contract);
}

fn unnamed_parameters(path: &str) -> String {
    path.split('/')
        .map(|part| if part.starts_with('{') { "{}" } else { part })
        .collect::<Vec<_>>()
        .join("/")
}

fn sources(directory: &std::path::Path, found: &mut Vec<String>) {
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            sources(&path, found);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            found.push(std::fs::read_to_string(path).unwrap());
        }
    }
}

/// Each method and path that a `.route(` call of the controller serves. All
/// routers are nested under /api, apart from /mcp.
fn served_routes() -> BTreeSet<(String, String)> {
    let mut files = Vec::new();
    sources(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut files,
    );
    let mut routes = BTreeSet::new();
    for source in &files {
        let source = source
            .split("\n#[cfg(test)]\nmod tests")
            .next()
            .unwrap_or(source);
        // Another way to add a route would escape this list.
        for other in [".route_service(", ".nest_service("] {
            assert!(!source.contains(other), "list the routes of {other}");
        }
        assert_eq!(
            source.matches(".nest(").count(),
            source.matches(".nest(\"/api\",").count(),
            "list the routes of a new nest"
        );
        for call in source.split(".route(").skip(1) {
            let mut depth = 1;
            let end = call
                .find(|c| {
                    depth += i32::from(c == '(') - i32::from(c == ')');
                    depth == 0
                })
                .expect("a closed .route( call");
            let call = &call[..end];
            let (path, handlers) = call
                .trim_start()
                .strip_prefix('"')
                .and_then(|call| call.split_once('"'))
                .expect("a literal route path");
            let path = match path {
                "/mcp" => path.to_owned(),
                _ => format!("/api{}", unnamed_parameters(path)),
            };
            let before = routes.len();
            for (handler, methods) in [
                ("get", &["get"][..]),
                ("post", &["post"]),
                ("put", &["put"]),
                ("delete", &["delete"]),
                ("patch", &["patch"]),
                // /mcp answers each other method with 405.
                ("any", &["get", "post"]),
            ] {
                let used = handlers
                    .match_indices(&format!("{handler}("))
                    .any(|(at, _)| {
                        !handlers[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_')
                    });
                if used {
                    routes.extend(methods.iter().map(|m| (m.to_string(), path.clone())));
                }
            }
            assert!(routes.len() > before, "no method found for {path}");
        }
    }
    routes
}

fn walk_refs(document: &Value, node: &Value) {
    match node {
        Value::Object(object) => {
            if let Some(reference) = object.get("$ref") {
                let target = resolve(document, reference);
                assert!(target.is_object(), "invalid reference: {reference}");
            }
            for value in object.values() {
                walk_refs(document, value);
            }
        }
        Value::Array(values) => {
            for value in values {
                walk_refs(document, value);
            }
        }
        _ => {}
    }
}

fn resolve<'a>(document: &'a Value, reference: &Value) -> &'a Value {
    let pointer = reference
        .as_str()
        .and_then(|reference| reference.strip_prefix("#/components/"))
        .expect("references must use local components");
    document
        .pointer(&format!("/components/{pointer}"))
        .unwrap_or_else(|| panic!("unresolved component: {reference}"))
}

#[test]
fn every_live_job_kind_has_one_typed_create_variant() {
    let mut app = Fixture::new();
    app.launch();
    let snapshot = app.json("GET", "/api/state", None, 200);
    assert!(snapshot["event_cursor"].is_u64());
    let capabilities: BTreeSet<_> = snapshot["capabilities"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();

    let contract: Value = serde_json::from_str(CONTRACT).unwrap();
    let schemas = &contract["components"]["schemas"];
    let job_create = &contract["paths"]["/api/jobs"]["post"];
    let request = resolve(
        &contract,
        &job_create["requestBody"]["content"]["application/json"]["schema"]["$ref"],
    );
    let variants = request["oneOf"].as_array().unwrap();
    let mapping = request["discriminator"]["mapping"].as_object().unwrap();
    let mut documented: BTreeSet<_> = variants
        .iter()
        .map(|variant| {
            let schema = resolve(&contract, &variant["$ref"]);
            let properties = schema
                .get("properties")
                .or_else(|| {
                    schema["allOf"].as_array()?.iter().find_map(|rules| {
                        rules
                            .get("properties")
                            .filter(|props| props.get("kind").is_some())
                    })
                })
                .expect("job variant must declare its kind and options");
            let kind = properties["kind"]["const"].as_str().unwrap();
            assert_eq!(mapping[kind], variant["$ref"]);
            let options = &properties["options"];
            let options = options
                .get("$ref")
                .map_or(options, |reference| resolve(&contract, reference));
            assert_eq!(options["type"], "object");
            assert!(
                options["additionalProperties"] == false
                    || options["maxProperties"] == 0
                    || options["oneOf"]
                        .as_array()
                        .is_some_and(|variants| !variants.is_empty()
                            && variants.iter().all(|variant| {
                                let variant = variant
                                    .get("$ref")
                                    .map_or(variant, |r| resolve(&contract, r));
                                variant["additionalProperties"] == false
                            }))
                    || options["allOf"].is_array(),
                "{kind} options are not constrained"
            );
            kind
        })
        .collect();
    let kinds: BTreeSet<_> = schemas["JobKind"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .map(|kind| kind.as_str().unwrap())
        .collect();
    assert_eq!(documented.len(), variants.len());
    assert_eq!(documented.len(), mapping.len());
    // Publishing is a live worker capability, but its operator-only
    // submission is intentionally absent from createJob and MCP.
    let hf_publish = &contract["paths"]["/api/admin/hf-publish"]["post"];
    assert_eq!(hf_publish["security"], json!([{"HfOperatorBearer":[]}]));
    let publish_schema = resolve(
        &contract,
        &hf_publish["requestBody"]["content"]["application/json"]["schema"]["$ref"],
    );
    assert_eq!(publish_schema["additionalProperties"], false);
    assert!(documented.insert("publish_hf"));
    assert_eq!(capabilities, documented);
    assert_eq!(capabilities, kinds);
}

#[test]
fn ssh_editor_setup_is_published_as_a_revisioned_admin_action_and_readback() {
    let mut app = Fixture::new();
    app.launch();
    let contract: Value = serde_json::from_str(CONTRACT).unwrap();
    let operation = &contract["paths"]["/api/admin/actions"]["post"];
    let action = resolve(
        &contract,
        &operation["requestBody"]["content"]["application/json"]["schema"]["$ref"],
    )["oneOf"]
        .as_array()
        .unwrap()
        .iter()
        .map(|variant| resolve(&contract, &variant["$ref"]))
        .find(|variant| variant["properties"]["action"]["const"] == "setup_weight_editor")
        .expect("setup_weight_editor is not published");
    let state = app.json("GET", "/api/admin/state", None, 200);
    let hosts = state["hosts"].as_array().unwrap();
    let local = hosts.iter().find(|host| host["id"] == "alpha").unwrap();
    let ssh = hosts.iter().find(|host| host["id"] == "beta").unwrap();
    let request = serde_json::json!({
        "action":"setup_weight_editor", "worker":"beta", "revision":ssh["revision"],
        "model_directory":"/models/editor", "credential":"fixture"
    });
    assert_closed_fields(action, &request);
    assert!(local["weight_editor"].get("setup").is_none());
    let setup = &ssh["weight_editor"]["setup"];
    let host_policy = &contract["components"]["schemas"]["AdminHostPolicy"];
    let setup_schema = resolve(
        &contract,
        &host_policy["properties"]["weight_editor"]["properties"]["setup"]["$ref"],
    );
    assert_closed_fields(setup_schema, setup);
    assert_eq!(setup["status"], "needs_setup");
    assert_eq!(setup["credentials"], serde_json::json!([]));
    assert!(setup["model_directory"].is_null());
    assert!(setup["reason"].is_string());
    // This fixture has an SSH definition, but no configured provision credential.
    app.json("POST", "/api/admin/actions", Some(request.clone()), 409);
    let mut bad = request;
    bad["model_directory"] = serde_json::json!("/models/../outside");
    app.json("POST", "/api/admin/actions", Some(bad), 400);
}

fn assert_closed_fields(schema: &Value, value: &Value) {
    assert_eq!(schema["type"], "object");
    assert_eq!(schema["additionalProperties"], false);
    let required: BTreeSet<_> = schema["required"]
        .as_array()
        .unwrap()
        .iter()
        .map(|key| key.as_str().unwrap())
        .collect();
    let keys = |object: &Value| {
        object
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect::<BTreeSet<_>>()
    };
    let actual = keys(value);
    let declared = keys(&schema["properties"]);
    assert!(
        actual.is_subset(&declared),
        "unexpected fields not in schema: {actual:?} vs {declared:?}"
    );
    let actual_refs: BTreeSet<&str> = actual.iter().map(String::as_str).collect();
    assert!(
        required.is_subset(&actual_refs),
        "missing required fields: {required:?} vs {actual_refs:?}"
    );
}

#[test]
fn managed_gguf_layer_recipe_is_discoverable_and_round_trips() {
    use serde_json::json;

    let mut app = Fixture::new();
    std::fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{"alpha":{"local":true,"capabilities":{
            "gguf_output":true,"gguf_hf_output":true,"gguf_layer_recipe":true
        }}}})
        .to_string(),
    )
    .unwrap();
    app.launch();
    let contract: Value = serde_json::from_str(CONTRACT).unwrap();
    let discover = app.json("GET", "/api/state", None, 200);
    assert_eq!(
        discover["hosts"][0]["capabilities"]["gguf_layer_recipe"],
        true
    );
    assert!(discover["capabilities"].get("gguf_layer_recipe").is_none());
    let per_host = &contract["components"]["schemas"]["HostCapabilityMap"];
    assert!(
        per_host["propertyNames"]["anyOf"]
            .as_array()
            .unwrap()
            .iter()
            .any(|branch| branch["enum"]
                .as_array()
                .is_some_and(|names| names.contains(&json!("gguf_layer_recipe"))))
    );

    let create = &contract["paths"]["/api/conversions"]["post"]["requestBody"]["content"]["application/json"];
    let mut request = create["examples"]["ggufLayerRecipe"]["value"].clone();
    assert!(
        request.is_object(),
        "managed recipe sample is not published"
    );
    let request_schema = resolve(&contract, &create["schema"]["$ref"]);
    // The STRATA discriminator wraps the GGUF branch, so the managed layer
    // recipe now sits one level deeper: else -> gguf -> layer recipe.
    let recipe_options = resolve(
        &contract,
        &request_schema["else"]["then"]["then"]["properties"]["options"]["$ref"],
    );
    let mut required_recipe_options = recipe_options.clone();
    assert_eq!(
        required_recipe_options["properties"]
            .as_object_mut()
            .unwrap()
            .remove("ppl_max_ratio")
            .unwrap()["$ref"],
        "#/components/schemas/GgufPplMaxRatio"
    );
    assert_closed_fields(&required_recipe_options, &request["options"]);
    let recipe = resolve(
        &contract,
        &recipe_options["properties"]["layer_recipe"]["$ref"],
    );
    assert_closed_fields(recipe, &request["options"]["layer_recipe"]);
    let source = app.register("alpha", "hf", "/source/base");
    request["input_ids"] = json!([source]);
    let result = app.json("POST", "/api/conversions", Some(request.clone()), 201);
    assert_eq!(result["format"], "gguf");
    assert_eq!(result["host"], "alpha");
    assert_eq!(result["input_ids"], request["input_ids"]);
    assert_eq!(result["options"], request["options"]);
    let inspect = result["job_ids"]["inspect"].as_str().unwrap();
    let job = app.json("GET", &format!("/api/jobs/{inspect}"), None, 200);
    assert_eq!(job["kind"], "inspect");
    assert_eq!(job["options"], request["options"]);

    let mut mixed = request.clone();
    mixed["options"]["preset"] = json!("Q8_0");
    app.json("POST", "/api/conversions", Some(mixed), 400);
    request["host"] = json!("auto");
    app.json("POST", "/api/conversions", Some(request), 400);
}

#[test]
fn job_format_schema_covers_every_conversion_format() {
    let contract: Value = serde_json::from_str(CONTRACT).unwrap();
    let schemas = &contract["components"]["schemas"];
    let formats_of = |schema: &Value| -> BTreeSet<String> {
        schema["properties"]["format"]["enum"]
            .as_array()
            .map(|values| {
                values
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default()
    };
    let conversions = formats_of(&schemas["Conversion"]);
    let jobs = formats_of(&schemas["Job"]);
    // A child job of a STRATA conversion serializes format "strata" (the field
    // is skipped only for HGN), so the Job schema must allow every format a
    // Conversion can carry.
    for format in &conversions {
        assert!(
            jobs.contains(format),
            "Job.format must allow \"{format}\": a child job of such a conversion serializes it"
        );
    }
}
