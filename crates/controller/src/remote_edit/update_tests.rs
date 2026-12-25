use super::super::{Installer, Receipt};
use crate::{
    infra_hosts::update_tests::{dispatcher, occupy, script},
    store::{Store, StoreLock},
};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};
use uuid::Uuid;

const GENERATION: Uuid = Uuid::from_u128(7);

struct Fixture {
    dir: tempfile::TempDir,
    store: StoreLock,
    editors: Installer,
    dispatcher: PathBuf,
    receipt: Receipt,
    transport: Value,
}

/// A lane whose dispatch configuration names a folder that the operator placed
/// by hand, as a lane that was set up by an earlier release can.
fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("state");
    let store = Store::open(&data).unwrap();
    let mut editors = Installer::open(&data).unwrap();
    let release = format!(
        "/home/b/.local/share/model-brewery/editors/gpu/{GENERATION}/releases/{}",
        "b".repeat(64)
    );
    editors.helper = Some(script(
        &dir.path().join("editor-provision"),
        &format!(
            r#"import json, pathlib, sys
here = pathlib.Path(__file__).parent
(here / "request").write_text(sys.stdin.read())
if (here / "forced").exists():
    print(json.dumps({{"state": "failed", "error": "This SSH login cannot run the install program."}}))
else:
    print(json.dumps({{"state": "updated", "root": "{release}"}}))
"#
        ),
    ));
    editors.package = Some("b".repeat(64));
    let transport = json!({"alias":"gpu","config":null});
    let lane = data.join("remote-edit").join(GENERATION.to_string());
    fs::create_dir(&lane).unwrap();
    fs::write(
        lane.join("dispatch.json"),
        json!({"hosts":{"gpu":{
            "ssh":"gpu","ssh_config":lane.join("ssh"),
            "remote_worker":"/home/b/hand/brewery-worker",
            "remote_config":"/home/b/hand/worker.json"
        }}})
        .to_string(),
    )
    .unwrap();
    Fixture {
        store: StoreLock::new(store).unwrap(),
        dispatcher: dispatcher(dir.path()),
        receipt: Receipt {
            generation: GENERATION,
            directory: "/models".into(),
            binding: crate::settings::binding(&transport),
        },
        transport,
        editors,
        dir,
    }
}

impl Fixture {
    fn active(&self) -> String {
        let config: Value =
            serde_json::from_slice(&fs::read(self.editors.config_for(GENERATION)).unwrap())
                .unwrap();
        config["hosts"]["gpu"]["remote_worker"]
            .as_str()
            .unwrap()
            .into()
    }

    async fn update(&self) -> Result<crate::infra_hosts::UpdateReport, crate::web::ApiError> {
        self.editors
            .update(
                &self.store,
                &self.dispatcher,
                "gpu",
                &self.receipt,
                Some(&self.transport),
            )
            .await
    }

    async fn rollback(&self) -> Result<crate::infra_hosts::UpdateReport, crate::web::ApiError> {
        self.editors
            .rollback(
                &self.store,
                &self.dispatcher,
                "gpu",
                &self.receipt,
                Some(&self.transport),
            )
            .await
    }

    fn status(&self) -> crate::infra_hosts::UpdateStatus {
        self.editors
            .update_status("gpu", &self.receipt, Some(&self.transport))
    }
}

#[tokio::test]
async fn an_update_stays_in_the_generation_and_a_rollback_returns() {
    let fixture = fixture();
    let hand = "/home/b/hand/brewery-worker";
    let status = fixture.status();
    assert!(status.available && status.can_update && !status.rollback_available);

    fs::write(fixture.dir.path().join("broken"), "").unwrap();
    assert_eq!(fixture.update().await.err().unwrap().0.as_u16(), 502);
    assert_eq!(fixture.active(), hand);
    fs::remove_file(fixture.dir.path().join("broken")).unwrap();

    fs::write(fixture.dir.path().join("forced"), "").unwrap();
    let error = fixture.update().await.err().unwrap();
    assert!(
        error.1.contains("cannot run the install program"),
        "{}",
        error.1
    );
    fs::remove_file(fixture.dir.path().join("forced")).unwrap();

    fixture.update().await.map_err(|e| e.1).unwrap();
    assert!(
        fixture
            .active()
            .contains(&format!("{GENERATION}/releases/"))
    );
    let request: Value =
        serde_json::from_slice(&fs::read(fixture.dir.path().join("request")).unwrap()).unwrap();
    assert_eq!(request["generation"], GENERATION.to_string());
    assert_eq!(request["current"]["config"], "/home/b/hand/worker.json");
    let status = fixture.status();
    assert!(!status.available && status.rollback_available);

    fixture
        .editors
        .rollback(
            &fixture.store,
            &fixture.dispatcher,
            "gpu",
            &fixture.receipt,
            Some(&fixture.transport),
        )
        .await
        .map_err(|e| e.1)
        .unwrap();
    assert_eq!(fixture.active(), hand);
    assert!(fixture.status().available);
}

#[tokio::test]
async fn the_hand_placed_install_stays_reachable_over_later_updates() {
    let mut fixture = fixture();
    let hand = "/home/b/hand/brewery-worker";
    fixture.update().await.map_err(|e| e.1).unwrap();
    let first = fixture.active();
    fs::remove_file(fixture.dir.path().join("request")).unwrap();
    // The same package again has nothing to do.
    fixture.update().await.map_err(|e| e.1).unwrap();
    assert!(!fixture.dir.path().join("request").exists(), "no SSH");
    assert_eq!(fixture.active(), first);

    // A later release.
    let second = format!(
        "/home/b/.local/share/model-brewery/editors/gpu/{GENERATION}/releases/{}",
        "c".repeat(64)
    );
    fixture.editors.helper = Some(script(
        &fixture.dir.path().join("editor-provision-2"),
        &format!(
            r#"import json
print(json.dumps({{"state": "updated", "root": "{second}"}}))
"#
        ),
    ));
    fixture.editors.package = Some("c".repeat(64));
    fixture.update().await.map_err(|e| e.1).unwrap();
    // Back to the replaced install, then past it to the original.
    for expected in [first.as_str(), hand] {
        fixture.rollback().await.map_err(|e| e.1).unwrap();
        assert_eq!(fixture.active(), expected);
    }
    // The original is not the release, so the replaced install is kept.
    fixture.rollback().await.map_err(|e| e.1).unwrap();
    assert_eq!(fixture.active(), first);
}

#[tokio::test]
async fn an_update_is_refused_while_a_job_uses_the_host() {
    let fixture = fixture();
    occupy(&fixture.dir.path().join("state"), "gpu");
    let error = fixture.update().await.err().unwrap();
    assert_eq!(error.1, crate::infra_hosts::WORKER_BUSY);
    assert!(!fixture.dir.path().join("request").exists(), "no SSH");
}

#[test]
fn a_lane_with_the_fixed_command_of_its_login_cannot_update() {
    let fixture = fixture();
    fs::write(
        fixture.editors.config_for(GENERATION),
        r#"{"hosts":{"gpu":{"ssh":"gpu"}}}"#,
    )
    .unwrap();
    let status = fixture.status();
    assert!(!status.can_update);
    assert!(status.reason.unwrap().contains("cannot install"));
}
