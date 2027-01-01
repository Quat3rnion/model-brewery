use super::super::{Provision, Registry, Row, Target, transport};
use crate::store::{Store, StoreLock};
use serde_json::json;
use std::{
    fs,
    os::unix::fs::PermissionsExt as _,
    path::{Path, PathBuf},
};

pub(crate) const KEY: &str =
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAABAgMEBQYHCAkKCwwNDg8QERITFBUWFxgZGhscHR4f";
pub(crate) const FINGERPRINT: &str = "SHA256:ZkAslGjFiUHdGf/WUL8rQvkib4PTvQatUV0OUQSncCA";

pub(crate) fn script(path: &Path, body: &str) -> PathBuf {
    fs::write(path, format!("#!/usr/bin/python3\n{body}")).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    path.into()
}

/// A dispatcher that answers the two probe calls and records the candidate that
/// it got. `old` in the folder makes it an older worker.
pub(crate) fn dispatcher(dir: &Path) -> PathBuf {
    script(
        &dir.join("dispatch"),
        r#"import json, os, pathlib, sys
here = pathlib.Path(__file__).parent
config = json.loads(pathlib.Path(os.environ["BREWERY_DISPATCH_CONFIG"]).read_text())
with (here / "probed").open("a") as f:
    f.write(config["hosts"][sys.argv[2]]["remote_worker"] + " " + sys.argv[1] + "\n")
if (here / "broken").exists():
    sys.exit(1)
if sys.argv[1] == "protocol":
    print(json.dumps({"protocol": 2 if (here / "old").exists() else 10}))
else:
    print(json.dumps({"state": "missing"}))
"#,
    )
}

/// Add an active job on `host`.
pub(crate) fn occupy(data: &Path, host: &str) {
    rusqlite::Connection::open(data.join("controller.db"))
        .unwrap()
        .execute(
            "INSERT INTO jobs(id,state,body,envelope) VALUES('held','queued',?1,'{}')",
            [json!({"host":host}).to_string()],
        )
        .unwrap();
}

fn install(bundle: char) -> transport::Install {
    let pin = bundle.to_string().repeat(64);
    let root = format!("/home/b/.local/share/model-brewery/workers/reader/{pin}");
    transport::Install {
        bundle_id: pin,
        worker: format!("{root}/brewery-worker"),
        config: format!("{root}/worker.json"),
    }
}

struct Fixture {
    dir: tempfile::TempDir,
    store: StoreLock,
    ssh: Registry,
    dispatcher: PathBuf,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("state");
    let store = Store::open(&data).unwrap();
    let mut ssh = Registry::open(&data, None).unwrap();
    let identity = dir.path().join("identity");
    assert!(
        std::process::Command::new("/usr/bin/ssh-keygen")
            .args(["-q", "-t", "ed25519", "-N", "", "-f"])
            .arg(&identity)
            .status()
            .unwrap()
            .success()
    );
    let helper = script(
        &dir.path().join("provision"),
        &format!(
            r#"import json, pathlib, sys
here = pathlib.Path(__file__).parent
request = json.load(sys.stdin)
(here / "request").write_text(json.dumps(request))
root = "/home/b/.local/share/model-brewery/workers/reader/" + "b" * 64
print(json.dumps({{"state": "updated", "host_key": "{KEY}", "bundle_id": "b" * 64,
                  "worker": root + "/brewery-worker", "config": root + "/worker.json"}}))
"#
        ),
    );
    ssh.helper = Some(transport::Helper(helper));
    ssh.bundle = Some("b".repeat(64));
    let row = Row {
        id: "reader".into(),
        name: "Reader".into(),
        target: Target {
            host: "reader.invalid".into(),
            user: "brewery".into(),
            port: 22,
            fingerprint: FINGERPRINT.into(),
        },
        identity_file: Some(identity.to_str().unwrap().into()),
        checked_identity: Some(identity.to_str().unwrap().into()),
        revision: 4,
        previous: None,
        bound: None,
        provision: Provision::Installed {
            key: KEY.into(),
            install: install('a'),
        },
    };
    {
        let mut state = ssh.state.lock().unwrap();
        let mut next = state.clone();
        next.rows.insert("reader".into(), row);
        ssh.commit(&mut state, next).unwrap();
    }
    let dispatcher = dispatcher(dir.path());
    Fixture {
        store: StoreLock::new(store).unwrap(),
        dir,
        ssh,
        dispatcher,
    }
}

impl Fixture {
    fn active(&self) -> String {
        let config: serde_json::Value = serde_json::from_slice(
            &fs::read(self.dir.path().join("state/ssh-hosts/dispatch.json")).unwrap(),
        )
        .unwrap();
        config["hosts"]["reader"]["remote_worker"]
            .as_str()
            .unwrap()
            .into()
    }

    fn binding(&self) -> Option<String> {
        self.ssh.defined_hosts().unwrap()[0]
            .provision_binding
            .clone()
    }

    async fn update(&self) -> Result<super::UpdateReport, crate::web::ApiError> {
        self.ssh
            .update(&self.store, &self.dispatcher, "reader")
            .await
    }
}

#[tokio::test]
async fn an_update_switches_after_the_probe_and_a_rollback_returns() {
    let fixture = fixture();
    let binding = fixture.binding();
    let status = fixture.ssh.update_status("reader");
    assert!(status.available && status.can_update && !status.rollback_available);

    // A candidate that does not answer, or that is too old, is never active.
    for fault in ["broken", "old"] {
        fs::write(fixture.dir.path().join(fault), "").unwrap();
        assert_eq!(fixture.update().await.err().unwrap().0.as_u16(), 502);
        assert_eq!(fixture.active(), install('a').worker);
        fs::remove_file(fixture.dir.path().join(fault)).unwrap();
    }

    fixture.update().await.map_err(|e| e.1).unwrap();
    assert_eq!(fixture.active(), install('b').worker);
    let request = fs::read_to_string(fixture.dir.path().join("request")).unwrap();
    assert!(request.contains(&install('a').config), "{request}");
    assert_eq!(fixture.binding(), binding, "saved profiles stay bound");
    let status = fixture.ssh.update_status("reader");
    assert!(!status.available && status.rollback_available);

    // The switch is durable.
    let reopened = Registry::open(&fixture.dir.path().join("state"), None).unwrap();
    assert_eq!(
        reopened.defined_hosts().unwrap()[0].provision_binding,
        binding
    );
    assert_eq!(fixture.active(), install('b').worker);

    fixture
        .ssh
        .rollback(&fixture.store, &fixture.dispatcher, "reader")
        .await
        .map_err(|e| e.1)
        .unwrap();
    assert_eq!(fixture.active(), install('a').worker);
    assert!(fixture.ssh.update_status("reader").available);
    assert_eq!(fixture.binding(), binding);
}

#[tokio::test]
async fn an_update_is_refused_while_a_job_uses_the_worker() {
    let fixture = fixture();
    occupy(&fixture.dir.path().join("state"), "reader");
    let error = fixture.update().await.err().unwrap();
    assert_eq!(error.0.as_u16(), 409);
    assert_eq!(error.1, super::WORKER_BUSY);
    assert!(!fixture.dir.path().join("request").exists(), "no SSH");
    assert_eq!(fixture.active(), install('a').worker);
}
