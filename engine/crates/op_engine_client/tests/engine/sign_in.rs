//! The sign-in at the engine's door: what each call carries, what is refused at start, and that the
//! secret is in no `Debug` output and no error.

use std::fs;
use std::net::SocketAddr;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use op_config::{Env, EnvError};
use op_engine_client::{EngineClient, EnginePlan, EngineSettings, MODEL, SignIn};
use tempfile::TempDir;
use tonic::service::Interceptor;
use tonic::{Request, Status};

use crate::answers::{case_named, plan_of, response_of};
use crate::support::{Entries, Fake, Reply, Stub, serve_fake};

const PHOTO: &[u8] = b"photo";
const SECRET: &str = "5ec2e7-0123456789abcdef0123456789abcdef";
const FILE: &str = "OP_FRAME_ENGINE_CLIENT_SECRET_FILE";
const NAME: &str = "OP_FRAME_ENGINE_CLIENT";
const CLASS: &str = "OP_FRAME_ENGINE_QUEUE_CLASS";

fn settings_of(addr: SocketAddr, pairs: &[(&str, &str)]) -> Result<EngineSettings, EnvError> {
    let url = addr.to_string();
    let mut all = vec![("OP_FRAME_ENGINE_URL", url.as_str())];
    all.extend_from_slice(pairs);
    let mut settings = EngineSettings::from_env(&Env::from_pairs(all), 1, 4)?;
    settings.deadline = Duration::from_secs(2);
    Ok(settings)
}

/// Settings that read no address: for what is decided before any call.
fn read(pairs: &[(&str, &str)]) -> Result<EngineSettings, EnvError> {
    settings_of("127.0.0.1:9".parse().unwrap(), pairs)
}

fn secret_file(dir: &TempDir, text: &str) -> PathBuf {
    let path = dir.path().join("secret");
    fs::write(&path, text).unwrap();
    path
}

fn text(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn signed(secret: &str, client: &str, class: &str) -> Entries {
    [
        Some(format!("Bearer {secret}")),
        Some(client.to_owned()),
        Some(class.to_owned()),
    ]
}

async fn engine() -> (Arc<Fake>, EnginePlan, SocketAddr) {
    let case = case_named("frame_only");
    let fake = Arc::new(Fake::default());
    fake.answering(response_of(&case));
    fake.ready.lock().unwrap().insert(MODEL.to_owned(), true);
    let addr = serve_fake(Arc::clone(&fake)).await;
    (fake, plan_of(&case), addr)
}

#[tokio::test]
async fn every_call_carries_the_three_sign_in_entries() {
    let dir = TempDir::new().unwrap();
    let file = secret_file(&dir, &format!("{SECRET}\n"));
    let (fake, plan, addr) = engine().await;
    let defaults = settings_of(addr, &[(FILE, text(&file))]).unwrap();
    let client = EngineClient::new(&defaults, None).unwrap();
    assert!(client.process(PHOTO, &plan, None).await.unwrap().ok());
    assert!(client.probe_ready(MODEL).await.ready());
    let named = settings_of(
        addr,
        &[
            (FILE, text(&file)),
            (NAME, "other-app"),
            (CLASS, " Interactive "),
        ],
    )
    .unwrap();
    let client = EngineClient::new(&named, None).unwrap();
    assert!(client.process(PHOTO, &plan, None).await.unwrap().ok());
    let ours = signed(SECRET, "openprocessor", "bulk");
    assert_eq!(
        *fake.sign_ins.lock().unwrap(),
        [
            ours.clone(),
            ours,
            signed(SECRET, "other-app", "interactive")
        ]
    );
}

#[tokio::test]
async fn with_no_secret_file_no_sign_in_entry_is_sent() {
    let (fake, plan, addr) = engine().await;
    let settings =
        settings_of(addr, &[(NAME, "other-app"), (CLASS, "live"), (FILE, "  ")]).unwrap();
    assert_eq!(settings.credentials, None);
    let client = EngineClient::new(&settings, None).unwrap();
    assert!(client.process(PHOTO, &plan, None).await.unwrap().ok());
    assert_eq!(*fake.sign_ins.lock().unwrap(), [[None, None, None]]);
}

#[tokio::test]
async fn a_mounted_secret_link_of_mode_0440_is_read_and_read_again_when_it_is_rotated() {
    let dir = TempDir::new().unwrap();
    let root = dir.path();
    // the layout of a mounted secret: the file's path leads through a link that is swapped
    for (version, secret) in [("..v1", "first-secret"), ("..v2", "other-secret")] {
        fs::create_dir(root.join(version)).unwrap();
        let file = root.join(version).join("secret");
        fs::write(&file, secret).unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o440)).unwrap();
    }
    symlink("..v1", root.join("..data")).unwrap();
    symlink("..data/secret", root.join("secret")).unwrap();
    let (fake, plan, addr) = engine().await;
    let settings = settings_of(addr, &[(FILE, text(&root.join("secret")))]).unwrap();
    let client = EngineClient::new(&settings, None).unwrap();
    client.process(PHOTO, &plan, None).await.unwrap();
    symlink("..v2", root.join("..data_new")).unwrap();
    fs::rename(root.join("..data_new"), root.join("..data")).unwrap();
    client.process(PHOTO, &plan, None).await.unwrap();
    assert_eq!(
        *fake.sign_ins.lock().unwrap(),
        [
            signed("first-secret", "openprocessor", "bulk"),
            signed("other-secret", "openprocessor", "bulk")
        ]
    );
}

#[tokio::test]
async fn a_secret_file_that_is_gone_later_stops_the_call_before_it_is_sent() {
    let dir = TempDir::new().unwrap();
    let file = secret_file(&dir, SECRET);
    let (fake, plan, addr) = engine().await;
    let settings = settings_of(addr, &[(FILE, text(&file))]).unwrap();
    let client = EngineClient::new(&settings, None).unwrap();
    fs::remove_file(&file).unwrap();
    let error = client.process(PHOTO, &plan, None).await.unwrap_err();
    assert_eq!(
        (error.code_name(), error.attempts()),
        ("UNAUTHENTICATED", 1)
    );
    assert!(error.to_string().contains(text(&file)), "{error}");
    assert_eq!(fake.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn a_secret_file_that_cannot_be_used_stops_the_settings_and_is_never_quoted() {
    let dir = TempDir::new().unwrap();
    let missing = dir.path().join("absent");
    let refusal = read(&[(FILE, text(&missing))]).unwrap_err().to_string();
    assert!(refusal.contains(FILE), "{refusal}");
    assert!(refusal.contains(text(&missing)), "{refusal}");
    for unusable in [
        String::new(),
        " \n".to_owned(),
        format!("{SECRET}\nsecond line"),
        format!("{SECRET}\u{e9}"),
    ] {
        let file = secret_file(&dir, &unusable);
        let refusal = read(&[(FILE, text(&file))]).unwrap_err();
        for shown in [refusal.to_string(), format!("{refusal:?}")] {
            assert!(shown.contains(FILE), "{unusable:?}: {shown}");
            assert!(!shown.contains(SECRET), "{shown}");
        }
    }
    let file = secret_file(&dir, SECRET);
    let refusal = read(&[(FILE, text(&file)), (NAME, "two\nlines")]).unwrap_err();
    assert!(
        matches!(&refusal, EnvError::Invalid { key, .. } if key == NAME),
        "{refusal}"
    );
}

#[test]
fn a_queue_class_nobody_knows_is_refused_with_or_without_a_secret() {
    let refusal = read(&[(CLASS, "urgent")]).unwrap_err().to_string();
    assert!(
        refusal.contains(CLASS) && refusal.contains("backfill"),
        "{refusal}"
    );
    let dir = TempDir::new().unwrap();
    let file = secret_file(&dir, SECRET);
    for (word, sent) in [("", "bulk"), ("LIVE", "live"), ("backfill", "backfill")] {
        let settings = read(&[(FILE, text(&file)), (CLASS, word)]).unwrap();
        let request = SignIn::from(settings.credentials)
            .call(Request::new(()))
            .unwrap();
        assert_eq!(request.metadata().get("op-queue-class").unwrap(), sent);
    }
}

#[tokio::test]
async fn no_debug_output_and_no_error_of_a_call_holds_the_secret() {
    let dir = TempDir::new().unwrap();
    let file = secret_file(&dir, SECRET);
    let (fake, plan, addr) = engine().await;
    let settings = settings_of(addr, &[(FILE, text(&file))]).unwrap();
    let credentials = settings.credentials.clone().unwrap();
    assert_eq!(
        format!("{credentials:?}"),
        r#"Credentials { client: "openprocessor", .. }"#
    );
    let mut sign_in = SignIn::from(Some(credentials));
    let request = sign_in.call(Request::new(())).unwrap();
    assert!(request.metadata().get("authorization").is_some());
    for shown in [
        format!("{settings:?}"),
        format!("{sign_in:?}"),
        format!("{request:?}"),
    ] {
        assert!(!shown.contains(SECRET), "{shown}");
    }
    // a refused sign-in is not sent again
    fake.then(Reply::Fail(Status::unauthenticated("who are you")));
    let client = EngineClient::new(&settings, None).unwrap();
    let error = client.process(PHOTO, &plan, None).await.unwrap_err();
    assert_eq!(error.code_name(), "UNAUTHENTICATED");
    assert_eq!(fake.calls.load(Ordering::SeqCst), 1);
    for shown in [error.to_string(), format!("{error:?}")] {
        assert!(!shown.contains(SECRET), "{shown}");
    }
}

/// The clients file the installer writes, for the one client `openprocessor`.
fn clients_file(dir: &TempDir, secret: &Path) -> PathBuf {
    let path = dir.path().join("clients.toml");
    let table = format!(
        "[[client]]\nname = \"openprocessor\"\nsecret_file = \"{}\"\nmax_class = \"live\"\n\
         max_in_flight = 64\nmounts = []\noperator = true\n",
        secret.display()
    );
    fs::write(&path, table).unwrap();
    for file in [&path, secret] {
        fs::set_permissions(file, fs::Permissions::from_mode(0o600)).unwrap();
    }
    path
}

#[tokio::test]
async fn the_engines_own_door_lets_this_client_in_and_no_other() {
    let dir = TempDir::new().unwrap();
    let file = secret_file(&dir, SECRET);
    let stub = Stub::start_signed(clients_file(&dir, &file)).await;
    let plan = plan_of(&case_named("frame_only"));

    let own = settings_of(stub.addr, &[(FILE, text(&file)), (CLASS, "interactive")]).unwrap();
    let client = EngineClient::new(&own, None).unwrap();
    client.process(PHOTO, &plan, None).await.unwrap();
    assert!(client.probe_ready(MODEL).await.ready());

    let other = TempDir::new().unwrap();
    let wrong = secret_file(&other, "another-0123456789abcdef0123456789abcdef");
    for pairs in [
        vec![],
        vec![(FILE, text(&wrong))],
        vec![(FILE, text(&file)), (NAME, "nobody")],
    ] {
        let settings = settings_of(stub.addr, &pairs).unwrap();
        let client = EngineClient::new(&settings, None).unwrap();
        let error = client.process(PHOTO, &plan, None).await.unwrap_err();
        assert_eq!(error.code_name(), "UNAUTHENTICATED", "{pairs:?}");
    }
}
