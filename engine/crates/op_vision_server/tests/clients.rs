//! The clients file and what a signed-in caller may do.

#![expect(
    clippy::unwrap_used,
    reason = "the helpers outside #[test] functions are test code too"
)]

use std::fs;
use std::num::NonZeroU32;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};

use http::HeaderMap;
use op_vision_proto::metadata::{AUTHORIZATION_KEY, CLIENT_KEY, QUEUE_CLASS_KEY, QueueClass};
use op_vision_proto::reason::Reason;
use op_vision_server::clients::{ClientSpec, Clients, ClientsError, ReadFault};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

const SECRET: &str = "first-secret-0123456789-0123456789";
const OTHER: &str = "other-secret-0123456789-0123456789";

/// The clients file the Helm chart writes, read from its template.
const CHART: &str = include_str!("../../../../deploy/helm/openprocessor/templates/_helpers.tpl");

fn write(path: &Path, content: &str, mode: u32) {
    fs::write(path, content).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
}

struct Folder(TempDir);

impl Folder {
    fn new() -> Self {
        Self(tempfile::tempdir().unwrap())
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.path().join(name)
    }

    /// A secret file as compose has it: a plain file of mode 600.
    fn secret(&self, name: &str, content: &str) -> PathBuf {
        let path = self.path(name);
        write(&path, content, 0o600);
        path
    }

    fn clients(&self, text: &str) -> PathBuf {
        let path = self.path("clients.toml");
        write(&path, text, 0o600);
        path
    }

    fn read(&self, text: &str) -> Result<Clients, ClientsError> {
        Clients::from_file(&self.clients(text))
    }
}

fn table(name: &str, secret_file: &Path) -> String {
    format!(
        "[[client]]\nname = \"{name}\"\nsecret_file = \"{}\"\nmax_class = \"interactive\"\n\
         max_in_flight = 2\nmounts = [\"photos\"]\noperator = false\n",
        secret_file.display()
    )
}

/// One client `app` whose secret file holds `content`.
fn one(folder: &Folder, content: &str) -> Result<Clients, ClientsError> {
    let secret = folder.secret("app", content);
    folder.read(&table("app", &secret))
}

fn spec(name: &str, secret: &str) -> ClientSpec {
    ClientSpec {
        name: name.to_owned(),
        secret: secret.to_owned(),
        max_class: QueueClass::Interactive,
        max_in_flight: NonZeroU32::new(2).unwrap(),
        mounts: vec!["photos".to_owned()],
        operator: false,
    }
}

fn app() -> Clients {
    Clients::of(vec![spec("app", SECRET)]).unwrap()
}

fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
    pairs
        .iter()
        .map(|&(key, value)| (key.parse().unwrap(), value.parse().unwrap()))
        .collect()
}

fn signed(name: &str, secret: &str) -> HeaderMap {
    let bearer = format!("Bearer {secret}");
    headers(&[(CLIENT_KEY, name), (AUTHORIZATION_KEY, &bearer)])
}

fn classed(class: &str) -> HeaderMap {
    let mut sent = signed("app", SECRET);
    sent.insert(QUEUE_CLASS_KEY, class.parse().unwrap());
    sent
}

#[test]
fn the_charts_clients_file_is_read() {
    let (_, below) = CHART
        .split_once("{{- define \"op.engineClientsToml\" -}}\n")
        .unwrap();
    let (chart, _) = below.split_once("{{ end -}}").unwrap();
    let mounted = "/run/secrets/op_engine";
    assert!(chart.contains(mounted));
    let folder = Folder::new();
    // As a Kubernetes secret volume lays a file out: a symlink to a file of mode 0440.
    fs::create_dir(folder.path("..data")).unwrap();
    write(&folder.path("..data/openprocessor"), SECRET, 0o440);
    symlink("..data/openprocessor", folder.path("openprocessor")).unwrap();
    write(
        &folder.path("..data/clients.toml"),
        &chart.replace(mounted, &folder.0.path().display().to_string()),
        0o440,
    );
    symlink("..data/clients.toml", folder.path("clients.toml")).unwrap();

    let clients = Clients::from_file(&folder.path("clients.toml")).unwrap();
    assert_eq!(clients.health_secret(), Some(("openprocessor", SECRET)));
    let mut sent = signed("openprocessor", SECRET);
    sent.insert(QUEUE_CLASS_KEY, "live".parse().unwrap());
    let caller = clients.admit(&sent).unwrap();
    assert!(caller.operator());
    for mount in ["landing", "source", "projects"] {
        assert!(caller.may_read(&format!("{mount}/a.jpg")), "{mount}");
    }
}

#[test]
fn a_plain_secret_file_is_read_without_the_whitespace_around_it() {
    let folder = Folder::new();
    let clients = one(&folder, &format!("{SECRET}\n")).unwrap();
    assert!(clients.admit(&signed("app", SECRET)).is_ok());
}

#[test]
fn a_file_with_no_client_is_refused() {
    let folder = Folder::new();
    for text in ["", "client = []\n"] {
        assert!(
            matches!(folder.read(text), Err(ClientsError::NoClient)),
            "{text:?}"
        );
    }
    assert!(matches!(Clients::of(vec![]), Err(ClientsError::NoClient)));
}

#[test]
fn two_clients_with_one_name_are_refused() {
    let specs = vec![spec("app", SECRET), spec("app", OTHER)];
    assert!(matches!(
        Clients::of(specs),
        Err(ClientsError::DuplicateName { name }) if name == "app"
    ));
}

#[test]
fn two_clients_with_one_secret_are_refused() {
    let folder = Folder::new();
    let first = folder.secret("first", SECRET);
    let second = folder.secret("second", &format!("{SECRET}\n"));
    let text = table("first", &first) + &table("second", &second);
    assert!(matches!(
        folder.read(&text),
        Err(ClientsError::DuplicateSecret { .. })
    ));
}

#[test]
fn a_relative_secret_file_is_refused() {
    let folder = Folder::new();
    let result = folder.read(&table("app", Path::new("secrets/app")));
    assert!(matches!(
        result,
        Err(ClientsError::RelativeSecretFile { .. })
    ));
}

#[test]
fn a_missing_secret_file_is_refused() {
    let folder = Folder::new();
    let result = folder.read(&table("app", &folder.path("nothing")));
    assert!(matches!(
        result,
        Err(ClientsError::SecretFile {
            fault: ReadFault::Io(_),
            ..
        })
    ));
    let result = folder.read(&table("app", folder.0.path()));
    assert!(matches!(
        result,
        Err(ClientsError::SecretFile {
            fault: ReadFault::NotAFile,
            ..
        })
    ));
}

#[test]
fn an_empty_secret_is_refused() {
    let folder = Folder::new();
    for content in ["", " \n"] {
        assert!(
            matches!(one(&folder, content), Err(ClientsError::EmptySecret { .. })),
            "{content:?}"
        );
    }
}

#[test]
fn a_secret_under_32_bytes_is_refused() {
    let folder = Folder::new();
    assert!(matches!(
        one(&folder, &"a".repeat(31)),
        Err(ClientsError::ShortSecret { .. })
    ));
    assert!(one(&folder, &"a".repeat(32)).is_ok());
}

#[test]
fn a_secret_no_header_can_carry_is_refused() {
    let folder = Folder::new();
    for content in [format!("{SECRET}\n{OTHER}"), format!("{SECRET}é")] {
        assert!(matches!(
            one(&folder, &content),
            Err(ClientsError::UnsendableSecret { .. })
        ));
    }
}

#[test]
fn a_file_others_can_read_or_write_is_refused() {
    let folder = Folder::new();
    let secret = folder.secret("app", SECRET);
    let file = folder.clients(&table("app", &secret));
    for mode in [0o604, 0o602, 0o644] {
        fs::set_permissions(&secret, fs::Permissions::from_mode(mode)).unwrap();
        assert!(
            matches!(
                Clients::from_file(&file),
                Err(ClientsError::SecretFile {
                    fault: ReadFault::OpenToOthers,
                    ..
                })
            ),
            "{mode:o}"
        );
    }
    fs::set_permissions(&secret, fs::Permissions::from_mode(0o640)).unwrap();
    assert!(Clients::from_file(&file).is_ok());
    fs::set_permissions(&file, fs::Permissions::from_mode(0o646)).unwrap();
    assert!(matches!(
        Clients::from_file(&file),
        Err(ClientsError::File {
            fault: ReadFault::OpenToOthers,
            ..
        })
    ));
}

#[test]
fn an_unknown_field_is_refused() {
    let folder = Folder::new();
    let secret = folder.secret("app", SECRET);
    let good = table("app", &secret);
    for text in [
        format!("{good}admin = true\n"),
        format!("version = 1\n{good}"),
    ] {
        assert!(
            matches!(folder.read(&text), Err(ClientsError::Syntax { .. })),
            "{text}"
        );
    }
}

#[test]
fn no_field_has_a_default() {
    let folder = Folder::new();
    let secret = folder.secret("app", SECRET);
    let good = table("app", &secret);
    assert!(folder.read(&good).is_ok());
    for field in [
        "name",
        "secret_file",
        "max_class",
        "max_in_flight",
        "mounts",
        "operator",
    ] {
        let without: String = good
            .lines()
            .filter(|line| !line.starts_with(field))
            .map(|line| format!("{line}\n"))
            .collect();
        assert!(
            matches!(folder.read(&without), Err(ClientsError::Syntax { .. })),
            "{field}"
        );
    }
}

#[test]
fn a_wrong_value_is_refused() {
    let folder = Folder::new();
    let secret = folder.secret("app", SECRET);
    let good = table("app", &secret);
    let zero = good.replace("max_in_flight = 2", "max_in_flight = 0");
    assert!(matches!(
        folder.read(&zero),
        Err(ClientsError::Syntax { line: 5, .. })
    ));
    let class = good.replace("\"interactive\"", "\"urgent\"");
    assert!(matches!(
        folder.read(&class),
        Err(ClientsError::BadClass { .. })
    ));
}

#[test]
fn a_seventeenth_client_is_refused() {
    let specs = |count| {
        (0..count)
            .map(|n| spec(&format!("app-{n}"), &format!("{n:032}")))
            .collect()
    };
    assert!(Clients::of(specs(16)).is_ok());
    assert!(matches!(
        Clients::of(specs(17)),
        Err(ClientsError::TooMany { count: 17 })
    ));
}

#[test]
fn a_name_is_a_to_z_digits_and_hyphens() {
    let long = "a".repeat(65);
    for name in ["", "App", "a_b", "a b", "é", long.as_str()] {
        assert!(
            matches!(
                Clients::of(vec![spec(name, SECRET)]),
                Err(ClientsError::BadName { number: 1 })
            ),
            "{name:?}"
        );
    }
    assert!(Clients::of(vec![spec(&"a".repeat(64), SECRET)]).is_ok());
}

#[test]
fn a_mount_that_is_not_a_plain_path_is_refused() {
    for mount in ["", "/photos", "photos/", "a//b", "..", "a/./b"] {
        let mut with = spec("app", SECRET);
        with.mounts = vec![mount.to_owned()];
        assert!(
            matches!(Clients::of(vec![with]), Err(ClientsError::BadMount { .. })),
            "{mount:?}"
        );
    }
}

#[test]
fn a_right_name_and_secret_is_admitted() {
    let caller = app().admit(&signed("app", SECRET)).unwrap();
    assert_eq!(caller.name(), "app");
    assert_eq!(caller.class(), QueueClass::Bulk);
    assert!(!caller.operator());
    assert_eq!(caller.fairness(), Sha256::digest(b"app")[..16]);
}

#[test]
fn a_wrong_name_with_a_right_secret_is_refused() {
    let clients = Clients::of(vec![spec("app", SECRET), spec("web", OTHER)]).unwrap();
    for sent in [signed("web", SECRET), signed("nobody", SECRET)] {
        assert_eq!(
            clients.admit(&sent).unwrap_err(),
            Reason::CredentialsRefused
        );
    }
}

#[test]
fn a_right_name_without_its_secret_is_refused() {
    let basic = format!("Basic {SECRET}");
    for sent in [
        signed("app", OTHER),
        signed("app", ""),
        headers(&[(CLIENT_KEY, "app")]),
        headers(&[(CLIENT_KEY, "app"), (AUTHORIZATION_KEY, SECRET)]),
        headers(&[(CLIENT_KEY, "app"), (AUTHORIZATION_KEY, &basic)]),
        headers(&[(AUTHORIZATION_KEY, &format!("Bearer {SECRET}"))]),
    ] {
        assert_eq!(app().admit(&sent).unwrap_err(), Reason::CredentialsRefused);
    }
}

#[test]
fn a_class_is_taken_up_to_the_clients_own() {
    let clients = app();
    let class = |word| clients.admit(&classed(word)).map(|c| c.class());
    assert_eq!(class("interactive"), Ok(QueueClass::Interactive));
    assert_eq!(class("backfill"), Ok(QueueClass::Backfill));
    assert_eq!(class("live").unwrap_err(), Reason::QueueClassNotAllowed);
    assert_eq!(class("urgent").unwrap_err(), Reason::QueueClassUnknown);
}

#[test]
fn a_caller_who_is_not_signed_in_learns_nothing_of_classes() {
    let mut sent = signed("app", OTHER);
    sent.insert(QUEUE_CLASS_KEY, "urgent".parse().unwrap());
    assert_eq!(app().admit(&sent).unwrap_err(), Reason::CredentialsRefused);
}

#[test]
fn a_mount_is_whole_path_parts() {
    let mut with = spec("app", SECRET);
    with.mounts = vec!["photos".to_owned(), "projects/seven".to_owned()];
    let clients = Clients::of(vec![with]).unwrap();
    let caller = clients.admit(&signed("app", SECRET)).unwrap();
    for key in ["photos/a.jpg", "photos/x/y.jpg", "projects/seven/a.jpg"] {
        assert!(caller.may_read(key), "{key}");
    }
    for key in [
        "photos2/x",
        "photos",
        "photos/",
        "/photos/a.jpg",
        "photos//a.jpg",
        "photos/./a.jpg",
        "photos/../a.jpg",
        "photos/a\\b",
        "photos/a\n",
        "other/photos/a.jpg",
        "projects/seventy/a.jpg",
        "projects/a.jpg",
        "",
    ] {
        assert!(!caller.may_read(key), "{key:?}");
    }
}

#[test]
fn a_client_without_mounts_reads_no_key() {
    let mut with = spec("app", SECRET);
    with.mounts = vec![];
    let clients = Clients::of(vec![with]).unwrap();
    let caller = clients.admit(&signed("app", SECRET)).unwrap();
    assert!(!caller.may_read("photos/a.jpg"));
}

#[test]
fn a_client_is_held_to_its_calls_in_flight() {
    let clients = Clients::of(vec![spec("app", SECRET), spec("web", OTHER)]).unwrap();
    let caller = clients.admit(&signed("app", SECRET)).unwrap();
    let first = caller.take_slot().unwrap();
    // A second call of the same client shares the count.
    let again = clients.admit(&signed("app", SECRET)).unwrap();
    let _second = again.take_slot().unwrap();
    assert_eq!(caller.take_slot().unwrap_err(), Reason::ClientInFlightLimit);
    let other = clients.admit(&signed("web", OTHER)).unwrap();
    assert!(other.take_slot().is_ok());
    drop(first);
    assert!(caller.take_slot().is_ok());
}

#[test]
fn a_reload_keeps_the_calls_in_flight() {
    let folder = Folder::new();
    let secret = folder.secret("app", SECRET);
    let file = folder.clients(&table("app", &secret));
    let before = Clients::from_file(&file).unwrap();
    let caller = before.admit(&signed("app", SECRET)).unwrap();
    let held = [caller.take_slot().unwrap(), caller.take_slot().unwrap()];

    write(&secret, OTHER, 0o600);
    let after = before.reloaded(&file).unwrap();
    assert_eq!(
        after.admit(&signed("app", SECRET)).unwrap_err(),
        Reason::CredentialsRefused
    );
    let renewed = after.admit(&signed("app", OTHER)).unwrap();
    assert_eq!(
        renewed.take_slot().unwrap_err(),
        Reason::ClientInFlightLimit
    );
    drop(held);
    assert!(renewed.take_slot().is_ok());
}

#[test]
fn a_reload_of_a_bad_file_is_refused_and_the_table_stays() {
    let folder = Folder::new();
    let before = one(&folder, SECRET).unwrap();
    let file = folder.clients("client = []\n");
    assert!(matches!(
        before.reloaded(&file),
        Err(ClientsError::NoClient)
    ));
    assert!(before.admit(&signed("app", SECRET)).is_ok());
}

#[test]
fn no_secret_shows_in_debug_output_or_errors() {
    // A secret typed where it does not belong, in each way the file can be wrong.
    const TYPED: &str = "TypedSecret0123456789TypedSecret0123456789";
    let folder = Folder::new();
    let secret = folder.secret("app", SECRET);
    let good = table("app", &secret);
    let path = secret.display().to_string();
    let wrong = [
        format!("{good}secret = \"{TYPED}\"\n"),
        format!("{good}{TYPED} = 1\n"),
        good.replace("max_in_flight = 2", &format!("max_in_flight = \"{TYPED}\"")),
        good.replace("operator = false", &format!("operator = \"{TYPED}")),
        good.replace("\"app\"", &format!("\"{TYPED}\"")),
        good.replace("\"interactive\"", &format!("\"{TYPED}\"")),
        good.replace(&path, TYPED),
        good.replace(&path, &format!("/{TYPED}")),
        good.replace("\"photos\"", &format!("\"../{TYPED}\"")),
    ];
    let mut shown = Vec::new();
    for text in wrong {
        let error = folder.read(&text).unwrap_err();
        shown.push(format!("{error} {error:?}"));
    }
    let clients = one(&folder, SECRET).unwrap();
    let caller = clients.admit(&signed("app", SECRET)).unwrap();
    shown.push(format!("{clients:?} {caller:?} {:?}", spec("app", SECRET)));
    for text in shown {
        assert!(!text.contains(TYPED), "{text}");
        assert!(!text.contains(SECRET), "{text}");
    }
}

#[test]
fn the_health_check_signs_in_as_an_operator_or_as_the_first_client() {
    let plain = || spec("app", SECRET);
    let operator = ClientSpec {
        operator: true,
        ..spec("product", OTHER)
    };
    let clients = Clients::of(vec![plain(), operator]).unwrap();
    assert_eq!(clients.health_secret(), Some(("product", OTHER)));
    let alone = Clients::of(vec![plain()]).unwrap();
    assert_eq!(alone.health_secret(), Some(("app", SECRET)));
}

#[test]
fn an_engine_with_no_clients_file_has_one_operator_whatever_is_sent() {
    let local = Clients::local();
    assert_eq!(local.health_secret(), None);
    for sent in [HeaderMap::new(), signed("somebody", SECRET)] {
        let caller = local.admit(&sent).unwrap();
        assert_eq!((caller.name(), caller.class()), ("local", QueueClass::Bulk));
        assert!(caller.operator() && caller.may_read("landing/7/a.0"));
    }
    let live = local.admit(&headers(&[(QUEUE_CLASS_KEY, "live")])).unwrap();
    assert_eq!(live.class(), QueueClass::Live);
    let odd = headers(&[(QUEUE_CLASS_KEY, "soon"), (CLIENT_KEY, "somebody")]);
    let reason = local.admit(&odd).unwrap_err();
    assert_eq!(reason, Reason::QueueClassUnknown);
    assert_eq!(local.refused_name(&odd, reason), Some("local"));
}

#[test]
fn a_refusal_is_named_only_for_a_client_that_signed_in() {
    let clients = app();
    let name_of = |sent: &HeaderMap| {
        let reason = clients.admit(sent).unwrap_err();
        clients.refused_name(sent, reason).map(str::to_owned)
    };
    assert_eq!(name_of(&signed("app", OTHER)), None);
    assert_eq!(name_of(&signed("stranger", SECRET)), None);
    assert_eq!(name_of(&classed("live")), Some("app".to_owned()));
    assert_eq!(name_of(&classed("soon")), Some("app".to_owned()));
}

#[test]
fn a_table_is_the_same_until_a_right_or_a_secret_changes() {
    let one = |change: fn(&mut ClientSpec)| {
        let mut client = spec("app", SECRET);
        change(&mut client);
        Clients::of(vec![client]).unwrap()
    };
    let before = app();
    let slot = before.admit(&signed("app", SECRET)).unwrap().take_slot();
    assert_eq!(before.in_flight().collect::<Vec<_>>(), [("app", 1)]);
    assert!(before.same(&one(|_| {})), "calls in flight are no change");
    drop(slot);
    let changes: [fn(&mut ClientSpec); 6] = [
        |c| c.name = "other".to_owned(),
        |c| c.secret = OTHER.to_owned(),
        |c| c.max_class = QueueClass::Live,
        |c| c.max_in_flight = NonZeroU32::MIN,
        |c| c.mounts.clear(),
        |c| c.operator = true,
    ];
    for (at, change) in changes.into_iter().enumerate() {
        assert!(!before.same(&one(change)), "change {at}");
    }
}
