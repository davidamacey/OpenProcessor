//! The published port's settings: what is refused, and what the refusal says.

use std::path::Path;

use super::*;

/// The settings with `pairs` set, a folder's file named by its bare name.
fn read(folder: &Path, pairs: &[(&str, &str)]) -> Result<DoorSettings, String> {
    let lookup = |name: &str| {
        let (_, value) = pairs.iter().find(|(key, _)| *key == name)?;
        Some(if name.ends_with("_FILE") {
            folder.join(value).display().to_string()
        } else {
            (*value).to_owned()
        })
    };
    DoorSettings::from_lookup(&lookup).map_err(|e| e.to_string())
}

const PUBLIC: [(&str, &str); 3] = [
    (CLIENTS_FILE, "clients.toml"),
    (PUBLISHED_PORT, "8003"),
    (PUBLISHED_ON, "0.0.0.0"),
];
const TLS: [(&str, &str); 2] = [(TLS_CERT_FILE, "cert"), (TLS_KEY_FILE, "key")];

/// A folder with a certificate `cert`, its key `key` and the key of another certificate `other`.
fn folder() -> tempfile::TempDir {
    let folder = tempfile::tempdir().expect("a folder");
    let made =
        || rcgen::generate_simple_self_signed(vec!["localhost".to_owned()]).expect("a certificate");
    let (one, two) = (made(), made());
    for (name, text) in [
        ("cert", one.cert.pem()),
        ("key", one.signing_key.serialize_pem()),
        ("other", two.signing_key.serialize_pem()),
    ] {
        fs::write(folder.path().join(name), text).expect("written");
    }
    folder
}

#[test]
fn nothing_set_is_an_engine_on_loopback_with_no_published_port() {
    let folder = folder();
    let none = read(folder.path(), &[]).expect("fine");
    assert!(none.clients_file.is_none() && none.published.is_none());
    let blank = read(folder.path(), &[(PUBLISHED_PORT, " "), (PUBLISHED_ON, "")]);
    assert!(
        blank
            .expect("compose passes empty text")
            .published
            .is_none()
    );
}

#[test]
fn a_published_port_needs_a_clients_file_and_a_port_number() {
    let folder = folder();
    let why = read(folder.path(), &PUBLIC[1..]).expect_err("nobody signs in");
    assert!(why.contains(CLIENTS_FILE), "{why}");
    for port in ["0", "65536", "https"] {
        let why = read(folder.path(), &[PUBLIC[0], (PUBLISHED_PORT, port)]).expect_err(port);
        assert!(why.contains(PUBLISHED_PORT), "{why}");
    }
}

#[test]
fn a_public_address_without_a_certificate_refuses_to_start() {
    let folder = folder();
    for on in [Some("0.0.0.0"), Some("192.0.2.7"), Some("[::]"), None] {
        let mut set = vec![PUBLIC[0], PUBLIC[1]];
        set.extend(on.map(|on| (PUBLISHED_ON, on)));
        let missing = [(TLS_CERT_FILE, "gone"), (TLS_KEY_FILE, "gone")];
        for tls in [&[][..], &missing] {
            let why = read(folder.path(), &[&set, tls].concat()).expect_err("in the clear");
            assert!(why.contains("not published on loopback"), "{on:?}: {why}");
        }
    }
}

#[test]
fn loopback_may_go_without_a_certificate_when_both_files_are_absent() {
    let folder = folder();
    for on in ["127.0.0.1", "::1", "[::1]"] {
        let set = [PUBLIC[0], PUBLIC[1], (PUBLISHED_ON, on)];
        let missing = [(TLS_CERT_FILE, "gone"), (TLS_KEY_FILE, "gone")];
        for tls in [&[][..], &missing] {
            let published = read(folder.path(), &[&set, tls].concat())
                .expect(on)
                .published
                .expect("published");
            assert_eq!(published.port, 8003);
            assert!(published.tls.is_none());
        }
    }
    let why = read(
        folder.path(),
        &[PUBLIC[0], PUBLIC[1], (PUBLISHED_ON, "localhost")],
    );
    assert!(why.expect_err("a name").contains("not an IP address"));
}

#[test]
fn a_certificate_is_used_only_with_its_own_key() {
    let folder = folder();
    let whole = read(folder.path(), &[&PUBLIC[..], &TLS].concat()).expect("a pair");
    assert!(whole.published.expect("published").tls.is_some());
    let loopback = [PUBLIC[0], PUBLIC[1], (PUBLISHED_ON, "127.0.0.1")];
    for (tls, says) in [
        ([TLS[0], (TLS_KEY_FILE, "gone")], "needs its key"),
        ([(TLS_CERT_FILE, "gone"), TLS[1]], "needs its key"),
        (
            [TLS[0], (TLS_KEY_FILE, "other")],
            "not a certificate and its key",
        ),
        (
            [(TLS_CERT_FILE, "key"), TLS[1]],
            "not a certificate and its key",
        ),
        ([TLS[0], (TLS_KEY_FILE, ".")], TLS_KEY_FILE),
    ] {
        let why = read(folder.path(), &[&loopback[..], &tls].concat()).expect_err(says);
        assert!(why.contains(says), "{why}");
        assert!(!why.contains("PRIVATE KEY"), "{why}");
    }
}
