use super::*;

struct Dirs {
    _root: tempfile::TempDir,
    store: std::path::PathBuf,
    landing: std::path::PathBuf,
    sources: std::path::PathBuf,
}

fn dirs() -> Dirs {
    let root = tempfile::tempdir().expect("a directory");
    let make = |name: &str| {
        let dir = root.path().join(name);
        std::fs::create_dir(&dir).expect("made");
        dir
    };
    Dirs {
        store: make("store"),
        landing: make("landing"),
        sources: make("sources"),
        _root: root,
    }
}

fn env_of(store: &Path) -> Env {
    Env::from_pairs([(STORAGE_URL_KEY, format!("file://{}", store.display()))])
}

#[test]
fn with_no_storage_url_the_engine_has_no_store() {
    let d = dirs();
    let built = DerivedStore::from_settings(&Env::default(), Some(&d.landing), Some(&d.sources));
    assert!(matches!(built, Ok(None)));
}

#[test]
fn a_storage_url_with_a_root_unset_is_refused_naming_both_variables() {
    let d = dirs();
    for (landing, sources) in [
        (None, Some(d.sources.as_path())),
        (Some(d.landing.as_path()), None),
        (None, None),
    ] {
        let err =
            DerivedStore::from_settings(&env_of(&d.store), landing, sources).expect_err("refused");
        assert!(
            err.contains(LANDING_ROOT) && err.contains(SOURCE_ROOT),
            "{err}"
        );
    }
}

#[test]
fn a_missing_store_directory_or_root_refuses_the_start() {
    let d = dirs();
    let gone = d.store.join("not_here");
    let err = DerivedStore::from_settings(&env_of(&gone), Some(&d.landing), Some(&d.sources))
        .expect_err("refused");
    assert!(err.contains("not_here"), "{err}");
    let err = DerivedStore::from_settings(
        &env_of(&d.store),
        Some(&d.landing.join("nope")),
        Some(&d.sources),
    )
    .expect_err("refused");
    assert!(err.contains("nope"), "{err}");
}

#[test]
fn a_good_url_builds_the_store_once() {
    let d = dirs();
    let built = DerivedStore::from_settings(&env_of(&d.store), Some(&d.landing), Some(&d.sources))
        .expect("built");
    assert!(built.is_some());
}
