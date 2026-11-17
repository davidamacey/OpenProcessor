//! The person's own S3 buckets: objects named by `OP_S3_ALLOWED` that are read, never written.
//!
//! This is not the durable store ([`crate::durable`]): the buckets here belong to the person, are
//! several, and are reached with the process's `AWS_*` credentials and the `OP_S3_*` settings the
//! Python API read before the fetch moved to Rust. The client is `object_store` 0.14.2
//! (<https://docs.rs/object_store/0.14.2/object_store/aws/struct.AmazonS3Builder.html>): one
//! [`AmazonS3Builder`] store per allowed bucket, built on first use, with the crate's own
//! retries. A version is selected through [`GetOptions::version`] and the size, entity tag and
//! version come from the answer's [`object_store::ObjectMeta`].
//!
//! Every call checks the allow list first, so a caller that forgot to check still cannot reach a
//! bucket or prefix the person did not name. Nothing is logged here and no error text carries a
//! credential: credentials travel in request headers, never in the text of an error.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use object_store::aws::AmazonS3Builder;
use object_store::path::Path as ObjectPath;
use object_store::{ClientOptions, GetOptions, ObjectMeta, ObjectStore};

/// Seconds to connect to the bucket's endpoint (what the Python client allowed).
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Seconds one request may take, from connecting to the end of the body: the longest a
/// maximum-size object may take to download. The crate's default of 30 seconds would cut a large
/// photo off.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
/// Characters of a store's error text kept in a detail (the Python client kept 300).
const DETAIL_LIMIT: usize = 300;

/// The buckets and key prefixes the person allowed (`OP_S3_ALLOWED`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Allowlist {
    entries: Vec<(String, String)>,
}

impl Allowlist {
    /// Parse `bucket[/prefix]` entries separated by commas; an entry may be written
    /// `s3://bucket/prefix`, blanks around an entry are dropped and a leading `/` of a prefix too.
    #[must_use]
    pub fn parse(text: &str) -> Self {
        let entries = text
            .split(',')
            .filter_map(|item| {
                let item = item.trim();
                let item = item.strip_prefix("s3://").unwrap_or(item);
                if item.is_empty() {
                    return None;
                }
                let (bucket, prefix) = item.split_once('/').unwrap_or((item, ""));
                Some((bucket.to_owned(), prefix.trim_start_matches('/').to_owned()))
            })
            .collect();
        Self { entries }
    }

    /// Whether nothing is allowed (S3 is off).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether `key` of `bucket` lies inside the list: the bucket is named and the key starts
    /// with the entry's prefix (an entry without a prefix allows the whole bucket).
    #[must_use]
    pub fn allows(&self, bucket: &str, key: &str) -> bool {
        self.entries
            .iter()
            .any(|(b, prefix)| b == bucket && key.starts_with(prefix.as_str()))
    }
}

/// How the buckets are reached.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SourceConfig {
    /// The buckets and prefixes that may be read.
    pub allowed: Allowlist,
    /// An S3-compatible server (`OP_S3_ENDPOINT_URL`); `None` is Amazon S3.
    pub endpoint_url: Option<String>,
    /// The region (`OP_S3_REGION`); `None` leaves it to `AWS_REGION` and the crate's default.
    pub region: Option<String>,
    /// Address buckets as `endpoint/bucket/key` (`OP_S3_PATH_STYLE`). With an endpoint that is
    /// always the case: the crate puts the bucket in the host only for Amazon's own endpoints.
    pub path_style: bool,
}

/// Why an object could not be read. The kinds are the Python client's `gone`, `forbidden` and
/// `fetch_error`, plus the two refusals that never reach a store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceError {
    /// `OP_S3_ALLOWED` is empty: S3 is off.
    NotConfigured,
    /// The bucket or key is outside `OP_S3_ALLOWED`.
    NotAllowed {
        /// The bucket asked for.
        bucket: String,
        /// The key asked for.
        key: String,
    },
    /// The key is not a key this client can name (empty, a leading or trailing `/`, an empty
    /// segment, `.` or `..`, a control character).
    BadKey {
        /// The key as given.
        key: String,
        /// What is wrong with it.
        reason: String,
    },
    /// No such key, version or bucket.
    Gone(String),
    /// The store refused the credentials or the request (access denied).
    Forbidden(String),
    /// Any other failure: a network error, a timeout, a server error.
    Failed(String),
}

impl fmt::Display for SourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotConfigured => {
                f.write_str("S3 is not configured: set OP_S3_ALLOWED to bucket[/prefix] entries")
            }
            Self::NotAllowed { bucket, key } => {
                write!(f, "s3://{bucket}/{key} is outside OP_S3_ALLOWED")
            }
            Self::BadKey { key, reason } => write!(f, "object key {key:?} is refused: {reason}"),
            Self::Gone(text) | Self::Forbidden(text) | Self::Failed(text) => f.write_str(text),
        }
    }
}

impl std::error::Error for SourceError {}

/// What a store says about one object version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectInfo {
    /// The size in bytes.
    pub size: u64,
    /// The entity tag without its quotes, when the store gave one.
    pub etag: Option<String>,
    /// The version id, when the bucket is versioned.
    pub version_id: Option<String>,
}

impl From<&ObjectMeta> for ObjectInfo {
    fn from(meta: &ObjectMeta) -> Self {
        let etag = meta
            .e_tag
            .as_deref()
            .map(|tag| tag.trim_matches('"'))
            .filter(|tag| !tag.is_empty())
            .map(str::to_owned);
        Self {
            size: meta.size,
            etag,
            version_id: meta.version.clone(),
        }
    }
}

/// The body of an open object: the chunks as they arrive.
pub type ObjectBody = BoxStream<'static, Result<Bytes, SourceError>>;

/// A bucket's client, built on first use; the text is why it could not be built.
type StoreCell = OnceLock<Result<Arc<dyn ObjectStore>, String>>;

/// The person's buckets. Cheap to share behind an [`Arc`]; holds no state a request changes
/// except the built clients, which are rebuilt identically by any process.
#[derive(Debug)]
pub struct SourceObjects {
    config: SourceConfig,
    stores: HashMap<String, StoreCell>,
}

impl SourceObjects {
    /// The client for `config`. A store is built on the first read of its bucket, so a setting
    /// the builder refuses fails the items that need it, not the start of the front.
    #[must_use]
    pub fn new(config: SourceConfig) -> Self {
        Self::from_stores(config, [])
    }

    /// The same, with `stores` standing in for the buckets they name (tests, and callers that
    /// build their own). The allow list still decides what may be read.
    #[must_use]
    pub fn from_stores(
        config: SourceConfig,
        stores: impl IntoIterator<Item = (String, Arc<dyn ObjectStore>)>,
    ) -> Self {
        let mut cells: HashMap<String, StoreCell> = config
            .allowed
            .entries
            .iter()
            .map(|(bucket, _)| (bucket.clone(), OnceLock::new()))
            .collect();
        for (bucket, store) in stores {
            let cell = OnceLock::new();
            cell.get_or_init(|| Ok(store));
            cells.insert(bucket, cell);
        }
        Self {
            config,
            stores: cells,
        }
    }

    /// The allow list.
    #[must_use]
    pub fn allowlist(&self) -> &Allowlist {
        &self.config.allowed
    }

    /// Refuse a bucket and key outside the allow list.
    ///
    /// # Errors
    ///
    /// [`SourceError::NotConfigured`] while the list is empty, [`SourceError::NotAllowed`] for
    /// anything outside it.
    pub fn check(&self, bucket: &str, key: &str) -> Result<(), SourceError> {
        if self.config.allowed.is_empty() {
            Err(SourceError::NotConfigured)
        } else if self.config.allowed.allows(bucket, key) {
            Ok(())
        } else {
            Err(SourceError::NotAllowed {
                bucket: bucket.to_owned(),
                key: key.to_owned(),
            })
        }
    }

    /// The size, entity tag and version of an object (a `HEAD`), of `version` when given.
    ///
    /// # Errors
    ///
    /// The refusals of [`SourceObjects::check`], [`SourceError::BadKey`], and the classified
    /// failure of the store.
    pub async fn head(
        &self,
        bucket: &str,
        key: &str,
        version: Option<&str>,
    ) -> Result<ObjectInfo, SourceError> {
        let (store, path) = self.target(bucket, key)?;
        let options = GetOptions {
            head: true,
            version: version.map(str::to_owned),
            ..GetOptions::default()
        };
        let result = store
            .get_opts(&path, options)
            .await
            .map_err(|e| classify("head", bucket, key, &e))?;
        Ok(ObjectInfo::from(&result.meta))
    }

    /// Start reading an object (a `GET`), of `version` when given: what the store says about it
    /// and its body as a stream, so a photo is never held whole in memory.
    ///
    /// # Errors
    ///
    /// As [`SourceObjects::head`]. A failure while the body is read comes out of the stream.
    pub async fn open(
        &self,
        bucket: &str,
        key: &str,
        version: Option<&str>,
    ) -> Result<(ObjectInfo, ObjectBody), SourceError> {
        let (store, path) = self.target(bucket, key)?;
        let options = GetOptions {
            version: version.map(str::to_owned),
            ..GetOptions::default()
        };
        let result = store
            .get_opts(&path, options)
            .await
            .map_err(|e| classify("get", bucket, key, &e))?;
        let info = ObjectInfo::from(&result.meta);
        let (bucket, key) = (bucket.to_owned(), key.to_owned());
        let body = result
            .into_stream()
            .map(move |chunk| chunk.map_err(|e| classify("read", &bucket, &key, &e)))
            .boxed();
        Ok((info, body))
    }

    fn target(
        &self,
        bucket: &str,
        key: &str,
    ) -> Result<(&Arc<dyn ObjectStore>, ObjectPath), SourceError> {
        self.check(bucket, key)?;
        let path = object_path(key)?;
        let cell = self
            .stores
            .get(bucket)
            .ok_or_else(|| SourceError::NotAllowed {
                bucket: bucket.to_owned(),
                key: key.to_owned(),
            })?;
        let store = cell
            .get_or_init(|| build_store(&self.config, bucket))
            .as_ref()
            .map_err(|text| SourceError::Failed(text.clone()))?;
        Ok((store, path))
    }
}

/// The key as the store sees it. The crate strips a leading or trailing `/` when it parses a key,
/// which would read another object than the one named, so such a key is refused instead.
fn object_path(key: &str) -> Result<ObjectPath, SourceError> {
    let bad = |reason: String| SourceError::BadKey {
        key: key.to_owned(),
        reason,
    };
    let path = ObjectPath::parse(key).map_err(|e| bad(e.to_string()))?;
    if path.as_ref() == key && !key.is_empty() {
        Ok(path)
    } else {
        Err(bad("not a plain object key".to_owned()))
    }
}

fn build_store(config: &SourceConfig, bucket: &str) -> Result<Arc<dyn ObjectStore>, String> {
    op_config::install_tls_provider();
    let options = ClientOptions::new()
        .with_connect_timeout(CONNECT_TIMEOUT)
        .with_timeout(REQUEST_TIMEOUT);
    let mut builder = AmazonS3Builder::from_env()
        .with_bucket_name(bucket)
        .with_client_options(options)
        .with_virtual_hosted_style_request(config.endpoint_url.is_none() && !config.path_style);
    if let Some(region) = &config.region {
        builder = builder.with_region(region);
    }
    if let Some(endpoint) = &config.endpoint_url {
        builder = builder
            .with_endpoint(endpoint)
            .with_allow_http(endpoint.starts_with("http://"));
    }
    builder
        .build()
        .map(|store| Arc::new(store) as Arc<dyn ObjectStore>)
        .map_err(|e| format!("the client for bucket {bucket} cannot be built: {e}"))
}

fn classify(op: &str, bucket: &str, key: &str, error: &object_store::Error) -> SourceError {
    let mut text = format!("{op} of s3://{bucket}/{key} failed: {error}");
    if let Some((cut, _)) = text.char_indices().nth(DETAIL_LIMIT) {
        text.truncate(cut);
    }
    match error {
        object_store::Error::NotFound { .. } => SourceError::Gone(text),
        object_store::Error::PermissionDenied { .. }
        | object_store::Error::Unauthenticated { .. } => SourceError::Forbidden(text),
        _ => SourceError::Failed(text),
    }
}

#[cfg(test)]
mod tests {
    use object_store::memory::InMemory;
    use object_store::{ObjectStoreExt, PutPayload};

    use super::*;

    /// The cases of Python's `test_s3_is_off_unless_configured_and_the_allow_list_binds_bucket_and_prefix`
    /// (`tests/curation/test_object_ref.py`), same input, same answers.
    #[test]
    fn the_allow_list_binds_bucket_and_prefix_as_the_python_rule_does() {
        let list = Allowlist::parse("whole, scoped/in/ ,s3://uri/form");
        for (bucket, key) in [
            ("whole", "anything/at/all.jpg"),
            ("scoped", "in/deep/x.jpg"),
            ("uri", "form/k"),
        ] {
            assert!(list.allows(bucket, key), "{bucket}/{key}");
        }
        for (bucket, key) in [
            ("scoped", "out/x.jpg"),
            ("scoped", ""),
            ("unlisted", "in/x.jpg"),
        ] {
            assert!(!list.allows(bucket, key), "{bucket}/{key}");
        }
    }

    #[test]
    fn an_empty_list_is_s3_off_and_blank_entries_are_dropped() {
        assert!(Allowlist::parse("").is_empty());
        assert!(Allowlist::parse(" , ,").is_empty());
        let off = SourceObjects::new(SourceConfig::default());
        assert_eq!(off.check("b", "k"), Err(SourceError::NotConfigured));
        assert_eq!(
            Allowlist::parse("b//x/").entries,
            [("b".into(), "x/".into())]
        );
    }

    #[test]
    fn the_store_errors_map_to_the_three_kinds() {
        let path = || "p".to_owned();
        let source = || "x".into();
        let kind = |e: object_store::Error| classify("get", "b", "k", &e);
        assert!(matches!(
            kind(object_store::Error::NotFound {
                path: path(),
                source: source()
            }),
            SourceError::Gone(_)
        ));
        assert!(matches!(
            kind(object_store::Error::PermissionDenied {
                path: path(),
                source: source()
            }),
            SourceError::Forbidden(_)
        ));
        assert!(matches!(
            kind(object_store::Error::Unauthenticated {
                path: path(),
                source: source()
            }),
            SourceError::Forbidden(_)
        ));
        assert!(matches!(
            kind(object_store::Error::Generic {
                store: "S3",
                source: source()
            }),
            SourceError::Failed(_)
        ));
    }

    #[test]
    fn an_error_text_is_cut_to_the_detail_limit() {
        let long = "e".repeat(2 * DETAIL_LIMIT);
        let error = object_store::Error::Generic {
            store: "S3",
            source: long.into(),
        };
        let SourceError::Failed(text) = classify("get", "b", "k", &error) else {
            panic!("a generic failure is Failed");
        };
        assert_eq!(text.chars().count(), DETAIL_LIMIT);
    }

    #[test]
    fn a_key_the_crate_would_rewrite_is_refused() {
        for bad in [
            "",
            "/a.jpg",
            "a.jpg/",
            "a//b.jpg",
            "a/../b.jpg",
            "./b.jpg",
            "a\nb.jpg",
        ] {
            assert!(
                matches!(object_path(bad), Err(SourceError::BadKey { .. })),
                "{bad:?}"
            );
        }
        for good in ["a.jpg", "dir/a b#1%.JPG", "né/ü.jpg"] {
            assert_eq!(object_path(good).unwrap().as_ref(), good);
        }
    }

    #[test]
    fn the_client_builds_for_a_custom_endpoint_and_for_amazon() {
        let custom = SourceConfig {
            allowed: Allowlist::parse("b"),
            endpoint_url: Some("http://minio:9000".into()),
            region: Some("us-east-1".into()),
            path_style: true,
        };
        assert!(build_store(&custom, "b").is_ok());
        let amazon = SourceConfig {
            allowed: Allowlist::parse("b"),
            ..SourceConfig::default()
        };
        assert!(build_store(&amazon, "b").is_ok());
    }

    #[tokio::test]
    async fn head_and_open_read_an_allowed_object_and_refuse_the_rest() {
        let memory = Arc::new(InMemory::new());
        memory
            .put(
                &ObjectPath::from("p/a.jpg"),
                PutPayload::from_static(b"12345"),
            )
            .await
            .unwrap();
        let config = SourceConfig {
            allowed: Allowlist::parse("b/p/"),
            ..SourceConfig::default()
        };
        let sources = SourceObjects::from_stores(config, [("b".to_owned(), memory as Arc<_>)]);
        let info = sources.head("b", "p/a.jpg", None).await.unwrap();
        assert_eq!(info.size, 5);
        let (opened, mut body) = sources.open("b", "p/a.jpg", None).await.unwrap();
        assert_eq!(opened, info);
        let mut read = Vec::new();
        while let Some(chunk) = body.next().await {
            read.extend_from_slice(&chunk.unwrap());
        }
        assert_eq!(read, b"12345");
        assert!(matches!(
            sources.head("b", "p/none.jpg", None).await,
            Err(SourceError::Gone(_))
        ));
        assert!(matches!(
            sources.head("b", "q/a.jpg", None).await,
            Err(SourceError::NotAllowed { .. })
        ));
        assert!(matches!(
            sources.head("b", "p//a.jpg", None).await,
            Err(SourceError::BadKey { .. })
        ));
    }
}
