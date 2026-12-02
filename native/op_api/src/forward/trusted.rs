//! The peers whose `X-Forwarded-For` and `X-Forwarded-Proto` the front believes (chapter 13,
//! finding B3).
//!
//! Browsers reach the front through Cropwright's nginx, so the peer of every request is the nginx
//! container and the person's address is in the header nginx wrote (`X-Forwarded-For
//! $remote_addr`, which replaces whatever the client sent). Any other peer, a container of the
//! compose network or a LAN host that reaches the published port, could write the header itself,
//! so its value is never believed and the peer's own address is used.
//!
//! A trusted peer is a CIDR range or a service name. A name is resolved through the system
//! resolver (Docker's embedded DNS inside a compose network) when the front starts and again every
//! [`REFRESH_EVERY`], each lookup bounded by [`LOOKUP_TIMEOUT`], so no subnet is pinned: a pinned
//! subnet stops two stacks on one host from starting. A lookup that fails or times out leaves that
//! name with no address until the next refresh: the header is then not believed, never the other
//! way round. `src/core/client_ip.py` makes the same decision on the Python side with the same
//! interval.
//!
//! Lookups use tokio's `lookup_host`
//! (<https://docs.rs/tokio/1.54.1/tokio/net/fn.lookup_host.html>), and ranges `ipnet`
//! (<https://docs.rs/ipnet/2.12.2/ipnet/enum.IpNet.html>).

use std::collections::HashSet;
use std::net::IpAddr;
use std::sync::{Arc, RwLock, Weak};
use std::time::Duration;

use ipnet::IpNet;

/// How often the addresses of the service names are looked up again.
pub const REFRESH_EVERY: Duration = Duration::from_secs(30);
/// The most a lookup of one name may take.
pub const LOOKUP_TIMEOUT: Duration = Duration::from_secs(2);

/// Why a list of trusted peers is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidPeer(pub String);

impl std::fmt::Display for InvalidPeer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?} is neither an address range (10.0.0.0/8) nor a service name",
            self.0
        )
    }
}

impl std::error::Error for InvalidPeer {}

/// The trusted peers as configured: ranges and names, not yet resolved.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrustedSpec {
    nets: Vec<IpNet>,
    names: Vec<String>,
}

impl TrustedSpec {
    /// Read a comma separated list of ranges (`10.0.0.0/8`, `::1/128`), single addresses and
    /// service names. An empty list trusts nobody.
    ///
    /// # Errors
    ///
    /// [`InvalidPeer`] for an item that is none of those.
    pub fn parse(list: &str) -> Result<Self, InvalidPeer> {
        let mut spec = Self::default();
        for item in list.split(',').map(str::trim).filter(|i| !i.is_empty()) {
            if let Ok(net) = item.parse::<IpNet>() {
                spec.nets.push(net);
            } else if let Ok(address) = item.parse::<IpAddr>() {
                spec.nets.push(IpNet::from(address));
            } else if is_service_name(item) {
                spec.names.push(item.to_owned());
            } else {
                return Err(InvalidPeer(item.to_owned()));
            }
        }
        Ok(spec)
    }
}

/// The characters of a DNS label sequence, as `src/config/accounts.py` accepts a service name.
fn is_service_name(item: &str) -> bool {
    let bytes = item.as_bytes();
    let edge = |b: u8| b.is_ascii_alphanumeric();
    (1..=64).contains(&bytes.len())
        && edge(bytes[0])
        && edge(bytes[bytes.len() - 1])
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

struct Inner {
    nets: Vec<IpNet>,
    names: Vec<String>,
    resolved: RwLock<HashSet<IpAddr>>,
}

/// The peers the front believes, cheap to clone and shared by every request.
#[derive(Clone)]
pub struct TrustedFronts {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for TrustedFronts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrustedFronts")
            .field("nets", &self.inner.nets)
            .field("names", &self.inner.names)
            .finish_non_exhaustive()
    }
}

impl TrustedFronts {
    /// Resolve the names of `spec` once and keep them fresh from a task that ends when the last
    /// clone is dropped.
    pub async fn start(spec: &TrustedSpec) -> Self {
        let fronts = Self::fixed(spec);
        if !spec.names.is_empty() {
            fronts.refresh().await;
            tokio::spawn(refresh_loop(Arc::downgrade(&fronts.inner)));
        }
        fronts
    }

    /// The ranges of `spec` only: no name is resolved and nothing is refreshed.
    #[must_use]
    pub fn fixed(spec: &TrustedSpec) -> Self {
        Self {
            inner: Arc::new(Inner {
                nets: spec.nets.clone(),
                names: spec.names.clone(),
                resolved: RwLock::new(HashSet::new()),
            }),
        }
    }

    /// Whether the peer at `address` is trusted.
    #[must_use]
    pub fn contains(&self, address: IpAddr) -> bool {
        let address = address.to_canonical();
        self.inner.nets.iter().any(|net| net.contains(&address))
            || self
                .inner
                .resolved
                .read()
                .is_ok_and(|resolved| resolved.contains(&address))
    }

    /// Look the names up again and replace what was known.
    pub async fn refresh(&self) {
        refresh_inner(&self.inner).await;
    }
}

async fn refresh_inner(inner: &Inner) {
    let mut found = HashSet::new();
    for name in &inner.names {
        match tokio::time::timeout(LOOKUP_TIMEOUT, tokio::net::lookup_host((name.as_str(), 0)))
            .await
        {
            Ok(Ok(addresses)) => found.extend(addresses.map(|a| a.ip().to_canonical())),
            // A name that does not resolve is ordinary outside a compose network (a developer's
            // host) and while the front's peer is down; it only means its header is not believed.
            Ok(Err(error)) => {
                tracing::debug!(%name, %error, "a trusted front's name did not resolve");
            }
            Err(_) => tracing::warn!(%name, "the lookup of a trusted front's name timed out"),
        }
    }
    match inner.resolved.write() {
        Ok(mut resolved) => *resolved = found,
        Err(poisoned) => *poisoned.into_inner() = found,
    }
}

async fn refresh_loop(inner: Weak<Inner>) {
    loop {
        tokio::time::sleep(REFRESH_EVERY).await;
        let Some(inner) = inner.upgrade() else { return };
        refresh_inner(&inner).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn address(text: &str) -> IpAddr {
        text.parse().unwrap()
    }

    #[test]
    fn a_list_holds_ranges_addresses_and_service_names() {
        let spec = TrustedSpec::parse("10.0.0.0/8, 192.0.2.7 ,cropwright,::1/128,,").unwrap();
        assert_eq!(spec.nets.len(), 3);
        assert_eq!(spec.names, ["cropwright"]);
        assert_eq!(TrustedSpec::parse("").unwrap(), TrustedSpec::default());
    }

    #[test]
    fn an_item_that_is_neither_is_refused_by_name() {
        for bad in [
            "10.0.0.0/33",
            "not a name",
            "-lead",
            "trail-",
            "a/b",
            "x".repeat(65).as_str(),
        ] {
            assert!(TrustedSpec::parse(bad).is_err(), "{bad}");
        }
        let error = TrustedSpec::parse("fine,bad name").unwrap_err();
        assert!(error.to_string().contains("bad name"), "{error}");
    }

    #[tokio::test]
    async fn a_range_and_an_address_trust_their_members_and_a_mapped_v4_peer_counts_as_v4() {
        let fronts =
            TrustedFronts::start(&TrustedSpec::parse("10.1.0.0/16,192.0.2.7").unwrap()).await;
        assert!(fronts.contains(address("10.1.200.3")));
        assert!(fronts.contains(address("192.0.2.7")));
        assert!(fronts.contains(address("::ffff:192.0.2.7")));
        assert!(!fronts.contains(address("10.2.0.1")));
        assert!(!fronts.contains(address("192.0.2.8")));
    }

    #[tokio::test]
    async fn nobody_is_trusted_by_default() {
        let fronts = TrustedFronts::start(&TrustedSpec::default()).await;
        assert!(!fronts.contains(address("127.0.0.1")));
    }

    #[tokio::test]
    async fn a_name_resolves_and_a_name_that_does_not_trusts_nobody_without_a_panic() {
        let fronts = TrustedFronts::start(&TrustedSpec::parse("localhost").unwrap()).await;
        assert!(fronts.contains(address("127.0.0.1")) || fronts.contains(address("::1")));
        let missing =
            TrustedFronts::start(&TrustedSpec::parse("no-such-front.invalid").unwrap()).await;
        assert!(!missing.contains(address("127.0.0.1")));
    }

    #[tokio::test]
    async fn a_refresh_replaces_what_was_known() {
        let fronts = TrustedFronts::start(&TrustedSpec::parse("localhost").unwrap()).await;
        fronts
            .inner
            .resolved
            .write()
            .unwrap()
            .insert(address("203.0.113.5"));
        assert!(fronts.contains(address("203.0.113.5")));
        fronts.refresh().await;
        assert!(
            !fronts.contains(address("203.0.113.5")),
            "stale address kept"
        );
        assert!(fronts.contains(address("127.0.0.1")) || fronts.contains(address("::1")));
    }
}
