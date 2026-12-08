//! What the forwarder does to the header sets of a request and its response.
//!
//! Hop-by-hop fields describe one connection, not the message, so a proxy removes them and each
//! connection gets its own (RFC 9110 section 7.6.1,
//! <https://www.rfc-editor.org/rfc/rfc9110#section-7.6.1>): `Connection`, `Keep-Alive`,
//! `Proxy-Authenticate`, `Proxy-Authorization`, `TE`, `Trailer`, `Transfer-Encoding`, `Upgrade`
//! (and the older `Proxy-Connection`), plus every field name the `Connection` field lists.
//!
//! A body streams through without being measured, so its framing is each hop's own:
//!
//! - `Transfer-Encoding` is removed on both sides; hyper's server has already decoded a chunked
//!   request body, and the client side chunks it again when the length is not known.
//! - `Content-Length` is kept as it came. hyper sends a body whose length is known with that
//!   length and checks the byte count while streaming, so a body that is longer or shorter than
//!   it says fails the request; nothing is buffered to count.

use std::net::IpAddr;

use http::HeaderMap;
use http::header::{
    AUTHORIZATION, CONNECTION, CONTENT_LENGTH, COOKIE, HOST, HeaderName, HeaderValue, ORIGIN,
    PROXY_AUTHENTICATE, PROXY_AUTHORIZATION, TE, TRAILER, TRANSFER_ENCODING, UPGRADE, USER_AGENT,
};

use super::trusted::TrustedFronts;
use crate::middleware::request_id::X_REQUEST_ID;

const KEEP_ALIVE: HeaderName = HeaderName::from_static("keep-alive");
const PROXY_CONNECTION: HeaderName = HeaderName::from_static("proxy-connection");
const X_FORWARDED_FOR: HeaderName = HeaderName::from_static("x-forwarded-for");
const X_FORWARDED_PROTO: HeaderName = HeaderName::from_static("x-forwarded-proto");
const SEC_FETCH_SITE: HeaderName = HeaderName::from_static("sec-fetch-site");

/// What the front's own calls to Python carry of the request they act for: the person's
/// credential and origin, which Python reads as the request's own (`INTERFACE.md` chapter 13,
/// section 6, finding D11), the browser's name for the log and the id that ties the calls to one
/// request. Nothing else of the request is sent on.
const CALL_FIELDS: [HeaderName; 6] = [
    COOKIE,
    AUTHORIZATION,
    ORIGIN,
    SEC_FETCH_SITE,
    USER_AGENT,
    X_REQUEST_ID,
];

const HOP_BY_HOP: [HeaderName; 9] = [
    CONNECTION,
    KEEP_ALIVE,
    PROXY_AUTHENTICATE,
    PROXY_AUTHORIZATION,
    TE,
    TRAILER,
    TRANSFER_ENCODING,
    UPGRADE,
    PROXY_CONNECTION,
];

/// Fields a `Connection` list may not take away: the ones the message cannot be understood
/// without, and the id that ties the request to its logs.
const KEPT_EVEN_IF_LISTED: [HeaderName; 3] = [HOST, CONTENT_LENGTH, X_REQUEST_ID];

/// Remove the hop-by-hop fields, and the fields the `Connection` field names.
pub fn strip_hop_by_hop(headers: &mut HeaderMap) {
    let listed: Vec<HeaderName> = headers
        .get_all(CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .filter_map(|token| HeaderName::from_bytes(token.trim().as_bytes()).ok())
        .filter(|name| !KEPT_EVEN_IF_LISTED.contains(name))
        .collect();
    for name in HOP_BY_HOP.iter().chain(&listed) {
        headers.remove(name);
    }
}

/// Tell the Python API who connected: `X-Forwarded-For` is one address and `X-Forwarded-Proto` is
/// `http` or `https` (chapter 13, finding B3).
///
/// The front is the edge for a client that reaches it directly, so a header such a client wrote is
/// never believed: `X-Forwarded-For` is the peer's own address and `X-Forwarded-Proto` is `http`
/// (a LAN client must not be able to claim `https`, which the `https_required` guard reads). Only
/// a peer in `trusted` (Cropwright's nginx, which replaces both headers with what it saw) is
/// believed, and its `X-Forwarded-For` only when it is exactly one valid address; any chain or
/// garbage is replaced by the peer's address. uvicorn runs with `--no-proxy-headers` and
/// `src/core/client_ip.py` decides again from the peer of the front, so a client's own header never
/// chooses its address. `Host` and `X-Forwarded-Host` are left as the client sent them, which is
/// also what `src/core/request_origin.py` reads.
///
/// Call it after [`strip_hop_by_hop`]: a client that names `X-Forwarded-For` in `Connection`
/// must not be able to make the proxy drop its own entry.
pub fn add_forwarded(headers: &mut HeaderMap, peer: IpAddr, trusted: &TrustedFronts) {
    let address = client_address(headers, peer, trusted);
    let proto = forwarded_proto(headers, peer, trusted);
    if let Ok(value) = HeaderValue::from_str(&address.to_string()) {
        headers.insert(X_FORWARDED_FOR, value);
    }
    headers.insert(X_FORWARDED_PROTO, HeaderValue::from_static(proto));
}

/// The address of the person: the one address a trusted peer wrote, else the peer's own.
#[must_use]
pub fn client_address(headers: &HeaderMap, peer: IpAddr, trusted: &TrustedFronts) -> IpAddr {
    let peer = peer.to_canonical();
    if trusted.contains(peer)
        && let Some(address) = single_address(headers)
    {
        return address;
    }
    peer
}

/// Exactly one `X-Forwarded-For` field holding exactly one address.
fn single_address(headers: &HeaderMap) -> Option<IpAddr> {
    let mut values = headers.get_all(X_FORWARDED_FOR).iter();
    let only = values.next()?;
    if values.next().is_some() {
        return None;
    }
    let text = only.to_str().ok()?.trim().trim_matches(['[', ']']);
    text.parse::<IpAddr>().ok().map(|a| a.to_canonical())
}

fn forwarded_proto(headers: &HeaderMap, peer: IpAddr, trusted: &TrustedFronts) -> &'static str {
    if !trusted.contains(peer) {
        return "http";
    }
    let mut values = headers.get_all(X_FORWARDED_PROTO).iter();
    match (values.next().and_then(|v| v.to_str().ok()), values.next()) {
        (Some(v), None) if v.trim().eq_ignore_ascii_case("https") => "https",
        _ => "http",
    }
}

/// The fields of `request` a call the front makes to Python for it carries (`CALL_FIELDS`), and
/// `X-Forwarded-For` with the client's address ([`client_address`]), which Python only logs and
/// counts (it believes it only from the front's own address and never uses it to tell who the
/// person is).
#[must_use]
pub fn for_call(request: &HeaderMap, peer: IpAddr, trusted: &TrustedFronts) -> HeaderMap {
    let mut out = HeaderMap::new();
    for name in &CALL_FIELDS {
        for value in request.get_all(name) {
            out.append(name.clone(), value.clone());
        }
    }
    if let Ok(value) = HeaderValue::from_str(&client_address(request, peer, trusted).to_string()) {
        out.insert(X_FORWARDED_FOR, value);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::trusted::TrustedSpec;
    use super::*;

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.append(
                HeaderName::from_bytes(name.as_bytes()).unwrap(),
                HeaderValue::from_str(value).unwrap(),
            );
        }
        map
    }

    #[test]
    fn the_standard_hop_by_hop_fields_go_and_the_rest_stay() {
        let mut map = headers(&[
            ("connection", "keep-alive"),
            ("keep-alive", "timeout=5"),
            ("proxy-authorization", "x"),
            ("te", "trailers"),
            ("trailer", "x-t"),
            ("transfer-encoding", "chunked"),
            ("upgrade", "websocket"),
            ("proxy-connection", "keep-alive"),
            ("accept", "*/*"),
            ("content-length", "5"),
            ("authorization", "Bearer t"),
        ]);
        strip_hop_by_hop(&mut map);
        let left: Vec<&str> = map.keys().map(HeaderName::as_str).collect();
        assert_eq!(left.len(), 3, "{left:?}");
        for kept in ["accept", "content-length", "authorization"] {
            assert!(map.contains_key(kept), "{kept}");
        }
    }

    #[test]
    fn a_field_the_connection_field_names_goes_with_it() {
        let mut map = headers(&[
            ("connection", "close, X-Private, x-other"),
            ("x-private", "1"),
            ("x-other", "2"),
            ("x-kept", "3"),
        ]);
        strip_hop_by_hop(&mut map);
        assert!(map.contains_key("x-kept"));
        assert!(!map.contains_key("x-private") && !map.contains_key("x-other"));
    }

    #[test]
    fn the_connection_field_cannot_take_away_the_host_length_or_request_id() {
        let mut map = headers(&[
            ("connection", "host, content-length, x-request-id"),
            ("host", "example.test"),
            ("content-length", "3"),
            ("x-request-id", "abc"),
        ]);
        strip_hop_by_hop(&mut map);
        for kept in ["host", "content-length", "x-request-id"] {
            assert!(map.contains_key(kept), "{kept}");
        }
    }

    #[test]
    fn a_call_carries_the_credential_and_origin_fields_and_the_address_and_nothing_else() {
        let map = headers(&[
            ("cookie", "__Host-op_session=t"),
            ("cookie", "other=1"),
            ("authorization", "Bearer k"),
            ("origin", "https://photos.example.test"),
            ("sec-fetch-site", "same-origin"),
            ("user-agent", "agent/1"),
            ("x-request-id", "abc"),
            ("x-forwarded-for", "203.0.113.9"),
            ("content-type", "multipart/form-data"),
            ("content-length", "99"),
            ("host", "example.test"),
        ]);
        let out = for_call(&map, "192.0.2.7".parse().unwrap(), &trusting(""));
        let mut names: Vec<&str> = out.keys().map(HeaderName::as_str).collect();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                "authorization",
                "cookie",
                "origin",
                "sec-fetch-site",
                "user-agent",
                "x-forwarded-for",
                "x-request-id"
            ]
        );
        assert_eq!(out.get_all("cookie").iter().count(), 2);
        assert_eq!(out["x-forwarded-for"], "192.0.2.7");
    }

    fn trusting(list: &str) -> TrustedFronts {
        TrustedFronts::fixed(&TrustedSpec::parse(list).unwrap())
    }

    fn forwarded(
        pairs: &[(&str, &str)],
        peer: &str,
        trusted: &TrustedFronts,
    ) -> (HeaderMap, HeaderMap) {
        let mut map = headers(pairs);
        let sent = map.clone();
        add_forwarded(&mut map, peer.parse().unwrap(), trusted);
        (map, for_call(&sent, peer.parse().unwrap(), trusted))
    }

    #[test]
    fn a_trusted_peer_keeps_a_one_address_header() {
        let nginx = trusting("172.18.0.0/16");
        let (map, call) = forwarded(&[("x-forwarded-for", "203.0.113.9")], "172.18.0.5", &nginx);
        assert_eq!(map["x-forwarded-for"], "203.0.113.9");
        assert_eq!(call["x-forwarded-for"], "203.0.113.9");
        let (map, _) = forwarded(
            &[("x-forwarded-for", "[2001:db8::7]")],
            "172.18.0.5",
            &nginx,
        );
        assert_eq!(map["x-forwarded-for"], "2001:db8::7");
    }

    #[test]
    fn a_trusted_peer_with_a_chain_or_garbage_gets_the_peers_address() {
        let nginx = trusting("172.18.0.0/16");
        for sent in [
            vec![("x-forwarded-for", "203.0.113.9, 198.51.100.2")],
            vec![
                ("x-forwarded-for", "203.0.113.9"),
                ("x-forwarded-for", "198.51.100.2"),
            ],
            vec![("x-forwarded-for", "not an address")],
            vec![("x-forwarded-for", "")],
            vec![],
        ] {
            let (map, call) = forwarded(&sent, "172.18.0.5", &nginx);
            assert_eq!(map.get_all("x-forwarded-for").iter().count(), 1, "{sent:?}");
            assert_eq!(map["x-forwarded-for"], "172.18.0.5", "{sent:?}");
            assert_eq!(call["x-forwarded-for"], "172.18.0.5", "{sent:?}");
        }
    }

    #[test]
    fn an_untrusted_peers_header_is_overwritten_with_its_own_address() {
        let nginx = trusting("172.18.0.0/16");
        let (map, call) = forwarded(
            &[
                ("x-forwarded-for", "203.0.113.9"),
                ("x-forwarded-for", "198.51.100.2"),
            ],
            "192.0.2.7",
            &nginx,
        );
        let seen: Vec<_> = map.get_all("x-forwarded-for").iter().collect();
        assert_eq!(seen, ["192.0.2.7"]);
        assert_eq!(call["x-forwarded-for"], "192.0.2.7");
        let (map, _) = forwarded(
            &[("x-forwarded-for", "203.0.113.9")],
            "192.0.2.7",
            &trusting(""),
        );
        assert_eq!(
            map["x-forwarded-for"], "192.0.2.7",
            "an empty list trusts nobody"
        );
    }

    #[test]
    fn an_untrusted_proto_is_http_whatever_it_claims_and_a_trusted_one_is_kept() {
        let nginx = trusting("172.18.0.0/16");
        let (map, _) = forwarded(&[("x-forwarded-proto", "https")], "192.0.2.7", &nginx);
        assert_eq!(map["x-forwarded-proto"], "http");
        let (map, _) = forwarded(&[("x-forwarded-proto", "https")], "172.18.0.5", &nginx);
        assert_eq!(map["x-forwarded-proto"], "https");
        let (map, _) = forwarded(&[("x-forwarded-proto", "HTTPS")], "172.18.0.5", &nginx);
        assert_eq!(map["x-forwarded-proto"], "https");
        for odd in ["gopher", "https, http", ""] {
            let (map, _) = forwarded(&[("x-forwarded-proto", odd)], "172.18.0.5", &nginx);
            assert_eq!(map["x-forwarded-proto"], "http", "{odd:?}");
        }
        let (map, _) = forwarded(&[], "172.18.0.5", &nginx);
        assert_eq!(map["x-forwarded-proto"], "http");
    }

    #[test]
    fn a_mapped_address_is_written_as_v4_and_the_host_fields_pass() {
        let mut map = headers(&[("x-forwarded-host", "photos.test")]);
        add_forwarded(&mut map, "::ffff:192.0.2.7".parse().unwrap(), &trusting(""));
        assert_eq!(map["x-forwarded-host"], "photos.test");
        assert_eq!(map["x-forwarded-for"], "192.0.2.7");
        let nginx = trusting("192.0.2.0/24");
        let (map, _) = forwarded(
            &[("x-forwarded-for", "203.0.113.9")],
            "::ffff:192.0.2.7",
            &nginx,
        );
        assert_eq!(
            map["x-forwarded-for"], "203.0.113.9",
            "a mapped peer is judged as v4"
        );
    }
}
