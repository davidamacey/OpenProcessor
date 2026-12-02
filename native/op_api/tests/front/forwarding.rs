//! What reaches the Python API and what comes back: the message, unchanged but for the hop.

use std::convert::Infallible;

use axum::body::{Body, Bytes};
use http::StatusCode;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::support::{
    bounded, get_internal, get_path, refusing_address, request, send, start_front, start_stub,
};

#[tokio::test]
async fn method_path_query_headers_and_body_reach_the_upstream_unchanged() {
    bounded(
        "method_path_query_headers_and_body_reach_the_upstream_unchanged",
        async {
            let (stub, _control) = start_stub().await;
            let front = start_front(stub, &[]).await;
            let sent = request(&front, "POST", "/echo/a%20b/c?x=1&y=%C3%A9&x=2")
                .header("content-type", "application/json")
                .header("x-custom", "one")
                .header("authorization", "Bearer t")
                .body(Body::from(r#"{"k":1}"#))
                .unwrap();
            let answer = send(sent).await;
            assert_eq!(answer.status, StatusCode::OK);
            assert_eq!(answer.headers["x-from-upstream"], "yes");
            let seen = answer.json();
            assert_eq!(seen["method"], "POST");
            assert_eq!(seen["target"], "/echo/a%20b/c?x=1&y=%C3%A9&x=2");
            assert_eq!(seen["body_len"], 7);
            assert_eq!(seen["headers"]["content-type"][0], "application/json");
            assert_eq!(seen["headers"]["x-custom"][0], "one");
            assert_eq!(seen["headers"]["authorization"][0], "Bearer t");
            front.stop().await;
        },
    )
    .await;
}

#[tokio::test]
async fn every_method_is_forwarded_and_a_status_and_body_come_back_as_they_are() {
    bounded(
        "every_method_is_forwarded_and_a_status_and_body_come_back_as_they_are",
        async {
            let (stub, _control) = start_stub().await;
            let front = start_front(stub, &[]).await;
            for method in ["GET", "PUT", "PATCH", "DELETE", "OPTIONS"] {
                let seen = send(
                    request(&front, method, "/echo")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await;
                assert_eq!(seen.json()["method"], method);
            }
            for code in [201_u16, 404, 422, 500, 503] {
                let answer = get_path(&front, &format!("/status/{code}")).await;
                assert_eq!(answer.status.as_u16(), code);
                assert_eq!(&answer.body[..], b"stub says so");
            }
            front.stop().await;
        },
    )
    .await;
}

#[tokio::test]
async fn hop_by_hop_fields_of_the_request_are_not_sent_on_and_the_others_are() {
    bounded(
        "hop_by_hop_fields_of_the_request_are_not_sent_on_and_the_others_are",
        async {
            let (stub, _control) = start_stub().await;
            let front = start_front(stub, &[]).await;
            let sent = request(&front, "GET", "/echo")
                .header("connection", "x-drop-me, upgrade")
                .header("upgrade", "websocket")
                .header("x-drop-me", "1")
                .header("te", "trailers")
                .header("keep-alive", "timeout=1")
                .header("proxy-authorization", "x")
                .header("x-keep", "1")
                .body(Body::empty())
                .unwrap();
            let answer = send(sent).await;
            assert_eq!(
                answer.status,
                StatusCode::OK,
                "an upgrade request is answered as a plain request"
            );
            let headers = answer.json()["headers"].clone();
            for gone in [
                "connection",
                "upgrade",
                "x-drop-me",
                "te",
                "keep-alive",
                "proxy-authorization",
            ] {
                assert!(
                    headers.get(gone).is_none(),
                    "{gone} reached the upstream: {headers}"
                );
            }
            assert_eq!(headers["x-keep"][0], "1");
            front.stop().await;
        },
    )
    .await;
}

#[tokio::test]
async fn the_response_loses_its_hop_by_hop_fields_and_keeps_every_cookie() {
    bounded(
        "the_response_loses_its_hop_by_hop_fields_and_keeps_every_cookie",
        async {
            let (stub, _control) = start_stub().await;
            let front = start_front(stub, &[]).await;
            let answer = get_path(&front, "/headers-out").await;
            assert_eq!(&answer.body[..], b"body");
            assert!(answer.headers.get("x-secret").is_none());
            assert!(answer.headers.get("keep-alive").is_none());
            let cookies: Vec<_> = answer.headers.get_all("set-cookie").iter().collect();
            assert_eq!(cookies, ["a=1", "b=2"]);
            front.stop().await;
        },
    )
    .await;
}

/// The video routes answer for nginx in front (X-Accel-Redirect): the front must pass the proxy's
/// `X-Accel-Support` to the Python API and the redirect answer back, header for header, with an
/// empty body. Neither is a hop-by-hop field, so the forwarder has nothing to do with them.
#[tokio::test]
async fn the_accel_support_request_header_and_the_redirect_answer_pass_unchanged() {
    bounded(
        "the_accel_support_request_header_and_the_redirect_answer_pass_unchanged",
        async {
            let (stub, _control) = start_stub().await;
            let front = start_front(stub, &[]).await;

            let redirected = send(
                request(&front, "GET", "/accel")
                    .header("x-accel-support", "x-accel-redirect")
                    .header("range", "bytes=0-99")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
            assert_eq!(redirected.status, StatusCode::OK);
            assert!(redirected.body.is_empty());
            let expected = [
                ("x-accel-redirect", "/_op_store/projects/7/seg_00001.m4s"),
                ("content-type", "video/mp4"),
                ("cache-control", "private, max-age=3600"),
                ("content-disposition", "inline; filename=\"a.mp4\""),
            ];
            for (name, value) in expected {
                assert_eq!(redirected.headers[name], value, "{name}");
            }

            let streamed = get_path(&front, "/accel").await;
            assert_eq!(&streamed.body[..], b"streamed by the API");
            assert!(streamed.headers.get("x-accel-redirect").is_none());
            front.stop().await;
        },
    )
    .await;
}

#[tokio::test]
async fn the_upstream_sees_the_host_and_forwarded_fields_the_origin_rule_reads_and_the_peer_as_the_client()
 {
    bounded("the_upstream_sees_the_host_and_forwarded_fields_the_origin_rule_reads_and_the_peer_as_the_client", async {
    let (stub, _control) = start_stub().await;
    let front = start_front(stub, &[]).await;
    let sent = request(&front, "GET", "/echo")
        .header("host", "photos.test:5184")
        .header("x-forwarded-host", "gallery.test")
        .header("x-forwarded-for", "203.0.113.9")
        .header("x-forwarded-for", "198.51.100.2")
        .body(Body::empty())
        .unwrap();
    let headers = send(sent).await.json()["headers"].clone();
    assert_eq!(headers["host"][0], "photos.test:5184");
    assert_eq!(headers["x-forwarded-host"][0], "gallery.test");
    assert_eq!(
        headers["x-forwarded-for"],
        serde_json::json!(["127.0.0.1"]),
        "a client-supplied chain is dropped: the front is the edge and says who connected"
    );
    assert_eq!(headers["x-forwarded-proto"][0], "http");
    front.stop().await;
    })
    .await;
}

/// What the upstream saw of `x-forwarded-for` and `x-forwarded-proto` for a request from the
/// test client (peer `127.0.0.1`) that sent `sent`, through a front that trusts `trusted`.
async fn forwarded_seen(trusted: &str, sent: &[(&str, &str)]) -> (Vec<String>, Vec<String>) {
    let (stub, _control) = start_stub().await;
    let front = start_front(stub, &[("OP_API_TRUSTED_FRONTS", trusted)]).await;
    let mut builder = request(&front, "GET", "/echo");
    for (name, value) in sent {
        builder = builder.header(*name, *value);
    }
    let seen = send(builder.body(Body::empty()).unwrap()).await.json()["headers"].clone();
    front.stop().await;
    let list = |name: &str| -> Vec<String> {
        seen[name]
            .as_array()
            .map(|all| all.iter().map(|v| v.as_str().unwrap().to_owned()).collect())
            .unwrap_or_default()
    };
    (list("x-forwarded-for"), list("x-forwarded-proto"))
}

#[tokio::test]
async fn a_trusted_peer_keeps_a_one_address_header_and_its_scheme() {
    bounded(
        "a_trusted_peer_keeps_a_one_address_header_and_its_scheme",
        async {
            let sent = [
                ("x-forwarded-for", "203.0.113.9"),
                ("x-forwarded-proto", "https"),
            ];
            let (address, proto) = forwarded_seen("127.0.0.0/8", &sent).await;
            assert_eq!(address, ["203.0.113.9"]);
            assert_eq!(proto, ["https"]);
        },
    )
    .await;
}

#[tokio::test]
async fn a_trusted_peer_with_a_chain_or_garbage_gets_the_peers_address() {
    bounded(
        "a_trusted_peer_with_a_chain_or_garbage_gets_the_peers_address",
        async {
            for bad in [
                "203.0.113.9, 198.51.100.2",
                "not an address",
                "203.0.113.9,",
            ] {
                let (address, proto) =
                    forwarded_seen("127.0.0.1", &[("x-forwarded-for", bad)]).await;
                assert_eq!(address, ["127.0.0.1"], "{bad}");
                assert_eq!(proto, ["http"], "{bad}");
            }
        },
    )
    .await;
}

#[tokio::test]
async fn an_untrusted_peers_header_is_overwritten_and_its_https_claim_becomes_http() {
    bounded("an_untrusted_peers_header_is_overwritten", async {
        let sent = [
            ("x-forwarded-for", "203.0.113.9"),
            ("x-forwarded-proto", "https"),
        ];
        for trusted in ["10.0.0.0/8", ""] {
            let (address, proto) = forwarded_seen(trusted, &sent).await;
            assert_eq!(address, ["127.0.0.1"], "{trusted:?}");
            assert_eq!(proto, ["http"], "{trusted:?}");
        }
    })
    .await;
}

#[tokio::test]
async fn a_name_that_resolves_to_the_peer_is_trusted_and_one_that_does_not_is_not() {
    bounded("a_name_that_resolves_to_the_peer_is_trusted", async {
        let sent = [("x-forwarded-for", "203.0.113.9")];
        let (address, _) = forwarded_seen("localhost", &sent).await;
        assert_eq!(address, ["203.0.113.9"]);
        let (address, _) = forwarded_seen("no-such-front.invalid", &sent).await;
        assert_eq!(address, ["127.0.0.1"]);
    })
    .await;
}

#[tokio::test]
async fn a_set_cookie_and_a_cache_control_of_pythons_answer_reach_the_browser_unchanged() {
    bounded(
        "a_set_cookie_and_a_cache_control_reach_the_browser",
        async {
            let (stub, _control) = start_stub().await;
            let front = start_front(stub, &[]).await;
            let answer = get_path(&front, "/session-out").await;
            let cookies: Vec<_> = answer.headers.get_all("set-cookie").iter().collect();
            assert_eq!(
                cookies,
                ["__Host-op_session=t; Secure; HttpOnly; SameSite=Lax; Path=/; Max-Age=60"]
            );
            assert_eq!(answer.headers["cache-control"], "no-store");
            front.stop().await;
        },
    )
    .await;
}

#[tokio::test]
async fn a_body_with_a_length_keeps_it_and_one_without_is_sent_chunked() {
    bounded(
        "a_body_with_a_length_keeps_it_and_one_without_is_sent_chunked",
        async {
            let (stub, _control) = start_stub().await;
            let front = start_front(stub, &[]).await;
            let sized = send(
                request(&front, "POST", "/echo")
                    .body(Body::from("12345"))
                    .unwrap(),
            )
            .await
            .json();
            assert_eq!(sized["headers"]["content-length"][0], "5");
            assert!(sized["headers"].get("transfer-encoding").is_none());
            assert_eq!(sized["body_len"], 5);

            let (sender, receiver) = mpsc::channel::<Result<Bytes, Infallible>>(2);
            sender.send(Ok(Bytes::from_static(b"abc"))).await.unwrap();
            sender.send(Ok(Bytes::from_static(b"de"))).await.unwrap();
            drop(sender);
            let unsized_ = send(
                request(&front, "POST", "/echo")
                    .body(Body::from_stream(ReceiverStream::new(receiver)))
                    .unwrap(),
            )
            .await
            .json();
            assert_eq!(unsized_["headers"]["transfer-encoding"][0], "chunked");
            assert!(unsized_["headers"].get("content-length").is_none());
            assert_eq!(unsized_["body_len"], 5);
            front.stop().await;
        },
    )
    .await;
}

#[tokio::test]
async fn an_upstream_that_cannot_be_reached_is_a_503_with_retry_after_and_is_counted() {
    bounded(
        "an_upstream_that_cannot_be_reached_is_a_503_with_retry_after_and_is_counted",
        async {
            let (_refusing, nobody_home) = refusing_address();
            let front = start_front(nobody_home, &[]).await;
            let answer = get_path(&front, "/echo").await;
            assert_eq!(answer.status, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(answer.headers["retry-after"], "5");
            let body = answer.json();
            assert!(body["detail"].is_string(), "{body}");
            assert_eq!(
                body["request_id"],
                answer.headers["x-request-id"].to_str().unwrap()
            );
            let metrics = get_internal(&front, "/metrics/front").await;
            let text = String::from_utf8_lossy(&metrics.body);
            assert!(
                text.contains("op_api_forward_failures_total{reason=\"connect\"} 1"),
                "{text}"
            );
            front.stop().await;
        },
    )
    .await;
}
