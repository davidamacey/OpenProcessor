//! The refusal a restarting engine serves.

use super::*;
use tokio::net::TcpListener;

use crate::front::Keepalive;
use crate::front::door::metrics::DoorMetrics;
use crate::health;
use crate::settings::Settings;

fn configs() -> (FrontConfig, ServeConfig) {
    (
        FrontConfig {
            max_in_flight: 4,
            request_deadline_seconds: 5.0,
        },
        ServeConfig {
            max_message_mib: 4,
            drain: Duration::from_millis(200),
            keepalive: Keepalive::default(),
        },
    )
}

#[tokio::test]
async fn every_refused_call_names_the_reason_and_the_wait_left() {
    let refused = Refused::new(
        "model pe_image_encoder: no current engine",
        Duration::from_secs(90),
    );
    assert!(!refused.ready() && !refused.lost());
    for why in [
        refused.index(false).await.expect_err("index").to_string(),
        refused.load("m").await.expect_err("load").to_string(),
        refused.message(),
    ] {
        assert!(
            why.contains("model pe_image_encoder: no current engine"),
            "{why}"
        );
        assert!(why.contains("the next start is in "), "{why}");
        assert!(why.contains("waiting to restart"), "{why}");
    }
    assert!(!refused.is_ready("pe_image_encoder"));
}

#[tokio::test]
async fn the_engine_is_live_but_not_ready_while_it_waits_and_the_wait_ends_by_itself() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let port = listener.local_addr().expect("an address").port();
    let (front, serve_config) = configs();
    let door = Door::open(None, &DoorMetrics::default()).expect("no file to read");
    let settings = Settings::from_lookup(&|_| None).expect("the defaults");
    let vision = Vision::from_settings(&settings, &|_| None).expect("the defaults");
    let held = tokio::spawn(async move {
        hold(
            Ports::inner(listener),
            &door,
            Arc::new(vision),
            front,
            serve_config,
            "the CUDA context was lost",
            Duration::from_millis(600),
        )
        .await
    });
    let ready = health::probe(port, Duration::from_secs(3), None)
        .await
        .expect("it answers");
    assert!(
        !ready,
        "the container's health check sees a refusal, not a ready engine"
    );
    let ended = held.await.expect("joins").expect("serves");
    assert_eq!(ended, Held::Elapsed);
}
