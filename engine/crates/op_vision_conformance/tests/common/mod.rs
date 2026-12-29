//! A fake on a loopback listener and the whole kit run against it.

#![expect(
    clippy::unwrap_used,
    reason = "the helpers outside #[test] functions are test code too"
)]

use op_vision_conformance::{Inputs, Options, Report, Target, run};
use op_vision_fake::{ClientConfig, DEMO_KEY, DEMO_KEY_BYTES, FakeConfig, serve};

const NAME: &str = "kit";
const SECRET: &str = "a-test-secret";

pub fn config() -> FakeConfig {
    let mut client = ClientConfig::new(NAME, SECRET);
    // a folder inside one the engine was given
    client.mounts.push("projects/seven".to_owned());
    FakeConfig::new(vec![client])
}

pub async fn kit(config: FakeConfig) -> Report {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        serve(config, listener, std::future::pending())
            .await
            .unwrap();
    });
    let target = Target {
        address: format!("http://{address}"),
        client: NAME.to_owned(),
        secret: SECRET.to_owned(),
        class: None,
        ca_certificate: None,
    };
    let inputs = Inputs {
        images: vec![b"a conformance image".to_vec()],
        clip: Some(vec![5; 100_000]),
        key: Some((DEMO_KEY.to_owned(), DEMO_KEY_BYTES)),
    };
    let options = Options {
        only: Vec::new(),
        layer_1: false,
    };
    run(target, inputs, options).await.unwrap()
}
