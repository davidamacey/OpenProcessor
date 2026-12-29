//! `op.vision.v1beta1` over the stub pipeline, by its own client through the door (plan 38, card
//! `svc-adapter`): every method that is built, what `Capabilities` says of them, and every way a call
//! ends early. No card and no model weights.

#[path = "../door_host/mod.rs"]
#[expect(
    dead_code,
    reason = "the host is shared with the tests of the door, which use the rest"
)]
mod door_host;

mod calls;
mod capabilities;
mod clip_process;
mod clips;
mod host;
mod log;
mod masks;
mod memory;
mod methods;
mod on_demand;
mod plates;
mod segmenter;
mod text;
mod words;
