//! The words an image or a clip that starts with `fake:` gives the fake, the idiom of the engine's
//! own stub (`frame_engine/src/stub.rs`).

use std::time::Duration;

use op_vision_proto::reason::Reason;

const PREFIX: &[u8] = b"fake:";

/// What the input asks of the fake. Plain input asks nothing.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Steer {
    pub(crate) fail: Option<Reason>,
    pub(crate) hold: Duration,
    pub(crate) corrupt: bool,
    /// The time from which a clip has no frame that decodes.
    pub(crate) cut: Option<Duration>,
}

impl Steer {
    pub(crate) fn of(bytes: &[u8]) -> Self {
        let mut steer = Self::default();
        let Some(rest) = bytes.strip_prefix(PREFIX) else {
            return steer;
        };
        let words = rest.split(|byte| *byte == 0).next().unwrap_or_default();
        let words = std::str::from_utf8(words).unwrap_or_default();
        for word in words.split([' ', ',', '\n']) {
            match word.split_once('=') {
                Some(("fail", reason)) => steer.fail = reason.parse().ok(),
                Some(("hold_ms", ms)) => {
                    steer.hold = ms.parse().map_or(Duration::ZERO, Duration::from_millis);
                }
                Some(("cut_ms", ms)) => steer.cut = ms.parse().ok().map(Duration::from_millis),
                _ if word == "corrupt" => steer.corrupt = true,
                _ => {}
            }
        }
        steer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_marked_input_steers() {
        assert_eq!(Steer::of(b"hold_ms=5"), Steer::default());
        let steer = Steer::of(b"fake:fail=QUEUE_FULL hold_ms=5,corrupt cut_ms=7\0fail=DEADLINE");
        assert_eq!(steer.fail, Some(Reason::QueueFull));
        assert_eq!(steer.hold, Duration::from_millis(5));
        assert!(steer.corrupt);
        assert_eq!(steer.cut, Some(Duration::from_millis(7)));
    }
}
