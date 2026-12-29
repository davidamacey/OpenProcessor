//! The engine's own clock for a call. The server library's timer answers `CANCELLED`, so this one
//! ends the call a little before the caller's deadline with `DEADLINE_EXCEEDED`
//! (`src/transport/service/grpc_timeout.rs` and `src/status.rs` of tonic 0.14.9; the library
//! does not export its parser of the header).

use std::time::Duration;

use crate::pb::Limits;

const TIMEOUT_HEADER: &str = "grpc-timeout";
/// The most the engine's clock runs ahead of the caller's.
const MARGIN: Duration = Duration::from_millis(50);
/// The deadline of a call that sets none, where the limits state none.
const DEFAULT: Duration = Duration::from_secs(30);
/// The longest deadline, where the limits state none.
const LONGEST: Duration = Duration::from_secs(300);

/// `grpc-timeout`: one to eight digits and one unit (gRPC over HTTP/2, "Requests").
fn parse_timeout(value: &str) -> Option<Duration> {
    let (digits, unit) = value.split_at_checked(value.len().checked_sub(1)?)?;
    if digits.is_empty() || digits.len() > 8 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let count: u64 = digits.parse().ok()?;
    match unit {
        "H" => Some(Duration::from_secs(count * 3600)),
        "M" => Some(Duration::from_secs(count * 60)),
        "S" => Some(Duration::from_secs(count)),
        "m" => Some(Duration::from_millis(count)),
        "u" => Some(Duration::from_micros(count)),
        "n" => Some(Duration::from_nanos(count)),
        _ => None,
    }
}

/// A limit of the wire; unset, zero or negative is `unset`.
fn limit(value: Option<prost_types::Duration>, unset: Duration) -> Duration {
    value
        .and_then(|value| Duration::try_from(value).ok())
        .filter(|value| !value.is_zero())
        .unwrap_or(unset)
}

/// How long the engine works on a call: the caller's deadline, or the default where it sets none,
/// never above the longest, ended 50 ms early. A deadline under 200 ms gives up a quarter of
/// itself instead, so that a short call is not refused before it starts.
pub fn budget(metadata: &http::HeaderMap, limits: &Limits) -> Duration {
    let asked = metadata
        .get(TIMEOUT_HEADER)
        .and_then(|value| value.to_str().ok())
        .and_then(parse_timeout)
        .unwrap_or_else(|| limit(limits.default_deadline, DEFAULT))
        .min(limit(limits.max_deadline, LONGEST));
    asked.saturating_sub(MARGIN.min(asked / 4))
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn seconds(seconds: i64) -> prost_types::Duration {
        prost_types::Duration { seconds, nanos: 0 }
    }

    fn limits() -> Limits {
        Limits {
            default_deadline: Some(seconds(10)),
            max_deadline: Some(seconds(20)),
            ..Limits::default()
        }
    }

    fn sent(value: &str) -> http::HeaderMap {
        let mut headers = http::HeaderMap::new();
        headers.insert(TIMEOUT_HEADER, value.parse().unwrap());
        headers
    }

    const fn millis(count: u64) -> Duration {
        Duration::from_millis(count)
    }

    #[test]
    fn the_header_is_digits_and_one_unit() {
        assert_eq!(parse_timeout("200m"), Some(millis(200)));
        assert_eq!(parse_timeout("2S"), Some(Duration::from_secs(2)));
        assert_eq!(parse_timeout("1H"), Some(Duration::from_secs(3600)));
        for bad in ["", "m", "200", "123456789m", "+5S", "2x", "é"] {
            assert_eq!(parse_timeout(bad), None, "{bad}");
        }
    }

    #[test]
    fn the_engine_ends_50_ms_before_the_caller() {
        assert_eq!(budget(&sent("2S"), &limits()), millis(1950));
        assert_eq!(budget(&sent("100m"), &limits()), millis(75));
    }

    #[test]
    fn a_call_with_no_readable_deadline_gets_the_default() {
        assert_eq!(budget(&http::HeaderMap::new(), &limits()), millis(9950));
        assert_eq!(budget(&sent("soon"), &limits()), millis(9950));
    }

    #[test]
    fn a_long_deadline_is_cut_to_the_longest() {
        assert_eq!(budget(&sent("1H"), &limits()), millis(19_950));
    }

    #[test]
    fn unset_limits_are_30_and_300_seconds() {
        let unset = Limits::default();
        assert_eq!(budget(&http::HeaderMap::new(), &unset), millis(29_950));
        assert_eq!(budget(&sent("1H"), &unset), millis(299_950));
    }
}
