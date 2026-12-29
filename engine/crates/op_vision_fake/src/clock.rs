//! The engine's own clock for a call. The library's timer answers `CANCELLED`, so this one ends the
//! call a little earlier with `DEADLINE_EXCEEDED` (`src/transport/service/grpc_timeout.rs` and
//! `src/status.rs` of tonic 0.14.9).

use std::time::Duration;

use op_vision_proto::v1beta1::Limits;
use tonic::metadata::MetadataMap;

const TIMEOUT_KEY: &str = "grpc-timeout";
/// The most the engine's clock runs ahead of the library's.
const MARGIN: Duration = Duration::from_millis(50);
/// Used where the limits state no longest deadline.
const LONGEST: Duration = Duration::from_secs(300);

/// A duration of the wire; a negative one is none. The sign is read before the conversion, which
/// negates the seconds and so overflows on the lowest number.
pub(crate) fn duration(value: Option<prost_types::Duration>) -> Option<Duration> {
    let value = value?.normalized();
    if value.seconds < 0 || value.nanos < 0 {
        return None;
    }
    Duration::try_from(value).ok()
}

/// The longest deadline the limits accept.
pub(crate) fn longest(limits: &Limits) -> Duration {
    duration(limits.max_deadline).unwrap_or(LONGEST)
}

/// `grpc-timeout`: at most eight digits and one unit (gRPC over HTTP/2, "Requests").
fn parse_timeout(value: &str) -> Option<Duration> {
    let (digits, unit) = value.split_at_checked(value.len().checked_sub(1)?)?;
    if digits.is_empty() || digits.len() > 8 {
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

/// How long the engine works on a call: the caller's deadline or the default, never above the
/// longest, less the margin.
pub(crate) fn budget(metadata: &MetadataMap, limits: &Limits) -> Duration {
    let longest = longest(limits);
    let asked = metadata
        .get(TIMEOUT_KEY)
        .and_then(|value| value.to_str().ok())
        .and_then(parse_timeout)
        .or_else(|| duration(limits.default_deadline))
        .map_or(longest, |asked| asked.min(longest));
    asked.saturating_sub(MARGIN.min(asked / 4))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_header_is_digits_and_one_unit() {
        assert_eq!(parse_timeout("200m"), Some(Duration::from_millis(200)));
        assert_eq!(parse_timeout("2S"), Some(Duration::from_secs(2)));
        assert_eq!(parse_timeout("1H"), Some(Duration::from_secs(3600)));
        for bad in ["", "m", "200", "123456789m", "2x", "é"] {
            assert_eq!(parse_timeout(bad), None, "{bad}");
        }
    }
}
