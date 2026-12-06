//! The `Range` and `If-Range` request headers of a stored file's send, by RFC 9110
//! (<https://www.rfc-editor.org/rfc/rfc9110#section-14>, <https://www.rfc-editor.org/rfc/rfc9110#section-13.1.5>).
//!
//! A media element asks for one byte range, so only one is served: a request with several ranges
//! is answered for its first (the rule of `SingleRangeFileResponse` in the Python API). A value
//! that is not a valid `bytes` range set is ignored, which answers the whole object.

use std::ops::Range;

use axum::body::Bytes;
use http::HeaderValue;
use op_storage::originals::ByteRange;

/// The first range of a `Range` header, `None` when the header is not a `bytes` range set the
/// server understands (another unit, no `=`, a non-number, an end before its start, an empty
/// spec): the request is then answered as if it had no range.
#[must_use]
pub fn parse(value: &HeaderValue) -> Option<ByteRange> {
    let (unit, set) = value.to_str().ok()?.split_once('=')?;
    if !unit.trim().eq_ignore_ascii_case("bytes") {
        return None;
    }
    let (start, end) = set.split(',').next()?.trim().split_once('-')?;
    match (start, end) {
        ("", "") => None,
        ("", length) => number(length).map(ByteRange::Suffix),
        (start, "") => Some(ByteRange::Span {
            start: number(start)?,
            end_inclusive: None,
        }),
        (start, end) => {
            let (start, end) = (number(start)?, number(end)?);
            (end >= start).then_some(ByteRange::Span {
                start,
                end_inclusive: Some(end),
            })
        }
    }
}

fn number(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// Whether an `If-Range` header lets the `Range` stand: only an entity tag equal to the answer's
/// `etag` does, by the strong comparison (a weak tag never matches, RFC 9110 section 13.1.5). A
/// date, any other tag, or no `etag` on the answer means the whole object is sent.
#[must_use]
pub fn if_range_holds(if_range: &HeaderValue, etag: Option<&HeaderValue>) -> bool {
    let Some(etag) = etag else {
        return false;
    };
    if_range.as_bytes().starts_with(b"\"") && if_range == etag
}

/// The bytes of an object of `total` bytes that `range` covers, `None` when none is in it (a
/// start at or past the end, a suffix of 0, an empty object): the `416` case.
#[must_use]
pub fn cut(range: ByteRange, total: u64) -> Option<Range<u64>> {
    let span = match range {
        ByteRange::Span {
            start,
            end_inclusive,
        } => start..end_inclusive.map_or(total, |end| end.saturating_add(1).min(total)),
        ByteRange::Suffix(length) => total.saturating_sub(length)..total,
    };
    (span.start < span.end).then_some(span)
}

/// The part of `bytes` that `span` names (made by [`cut`] for `bytes.len()`).
#[must_use]
pub fn slice(bytes: &Bytes, span: &Range<u64>) -> Option<Bytes> {
    let start = usize::try_from(span.start).ok()?;
    let end = usize::try_from(span.end).ok()?;
    (start <= end && end <= bytes.len()).then(|| bytes.slice(start..end))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(text: &str) -> HeaderValue {
        HeaderValue::from_str(text).unwrap()
    }

    #[expect(
        clippy::unnecessary_wraps,
        reason = "`parse` returns an `Option`, and every case compares against one"
    )]
    fn span(start: u64, end_inclusive: Option<u64>) -> Option<ByteRange> {
        Some(ByteRange::Span {
            start,
            end_inclusive,
        })
    }

    #[test]
    fn every_form_of_one_range_parses() {
        assert_eq!(parse(&header("bytes=0-99")), span(0, Some(99)));
        assert_eq!(parse(&header("bytes=100-")), span(100, None));
        assert_eq!(parse(&header("bytes=-50")), Some(ByteRange::Suffix(50)));
        assert_eq!(parse(&header("bytes=5-5")), span(5, Some(5)));
        assert_eq!(parse(&header("Bytes = 0-9")), span(0, Some(9)));
        assert_eq!(parse(&header(" bytes=0-9 ")), span(0, Some(9)));
    }

    #[test]
    fn several_ranges_answer_for_the_first() {
        assert_eq!(parse(&header("bytes=0-9, 20-29")), span(0, Some(9)));
        assert_eq!(parse(&header("bytes=-5,0-1")), Some(ByteRange::Suffix(5)));
    }

    #[test]
    fn a_value_that_is_no_range_is_ignored() {
        for bad in [
            "",
            "bytes",
            "bytes=",
            "bytes=-",
            "bytes=abc",
            "bytes=1-2-3",
            "bytes=9-1",
            "bytes=+1-2",
            "bytes=1 -2",
            "bytes=99999999999999999999-",
            "items=0-9",
            "0-9",
        ] {
            assert_eq!(parse(&header(bad)), None, "{bad:?}");
        }
    }

    #[test]
    fn cut_clamps_the_end_and_finds_no_byte_past_the_end() {
        assert_eq!(cut(ByteRange::Suffix(50), 200), Some(150..200));
        assert_eq!(cut(ByteRange::Suffix(500), 200), Some(0..200));
        assert_eq!(cut(ByteRange::Suffix(0), 200), None);
        assert_eq!(cut(ByteRange::Suffix(5), 0), None);
        let from = |start, end_inclusive| ByteRange::Span {
            start,
            end_inclusive,
        };
        assert_eq!(cut(from(0, Some(99)), 200), Some(0..100));
        assert_eq!(cut(from(100, None), 200), Some(100..200));
        assert_eq!(cut(from(150, Some(900)), 200), Some(150..200));
        assert_eq!(cut(from(200, None), 200), None);
        assert_eq!(cut(from(0, None), 0), None);
    }

    #[test]
    fn slice_cuts_the_bytes_and_refuses_a_span_beyond_them() {
        let bytes = Bytes::from_static(b"0123456789");
        assert_eq!(slice(&bytes, &(2..5)).unwrap(), &b"234"[..]);
        assert_eq!(slice(&bytes, &(5..11)), None);
    }

    #[test]
    fn only_an_equal_strong_tag_keeps_the_range() {
        let etag = header("\"v1\"");
        assert!(if_range_holds(&header("\"v1\""), Some(&etag)));
        assert!(!if_range_holds(&header("\"v2\""), Some(&etag)));
        assert!(!if_range_holds(&header("\"v1\""), None));
        assert!(!if_range_holds(
            &header("Wed, 21 Oct 2015 07:28:00 GMT"),
            Some(&etag)
        ));
        let weak = header("W/\"v1\"");
        assert!(!if_range_holds(&weak, Some(&weak)));
    }
}
