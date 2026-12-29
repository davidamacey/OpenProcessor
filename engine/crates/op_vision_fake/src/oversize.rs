//! The response layer for a message above the decode limit. tonic answers `OUT_OF_RANGE` with no
//! details before any handler runs (`src/codec/decode.rs` of tonic 0.14.9); the contract answers
//! `RESOURCE_EXHAUSTED` with the reason `MESSAGE_TOO_LARGE`. A refusal made before the handler is in
//! the response headers (a trailers-only response).

use http::{HeaderMap, Response};
use op_vision_proto::reason::Reason;

use crate::errors::refuse;

const OUT_OF_RANGE: &str = "11";

/// The headers of the mapped refusal, encoded once.
pub(crate) fn headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    // It fails only for a text that is no header value; a reason word is one.
    if refuse(Reason::MessageTooLarge)
        .add_header(&mut headers)
        .is_err()
    {
        headers.clear();
    }
    headers
}

pub(crate) fn remap<B>(mut response: Response<B>, refusal: &HeaderMap) -> Response<B> {
    let headers = response.headers_mut();
    if headers
        .get("grpc-status")
        .is_some_and(|v| v == OUT_OF_RANGE)
    {
        for (name, value) in refusal {
            headers.insert(name.clone(), value.clone());
        }
    }
    response
}
