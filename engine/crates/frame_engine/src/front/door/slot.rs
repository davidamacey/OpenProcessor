//! The inner layer: it takes the slot out of the request and keeps it until the answer's status is
//! handed to the transport, so a client that has seen an answer can ask again at once.
//!
//! The tests of [`SlotBody`] poll it by hand: the HTTP/2 server drops a body right after it has queued
//! the trailers, so a slot that is freed by the drop alone passes every test over a real connection.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};

use bytes::Bytes;
use hyper::body::{Body as HttpBody, Frame, SizeHint};
use op_vision_server::clients::Slot;
use tonic::Status;
use tonic::body::Body;
use tonic::codegen::Service;
use tonic::codegen::http::{Request, Response};
use tower::Layer;

/// A slot on its way from the door to this layer. Request extensions ask for `Clone`, hence the `Arc`.
#[derive(Debug, Clone)]
pub(super) struct Held {
    /// Never read: the last clone's drop gives the slot back.
    _slot: Arc<Slot>,
}

impl Held {
    /// Wraps a taken slot.
    pub(super) fn new(slot: Slot) -> Self {
        Self {
            _slot: Arc::new(slot),
        }
    }
}

/// Puts [`HoldSlot`] around a service. It goes inside the door's layer.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct HoldSlotLayer;

impl<S> Layer<S> for HoldSlotLayer {
    type Service = HoldSlot<S>;

    fn layer(&self, inner: S) -> Self::Service {
        HoldSlot { inner }
    }
}

/// The service of [`HoldSlotLayer`].
#[derive(Debug, Clone)]
pub struct HoldSlot<S> {
    inner: S,
}

impl<S, B> Service<Request<B>> for HoldSlot<S>
where
    S: Service<Request<B>, Response = Response<Body>>,
    S::Future: Send + 'static,
{
    type Response = Response<Body>;
    type Error = S::Error;
    type Future = Pin<Box<dyn Future<Output = Result<Response<Body>, S::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut request: Request<B>) -> Self::Future {
        // Removed, not read: tonic hands the extensions on to the handler, which would then share the
        // slot's lifetime.
        let held = request.extensions_mut().remove::<Held>();
        let answer = self.inner.call(request);
        // A cancelled call, a deadline and a dropped connection all drop this future, and `held` with it.
        Box::pin(async move {
            let response = answer.await?;
            Ok(match held {
                Some(held) => keep_until_answered(response, held),
                None => response,
            })
        })
    }
}

/// A status in the headers is the whole answer: the slot is free now. Else the body holds it.
fn keep_until_answered(response: Response<Body>, held: Held) -> Response<Body> {
    if response.headers().contains_key("grpc-status") {
        return response;
    }
    response.map(|inner| {
        Body::new(SlotBody {
            inner,
            held: Some(held),
        })
    })
}

/// An answer's body that lets the slot go when it hands on the trailers, on an error, at its end,
/// or when it is dropped.
#[derive(Debug)]
struct SlotBody {
    inner: Body,
    held: Option<Held>,
}

impl HttpBody for SlotBody {
    type Data = Bytes;
    type Error = Status;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Status>>> {
        let frame = ready!(Pin::new(&mut self.inner).poll_frame(cx));
        let more_follows = matches!(&frame, Some(Ok(frame)) if !frame.is_trailers());
        if !more_follows {
            self.held = None;
        }
        Poll::Ready(frame)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::task::Waker;

    use op_vision_server::clients::{Caller, Clients};
    use tonic::codegen::http::HeaderMap;

    use super::*;

    /// A body of prepared frames that is not "at its end" until they are gone.
    struct Frames(VecDeque<Result<Frame<Bytes>, Status>>);

    impl HttpBody for Frames {
        type Data = Bytes;
        type Error = Status;

        fn poll_frame(
            mut self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
        ) -> Poll<Option<Result<Frame<Bytes>, Status>>> {
            Poll::Ready(self.0.pop_front())
        }
    }

    fn data() -> Frame<Bytes> {
        Frame::data(Bytes::from_static(b"x"))
    }

    fn trailers() -> Frame<Bytes> {
        Frame::trailers(HeaderMap::new())
    }

    /// A client's calls in flight.
    struct Slots(Clients, Caller);

    impl Slots {
        fn new() -> Self {
            let clients = Clients::local();
            let caller = clients.admit(&HeaderMap::new()).expect("the local caller");
            Self(clients, caller)
        }

        fn taken(&self) -> u32 {
            self.0.in_flight().map(|(_, held)| held).sum()
        }
    }

    fn held(slots: &Slots) -> Held {
        Held::new(slots.1.take_slot().expect("a free slot"))
    }

    fn body(slots: &Slots, frames: Vec<Result<Frame<Bytes>, Status>>) -> Body {
        let response = Response::new(Body::new(Frames(frames.into())));
        keep_until_answered(response, held(slots)).into_body()
    }

    fn next(body: &mut Body) {
        let mut cx = Context::from_waker(Waker::noop());
        assert!(Pin::new(body).poll_frame(&mut cx).is_ready());
    }

    #[test]
    fn the_slot_is_free_when_the_trailers_are_handed_on() {
        let slots = Slots::new();
        let mut body = body(&slots, vec![Ok(data()), Ok(trailers())]);
        next(&mut body);
        assert_eq!(slots.taken(), 1, "data keeps the slot");
        next(&mut body);
        assert_eq!(slots.taken(), 0, "free while the body lives");
    }

    #[test]
    fn an_error_frees_the_slot() {
        let slots = Slots::new();
        let mut body = body(&slots, vec![Err(Status::internal("broke"))]);
        next(&mut body);
        assert_eq!(slots.taken(), 0);
    }

    #[test]
    fn an_end_without_trailers_frees_the_slot() {
        let slots = Slots::new();
        let mut body = body(&slots, vec![Ok(data())]);
        next(&mut body);
        assert_eq!(slots.taken(), 1);
        next(&mut body);
        assert_eq!(slots.taken(), 0);
    }

    #[test]
    fn a_dropped_body_frees_the_slot() {
        let slots = Slots::new();
        let mut body = body(&slots, vec![Ok(data()), Ok(trailers())]);
        next(&mut body);
        drop(body);
        assert_eq!(slots.taken(), 0);
    }

    #[test]
    fn a_status_in_the_headers_frees_the_slot_at_once() {
        let slots = Slots::new();
        let mut response = Response::new(Body::new(Frames(vec![Ok(data())].into())));
        response.headers_mut().insert("grpc-status", 3_i32.into());
        let answered = keep_until_answered(response, held(&slots));
        assert_eq!(slots.taken(), 0, "free while the answer lives");
        drop(answered);
    }
}
