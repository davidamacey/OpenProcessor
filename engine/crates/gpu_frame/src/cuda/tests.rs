use super::*;

struct Fake(u64, usize);
impl DeviceRange for Fake {
    fn device_addr(&self) -> u64 {
        self.0
    }
    fn byte_len(&self) -> usize {
        self.1
    }
}

#[test]
fn device_ranges_refuse_bytes_outside_them() {
    let r = Fake(4096, 100);
    assert_eq!(r.checked_addr(0, 100), Ok(4096));
    assert_eq!(r.checked_addr(60, 40), Ok(4156));
    assert!(r.checked_addr(60, 41).is_err());
    assert!(r.checked_addr(usize::MAX, 2).is_err());
}

#[test]
fn a_rectangle_reaches_its_last_row_only_and_packs_its_rows() {
    // three rows of 6 bytes in a frame of 30-byte rows: 2 pitches and one row from the start
    assert_eq!(rect_span(30, 6, 3), Ok(66));
    assert_eq!(rect_bytes(30, 6, 3), Ok(18));
    assert_eq!(rect_span(30, 6, 0), Ok(0));
    assert!(rect_bytes(5, 6, 1).is_err(), "a row wider than its pitch");
    assert!(rect_span(usize::MAX, 6, 3).is_err());
    assert!(rect_bytes(usize::MAX, usize::MAX, 2).is_err());
    // a crop at offset 60 of a 126-byte range fits exactly; one row more does not
    let frame = Fake(4096, 126);
    assert_eq!(
        frame.checked_addr(60, rect_span(30, 6, 3).expect("span")),
        Ok(4156)
    );
    assert!(
        frame
            .checked_addr(60, rect_span(30, 6, 4).expect("span"))
            .is_err()
    );
}

/// On a card: a stream that waited for an event handed over raw reads what the recording
/// stream wrote before the event.
#[test]
#[ignore = "needs a card"]
fn a_stream_waits_for_an_event_handed_over_raw() {
    let ctx = Context::new(0).expect("card 0");
    let (writer, reader) = (
        Stream::new(&ctx).expect("stream"),
        Stream::new(&ctx).expect("stream"),
    );
    let arena = crate::InputArena::new(&ctx, 64 << 20).expect("arena");
    let slot = arena.slice_now(64 << 20).expect("the whole arena");
    writer.memset(&slot, 0, slot.byte_len(), 7).expect("memset");
    let event = writer.record().expect("event");
    // SAFETY: `event` is a live event of this context, alive until after the call.
    unsafe { reader.wait_raw_event(event.as_usize()) }.expect("wait");
    let bytes = reader.read_to_host(&slot).expect("read");
    assert!(bytes.iter().all(|&b| b == 7));
}

/// On a card: a 2D memset writes its rows and nothing between them, and refuses a rectangle that
/// leaves the range or a row wider than its pitch.
#[test]
#[ignore = "needs a card"]
fn a_2d_memset_writes_its_rows_only() {
    let ctx = Context::new(0).expect("card 0");
    let stream = Stream::new(&ctx).expect("stream");
    let arena = crate::InputArena::new(&ctx, 1 << 20).expect("arena");
    let slot = arena.slice_now(64).expect("a slot");
    stream.memset(&slot, 0, 64, 0).expect("memset");
    // rows of 3 bytes at offsets 2, 10, 18 in a 64-byte range of 8-byte rows
    stream.memset_2d(&slot, 2, 8, 3, 3, 9).expect("memset 2d");
    let bytes = stream.read_to_host(&slot).expect("read");
    for (i, &b) in bytes.iter().enumerate() {
        let inside = (2..2 + 2 * 8 + 3).contains(&i) && (i - 2) % 8 < 3;
        assert_eq!(b, if inside { 9 } else { 0 }, "byte {i}");
    }
    assert!(
        stream.memset_2d(&slot, 2, 8, 9, 1, 9).is_err(),
        "wider than its pitch"
    );
    assert!(
        stream.memset_2d(&slot, 50, 8, 3, 3, 9).is_err(),
        "past the range"
    );
}

/// On a card: work queued through the cudarc view of a stream runs in order with the stream's own
/// work, so a read on the stream sees a cudarc memset with no event or host wait between them.
#[test]
#[ignore = "needs a card"]
fn the_cudarc_view_queues_on_the_same_stream() {
    use cudakit::cudarc::driver::result;
    let ctx = Context::new(0).expect("card 0");
    let stream = Stream::new(&ctx).expect("stream");
    assert_eq!(stream.cuda_stream().cu_stream(), stream.raw());
    let arena = crate::InputArena::new(&ctx, 1 << 20).expect("arena");
    let slot = arena.slice_now(64).expect("a slot");
    stream.memset(&slot, 0, 64, 1).expect("memset");
    // SAFETY: the slot's 64 bytes are live device memory of this context, and the view's stream is
    // the one the read below is queued on.
    unsafe { result::memset_d8_async(slot.device_addr(), 5, 64, stream.cuda_stream().cu_stream()) }
        .expect("memset through the view");
    let bytes = stream.read_to_host(&slot).expect("read");
    assert!(bytes.iter().all(|&b| b == 5));
}

/// On a card: an event recorded on the cudarc view of a stream covers the work queued through the
/// view, so a second stream that waits for it reads what the view wrote.
#[test]
#[ignore = "needs a card"]
fn an_event_recorded_on_a_cudarc_stream_orders_another_stream() {
    use cudakit::cudarc::driver::result;
    let ctx = Context::new(0).expect("card 0");
    let (writer, reader) = (
        Stream::new(&ctx).expect("stream"),
        Stream::new(&ctx).expect("stream"),
    );
    let arena = crate::InputArena::new(&ctx, 1 << 20).expect("arena");
    let slot = arena.slice_now(1 << 20).expect("a slot");
    // SAFETY: the slot is live device memory of this context, and the view's stream is the one the
    // event is recorded on.
    unsafe {
        result::memset_d8_async(
            slot.device_addr(),
            9,
            1 << 20,
            writer.cuda_stream().cu_stream(),
        )
    }
    .expect("memset through the view");
    let event = Event::record_on(&ctx, writer.cuda_stream()).expect("event");
    reader.wait_event(&event).expect("wait");
    let bytes = reader.read_to_host(&slot).expect("read");
    assert!(bytes.iter().all(|&b| b == 9));
}
