//! The square of a photo in the flow on the host fake, which writes it with the kernels' arithmetic on
//! real pixels: what it shows, that its slice and its host memory go back on every way out, and that a
//! photo asked for more is worked on as before.

use std::io::Cursor;

use tokio::sync::Notify;
use tokio::time::timeout;

use super::admit::held;
use super::fake::ReadGate;
use super::*;
use crate::branches::square::{self, BYTES, HOST_BYTES, SIDE, Square};
use crate::kernels::{orient_host, oriented_dims};
use crate::pipeline::{PhotoError, Pipeline};

/// How long a test waits for what must come; only a fault makes it wait so long.
const LONG: Duration = Duration::from_secs(60);

type Rgb = [u8; 3];

const GREY: Rgb = [96, 96, 96];
const RED: Rgb = [250, 10, 20];
const GREEN: Rgb = [10, 240, 30];
const BLUE: Rgb = [20, 30, 230];

/// The rows of a `w x h` picture.
fn painted(w: u16, h: u16, colour: impl Fn(u16, u16) -> Rgb) -> Vec<u8> {
    let colour = &colour;
    let rows = (0..h).flat_map(|y| (0..w).flat_map(move |x| colour(x, y)));
    rows.collect()
}

fn asked(image: Bytes) -> Photo {
    Photo {
        image: ImageInput::Bytes(image),
        plan: square::alone(u32::MAX),
        boxes: None,
        derived: None,
        request: Arc::new(RequestState::new(RequestClock::start(Instant::now(), 30.0))),
    }
}

/// The square of the JPEG whose stored pixels are `stored`, with an EXIF orientation.
async fn square_of(stored: Vec<u8>, (w, h): (u16, u16), orientation: u16) -> Square {
    let b = bed();
    b.fake.set(|s| s.stored = Some(stored));
    let answer = b.flow.process(asked(jpeg(w, h, orientation))).await;
    let answer = answer.expect("answer");
    assert_eq!(answer.status, "ok");
    let square = answer.square.expect("a square");
    assert_eq!(square.rgb.len(), BYTES);
    square
}

fn pixel(square: &Square, x: u32, y: u32) -> Rgb {
    let at = 3 * (y * SIDE + x) as usize;
    square.rgb[at..at + 3].try_into().expect("a pixel")
}

/// Waits (bounded) until `done`.
async fn until(what: &str, done: impl Fn() -> bool) {
    let wait = async {
        while !done() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let waited = timeout(LONG, wait).await;
    waited.unwrap_or_else(|_| panic!("waited {LONG:?} for {what}"));
}

/// [`assert_released`] once the jobs of a photo that ended early have let go.
async fn released(b: &Bed) {
    until("the slice and the frame", || {
        b.fake.slab.usage().in_use == 0 && b.fake.frames.load(Ordering::SeqCst) == 0
    })
    .await;
    assert_released(b).await;
}

fn read_backs(b: &Bed) -> Vec<usize> {
    let read = |event| match event {
        Event::ReadBack(bytes) => Some(bytes),
        _ => None,
    };
    b.fake.events().into_iter().filter_map(read).collect()
}

#[tokio::test]
async fn a_picture_three_times_as_wide_as_high_keeps_its_left_and_its_right_edge() {
    let marked = painted(300, 100, |x, _| match x {
        0..10 => RED,
        290.. => BLUE,
        _ => GREY,
    });
    let square = square_of(marked, (300, 100), 1).await;
    assert_eq!(square.display, (300, 100));
    for y in [0, 500, 1007] {
        for x in [0, 25] {
            assert_eq!(pixel(&square, x, y), RED, "{x}, {y}");
            assert_eq!(pixel(&square, 1007 - x, y), BLUE, "{x} from the right, {y}");
        }
        for x in [60, 504, 940] {
            assert_eq!(pixel(&square, x, y), GREY, "{x}, {y}");
        }
    }
}

#[tokio::test]
async fn the_square_is_of_the_displayed_picture_in_every_orientation() {
    // four quarters of one colour each: no turn and no mirror of it looks like another
    let quarters = painted(300, 100, |x, y| match (x < 150, y < 50) {
        (true, true) => RED,
        (false, true) => GREEN,
        (true, false) => BLUE,
        (false, false) => GREY,
    });
    for orientation in 1..=8 {
        let square = square_of(quarters.clone(), (300, 100), orientation).await;
        let tag = u32::from(orientation);
        let (w, h) = oriented_dims(300, 100, tag);
        assert_eq!(square.display, (w, h), "orientation {tag}");
        let (upright, ..) = orient_host(&quarters, 300, 100, tag);
        // points away from the borders of the quarters
        for (x, y) in [
            (5, 5),
            (300, 100),
            (900, 5),
            (5, 900),
            (1002, 1002),
            (700, 800),
        ] {
            let at = 3 * (y * h / SIDE * w + x * w / SIDE) as usize;
            assert_eq!(
                pixel(&square, x, y),
                upright[at..at + 3],
                "orientation {tag} at {x}, {y}"
            );
        }
    }
}

#[tokio::test]
async fn a_larger_picture_is_averaged_and_no_column_of_it_is_skipped() {
    // four columns an output, one of them white: the two an unfiltered resample reads are black
    let lines = painted(4032, 8, |x, _| if x % 4 == 0 { [255; 3] } else { [0; 3] });
    let square = square_of(lines, (4032, 8), 1).await;
    for x in [1, 500, 1006] {
        let [red, ..] = pixel(&square, x, 500);
        assert!((40..90).contains(&red), "column {x} is {red}");
    }
}

#[tokio::test]
async fn a_file_of_the_host_route_gives_the_square_a_jpeg_of_the_same_pixels_gives() {
    let quarters = painted(300, 100, |x, y| [x as u8, y as u8, (x / 3) as u8]);
    let b = bed();
    let answer = b.flow.process(asked(png(300, 100, quarters.clone()))).await;
    let answer = answer.expect("answer");
    assert_eq!(answer.decode_route, "cpu_not_jpeg");
    let of_png = answer.square.expect("a square");
    assert_eq!(of_png, square_of(quarters, (300, 100), 1).await);
}

#[tokio::test]
async fn a_photo_decoded_smaller_says_the_size_it_is_shown_at() {
    let mut b = bed();
    // a half of the 32 x 24 file's sides
    b.flow.settings.max_megapixels = 0.000_192;
    let file = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/raw/rggb_o6.dng");
    let raw = Bytes::from(std::fs::read(file).expect("raw corpus file"));
    let answer = b.flow.process(asked(raw)).await.expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(answer.square.expect("a square").display, (24, 32));
}

#[tokio::test]
async fn a_square_alone_is_one_decode_and_one_copy_with_its_rows_made_on_the_pool() {
    let b = bed();
    let answer = b.flow.process(asked(jpeg(1000, 750, 1))).await;
    let answer = answer.expect("answer");
    let decode = Event::Decode {
        bytes: vec![BYTES],
        fills: vec![None],
    };
    assert_eq!(b.fake.events(), [decode, Event::ReadBack(BYTES)]);
    assert_eq!(b.fake.host_peak.load(Ordering::SeqCst), 1, "one host job");
    assert!(answer.branches.is_empty(), "{:?}", answer.branches);
    let text = b.flow.metrics.render();
    assert!(
        text.contains("stage_observations_total{stage=\"square\"} 1"),
        "{text}"
    );
    assert!(
        text.contains("plan_photos_total{plan=\"square\"} 1"),
        "{text}"
    );
    let photo = asked(jpeg(1000, 750, 1));
    let runs = Runs::of(&photo.plan, None);
    assert_eq!(runs.widths(&photo.plan, (1000, 750)), [SIDE]);
    assert_eq!(
        runs.widths_after_decode(&photo, (1000, 750)),
        [] as [u32; 0]
    );
    drop(answer);
    assert_released(&b).await;
}

#[tokio::test]
async fn a_side_above_the_longest_of_the_ask_is_refused_from_the_header() {
    let b = bed();
    let ask = |longest, orientation| {
        let mut photo = asked(jpeg(300, 100, orientation));
        photo.plan = square::alone(longest);
        b.flow.process(photo)
    };
    // the displayed sides count, whichever way the picture is turned
    for orientation in [1, 6] {
        let refused = ask(299, orientation).await.expect("answer");
        assert_eq!((refused.status.as_str(), refused.square), ("huge", None));
    }
    assert_eq!((read_backs(&b), b.fake.calls()), (Vec::new(), Vec::new()));
    assert_eq!(b.fake.events(), [], "nothing was decoded");
    released(&b).await;
    assert_eq!(ask(300, 6).await.expect("answer").status, "ok");
}

#[tokio::test]
async fn a_square_beside_other_branches_changes_nothing_of_theirs() {
    let plain = bed();
    let before = plain.flow.process(photo(INGEST)).await.expect("answer");
    assert_eq!((before.square, read_backs(&plain)), (None, Vec::new()));
    let b = bed();
    let mut asked = photo(INGEST);
    asked.plan.square = Some(u32::MAX);
    let answer = b.flow.process(asked).await.expect("answer");
    assert!(answer.square.is_some());
    assert_eq!(answer.outputs, before.outputs);
    assert_eq!(answer.branches, before.branches);
    assert_eq!(b.fake.calls(), plain.fake.calls());
    drop(answer);
    assert_released(&b).await;
}

#[tokio::test]
async fn the_slice_goes_back_to_the_photos_window_with_the_copy() {
    let b = bed();
    let request = Arc::new(RequestState::new(RequestClock::start(Instant::now(), 30.0)));
    let mut clock = StageClock::new(Arc::clone(&request), Arc::clone(&b.flow.metrics));
    let mut calls = PhotoCalls::new(
        Arc::clone(&b.fake),
        Arc::clone(&b.flow.metrics),
        4 * MIB,
        Duration::from_millis(100),
        tokio::time::Instant::from_std(request.clock.deadline),
    );
    let slice = calls.stage(&mut clock, BYTES, clock::SQUARE).await;
    let slice = slice.expect("a slice");
    assert_eq!((calls.held(), b.fake.slab.usage().in_use), (BYTES, BYTES));
    calls.give_back(slice, BYTES);
    assert_eq!((calls.held(), b.fake.slab.usage().in_use), (0, 0));
}

#[tokio::test]
async fn a_read_back_that_fails_fails_the_photo_and_gives_everything_back() {
    for (fault, want) in [
        (GpuFault::OutOfMemory("cap".into()), "gpu_memory"),
        (GpuFault::ContextLost("700".into()), "lost"),
        (GpuFault::Failed("copy".into()), "engine"),
    ] {
        let b = bed();
        b.fake.set(|s| s.read_fault = Some(fault));
        let got = b.flow.process(asked(jpeg(1000, 750, 1))).await;
        match (want, got) {
            ("gpu_memory", Ok(a)) => assert_eq!((a.status.as_str(), a.square), (want, None)),
            ("lost", Err(PipelineError::ContextLost(_)))
            | ("engine", Err(PipelineError::Engine(_))) => {}
            (want, got) => panic!("{want}: {got:?}"),
        }
        assert_eq!(read_backs(&b), [BYTES]);
        released(&b).await;
    }
}

#[tokio::test]
async fn a_decode_that_gives_no_frame_gives_the_slice_back() {
    let b = bed();
    b.fake.set(|s| s.refuse = Some("decoder"));
    let answer = b.flow.process(asked(jpeg(1000, 750, 1))).await;
    let answer = answer.expect("answer");
    assert_eq!((answer.status.as_str(), answer.square), ("decoder", None));
    assert_eq!(read_backs(&b), [] as [usize; 0]);
    released(&b).await;
}

#[tokio::test]
async fn a_caller_that_leaves_before_the_copy_starts_gets_the_slice_back_without_one() {
    let b = bed();
    let photo = asked(jpeg(1000, 750, 1));
    let caller = Arc::clone(&photo.request);
    b.fake.set(|s| s.leaves_at_read = Some(caller));
    let ended = b.flow.process(photo).await.expect_err("cancelled");
    assert!(
        matches!(&ended, PipelineError::Engine(why) if why.contains("cancelled before it started")),
        "{ended:?}"
    );
    assert_eq!(read_backs(&b), [BYTES], "asked for");
    assert_eq!(b.fake.reads.load(Ordering::SeqCst), 0, "and never run");
    released(&b).await;
}

#[tokio::test]
async fn a_dropped_caller_leaves_the_slice_to_the_copy_that_runs_and_then_it_is_free() {
    let b = bed();
    let gate = Arc::new(ReadGate::default());
    b.fake.set(|s| s.read_gate = Some(Arc::clone(&gate)));
    let begun = tokio::select! {
        answer = b.flow.process(asked(jpeg(1000, 750, 1))) => panic!("answered {answer:?}"),
        begun = timeout(LONG, gate.begun.notified()) => begun,
    };
    // the photo is gone, and the copy still reads the slice
    let in_use = b.fake.slab.usage().in_use;
    gate.open.store(true, Ordering::SeqCst);
    begun.expect("the copy ran");
    assert_eq!(in_use, BYTES);
    released(&b).await;
}

/// The host bytes a photo asked for its square holds while it is decoded and while it is read back, and
/// the square.
async fn host_bytes(b: &Bed, image: Bytes) -> (u64, u64, Square) {
    let decoding = Arc::new(AtomicBool::new(false));
    let reading = Arc::new(ReadGate::default());
    b.fake.set(|s| {
        s.decode_gate = Some(Arc::clone(&decoding));
        s.read_gate = Some(Arc::clone(&reading));
    });
    let watched = async {
        // the lane is held, so what is read here is what the decode holds
        until("the decode", || !b.fake.events().is_empty()).await;
        let decode = b.flow.host.bytes_in_use();
        decoding.store(true, Ordering::SeqCst);
        let begun = timeout(LONG, reading.begun.notified()).await;
        let read = b.flow.host.bytes_in_use();
        reading.open.store(true, Ordering::SeqCst);
        begun.expect("the copy ran");
        (decode, read)
    };
    let (answer, (decode, read)) = tokio::join!(b.flow.process(asked(image)), watched);
    let square = answer.expect("answer").square.expect("a square");
    (decode, read, square)
}

#[tokio::test]
async fn the_square_is_counted_in_the_host_budget_until_its_last_reader_is_done() {
    let b = bed();
    let (decode, read, square) = host_bytes(&b, jpeg(1000, 750, 1)).await;
    assert_eq!((decode, read), (held(HOST_BYTES), held(HOST_BYTES)));
    let reader = square.rgb.slice(..12);
    drop(square);
    assert_eq!(
        b.flow.host.bytes_in_use(),
        held(BYTES as u64),
        "the rows alone"
    );
    drop(reader);
    assert_released(&b).await;
}

#[tokio::test]
async fn a_host_decode_and_its_square_ask_once_for_the_larger_need() {
    let b = bed();
    let picture = png(1600, 1000, painted(1600, 1000, |_, _| GREY));
    let need = crate::host::admit(&picture, 100.0).expect("admitted").need;
    assert!(need > HOST_BYTES, "{need}");
    let (decode, read, square) = host_bytes(&b, picture).await;
    assert_eq!((decode, read), (held(need), held(HOST_BYTES)));
    drop(square);
    assert_released(&b).await;
    // a small file needs less than its square does
    let b = bed();
    let (decode, _, square) = host_bytes(&b, png(30, 10, painted(30, 10, |_, _| GREY))).await;
    assert_eq!(decode, held(HOST_BYTES));
    drop(square);
    assert_released(&b).await;
}

#[tokio::test]
async fn a_host_budget_that_cannot_hold_a_square_refuses_the_photo_before_its_decode() {
    let Bed { fake, flow } = bed();
    let host = HostDecodeBudget::new(HOST_BYTES - 1024, 0.2, Gauge::default());
    let b = Bed {
        fake,
        flow: PhotoFlow { host, ..flow },
    };
    let answer = b.flow.process(asked(jpeg(1000, 750, 1))).await;
    assert_eq!(answer.expect("answer").status, "over_budget");
    assert_eq!(b.fake.events(), []);
    assert_released(&b).await;
    // a photo that asks for none still runs
    let answer = b.flow.process(photo(FRAME)).await.expect("answer");
    assert_eq!(answer.status, "ok");
}

fn png(w: u32, h: u32, rows: Vec<u8>) -> Bytes {
    let mut file = Cursor::new(Vec::new());
    image::RgbImage::from_raw(w, h, rows)
        .expect("a picture")
        .write_to(&mut file, image::ImageFormat::Png)
        .expect("a PNG");
    Bytes::from(file.into_inner())
}

/// A pipeline over the flow of a [`Bed`]; with none it answers every photo `ok` and makes nothing.
struct Served(Option<PhotoFlow<Fake, GpuBudget>>, Notify);

impl Pipeline for Served {
    fn ready(&self) -> bool {
        true
    }

    fn lost(&self) -> bool {
        false
    }

    fn wake(&self) -> &Notify {
        &self.1
    }

    async fn check(&self) {}

    async fn process(&self, photo: Photo) -> Result<PhotoAnswer, PipelineError> {
        match &self.0 {
            Some(flow) => flow.process(photo).await,
            None => Ok(refused(&photo.plan, "ok")),
        }
    }
}

#[tokio::test]
async fn a_pipeline_gives_the_square_or_says_why_there_is_none() {
    let Bed { fake, flow } = bed();
    let served = Served(Some(flow), Notify::new());
    // whatever the photo was going to be asked, the square is all that is made of it
    let square = served.square(photo(INGEST)).await.expect("a square");
    assert_eq!((square.rgb.len(), square.display), (BYTES, (1000, 750)));
    assert_eq!(fake.calls(), []);
    let broken = photo_of(Bytes::from_static(b"\xff\xd8\xff\xd9"), INGEST);
    let refusal = served.square(broken).await.expect_err("refused");
    assert_eq!(refusal, PhotoError::Refused("corrupt".into()));
    fake.set(|s| s.read_fault = Some(GpuFault::Failed("copy".into())));
    let failure = served.square(photo(FRAME)).await.expect_err("failed");
    assert_eq!(
        failure,
        PhotoError::Failed(PipelineError::Engine("copy".into()))
    );
    let nothing = Served(None, Notify::new()).square(photo(FRAME)).await;
    assert!(
        matches!(&nothing, Err(PhotoError::Failed(PipelineError::Engine(why))) if why.contains("no square")),
        "{nothing:?}"
    );
}
