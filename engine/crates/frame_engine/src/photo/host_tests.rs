//! The host route through the photo flow on the fake (the lane's host decode is CPU work, so the
//! fake runs it): the route each corpus file takes, the statuses and when they are answered, and
//! every photo status and decode route of the wire contract produced by a scenario.

use super::*;
use crate::photo::source;
use crate::wire::contract::contract;

const CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/host");

fn corpus(name: &str) -> Bytes {
    Bytes::from(std::fs::read(format!("{CORPUS}/{name}")).expect("corpus file"))
}

fn raw_corpus(name: &str) -> Bytes {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/raw");
    Bytes::from(std::fs::read(format!("{dir}/{name}")).expect("raw corpus file"))
}

fn size_of(a: &PhotoAnswer) -> Option<Vec<i32>> {
    match output(a, "size") {
        Some(Tensor::Int32 { data, .. }) => Some(data.clone()),
        _ => None,
    }
}

#[tokio::test]
async fn host_route_photos_are_decoded_on_the_lane_and_answer_their_route_and_upright_size() {
    let b = bed();
    for (file, route, size) in [
        ("png_rgb.png", "cpu_not_jpeg", [23, 15]),
        ("png_exif_orientation_6.png", "cpu_not_jpeg", [15, 23]),
        ("webp_lossless.webp", "cpu_not_jpeg", [23, 15]),
        ("tiff_exif_orientation_6.tif", "cpu_not_jpeg", [15, 23]),
        ("jpeg_progressive.jpg", "cpu_progressive", [23, 15]),
        ("jpeg_cmyk.jpg", "cpu_components", [23, 15]),
        ("gif_p.gif", "cpu_not_jpeg", [23, 15]),
    ] {
        let answer = b
            .flow
            .process(photo_of(corpus(file), INGEST))
            .await
            .expect("answer");
        assert_eq!(
            (answer.status.as_str(), answer.decode_route.as_str()),
            ("ok", route),
            "{file}"
        );
        assert_eq!(size_of(&answer), Some(size.to_vec()), "{file}");
        assert!(
            answer.branches.values().all(|s| *s == BranchState::Ok),
            "{file}: {:?}",
            answer.branches
        );
    }
    assert_released(&b).await;
}

#[tokio::test]
async fn a_camera_raw_is_decoded_on_the_lane_and_answers_the_cpu_raw_route_with_the_tag_it_applied()
{
    let b = bed();
    // 32 x 24 stored; the tags that turn the picture by a quarter answer 24 x 32
    for (file, size, frame) in [
        ("rggb_o1.dng", [32, 24], 1),
        ("rggb_o6.dng", [24, 32], 6),
        ("rggb_o3.dng", [32, 24], 3),
    ] {
        let answer = b
            .flow
            .process(photo_of(raw_corpus(file), INGEST))
            .await
            .expect("answer");
        assert_eq!(
            (answer.status.as_str(), answer.decode_route.as_str()),
            ("ok", "cpu_raw"),
            "{file}"
        );
        assert_eq!(size_of(&answer), Some(size.to_vec()), "{file}");
        assert_eq!(frame_of(&answer), Some(vec![frame]), "{file}");
    }
    assert_released(&b).await;
}

#[test]
fn a_raw_decoded_reduced_is_counted_under_the_container_raw() {
    let dng = raw_corpus("rggb_o1.dng");
    let decide = |max_megapixels: f64| {
        source::decide(
            &dng,
            route(&dng, 0.0, 100.0),
            max_megapixels,
            &op_config::formats::decoders_of_setting(None).unwrap(),
            &[],
            |_| vec![640],
        )
        .expect("decided")
    };
    assert_eq!(decide(100.0).reduced, None);
    // 192 pixels is a half of the 32 x 24 file's sides
    let reduced = decide(0.000_192);
    assert_eq!(reduced.reduced, Some("raw"));
    assert_eq!(reduced.decode_route, "cpu_raw");
}

fn frame_of(a: &PhotoAnswer) -> Option<Vec<i32>> {
    match output(a, "frame") {
        Some(Tensor::Int32 { shape, data }) => {
            assert_eq!(shape, &vec![1], "frame is one INT32");
            Some(data.clone())
        }
        _ => None,
    }
}

#[tokio::test]
async fn every_decoded_photo_answers_the_orientation_its_pixels_are_in() {
    let b = bed();
    for (file, route, frame) in [
        // the GPU route: the header's tag, 1 when absent or out of range
        ("jpeg_exif_orientation_1.jpg", "gpu", 1),
        ("jpeg_exif_orientation_3.jpg", "gpu", 3),
        ("jpeg_exif_orientation_6.jpg", "gpu", 6),
        ("jpeg_exif_orientation_8.jpg", "gpu", 8),
        ("jpeg_exif_orientation_9.jpg", "gpu", 1),
        // the host route applies the tag it read (EXIF, else XMP) to every format that has one
        // the header route reads the EXIF block only: an XMP-only tag is not applied, so 1
        ("jpeg_xmp_orientation_3.jpg", "gpu", 1),
        ("png_exif_orientation_6.png", "cpu_not_jpeg", 6),
        ("png_exif_orientation_3.png", "cpu_not_jpeg", 3),
        ("webp_exif_orientation_6.webp", "cpu_not_jpeg", 6),
        ("tiff_exif_orientation_6.tif", "cpu_not_jpeg", 6),
        // no tag: the pixels are in stored order
        ("png_rgb.png", "cpu_not_jpeg", 1),
        ("gif_p.gif", "cpu_not_jpeg", 1),
        ("jpeg_progressive.jpg", "cpu_progressive", 1),
        ("jpeg_cmyk.jpg", "cpu_components", 1),
    ] {
        let answer = b
            .flow
            .process(photo_of(corpus(file), INGEST))
            .await
            .expect("answer");
        assert_eq!(answer.status, "ok", "{file}");
        assert_eq!(answer.decode_route, route, "{file}");
        assert_eq!(frame_of(&answer), Some(vec![frame]), "{file}");
    }
    assert_released(&b).await;
}

#[tokio::test]
async fn a_photo_that_decoded_nowhere_answers_no_frame() {
    let b = bed();
    for file in [
        "damaged_text.bin",
        "huge_png_header.png",
        "damaged_soi_only.jpg",
    ] {
        let answer = b
            .flow
            .process(photo_of(corpus(file), INGEST))
            .await
            .expect("answer");
        assert_eq!(answer.decode_route, "none", "{file}");
        assert_eq!(frame_of(&answer), None, "{file}");
    }
}

#[tokio::test]
async fn host_refusals_come_before_the_budget_and_decode_failures_after_it() {
    let b = bed();
    for (file, status) in [
        ("damaged_text.bin", "decoder"),
        ("damaged_empty.bin", "decoder"),
        // 400 MP by its header is under the ceiling; the file has no pixels, which the profile
        // read at admission finds
        ("huge_png_header.png", "decoder"),
        ("huge_png_bomb.png", "huge"),
        ("damaged_soi_only.jpg", "corrupt"),
    ] {
        let answer = b
            .flow
            .process(photo_of(corpus(file), INGEST))
            .await
            .expect("answer");
        assert_eq!(
            (answer.status.as_str(), answer.decode_route.as_str()),
            (status, "none"),
            "{file}"
        );
    }
    assert_eq!(b.fake.events(), [], "refused before any decode");
    for file in [
        "damaged_truncated_no_eoi_gpu.jpg",
        "damaged_progressive_truncated.jpg",
        "damaged_png_truncated.png",
    ] {
        let answer = b
            .flow
            .process(photo_of(corpus(file), INGEST))
            .await
            .expect("answer");
        assert_eq!(
            (answer.status.as_str(), answer.decode_route.as_str()),
            ("decoder", "none"),
            "{file}"
        );
    }
    assert_eq!(
        b.fake
            .events()
            .iter()
            .filter(|e| matches!(e, Event::Decode { .. }))
            .count(),
        3,
        "each damaged file was decoded on a lane and refused there"
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn a_host_frame_reserves_one_upright_frame_and_its_need_decides_over_budget() {
    // 23 x 15 x 3 = 1035 bytes, rotated or not: the host frame arrives upright, so no copy is held
    // beside it (twice, 2070 bytes, would pass this budget)
    let b = bed_with(64 * MIB, 4 * MIB, 2048, 4);
    let answer = b
        .flow
        .process(photo_of(corpus("png_exif_orientation_6.png"), FRAME))
        .await
        .expect("answer");
    assert_eq!(answer.status, "ok");
    let b = bed_with(64 * MIB, 4 * MIB, 1034, 4);
    let answer = b
        .flow
        .process(photo_of(corpus("png_rgb.png"), FRAME))
        .await
        .expect("answer");
    assert_eq!(answer.status, "over_budget");
    assert_eq!(b.fake.events(), []);
}

/// The scenario that makes a photo answer `status`; a status the contract gains without a
/// scenario here fails the test.
async fn scenario(status: &str) -> PhotoAnswer {
    let (b, image) = match status {
        "ok" => (bed(), corpus("png_rgb.png")),
        "corrupt" => (bed(), corpus("damaged_soi_garbage.jpg")),
        "huge" => (bed(), jpeg(65_000, 20_000, 1)),
        "over_budget" => (
            bed_with(64 * MIB, 4 * MIB, MIB as u64, 4),
            jpeg(1000, 750, 1),
        ),
        "gpu_memory" => {
            let b = bed();
            b.fake
                .set(|s| s.decode_fault = Some(GpuFault::OutOfMemory("cap".into())));
            (b, jpeg(1000, 750, 1))
        }
        "decoder" => (bed(), corpus("damaged_truncated_half_small.jpg")),
        "derived_failed" => return super::derived::answer_of_a_refused_write().await,
        other => panic!("no scenario answers {other}: add one with the status's producer"),
    };
    b.flow
        .process(photo_of(image, INGEST))
        .await
        .expect("answer")
}

#[tokio::test]
async fn every_photo_status_of_the_contract_has_its_producer() {
    let statuses = &contract().photo_statuses;
    assert!(!statuses.is_empty());
    for status in statuses {
        let answer = scenario(status).await;
        assert_eq!(&answer.status, status);
        let refused = status != "ok";
        assert_eq!(answer.decode_route == "none", refused, "{status}");
        assert_eq!(answer.outputs.is_empty(), refused, "{status}");
        if refused {
            assert!(
                answer
                    .branches
                    .values()
                    .all(|s| *s == BranchState::Error(IMAGE_FAILED)),
                "{status}"
            );
        }
    }
}

/// A frame header of `precision` bits (no image data): routed `cpu_precision`.
fn twelve_bit_jpeg() -> Bytes {
    let mut b = jpeg(64, 48, 1).to_vec();
    let sof = b.windows(2).position(|w| w == [0xFF, 0xC0]).expect("SOF");
    b[sof + 4] = 12;
    Bytes::from(b)
}

#[test]
fn content_of_a_switched_off_decoder_is_refused_whatever_the_file_is_named() {
    let svg =
        Bytes::from_static(b"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"4\" height=\"4\"/>");
    let decide = |setting: &str| {
        source::decide(
            &svg,
            route(&svg, 0.0, 100.0),
            100.0,
            &op_config::formats::decoders_of_setting(Some(setting)).unwrap(),
            &[],
            |_| vec![640],
        )
        .map(|s| s.decode_route)
    };
    assert_eq!(decide(".jpg,.png").err(), Some("decoder"));
    assert!(decide(".jpg,.svg").is_ok());
}

#[test]
fn every_decode_route_of_the_contract_is_one_the_source_decides() {
    // `hi` is the cap the route compares the header with; the host admission keeps its own
    let decide = |image: &Bytes, lo: f64, hi: f64| {
        source::decide(
            image,
            route(image, lo, hi),
            100.0,
            &op_config::formats::decoders_of_setting(None).unwrap(),
            &[],
            |_| vec![640],
        )
        .map(|s| s.decode_route)
    };
    for name in &contract().decode_routes {
        let got = match name.as_str() {
            "gpu" => decide(&jpeg(1000, 750, 1), 0.0, 100.0),
            "cpu_not_jpeg" => decide(&corpus("png_rgb.png"), 0.0, 100.0),
            "cpu_precision" => decide(&twelve_bit_jpeg(), 0.0, 100.0),
            "cpu_components" => decide(&corpus("jpeg_cmyk.jpg"), 0.0, 100.0),
            "cpu_progressive" => decide(&corpus("jpeg_progressive.jpg"), 0.0, 100.0),
            "cpu_truncated" => decide(&corpus("damaged_truncated_no_eoi_gpu.jpg"), 0.0, 100.0),
            "cpu_small" => decide(&corpus("jpeg_baseline_420_small.jpg"), 1.0, 100.0),
            // a cap of 0.0001 MP (100 pixels) is below the small file's header
            "cpu_over_cap" => decide(&corpus("jpeg_baseline_420_small.jpg"), 0.0, 0.0001),
            "cpu_raw" => decide(&raw_corpus("rggb_o1.dng"), 0.0, 100.0),
            "none" => decide(&corpus("damaged_soi_only.jpg"), 0.0, 100.0)
                .map_err(|_| ())
                .err()
                .map(|()| "none".to_owned())
                .ok_or("refused"),
            other => panic!("no input routes {other}: add one"),
        };
        assert_eq!(got.as_deref(), Ok(name.as_str()), "{name}");
    }
}

/// A flow over `bed()` whose host decode budget is `bytes`.
fn bed_with_host_budget(bytes: u64) -> Bed {
    let Bed { fake, flow } = bed();
    let flow = PhotoFlow {
        host: HostDecodeBudget::new(bytes, 0.2, Gauge::default()),
        ..flow
    };
    Bed { fake, flow }
}

/// Bytes as the budget holds them: whole KiB, rounded up.
fn held(bytes: u64) -> u64 {
    bytes.div_ceil(1024) * 1024
}

/// What a corpus photo needs of the host decode budget.
fn host_need(name: &str) -> u64 {
    crate::host::admit(&corpus(name), 100.0)
        .expect("admitted")
        .need
}

#[tokio::test]
async fn a_host_need_above_the_whole_budget_is_over_budget_before_any_decode_and_says_why() {
    let need = host_need("png_rgb.png");
    let b = bed_with_host_budget(need - 1024);
    let answer = b
        .flow
        .process(photo_of(corpus("png_rgb.png"), FRAME))
        .await
        .expect("answer");
    assert_eq!(
        (answer.status.as_str(), answer.decode_route.as_str()),
        ("over_budget", "none")
    );
    assert_eq!(b.fake.events(), [], "no decoder was called");
    // the text the engine logs for it names the need and the setting
    let (needs, has) = (need.div_ceil(1 << 20), (need - 1024) >> 20);
    assert_eq!(
        never_fits_text(need, need - 1024),
        format!("host decode needs {needs} MiB, OP_FRAME_ENGINE_HOST_DECODE_MIB is {has} MiB")
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn two_photos_that_do_not_fit_together_decode_one_after_the_other() {
    let need = host_need("png_rgb.png");
    // room for one and a half
    let b = bed_with_host_budget(need + need / 2);
    let gate = Arc::new(AtomicBool::new(false));
    b.fake.set(|s| s.decode_gate = Some(Arc::clone(&gate)));
    let first = async { b.flow.process(photo_of(corpus("png_rgb.png"), FRAME)).await };
    let second = async {
        tokio::time::sleep(Duration::from_millis(20)).await;
        b.flow.process(photo_of(corpus("png_rgb.png"), FRAME)).await
    };
    // read while the second waits, then open the gate before anything is asserted: a failed
    // assertion must not leave the lane's decode blocked
    let opener = async {
        tokio::time::sleep(Duration::from_millis(80)).await;
        let in_use = b.flow.host.bytes_in_use();
        gate.store(true, Ordering::SeqCst);
        in_use
    };
    let (one, two, in_use) = tokio::join!(first, second, opener);
    assert_eq!(
        in_use,
        held(need),
        "the second was still waiting for the first's bytes"
    );
    assert_eq!(one.expect("first").status, "ok");
    assert_eq!(two.expect("second").status, "ok");
    assert_released(&b).await;
}

#[tokio::test]
async fn a_host_wait_that_runs_out_is_the_retryable_overload_not_over_budget() {
    let need = host_need("png_rgb.png");
    let b = bed_with_host_budget(need + need / 2);
    let gate = Arc::new(AtomicBool::new(false));
    b.fake.set(|s| s.decode_gate = Some(Arc::clone(&gate)));
    let first = async { b.flow.process(photo_of(corpus("png_rgb.png"), FRAME)).await };
    let second = async {
        tokio::time::sleep(Duration::from_millis(20)).await;
        let r = b.flow.process(photo_of(corpus("png_rgb.png"), FRAME)).await;
        gate.store(true, Ordering::SeqCst);
        r
    };
    let (one, two) = tokio::join!(first, second);
    assert_eq!(one.expect("first").status, "ok");
    let two = two.expect_err("overload");
    assert!(
        matches!(&two, PipelineError::Overload(o) if o.cause == "budget"),
        "{two:?}"
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn the_host_permit_is_taken_before_the_frame_permit_under_one_deadline() {
    let need = host_need("png_rgb.png");
    // one frame worker: the second photo gets its host bytes, then waits for the frame
    let Bed { fake, flow } = bed_with(64 * MIB, 4 * MIB, 512 * MIB as u64, 1);
    let flow = PhotoFlow {
        host: HostDecodeBudget::new(need * 4, 0.2, Gauge::default()),
        ..flow
    };
    let b = Bed { fake, flow };
    let gate = Arc::new(AtomicBool::new(false));
    b.fake.set(|s| s.decode_gate = Some(Arc::clone(&gate)));
    let first = async { b.flow.process(photo_of(corpus("png_rgb.png"), FRAME)).await };
    let second = async {
        tokio::time::sleep(Duration::from_millis(20)).await;
        let started = Instant::now();
        let r = b.flow.process(photo_of(corpus("png_rgb.png"), FRAME)).await;
        gate.store(true, Ordering::SeqCst);
        (r, started.elapsed())
    };
    let watcher = async {
        tokio::time::sleep(Duration::from_millis(100)).await;
        b.flow.host.bytes_in_use()
    };
    let (one, (two, waited), in_use) = tokio::join!(first, second, watcher);
    assert_eq!(
        in_use,
        2 * held(need),
        "the waiting photo already held its host bytes"
    );
    assert_eq!(one.expect("first").status, "ok");
    assert!(matches!(two, Err(PipelineError::Overload(_))), "{two:?}");
    assert!(
        waited < Duration::from_millis(600),
        "one deadline covers both waits, not one each: {waited:?}"
    );
    assert_released(&b).await;
}

/// The detections of an answer as boxes normalised by the answer's own `size`, through the
/// letterbox as Python undoes it: `(l - pad) / scale / size`.
fn normalised_boxes(a: &PhotoAnswer) -> Vec<[f64; 4]> {
    let Some(Tensor::Fp32 { data, .. }) = output(a, "det_boxes") else {
        panic!("no det_boxes");
    };
    let Some(Tensor::Fp64 { data: lb, .. }) = output(a, "letterbox") else {
        panic!("no letterbox");
    };
    let size = size_of(a).expect("size");
    let (w, h) = (f64::from(size[0]), f64::from(size[1]));
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|b| {
            let at = |v: f32, pad: f64, side: f64| (f64::from(v) - pad) / lb[0] / side;
            [
                at(b[0], lb[1], w),
                at(b[1], lb[2], h),
                at(b[2], lb[1], w),
                at(b[3], lb[2], h),
            ]
        })
        .collect()
}

#[tokio::test]
async fn a_photo_over_the_cap_answers_its_own_size_and_boxes_at_the_same_normalised_place() {
    let whole = bed();
    let Bed { fake, flow } = bed();
    let flow = PhotoFlow {
        // 100 pixels: the 23 x 15 photo is reduced to 12 x 8
        settings: PhotoSettings {
            max_megapixels: 0.0001,
            ..flow.settings.clone()
        },
        ..flow
    };
    let reduced = Bed { fake, flow };
    let image = corpus("jpeg_baseline_gpu.jpg");
    let full = whole
        .flow
        .process(photo_of(image.clone(), FRAME))
        .await
        .expect("answer");
    let small = reduced
        .flow
        .process(photo_of(image, FRAME))
        .await
        .expect("answer");
    assert_eq!(
        (full.status.as_str(), full.decode_route.as_str()),
        ("ok", "gpu")
    );
    assert_eq!(
        (small.status.as_str(), small.decode_route.as_str()),
        ("ok", "cpu_over_cap")
    );
    assert_eq!(size_of(&full), Some(vec![23, 15]));
    assert_eq!(
        size_of(&small),
        Some(vec![23, 15]),
        "the photo's size, not the frame's"
    );
    let (a, b) = (normalised_boxes(&full), normalised_boxes(&small));
    assert_eq!(a.len(), b.len());
    assert!(!a.is_empty());
    for (x, y) in a.iter().zip(&b) {
        for (k, (p, q)) in x.iter().zip(y).enumerate() {
            // one pixel of the 12 x 8 frame, along either axis
            assert!((p - q).abs() <= 1.0 / 8.0, "box {x:?} against {y:?} at {k}");
        }
    }
    let jpeg = ByContainer {
        container: "jpeg".into(),
    };
    assert_eq!(
        whole
            .flow
            .metrics
            .reduced_decodes
            .get_or_create(&jpeg)
            .get(),
        0
    );
    assert_eq!(
        reduced
            .flow
            .metrics
            .reduced_decodes
            .get_or_create(&jpeg)
            .get(),
        1,
        "the reduced decode is counted by container"
    );
    assert_released(&whole).await;
    assert_released(&reduced).await;
}

/// A PNG that claims `side` by `side` 8-bit RGB pixels and holds the start of its image data.
fn png_claiming(side: u32) -> Bytes {
    let chunk = |kind: &[u8; 4], body: &[u8]| {
        let mut out = u32::try_from(body.len())
            .expect("short")
            .to_be_bytes()
            .to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        out.extend_from_slice(&crc32fast::hash(&[kind.as_slice(), body].concat()).to_be_bytes());
        out
    };
    let mut ihdr = side.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&side.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut file = b"\x89PNG\r\n\x1a\n".to_vec();
    file.extend(chunk(b"IHDR", &ihdr));
    file.extend(chunk(
        b"IDAT",
        &[0x78, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01],
    ));
    file.extend(chunk(b"IEND", &[]));
    Bytes::from(file)
}

#[tokio::test]
async fn a_20000_pixel_square_png_claim_is_over_budget_of_a_256_mib_host_budget_before_any_decode()
{
    // 400 MP, reduced to 100 MP by the cap, needs gigabytes of host memory; the frame budget is
    // large enough that only the host budget refuses it
    let Bed { fake, flow } = bed_with(64 * MIB, 4 * MIB, 8 << 30, 4);
    let flow = PhotoFlow {
        host: HostDecodeBudget::new(256 << 20, 0.2, Gauge::default()),
        ..flow
    };
    let b = Bed { fake, flow };
    let answer = b
        .flow
        .process(photo_of(png_claiming(20_000), FRAME))
        .await
        .expect("answer");
    assert_eq!(
        (answer.status.as_str(), answer.decode_route.as_str()),
        ("over_budget", "none")
    );
    assert_eq!(b.fake.events(), [], "no decoder was called");
    assert_released(&b).await;
}
