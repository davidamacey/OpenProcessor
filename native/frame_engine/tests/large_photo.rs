//! A 150 MP photo (9999 x 14999, the larger of the two photos of the ch9 places set that were
//! refused as `huge`) is decoded once, reduced, under the default cap of 100 MP
//! (`docs/design/large_photo_decode_plan.md` section 12, item 2). The same construction as
//! `reduced_decode.rs` at full size, progressive and baseline: frame 7500 x 11250 at 3/4, the photo
//! 9999 x 14999, the square within one frame pixel of its place. About 1.5 GB of host memory and
//! seconds of work, so it is owed to the sweep:
//!
//! ```text
//! cargo test -p frame_engine --release --test large_photo -- --ignored --nocapture
//! ```
//!
//! The peak resident set of the process is printed (`VmHWM`) for the record.

#[path = "large_jpeg_support/mod.rs"]
#[expect(
    dead_code,
    reason = "the CMYK encoder and the turned square are the other tests'"
)]
mod large_jpeg_support;

use bytes::Bytes;
use frame_engine::host::{admit, decode_checked};
use frame_engine::jpeg_header::route;
use frame_engine::photo::source::{self, Origin};
use large_jpeg_support as support;

const PHOTO: (u32, u32) = (9999, 14999);
const FRAME: (u32, u32) = (7500, 11250);
/// The engine's default cap, megapixels.
const CAP_MP: f64 = 100.0;

fn peak_resident_mib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .expect("procfs")
        .lines()
        .find_map(|l| {
            l.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
        .expect("VmHWM")
        / 1024
}

fn decide(photo: &Bytes) -> source::Source {
    let decoders = op_config::formats::decoders_of_setting(None).expect("every decoder");
    source::decide(
        photo,
        route(photo, 0.0, CAP_MP),
        CAP_MP,
        &decoders,
        &[],
        |_| vec![640],
    )
    .unwrap_or_else(|status| panic!("refused as {status}"))
}

#[test]
#[ignore = "owed to the sweep: about 1.5 GB of host memory and seconds of work"]
fn a_150_megapixel_photo_decodes_reduced_and_keeps_the_square_in_place() {
    let rgb = support::picture(PHOTO.0 as usize, PHOTO.1 as usize);
    for (name, progressive, route_name) in [
        ("progressive", true, "cpu_progressive"),
        ("baseline", false, "cpu_over_cap"),
    ] {
        let file = Bytes::from(support::encode(
            &rgb,
            PHOTO.0 as usize,
            PHOTO.1 as usize,
            progressive,
        ));
        let started = std::time::Instant::now();
        let source = decide(&file);
        assert_eq!(source.decode_route, route_name, "{name}");
        assert_eq!(source.size, FRAME, "{name}: the frame is 3/4 of the photo");
        let Origin::Host { scale } = source.origin else {
            panic!("{name}: not the host route");
        };
        assert_eq!((scale.num, scale.denom), (3, 4), "{name}");
        assert_eq!(
            admit(&file, CAP_MP).expect(name).photo_size,
            PHOTO,
            "{name}"
        );
        let frame = decode_checked(&source.image, source.size, scale).expect(name);
        assert_eq!((frame.width, frame.height), FRAME, "{name}");
        let (cx, cy) = support::bright_centre(&frame.rgb, frame.width, frame.height);
        let (ex, ey) = support::upright_square(1);
        let (dx, dy) = (
            (cx - ex) * f64::from(frame.width),
            (cy - ey) * f64::from(frame.height),
        );
        assert!(
            dx.abs() <= 1.0 && dy.abs() <= 1.0,
            "{name}: {dx:.2}, {dy:.2} frame pixels off"
        );
        println!(
            "{name}: decoded in {:.1} s, peak resident set so far {} MiB",
            started.elapsed().as_secs_f64(),
            peak_resident_mib()
        );
    }
}
