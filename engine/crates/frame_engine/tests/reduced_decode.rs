//! A photo larger than the frame cap is decoded once, reduced, instead of refused
//! (`docs/design/large_photo_decode_plan.md` sections 5 and 12). A 4000 x 3000 picture is made
//! in memory and the cap is lowered to 10, 7, 5, 2, 1 and 0.5 MP, which picks the scales 7/8, 3/4,
//! 5/8, 3/8, 1/4 and 1/8 of the library's table. Each case goes through the same route, source and
//! host decode the lane runs, and the bright square must land at its normalised place.

#[path = "large_jpeg_support/mod.rs"]
#[expect(dead_code, reason = "the CMYK encoder is the host need test's")]
mod large_jpeg_support;

use bytes::Bytes;
use frame_engine::host::{self, decode_checked};
use frame_engine::jpeg_header::{Decoder, route};
use frame_engine::photo::source::{self, Origin};
use large_jpeg_support as support;

const SIZE: (u32, u32) = (4000, 3000);
/// A cap in megapixels, the scale it picks and the frame's size at it.
type Cap = (f64, (u32, u32), (u32, u32));
const CAPS: [Cap; 6] = [
    (10.0, (7, 8), (3500, 2625)),
    (7.0, (3, 4), (3000, 2250)),
    (5.0, (5, 8), (2500, 1875)),
    (2.0, (3, 8), (1500, 1125)),
    (1.0, (1, 4), (1000, 750)),
    (0.5, (1, 8), (500, 375)),
];

struct Photo {
    name: &'static str,
    bytes: Bytes,
    reason: &'static str,
    orientation: u16,
}

fn photos() -> Vec<Photo> {
    let rgb = support::picture(SIZE.0 as usize, SIZE.1 as usize);
    let enc = |progressive| support::encode(&rgb, SIZE.0 as usize, SIZE.1 as usize, progressive);
    let baseline = enc(false);
    vec![
        Photo {
            name: "progressive 4:2:0",
            bytes: Bytes::from(enc(true)),
            reason: "cpu_progressive",
            orientation: 1,
        },
        Photo {
            name: "baseline 4:2:0",
            bytes: Bytes::from(baseline.clone()),
            reason: "cpu_over_cap",
            orientation: 1,
        },
        Photo {
            name: "baseline 4:2:0, orientation 6",
            bytes: Bytes::from(support::with_orientation(&baseline, 6)),
            reason: "cpu_over_cap",
            orientation: 6,
        },
    ]
}

fn decide(photo: &Photo, cap: f64) -> Result<source::Source, &'static str> {
    let decoders = op_config::formats::decoders_of_setting(None).expect("every decoder");
    source::decide(
        &photo.bytes,
        route(&photo.bytes, 0.0, cap),
        cap,
        &decoders,
        &[],
        |_| vec![640],
    )
}

#[test]
fn every_cap_reduces_every_photo_to_the_table_size_and_keeps_the_square_in_place() {
    for photo in photos() {
        for (cap, (num, denom), (fw, fh)) in CAPS {
            let name = format!("{} at {cap} MP", photo.name);
            let turned = photo.orientation == 6;
            let upright = |(w, h): (u32, u32)| if turned { (h, w) } else { (w, h) };
            let routed = route(&photo.bytes, 0.0, cap);
            assert!(matches!(routed.decoder, Decoder::Cpu(_)), "{name}");

            let source = decide(&photo, cap).unwrap_or_else(|s| panic!("{name}: refused {s}"));
            assert_eq!(source.decode_route, photo.reason, "{name}");
            assert_eq!(source.size, upright((fw, fh)), "{name}: frame size");
            let Origin::Host { scale } = source.origin else {
                panic!("{name}: not the host route");
            };
            assert_eq!((scale.num, scale.denom), (num, denom), "{name}: scale");

            let admitted = host::admit(&photo.bytes, cap).expect(&name);
            assert_eq!(admitted.photo_size, upright(SIZE), "{name}: photo size");

            let frame = decode_checked(&source.image, source.size, scale)
                .unwrap_or_else(|s| panic!("{name}: decode {s}"));
            assert_eq!((frame.width, frame.height), source.size, "{name}");
            let (cx, cy) = support::bright_centre(&frame.rgb, frame.width, frame.height);
            let (ex, ey) = support::upright_square(photo.orientation);
            let (dx, dy) = (
                (cx - ex) * f64::from(frame.width),
                (cy - ey) * f64::from(frame.height),
            );
            assert!(
                dx.abs() <= 1.0 && dy.abs() <= 1.0,
                "{name}: the square is {dx:.2}, {dy:.2} frame pixels from its place"
            );
        }
    }
}

#[test]
fn a_photo_at_or_under_the_cap_is_not_reduced() {
    for photo in photos() {
        let name = photo.name;
        let source = decide(&photo, 12.0).unwrap_or_else(|s| panic!("{name}: refused {s}"));
        let Origin::Host { scale } = source.origin else {
            // a baseline photo at the cap goes to the GPU route, which is not reduced
            assert_eq!(photo.reason, "cpu_over_cap", "{name}");
            continue;
        };
        assert!(scale.is_one(), "{name}");
    }
}
