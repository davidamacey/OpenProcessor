//! A photo of any container that is larger than the frame cap is admitted at the scale of the
//! ladder and decoded to exactly that size (`docs/design/large_photo_decode_plan.md` section 12,
//! item 5). Small corpus files stand in for large ones: the cap is set to a quarter of each file's
//! pixels, which reduces it. Except for JPEG (reduced inside libjpeg-turbo) and JPEG 2000 (reduced
//! by openjp2, then shrunk), the reduced frame is the host area filter's shrink of the full decode,
//! which `golden_area.rs` holds to OpenCV.

use std::path::Path;

use frame_engine::branches::area::resize_area;
use frame_engine::host::{admit, decode_checked};
use frame_engine::scale::{self, Scale};

const GOLDEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden");

/// A corpus file, its folder under `tests/golden`, and whether its reduced frame is exactly the
/// area shrink of the full decode.
const FILES: [(&str, &str, bool); 17] = [
    ("host", "png_rgb.png", true),
    ("host", "png_rgba16.png", true),
    ("host", "tiff_rgb.tif", true),
    ("host", "tiff_cmyk.tif", true),
    ("host", "webp_lossless.webp", true),
    ("host", "gif_p.gif", true),
    ("host", "bmp_rgb.bmp", true),
    ("host", "jpeg_progressive.jpg", false),
    ("host", "jpeg_baseline_420_small.jpg", false),
    ("host", "jpeg_cmyk.jpg", false),
    ("host", "jpeg2000_rgb.jp2", false),
    ("formats", "j2k_rgb.j2k", false),
    ("formats", "jxl_traffic.jxl", true),
    ("formats", "psd_rgb.psd", true),
    ("formats", "svg_flat.svg", true),
    ("formats", "avif_rgb.avif", true),
    ("heic", "ten_bit.heic", true),
];

fn read(folder: &str, name: &str) -> Vec<u8> {
    std::fs::read(Path::new(GOLDEN).join(folder).join(name)).expect("a corpus file")
}

#[test]
fn a_photo_over_the_cap_is_admitted_at_the_ladder_size_and_decodes_to_it() {
    for (folder, name, exact) in FILES {
        let data = read(folder, name);
        let whole = admit(&data, 100.0).unwrap_or_else(|s| panic!("{name}: {s}"));
        assert!(whole.scale.is_one(), "{name}");
        let (w, h) = whole.stored;
        let cap_pixels = u64::from(w) * u64::from(h) / 4;
        #[expect(clippy::cast_precision_loss, reason = "a small cap in megapixels")]
        let cap_mp = cap_pixels as f64 / 1e6;

        let admitted = admit(&data, cap_mp).unwrap_or_else(|s| panic!("{name}: {s} at {cap_mp}"));
        let want = scale::reduced(w, h, cap_pixels).expect("a scale fits");
        assert_eq!(admitted.scale, want, "{name}");
        assert!(!admitted.scale.is_one(), "{name}: not reduced");
        assert_eq!(admitted.stored, want.size(w, h), "{name}: stored frame");
        assert_eq!(admitted.photo_size, whole.size, "{name}: photo size");
        assert!(
            u64::from(admitted.stored.0) * u64::from(admitted.stored.1) <= cap_pixels,
            "{name}"
        );

        let frame = decode_checked(&data, admitted.size, admitted.scale)
            .unwrap_or_else(|s| panic!("{name}: decode {s}"));
        assert_eq!((frame.width, frame.height), admitted.size, "{name}");
        if exact {
            let full = decode_checked(&data, whole.size, Scale::ONE).expect(name);
            let shrunk = resize_area(
                &full.rgb,
                (full.width as usize, full.height as usize),
                (frame.width as usize, frame.height as usize),
            )
            .expect(name);
            assert_eq!(
                frame.rgb, shrunk,
                "{name}: not the area shrink of the full decode"
            );
        }
    }
}
