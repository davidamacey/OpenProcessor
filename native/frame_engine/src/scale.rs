//! The size rule of a photo larger than the frame cap (`docs/design/large_photo_decode_plan.md`
//! section 5): the scale a photo is decoded at, and the ceiling past which it is refused.
//!
//! A photo over the cap is decoded once, reduced, so the frame the engine holds never exceeds the
//! cap. The reduction is a fraction from the table libjpeg-turbo reports through
//! `tj3GetScalingFactors` (`tj3SetScalingFactor` accepts nothing else, "Unsupported scaling
//! factor"); the same fraction and the same rounding give the target size for every container.
//! The table is read from the library, never rebuilt as `M/8`: 6/8, 4/8 and 2/8 are not in it.
//!
//! Reference: TurboJPEG 3 API, <https://libjpeg-turbo.org/Documentation/Documentation>
//! (`tj3GetScalingFactors`, `TJSCALED`) and the `turbojpeg-sys` 1.2.0 bindings.

use std::sync::OnceLock;

use turbojpeg_sys as tj;

/// The most pixels any container may claim, whatever the cap: libheif's default
/// `max_image_size_pixels` (32768 squared). Past it a photo is `huge`.
pub const MAX_SOURCE_PIXELS: u64 = 1 << 30;

/// The longest side of a JPEG: libjpeg's `JPEG_MAX_DIMENSION` (`jmorecfg.h`). Other containers
/// have no side ceiling here; each decoder keeps its own format limit.
pub const JPEG_MAX_SIDE: u32 = 65_500;

/// A scale `num / denom` in lowest terms, at most 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Scale {
    /// Numerator.
    pub num: u32,
    /// Denominator.
    pub denom: u32,
}

impl Scale {
    /// No reduction.
    pub const ONE: Self = Self { num: 1, denom: 1 };

    /// `TJSCALED(dim, self)`: `ceil(dim * num / denom)`, the size TurboJPEG decodes to and the
    /// target of every other container.
    #[must_use]
    pub fn scaled(self, dim: u32) -> u32 {
        let n = u64::from(dim) * u64::from(self.num);
        let d = u64::from(self.denom);
        // `num <= denom`, so the quotient fits in `u32`
        u32::try_from(n.div_ceil(d)).unwrap_or(u32::MAX)
    }

    /// The size of a `width x height` picture at this scale.
    #[must_use]
    pub fn size(self, width: u32, height: u32) -> (u32, u32) {
        (self.scaled(width), self.scaled(height))
    }

    /// Whether this is no reduction.
    #[must_use]
    pub fn is_one(self) -> bool {
        self == Self::ONE
    }
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The library's table of fractions, as it reports it.
fn library_table() -> Vec<(i32, i32)> {
    let mut count: std::ffi::c_int = 0;
    // SAFETY: `count` is a live `c_int` the call writes; the call has no other input.
    let list = unsafe { tj::tj3GetScalingFactors(&raw mut count) };
    let Ok(len) = usize::try_from(count) else {
        return Vec::new();
    };
    if list.is_null() || len == 0 {
        return Vec::new();
    }
    // SAFETY: on success the call returns a pointer to `count` entries of a static table of the
    // library; it is only read, within `len`, and never freed.
    let entries = unsafe { std::slice::from_raw_parts(list, len) };
    entries.iter().map(|f| (f.num, f.denom)).collect()
}

/// The decode scales, largest first: the library's entries up to 1/1, in lowest terms, without
/// duplicates.
fn ladder() -> &'static [Scale] {
    static LADDER: OnceLock<Vec<Scale>> = OnceLock::new();
    LADDER.get_or_init(|| {
        let mut out: Vec<Scale> = library_table()
            .into_iter()
            .filter_map(|(n, d)| Some((u32::try_from(n).ok()?, u32::try_from(d).ok()?)))
            .filter(|&(n, d)| n > 0 && d > 0 && n <= d)
            .map(|(n, d)| {
                let g = gcd(n, d);
                Scale {
                    num: n / g,
                    denom: d / g,
                }
            })
            .collect();
        // a/b > c/d  <=>  a*d > c*b
        out.sort_by(|a, b| {
            (u64::from(b.num) * u64::from(a.denom)).cmp(&(u64::from(a.num) * u64::from(b.denom)))
        });
        out.dedup();
        out
    })
}

/// `OP_FRAME_ENGINE_MAX_MEGAPIXELS` as the pixel count a frame may have, cut to whole pixels.
#[must_use]
pub fn cap_pixels(max_megapixels: f64) -> u64 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a non-negative cap in pixels, cut to whole pixels"
    )]
    let pixels = (max_megapixels * 1e6).max(0.0) as u64;
    pixels
}

/// The largest scale at most 1 that brings a `width x height` photo to `cap_pixels` or fewer at the
/// sizes of [`Scale::scaled`]; [`Scale::ONE`] when it already fits. `None` when even the smallest
/// entry does not fit (only with a lowered cap): the photo is `huge`.
#[must_use]
pub fn reduced(width: u32, height: u32, cap_pixels: u64) -> Option<Scale> {
    ladder().iter().copied().find(|s| {
        let (w, h) = s.size(width, height);
        u64::from(w) * u64::from(h) <= cap_pixels
    })
}

/// Whether a source of `width x height` is within the pixel ceiling, whatever the container.
#[must_use]
pub fn within_pixel_ceiling(width: u32, height: u32) -> bool {
    u64::from(width) * u64::from(height) <= MAX_SOURCE_PIXELS
}

/// Whether a JPEG's sides are within [`JPEG_MAX_SIDE`].
#[must_use]
pub fn jpeg_sides_allowed(width: u32, height: u32) -> bool {
    width <= JPEG_MAX_SIDE && height <= JPEG_MAX_SIDE
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAP: u64 = 100_000_000;

    fn s(num: u32, denom: u32) -> Scale {
        Scale { num, denom }
    }

    #[test]
    fn the_ladder_is_the_libraries_entries_up_to_one_in_lowest_terms_largest_first() {
        assert_eq!(
            ladder(),
            [
                s(1, 1),
                s(7, 8),
                s(3, 4),
                s(5, 8),
                s(1, 2),
                s(3, 8),
                s(1, 4),
                s(1, 8)
            ]
        );
    }

    #[test]
    fn every_ladder_entry_is_an_entry_of_the_library_table() {
        let table = library_table();
        assert!(!table.is_empty());
        for entry in ladder() {
            let known = table.iter().any(|&(n, d)| {
                i64::from(n) * i64::from(entry.denom) == i64::from(d) * i64::from(entry.num)
            });
            assert!(known, "{entry:?} is not in the library table");
        }
        // the entries 6/8, 4/8 and 2/8 are never built from eighths: only their lowest terms
        for bad in [s(6, 8), s(4, 8), s(2, 8)] {
            assert!(!ladder().contains(&bad));
        }
    }

    #[test]
    fn the_plan_table_of_real_photo_sizes() {
        type Case = ((u32, u32), Scale, (u32, u32));
        let cases: [Case; 7] = [
            ((9000, 13500), s(7, 8), (7875, 11813)),
            ((9999, 14999), s(3, 4), (7500, 11250)),
            ((11648, 8736), s(7, 8), (10192, 7644)),
            ((12000, 16000), s(5, 8), (7500, 10000)),
            ((16736, 11168), s(5, 8), (10460, 6980)),
            ((23296, 17472), s(3, 8), (8736, 6552)),
            ((40000, 26000), s(1, 4), (10000, 6500)),
        ];
        for ((w, h), want, frame) in cases {
            let got = reduced(w, h, CAP).unwrap();
            assert_eq!(got, want, "{w}x{h}");
            assert_eq!(got.size(w, h), frame, "{w}x{h}");
        }
    }

    #[test]
    fn a_photo_at_or_under_the_cap_is_not_reduced() {
        assert_eq!(reduced(10_000, 10_000, CAP), Some(Scale::ONE));
        assert_eq!(reduced(4000, 3000, CAP), Some(Scale::ONE));
        assert_eq!(reduced(10_001, 10_000, CAP), Some(s(7, 8)));
    }

    #[test]
    fn scaled_rounds_up_as_tjscaled_does() {
        assert_eq!(s(3, 8).scaled(1), 1);
        assert_eq!(s(1, 8).scaled(9), 2);
        assert_eq!(s(7, 8).scaled(9000), 7875);
        assert_eq!(s(7, 8).scaled(13500), 11813);
        assert_eq!(Scale::ONE.scaled(u32::MAX), u32::MAX);
    }

    #[test]
    fn nothing_fits_a_cap_below_the_smallest_entry() {
        // 1/8 of 8000 x 8000 is 1000 x 1000
        assert_eq!(reduced(8000, 8000, 999_999), None);
        assert_eq!(reduced(8000, 8000, 1_000_000), Some(s(1, 8)));
    }

    #[test]
    fn the_pixel_ceiling_is_two_to_the_thirty() {
        assert!(within_pixel_ceiling(32_768, 32_768));
        assert!(!within_pixel_ceiling(32_768, 32_769));
        assert!(within_pixel_ceiling(1, u32::MAX >> 2));
        assert!(!within_pixel_ceiling(60_000, 60_000));
        // a long panorama has no side ceiling of its own
        assert!(within_pixel_ceiling(100_000, 5_000));
    }

    #[test]
    fn the_jpeg_side_ceiling_is_sixty_five_thousand_five_hundred() {
        assert!(jpeg_sides_allowed(65_500, 1));
        assert!(jpeg_sides_allowed(1, 65_500));
        assert!(!jpeg_sides_allowed(65_501, 1));
        assert!(!jpeg_sides_allowed(1, 65_501));
    }
}
