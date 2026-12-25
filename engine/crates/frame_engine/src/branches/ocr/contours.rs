//! `cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)` of OpenCV 5.0.0, the call
//! the Python engine's DB post-process makes (`frame_engine/ocr/db_boxes.py`), ported from
//! `modules/imgproc/src/contours_new.cpp` and `contours_common.hpp` at the tag `5.0.0`
//! (<https://github.com/opencv/opencv/tree/5.0.0/modules/imgproc/src>).
//!
//! The Python binding always asks for the hierarchy, so the call takes the Suzuki border
//! following path, not the hierarchy-free fast path the same function has for `RETR_LIST`. What
//! the post-process reads of a contour is its point list (the minimum-area rectangle's convex hull
//! depends on the order of the points) and the order of the contours (the order of the boxes), so
//! both are reproduced step for step: the one-pixel zero border OpenCV adds, the raster scan, the
//! marks it leaves in the image (`2`, and `2 | 0x80` on a right border), a point at every change of
//! direction, and the list order: every contour is a child of the root inserted first, so the
//! answer is the reverse of the order the scan found them.

/// A point of a contour, `x, y` in the mask's pixels.
pub type Point = [i32; 2];

/// The direction codes' steps, `chainCodeDeltas`.
const DELTAS: [[isize; 2]; 8] = [
    [1, 0],
    [1, -1],
    [0, -1],
    [-1, -1],
    [-1, 0],
    [-1, 1],
    [0, 1],
    [1, 1],
];
/// `MAX_SIZE`: the direction search runs up to code 15 (twice round).
const MAX_SIZE: u8 = 16;
/// `MASK8_NEW`, a pixel of a traced border.
const NEW: i8 = 2;
/// `MASK8_NEW | MASK8_RIGHT`, a pixel of a border's right side.
const RIGHT: i8 = (0x80u8 | 0x02) as i8;

/// The padded image the scan marks, and its row step.
struct Scan {
    img: Vec<i8>,
    step: usize,
}

impl Scan {
    fn delta(&self, s: u8) -> isize {
        let [dx, dy] = DELTAS[usize::from(s % 8)];
        dx + dy * self.step as isize
    }

    fn at(&self, i: usize, s: u8) -> usize {
        i.wrapping_add_signed(self.delta(s))
    }

    /// `icvFetchContourEx<schar>` with `CHAIN_APPROX_SIMPLE`: the border from `start`, marking
    /// it, a point at every change of direction (`origin` is `start` in the mask's pixels).
    fn fetch(&mut self, start: usize, origin: Point, is_hole: bool) -> Vec<Point> {
        let i0 = start;
        let mut pt = origin;
        let mut out = Vec::new();
        let mut s_end: u8 = if is_hole { 0 } else { 4 };
        let mut s = s_end;
        let mut i1;
        loop {
            s = s.wrapping_sub(1) & 7;
            i1 = self.at(i0, s);
            if self.img[i1] != 0 || s == s_end {
                break;
            }
        }
        if s == s_end {
            self.img[i0] = RIGHT;
            out.push(pt);
            return out;
        }
        let mut i3 = i0;
        let mut prev_s = s ^ 4;
        loop {
            s_end = s;
            s = s.min(MAX_SIZE - 1);
            let mut i4 = i3;
            while s < MAX_SIZE - 1 {
                s += 1;
                i4 = self.at(i3, s);
                if self.img[i4] != 0 {
                    break;
                }
            }
            s &= 7;
            if u32::from(s).wrapping_sub(1) < u32::from(s_end) {
                self.img[i3] = RIGHT;
            } else if self.img[i3] == 1 {
                self.img[i3] = NEW;
            }
            if s != prev_s {
                out.push(pt);
            }
            prev_s = s;
            let [dx, dy] = DELTAS[usize::from(s)];
            pt = [pt[0] + dx as i32, pt[1] + dy as i32];
            if i4 == i0 && i3 == i1 {
                break;
            }
            i3 = i4;
            s = (s + 4) & 7;
        }
        out
    }
}

/// Pixels [`run_len`] compares at a time.
const RUN_BLOCK: usize = 16;

/// How many pixels at the front of `row` hold `value`. A text map is mostly one value for hundreds
/// of pixels, so whole blocks are compared before single pixels.
fn run_len(row: &[i8], value: i8) -> usize {
    let same = [value; RUN_BLOCK];
    let (blocks, _) = row.as_chunks::<RUN_BLOCK>();
    let whole = blocks.iter().take_while(|b| **b == same).count() * RUN_BLOCK;
    let rest = row[whole..].iter().take_while(|v| **v == value).count();
    whole + rest
}

/// The contours of the pixels of `map` (`w x h`, row after row) above `thresh`, in OpenCV's order.
/// The comparison is `f32`'s own, so a NaN is never above. The padded image is written straight from
/// the map: the mask in between would be a second pass over every pixel.
pub fn find_contours_above(map: &[f32], thresh: f32, w: usize, h: usize) -> Vec<Vec<Point>> {
    let step = w + 2;
    let mut img = vec![0i8; step * (h + 2)];
    let inside = img.chunks_exact_mut(step).skip(1).take(h);
    for (row, out) in map.chunks_exact(w.max(1)).zip(inside) {
        for (v, out) in row.iter().zip(&mut out[1..=w]) {
            *out = i8::from(*v > thresh);
        }
    }
    let mut scan = Scan { img, step };
    let (width, height) = (step - 1, h + 1);
    let mut found = Vec::new();
    for y in 1..height {
        let row = y * step;
        // `findNext` resumes one pixel right of the last contour's start with `prev` read again
        let (mut x, mut prev) = (1, 0i8);
        loop {
            x += run_len(&scan.img[row + x..row + width], prev);
            if x >= width {
                break;
            }
            let p = scan.img[row + x];
            let outer = prev == 0 && p == 1;
            if outer || (p == 0 && prev >= 1) {
                let sx = if outer { x } else { x - 1 };
                let origin = [sx as i32 - 1, y as i32 - 1];
                found.push(scan.fetch(row + sx, origin, !outer));
                prev = scan.img[row + x];
            } else {
                prev = p;
            }
            x += 1;
        }
    }
    found.reverse();
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A map that is 1 on `#` and 0 elsewhere, its width and its height.
    fn map(rows: &[&str]) -> (Vec<f32>, usize, usize) {
        let w = rows[0].len();
        let data = rows
            .iter()
            .flat_map(|r| r.bytes().map(|b| f32::from(u8::from(b == b'#'))))
            .collect();
        (data, w, rows.len())
    }

    #[test]
    fn a_square_is_its_four_corners_from_the_top_left_going_down() {
        // cv2.findContours of a 2 x 2 block at (1, 1) in a 5 x 5 mask
        let (m, w, h) = map(&[".....", ".##..", ".##..", ".....", "....."]);
        assert_eq!(
            find_contours_above(&m, 0.5, w, h),
            vec![vec![[1, 1], [1, 2], [2, 2], [2, 1]]]
        );
    }

    #[test]
    fn a_single_pixel_and_a_ring_give_outer_and_hole_contours_last_found_first() {
        let (m, w, h) = map(&["#....", ".....", "..###", "..#.#", "..###"]);
        let got = find_contours_above(&m, 0.5, w, h);
        assert_eq!(got.len(), 3, "the pixel, the ring and its hole: {got:?}");
        assert_eq!(got[2], vec![[0, 0]], "the pixel was found first");
        assert_eq!(got[1], vec![[2, 2], [2, 4], [4, 4], [4, 2]]);
        assert_eq!(got[0], vec![[2, 3], [3, 2], [4, 3], [3, 4]]);
        assert!(find_contours_above(&[0.0; 6], 0.5, 3, 2).is_empty());
    }

    /// The scan as it was before the runs were skipped: a mask first, then one pixel after another.
    fn pixel_by_pixel(map: &[f32], thresh: f32, w: usize, h: usize) -> Vec<Vec<Point>> {
        let step = w + 2;
        let mut img = vec![0i8; step * (h + 2)];
        for (i, v) in map.iter().enumerate() {
            img[(i / w + 1) * step + i % w + 1] = i8::from(*v > thresh);
        }
        let mut scan = Scan { img, step };
        let mut found = Vec::new();
        for y in 1..=h {
            let (mut x, mut prev) = (1, 0i8);
            while x <= w {
                let p = scan.img[y * step + x];
                let outer = prev == 0 && p == 1;
                if outer || (p == 0 && prev >= 1) {
                    let sx = if outer { x } else { x - 1 };
                    let origin = [sx as i32 - 1, y as i32 - 1];
                    found.push(scan.fetch(y * step + sx, origin, !outer));
                    prev = scan.img[y * step + x];
                } else {
                    prev = p;
                }
                x += 1;
            }
        }
        found.reverse();
        found
    }

    /// A map of runs: each run is above or not above `thresh`, `run` pixels long on average, its
    /// values taken from the ones a comparison could get wrong.
    fn random_map(rng: &mut impl FnMut(u32) -> u32, thresh: f32, len: usize, run: u32) -> Vec<f32> {
        let above = [thresh.next_up(), 1.0, f32::INFINITY];
        let not_above = [thresh, thresh.next_down(), 0.0, f32::NAN, f32::NEG_INFINITY];
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let text = rng(2) == 0;
            for _ in 0..=rng(run * 2) {
                let of: &[f32] = if text { &above } else { &not_above };
                out.push(of[rng(of.len() as u32) as usize]);
            }
        }
        out.truncate(len);
        out
    }

    #[test]
    fn skipping_runs_finds_the_contours_of_the_scan_of_every_pixel() {
        let mut state = 0x2545_f491u32;
        let mut rng = move |n: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) % n
        };
        let mut contours = 0;
        // widths around the block compared at once, and runs shorter and longer than it
        for w in [1usize, 2, 14, 15, 16, 17, 31, 32, 33, 47, 48, 64, 97] {
            for h in [1usize, 2, 19] {
                for run in [1u32, 4, 16, 60] {
                    for thresh in [0.0f32, 0.2, 0.3] {
                        let m = random_map(&mut rng, thresh, w * h, run);
                        let want = pixel_by_pixel(&m, thresh, w, h);
                        let got = find_contours_above(&m, thresh, w, h);
                        assert_eq!(got, want, "{w} x {h}, runs of {run}, above {thresh}");
                        contours += got.len();
                    }
                }
            }
        }
        assert!(contours > 1000, "{contours} contours");
    }

    #[test]
    fn a_run_ends_at_the_first_other_pixel_wherever_it_is_in_a_block() {
        for len in 0..50usize {
            assert_eq!(run_len(&vec![1; len], 1), len, "all of {len}");
            for at in 0..len {
                let mut row = vec![0i8; len];
                row[at] = RIGHT;
                assert_eq!(run_len(&row, 0), at, "{at} of {len}");
            }
        }
    }
}
