//! The outline of an object that the picture's edge cuts off.

use mask_outline::mask_polygon;

const SIDE: usize = 40;

#[test]
fn a_rectangle_has_its_four_corners_wherever_it_touches_the_edge() {
    for (x0, y0, x1, y1) in [
        (10, 10, 29, 24),
        (0, 0, 19, 14),
        (0, 10, 19, 24),
        (0, 25, 19, 39),
        (20, 0, 39, 14),
        (20, 25, 39, 39),
        (0, 0, 39, 39),
    ] {
        let mask: Vec<u8> = (0..SIDE * SIDE)
            .map(|i| u8::from((x0..=x1).contains(&(i % SIDE)) && (y0..=y1).contains(&(i / SIDE))))
            .collect();
        let mut corners = mask_polygon(&mask, SIDE, SIDE).unwrap_or_default();
        corners.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let at = |x: usize, y: usize| [x as f64 / SIDE as f64, y as f64 / SIDE as f64];
        assert_eq!(corners, [at(x0, y0), at(x0, y1), at(x1, y0), at(x1, y1)]);
    }
}
